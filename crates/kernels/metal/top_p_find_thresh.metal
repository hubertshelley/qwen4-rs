// Finds exact `top_p` nucleus cutoff threshold from the 2048-bin fixed-point histogram
// produced by `top_p_histogram.metal` in a single threadgroup per row (`clade:DES-397` Phase 1).
//
// Inputs:
//   hist:     [M, 2048] (uint32)
//   max_bits: [M]       (uint32)
//   top_p:    [1]       (float32)
// Output:
//   thresh:   [M, 1]    (float32, clamped <= max_p so top-1 token is always retained)
//
// Grid: (256, M, 1), Threadgroup: (256, 1, 1).

constexpr int NUM_BINS = 2048;
constexpr int BINS_PER_THREAD = 8;
constexpr float FP_SCALE = 268435456.0f; // 2^28

int tid = static_cast<int>(thread_position_in_threadgroup.x);
int lane = static_cast<int>(thread_index_in_simdgroup);
int sg_id = tid >> 5;
int m = static_cast<int>(threadgroup_position_in_grid.y);

auto h_row = hist + static_cast<long>(m) * NUM_BINS;

// Step 1: Each thread sums its contiguous 8-bin block `[tid*8 .. tid*8 + 7]`.
uint local_vals[BINS_PER_THREAD];
uint local_sum = 0u;
int base = tid * BINS_PER_THREAD;
for (int i = 0; i < BINS_PER_THREAD; ++i) {
  uint v = h_row[base + i];
  local_vals[i] = v;
  local_sum += v;
}

// Step 2: Simdgroup inclusive prefix sum across 32 threads.
uint sg_incl = simd_prefix_inclusive_sum(local_sum);
uint sg_excl = sg_incl - local_sum;

threadgroup uint sg_totals[8];
if (lane == 31) {
  sg_totals[sg_id] = sg_incl;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Step 3: Prefix sum across the 8 simdgroups in simdgroup 0.
threadgroup uint sg_offsets[8];
if (sg_id == 0 && lane < 8) {
  uint t = sg_totals[lane];
  uint incl = simd_prefix_inclusive_sum(t);
  sg_offsets[lane] = incl - t;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint thread_offset = sg_offsets[sg_id] + sg_excl;
uint target_q = static_cast<uint>(clamp(top_p[0], 0.0f, 1.0f) * FP_SCALE);

// Step 4: Find the smallest bin index `b*` whose inclusive cumulative sum >= target_q.
threadgroup atomic_uint first_bin;
if (tid == 0) {
  atomic_store_explicit(&first_bin, static_cast<uint>(NUM_BINS), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint running = thread_offset;
for (int i = 0; i < BINS_PER_THREAD; ++i) {
  running += local_vals[i];
  if (running >= target_q) {
    atomic_fetch_min_explicit(&first_bin, static_cast<uint>(base + i), memory_order_relaxed);
    break;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0) {
  uint b_star = atomic_load_explicit(&first_bin, memory_order_relaxed);
  float max_p = as_type<float>(max_bits[m]);
  float cutoff;
  if (b_star >= static_cast<uint>(NUM_BINS - 1)) {
    cutoff = 0.0f;
  } else {
    cutoff = exp2(-static_cast<float>(b_star + 1u) / 64.0f);
  }
  // Never drop the top-1 token even under FP32 rounding.
  thresh[m] = min(cutoff, max_p);
}
