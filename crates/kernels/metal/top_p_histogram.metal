// Single-pass 2048-bin log-space probability histogram + exact max_p tracker for sort-free
// GPU `top_p` nucleus sampling (`clade:DES-397` Phase 1).
//
// Replaces 14 iterations of `select + sum_axis` (70 Metal launches) with 1 coalesced DRAM pass.
// Uses 28-bit fixed-point scaling (`2^28 = 268435456`, max sum <= 2^28 << u32::MAX) for fast,
// overflow-free `atomic_uint` accumulation on all Apple Silicon GPUs.
//
// Inputs:
//   probs:    [M, V] (float32, normalized probability rows)
// Outputs (atomic_outputs = true, init_value = 0):
//   hist:     [M, 2048] (uint32 fixed-point mass per log2 bin, 64 bins/octave)
//   max_bits: [M]       (uint32 IEEE-754 bit pattern of row max probability)
//
// Grid: (256, NUM_BLOCKS, M), Threadgroup: (256, 1, 1).

constexpr int NUM_BINS = 2048;
constexpr float FP_SCALE = 268435456.0f; // 2^28

int tid = static_cast<int>(thread_position_in_threadgroup.x);
int block_id = static_cast<int>(threadgroup_position_in_grid.y);
int num_blocks = static_cast<int>(threadgroups_per_grid.y);
int m = static_cast<int>(threadgroup_position_in_grid.z);

threadgroup atomic_uint local_bins[NUM_BINS];
threadgroup atomic_uint local_max;

for (int b = tid; b < NUM_BINS; b += 256) {
  atomic_store_explicit(&local_bins[b], 0u, memory_order_relaxed);
}
if (tid == 0) {
  atomic_store_explicit(&local_max, 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

auto row = probs + static_cast<long>(m) * V;
int stride = num_blocks * 256;
int start = block_id * 256 + tid;

uint thread_max_bits = 0u;
for (int i = start; i < V; i += stride) {
  float p = row[i];
  if (p > 0.0f) {
    uint bits = as_type<uint>(p);
    if (bits > thread_max_bits) {
      thread_max_bits = bits;
    }
    int bin = clamp(static_cast<int>(-64.0f * log2(p)), 0, NUM_BINS - 1);
    uint q = static_cast<uint>(min(p, 1.0f) * FP_SCALE + 0.5f);
    if (q > 0u) {
      atomic_fetch_add_explicit(&local_bins[bin], q, memory_order_relaxed);
    }
  }
}

uint sg_max = simd_max(thread_max_bits);
if (thread_index_in_simdgroup == 0 && sg_max > 0u) {
  atomic_fetch_max_explicit(&local_max, sg_max, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

device atomic_uint* g_hist = hist + static_cast<long>(m) * NUM_BINS;
for (int b = tid; b < NUM_BINS; b += 256) {
  uint val = atomic_load_explicit(&local_bins[b], memory_order_relaxed);
  if (val > 0u) {
    atomic_fetch_add_explicit(&g_hist[b], val, memory_order_relaxed);
  }
}
if (tid == 0) {
  uint lm = atomic_load_explicit(&local_max, memory_order_relaxed);
  if (lm > 0u) {
    atomic_fetch_max_explicit(&max_bits[m], lm, memory_order_relaxed);
  }
}
