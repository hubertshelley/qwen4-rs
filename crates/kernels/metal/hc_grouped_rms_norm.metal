// Fused 4-stream grouped RMSNorm for Hyper-Connections & PLE (`group_size == D`).
// Replaces reshape -> fast::rms_norm -> reshape -> multiply in a single launch (81x/token).
//
// Inputs:
//   x: [N_GROUPS, D] (flattened from [B, S, HC, D], T)
//   w: [HC * D]      (T, indexed by (group_idx % HC) * D + d)
// Output:
//   out: [N_GROUPS, D] (T)
//
// Grid: (TG_SIZE, N_GROUPS, 1), Threadgroup: (TG_SIZE, 1, 1) where TG_SIZE = 256 (8 simdgroups).

constexpr int TG_SIZE = 256;
constexpr int NUM_SG = TG_SIZE / 32;

int tid = static_cast<int>(thread_position_in_threadgroup.x);
int group_id = static_cast<int>(threadgroup_position_in_grid.y);
int stream_id = group_id % HC;

auto x_row = x + static_cast<long>(group_id) * D;
auto w_row = w + static_cast<long>(stream_id) * D;
auto o_row = out + static_cast<long>(group_id) * D;

float sum_sq = 0.0f;
for (int i = tid; i < D; i += TG_SIZE) {
  float v = static_cast<float>(x_row[i]);
  sum_sq += v * v;
}
sum_sq = simd_sum(sum_sq);

threadgroup float sg_sums[NUM_SG];
int sg_id = tid >> 5;
int lane = tid & 31;
if (lane == 0) {
  sg_sums[sg_id] = sum_sq;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = 0.0f;
if (sg_id == 0) {
  total = (lane < NUM_SG) ? sg_sums[lane] : 0.0f;
  total = simd_sum(total);
  if (lane == 0) {
    sg_sums[0] = rsqrt(total / static_cast<float>(D) + EPS);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float inv_rms = sg_sums[0];
for (int i = tid; i < D; i += TG_SIZE) {
  float v = static_cast<float>(x_row[i]) * inv_rms;
  o_row[i] = static_cast<T>(v * static_cast<float>(w_row[i]));
}
