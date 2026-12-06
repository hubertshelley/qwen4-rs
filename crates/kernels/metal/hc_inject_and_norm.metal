// Fused Hyper-Connections residual injection + next grouped RMSNorm (`defer_write` pattern).
// Replaces `hc_inject_add` + `hc_grouped_rms_norm` in a single Metal launch, eliminating
// 80 dispatches and 80 full [B, S, 8192] global-memory round-trips per forward pass.
//
// Inputs:
//   hyper:  [N_GROUPS, D]  (flattened [B, S, HC, D], T)
//   x:      [N_TOKENS, D]  (T)
//   inject: [N_GROUPS]     (flattened [B, S, HC], T)
//   w:      [HC * D]       (T)
// Outputs:
//   h_out:  [N_GROUPS, D]  (T, updated 4-stream residual)
//   normed: [N_GROUPS, D]  (T, grouped RMSNorm of h_out)
//
// Grid: (TG_SIZE, N_GROUPS, 1), Threadgroup: (TG_SIZE, 1, 1) where TG_SIZE = 256.

constexpr int TG_SIZE = 256;
constexpr int NUM_SG = TG_SIZE / 32;
constexpr int MAX_REGS = 16; // Supports D up to 4096 in registers without reloading h_out.

int tid = static_cast<int>(thread_position_in_threadgroup.x);
int group_id = static_cast<int>(threadgroup_position_in_grid.y);
int tok_id = group_id / HC;
int stream_id = group_id % HC;

auto h_in = hyper + static_cast<long>(group_id) * D;
auto x_in = x + static_cast<long>(tok_id) * D;
auto w_in = w + static_cast<long>(stream_id) * D;
auto h_out_row = h_out + static_cast<long>(group_id) * D;
auto n_out_row = normed + static_cast<long>(group_id) * D;

float inj_val = static_cast<float>(inject[group_id]);

float regs[MAX_REGS];
float sum_sq = 0.0f;
int r = 0;
for (int i = tid; i < D; i += TG_SIZE) {
  T h_val = static_cast<T>(static_cast<float>(h_in[i]) + static_cast<float>(x_in[i]) * inj_val);
  h_out_row[i] = h_val;
  float fv = static_cast<float>(h_val);
  if (r < MAX_REGS) {
    regs[r] = fv;
  }
  ++r;
  sum_sq += fv * fv;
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
r = 0;
for (int i = tid; i < D; i += TG_SIZE) {
  float fv = (r < MAX_REGS) ? regs[r] : static_cast<float>(h_out_row[i]);
  ++r;
  n_out_row[i] = static_cast<T>((fv * inv_rms) * static_cast<float>(w_in[i]));
}
