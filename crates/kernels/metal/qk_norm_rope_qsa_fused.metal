// Zero-copy fused Q/K RMSNorm + [B, S, H, D] -> [B, H, S, D] transpose + partial NeoX RoPE
// reading directly from QSA fused `in_proj` output `[B * S, IN_STRIDE]` (`clade:DES-397` Phase 1).
//
// Layout inside each token row of `proj_all`:
//   q_and_gate: [0, HQ * 2 * D) with head `h` having Q at `[h * 2 * D .. h * 2 * D + D)`
//               and gate at `[h * 2 * D + D .. (h + 1) * 2 * D)`
//   k:          [K_OFF, K_OFF + HK * D)
//
// Inputs:
//   proj_all: [B * S, IN_STRIDE] (T, row-contiguous)
//   q_w:      [D]                (T)
//   k_w:      [D]                (T)
//   offsets:  [B]                (int32 per-request KV offset)
//   params:   [2]                (float32: [eps, -2.0 * log2(rope_theta) / rotary_dim])
//   dims:     [2]                (int32: [B, S])
// Outputs:
//   q_out:    [B, HQ, S, D]      (T)
//   k_out:    [B, HK, S, D]      (T)
//
// Grid:        (32, S * (HQ + HK), B)
// Threadgroup: (32, 1, 1)

uint lane = thread_position_in_threadgroup.x;
uint row_idx = threadgroup_position_in_grid.y;
uint b_idx = threadgroup_position_in_grid.z;

int B = dims[0];
int S = dims[1];
int total_heads = HQ + HK;

if (int(b_idx) >= B) {
  return;
}
int s_idx = int(row_idx) / total_heads;
if (s_idx >= S) {
  return;
}
int h_combined = int(row_idx) - s_idx * total_heads;
bool is_q = (h_combined < HQ);
int h_idx = is_q ? h_combined : (h_combined - HQ);
int H = is_q ? HQ : HK;

size_t tok_base = (size_t(b_idx) * size_t(S) + size_t(s_idx)) * size_t(IN_STRIDE);
size_t in_off = is_q
    ? (tok_base + size_t(h_idx) * size_t(2 * D))
    : (tok_base + size_t(K_OFF) + size_t(h_idx) * size_t(D));
size_t out_base = ((size_t(b_idx) * size_t(H) + size_t(h_idx)) * size_t(S) + size_t(s_idx)) * size_t(D);

auto in_ptr = proj_all + in_off;
auto w_ptr = is_q ? q_w : k_w;
auto out_ptr = is_q ? (q_out + out_base) : (k_out + out_base);

float eps = params[0];
float log_theta_inv = params[1];
float pos = float(offsets[b_idx] + s_idx);

float sq = 0.0f;
for (int d = int(lane); d < D; d += 32) {
  float v = float(in_ptr[d]);
  sq += v * v;
}
float inv_rms = metal::rsqrt(metal::simd_sum(sq) / float(D) + eps);

const int HALF_ROT = ROTARY_DIM / 2;
for (int j = int(lane); j < HALF_ROT; j += 32) {
  float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
  float x1 = float(in_ptr[j + HALF_ROT]) * inv_rms * float(w_ptr[j + HALF_ROT]);
  float angle = pos * metal::exp2(float(j) * log_theta_inv);
  float c_val;
  float s_val = metal::sincos(angle, c_val);
  out_ptr[j] = static_cast<T>(x0 * c_val - x1 * s_val);
  out_ptr[j + HALF_ROT] = static_cast<T>(x0 * s_val + x1 * c_val);
}

for (int d = ROTARY_DIM + int(lane); d < D; d += 32) {
  float v = float(in_ptr[d]) * inv_rms * float(w_ptr[d]);
  out_ptr[d] = static_cast<T>(v);
}
