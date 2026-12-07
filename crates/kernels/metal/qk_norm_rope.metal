// Fused Q/K RMSNorm + [B, S, H, D] -> [B, H, S, D] transpose + partial NeoX RoPE
// with per-batch heterogeneous offsets (`clade:RFC-62` P2 `qk_norm_rope.metal`).
//
// Inputs:
//   q_in:    [B, S, HQ, D] (row-contiguous)
//   k_in:    [B, S, HK, D] (row-contiguous)
//   q_w:     [D]           (RMSNorm weight, 1+w already folded)
//   k_w:     [D]           (RMSNorm weight, 1+w already folded)
//   offsets: [B]           (int32 per-request KV offset)
//   params:  [2]           (float32: [eps, -2.0 * log2(rope_theta) / rotary_dim])
//   dims:    [2]           (int32: [B, S])
// Outputs:
//   q_out:   [B, HQ, S, D]
//   k_out:   [B, HK, S, D]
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

size_t in_base = ((size_t(b_idx) * size_t(S) + size_t(s_idx)) * size_t(H) + size_t(h_idx)) * size_t(D);
size_t out_base = ((size_t(b_idx) * size_t(H) + size_t(h_idx)) * size_t(S) + size_t(s_idx)) * size_t(D);

const device T* in_ptr = is_q ? (q_in + in_base) : (k_in + in_base);
const device T* w_ptr = is_q ? q_w : k_w;
device T* out_ptr = is_q ? (q_out + out_base) : (k_out + out_base);

float eps = params[0];
float log_theta_inv = params[1];
float pos = float(offsets[b_idx] + s_idx);

// Pass 1: simdgroup RMS reduction in float32.
float sq = 0.0f;
for (int d = int(lane); d < D; d += 32) {
    float v = float(in_ptr[d]);
    sq += v * v;
}
float inv_rms = metal::rsqrt(metal::simd_sum(sq) / float(D) + eps);

// Pass 2a: rotary subspace [0, ROTARY_DIM) using NeoX half-split pairing (j, j + HALF_ROT).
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

// Pass 2b: pass-through tail [ROTARY_DIM, D) with RMSNorm + weight only.
for (int d = ROTARY_DIM + int(lane); d < D; d += 32) {
    float v = float(in_ptr[d]) * inv_rms * float(w_ptr[d]);
    out_ptr[d] = static_cast<T>(v);
}
