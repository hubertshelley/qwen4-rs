// Mega-fused Gated DeltaNet pre-recurrence kernel (`clade:DES-397` Phase 2).
//
// Replaces 9 separate ops per layer (270 -> 30 launches/step across 30 DeltaNet layers):
//   concat(conv_state, mixed_qkv) + contiguous(new_conv_state) + depthwise conv1d(K=4) +
//   SiLU + split(q, k, v) + rms_norm(q) * inv_scale_sq + rms_norm(k) * inv_scale
// while reading `mixed_qkv` directly from the fused `in_proj` buffer `[B, S, IN_STRIDE]`
// with zero intermediate split/copy!
//
// Inputs:
//   proj_all:   [B * S, IN_STRIDE]   (T, row-contiguous; mixed_qkv lives at cols [0..CONV_DIM))
//   conv_state: [B, KEEP, CONV_DIM]  (T, row-contiguous; KEEP = CONV_K - 1 = 3)
//   conv_w:     [CONV_DIM, CONV_K]   (T, row-contiguous depthwise weights)
//   dims:       [1]                  (int32: [S])
// Outputs:
//   q_out:          [B, S, HK, D]         (T, L2-normalized * 1/sqrt(D))
//   k_out:          [B, S, HK, D]         (T, L2-normalized)
//   v_out:          [B, S, HV, D]         (T, conv1d + SiLU)
//   new_conv_state: [B, KEEP, CONV_DIM]   (T, trailing KEEP raw inputs)
//
// Grid: (32, TOTAL_HEADS, B * S), Threadgroup: (32, 4, 1)
// where TOTAL_HEADS = 2 * HK + HV (= 64 for Qwen4-35B-A3B), D == 128 (4 elems/lane).

int lane = static_cast<int>(thread_index_in_simdgroup);
int head = static_cast<int>(thread_position_in_grid.y);
int bs = static_cast<int>(thread_position_in_grid.z);

constexpr int TOTAL_HEADS = 2 * HK + HV;
constexpr int CONV_DIM = TOTAL_HEADS * D;
constexpr int KEEP = CONV_K - 1;
constexpr int ELEMS = D / 32;

if (head >= TOTAL_HEADS) {
  return;
}

int S = dims[0];
int b = bs / S;
int s = bs - b * S;

auto cs_base = conv_state + static_cast<long>(b) * (KEEP * CONV_DIM);
auto proj_b = proj_all + static_cast<long>(b) * (S * IN_STRIDE);

float vals[ELEMS];
float sum_sq = 0.0f;

for (int i = 0; i < ELEMS; ++i) {
  int d_idx = lane + i * 32;
  int ch = head * D + d_idx;
  auto cw = conv_w + static_cast<long>(ch) * CONV_K;

  float acc = 0.0f;
  for (int k = 0; k < CONV_K; ++k) {
    int t_in = s + k - KEEP;
    float x_tap;
    if (t_in < 0) {
      x_tap = static_cast<float>(cs_base[static_cast<long>(t_in + KEEP) * CONV_DIM + ch]);
    } else {
      x_tap = static_cast<float>(proj_b[static_cast<long>(t_in) * IN_STRIDE + ch]);
    }
    acc = fma(x_tap, static_cast<float>(cw[k]), acc);
  }
  float silu_v = acc / (1.0f + exp(-acc));
  vals[i] = silu_v;
  if (head < 2 * HK) {
    sum_sq = fma(silu_v, silu_v, sum_sq);
  }

  // Last sequence step `s == S - 1` writes the updated trailing `KEEP` conv_state rows.
  if (s == S - 1) {
    auto ncs_base = new_conv_state + static_cast<long>(b) * (KEEP * CONV_DIM);
    for (int k = 0; k < KEEP; ++k) {
      int t_src = S - KEEP + k;
      T v_st;
      if (t_src < 0) {
        v_st = cs_base[static_cast<long>(t_src + KEEP) * CONV_DIM + ch];
      } else {
        v_st = proj_b[static_cast<long>(t_src) * IN_STRIDE + ch];
      }
      ncs_base[static_cast<long>(k) * CONV_DIM + ch] = v_st;
    }
  }
}

if (head < HK) {
  // Q head: L2-norm * (1 / sqrt(D)) matches `rms_norm(q, 1e-6/D) * (1/D)` identically.
  float total_sq = simd_sum(sum_sq);
  float scale = rsqrt(total_sq + 1e-6f) * rsqrt(static_cast<float>(D));
  long out_base = (static_cast<long>(bs) * HK + head) * D;
  for (int i = 0; i < ELEMS; ++i) {
    q_out[out_base + lane + i * 32] = static_cast<T>(vals[i] * scale);
  }
} else if (head < 2 * HK) {
  // K head: L2-norm matches `rms_norm(k, 1e-6/D) * (1/sqrt(D))` identically.
  int kh = head - HK;
  float total_sq = simd_sum(sum_sq);
  float scale = rsqrt(total_sq + 1e-6f);
  long out_base = (static_cast<long>(bs) * HK + kh) * D;
  for (int i = 0; i < ELEMS; ++i) {
    k_out[out_base + lane + i * 32] = static_cast<T>(vals[i] * scale);
  }
} else {
  // V head: pass-through conv1d + SiLU.
  int vh = head - 2 * HK;
  long out_base = (static_cast<long>(bs) * HV + vh) * D;
  for (int i = 0; i < ELEMS; ++i) {
    v_out[out_base + lane + i * 32] = static_cast<T>(vals[i]);
  }
}
