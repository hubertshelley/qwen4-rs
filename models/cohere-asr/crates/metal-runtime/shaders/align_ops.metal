#include <metal_stdlib>
using namespace metal;

// ============================================================================
// FP32 Alignment Heads: CTC Word Timestamp Head + Dilated Word Boundary Head
// Matches `_keep_in_fp32_modules_strict = ["alignment_head"]`
// ============================================================================

/// Projects encoder hidden state [T_enc, D_enc] (bf16) through CTC head [V, D_enc] (bf16) + bias -> [T_enc, V] (f32).
kernel void ctc_head_bf16_to_f32(
    device const bfloat* h [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& t_enc [[buffer(4)]],
    constant uint& d_enc [[buffer(5)]],
    constant uint& vocab [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint v = gid.x;
    uint t = gid.y;
    if (v >= vocab || t >= t_enc) return;

    device const bfloat* hr = h + (ulong)t * (ulong)d_enc;
    device const bfloat* wr = w + (ulong)v * (ulong)d_enc;
    float acc = float(bias[v]);
    uint d4 = d_enc / 4;
    for (uint i = 0; i < d4; ++i) {
        uint b = i * 4;
        float4 hv = float4(float(hr[b]), float(hr[b + 1]), float(hr[b + 2]), float(hr[b + 3]));
        float4 wv = float4(float(wr[b]), float(wr[b + 1]), float(wr[b + 2]), float(wr[b + 3]));
        acc += dot(hv, wv);
    }
    for (uint i = d4 * 4; i < d_enc; ++i) {
        acc += float(hr[i]) * float(wr[i]);
    }
    out[(ulong)t * (ulong)vocab + (ulong)v] = acc;
}

/// Fused CohereAsrV2AlignmentHeadProjector:
///   out[t_mel, c] = (enc_proj(h18[t_mel / 8])[c] + sub[t_mel % 8, c])  [if t_mel / 8 < T_enc else 0]
///                 + mel_proj_conv1d(mel, k=5, p=2)[t_mel, c]
/// Layout: out is [T_mel, C_align] (row-major, FP32).
kernel void boundary_projector_f32(
    device const bfloat* h18 [[buffer(0)]],       // [T_enc, D_enc]
    device const bfloat* enc_w [[buffer(1)]],     // [C_align, D_enc]
    device const bfloat* enc_b [[buffer(2)]],     // [C_align]
    device const bfloat* sub [[buffer(3)]],       // [subsampling_factor, C_align]
    device const float* mel [[buffer(4)]],        // [T_mel, num_mel_bins]
    device const bfloat* mel_w [[buffer(5)]],     // [C_align, num_mel_bins, 5]
    device const bfloat* mel_b [[buffer(6)]],     // [C_align]
    device float* out [[buffer(7)]],              // [T_mel, C_align]
    constant uint& t_mel [[buffer(8)]],
    constant uint& t_enc [[buffer(9)]],
    constant uint& d_enc [[buffer(10)]],
    constant uint& num_mel [[buffer(11)]],
    constant uint& c_align [[buffer(12)]],
    constant uint& sub_factor [[buffer(13)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint tm = gid.y;
    if (c >= c_align || tm >= t_mel) return;

    // 1. Encoder projection + subframe embedding
    uint te = tm / sub_factor;
    uint sf = tm % sub_factor;
    float enc_val = 0.0f;
    if (te < t_enc) {
        device const bfloat* hr = h18 + (ulong)te * (ulong)d_enc;
        device const bfloat* wr = enc_w + (ulong)c * (ulong)d_enc;
        enc_val = float(enc_b[c]) + float(sub[(ulong)sf * (ulong)c_align + (ulong)c]);
        for (uint d = 0; d < d_enc; ++d) {
            enc_val += float(hr[d]) * float(wr[d]);
        }
    }

    // 2. Mel Conv1d (in=num_mel, out=c_align, k=5, pad=2)
    float mel_val = float(mel_b[c]);
    device const bfloat* mw_c = mel_w + (ulong)c * (ulong)num_mel * 5;
    for (int k = 0; k < 5; ++k) {
        int ti = int(tm) + k - 2;
        if (ti < 0 || ti >= int(t_mel)) continue;
        device const float* mr = mel + (ulong)ti * (ulong)num_mel;
        for (uint m = 0; m < num_mel; ++m) {
            mel_val += mr[m] * float(mw_c[(ulong)m * 5 + (ulong)k]);
        }
    }

    out[(ulong)tm * (ulong)c_align + (ulong)c] = enc_val + mel_val;
}

/// Exact MaskedGroupNorm(num_groups=1) over [0 .. valid_t) x [0 .. C).
/// Single threadgroup (256 threads) computes global mean & unbiased=False var, then normalizes.
/// Input/Output layout: [T_mel, C] (FP32). Masked frames (t >= valid_t) are set to 0.
kernel void masked_groupnorm1_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& t_mel [[buffer(4)]],
    constant uint& valid_t [[buffer(5)]],
    constant uint& c_dim [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_sum[256];
    threadgroup float s_sq[256];

    ulong total_valid = (ulong)valid_t * (ulong)c_dim;
    float local_sum = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        local_sum += x[i];
    }
    s_sum[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = (total_valid > 0) ? (s_sum[0] / float(total_valid)) : 0.0f;

    float local_sq = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        float d = x[i] - mean;
        local_sq += d * d;
    }
    s_sq[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float var = (total_valid > 0) ? (s_sq[0] / float(total_valid)) : 0.0f;
    float inv_std = rsqrt(var + 1e-5f);

    ulong total_all = (ulong)t_mel * (ulong)c_dim;
    for (ulong i = tid; i < total_all; i += tg_size) {
        uint t = uint(i / c_dim);
        uint c = uint(i % c_dim);
        if (t >= valid_t) {
            out[i] = 0.0f;
        } else {
            out[i] = (x[i] - mean) * inv_std * float(weight[c]) + float(bias[c]);
        }
    }
}

/// Exact GELU helper (erf polynomial approximation accurate to <1.5e-7).
static inline float exact_gelu(float x) {
    // Abramowitz & Stegun 7.1.26 for erf(z)
    float z = x * 0.7071067811865475f;
    float sign = (z < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_v = sign * (1.0f - poly * exp(-a * a));
    return 0.5f * x * (1.0f + erf_v);
}

/// Dilated Conv1d(C -> C, k=5, dilation=d, padding=2*d) + exact GELU.
/// Input/Output: [T_mel, C] (FP32), Weight: [C, C, 5] (bf16), Bias: [C] (bf16).
kernel void boundary_dilated_conv_gelu_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& t_mel [[buffer(4)]],
    constant uint& c_dim [[buffer(5)]],
    constant uint& dilation [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint tm = gid.y;
    if (co >= c_dim || tm >= t_mel) return;

    device const bfloat* w_co = w + (ulong)co * (ulong)c_dim * 5;
    float acc = float(bias[co]);
    int pad = int(2 * dilation);
    for (int k = 0; k < 5; ++k) {
        int ti = int(tm) + k * int(dilation) - pad;
        if (ti < 0 || ti >= int(t_mel)) continue;
        device const float* xr = x + (ulong)ti * (ulong)c_dim;
        for (uint ci = 0; ci < c_dim; ++ci) {
            acc += xr[ci] * float(w_co[(ulong)ci * 5 + (ulong)k]);
        }
    }
    out[(ulong)tm * (ulong)c_dim + (ulong)co] = exact_gelu(acc);
}

/// Pointwise 1x1 Conv1d(C_in -> C_out) with optional residual addition and optional valid_t mask.
/// Input: [T_mel, C_in] (FP32), Weight: [C_out, C_in, 1] (bf16), Bias: [C_out] (bf16),
/// Residual: [T_mel, C_out] (FP32), Output: [T_mel, C_out] (FP32).
kernel void boundary_pw_conv_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& t_mel [[buffer(5)]],
    constant uint& valid_t [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& add_residual [[buffer(9)]],
    constant uint& apply_mask [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint tm = gid.y;
    if (co >= c_out || tm >= t_mel) return;

    ulong out_idx = (ulong)tm * (ulong)c_out + (ulong)co;
    if (apply_mask != 0 && tm >= valid_t) {
        out[out_idx] = 0.0f;
        return;
    }

    device const float* xr = x + (ulong)tm * (ulong)c_in;
    device const bfloat* wr = w + (ulong)co * (ulong)c_in;
    float acc = float(bias[co]);
    for (uint ci = 0; ci < c_in; ++ci) {
        acc += xr[ci] * float(wr[ci]);
    }
    if (add_residual != 0) {
        acc += residual[out_idx];
    }
    out[out_idx] = acc;
}
