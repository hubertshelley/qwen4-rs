#include "common.cuh"

// ============================================================================
// FP32 Alignment Heads: CTC Word Timestamp Head + Dilated Word Boundary Head
// Matches `_keep_in_fp32_modules_strict = ["alignment_head"]`
// ============================================================================

/// Projects encoder hidden state [T_enc, D_enc] (bf16) through CTC head [V, D_enc] (bf16) + bias -> [T_enc, V] (f32).
TENSA_KERNEL ctc_head_bf16_to_f32(
    TENSA_GRID_PARAM,
    const bfloat* h,
    const bfloat* w,
    const bfloat* bias,
    float* out,
    uint t_enc,
    uint d_enc,
    uint vocab
) {
    const uint3 gid = thread_position_in_grid();
    const uint v = gid.x;
    const uint t = gid.y;
    if (v >= vocab || t >= t_enc) return;

    const bfloat* hr = h + static_cast<ulong>(t) * static_cast<ulong>(d_enc);
    const bfloat* wr = w + static_cast<ulong>(v) * static_cast<ulong>(d_enc);
    float acc = static_cast<float>(bias[v]);
    const uint d4 = d_enc / 4u;
    for (uint i = 0; i < d4; ++i) {
        const uint b = i * 4u;
        const float4 hv = make_float4(
            static_cast<float>(hr[b]),
            static_cast<float>(hr[b + 1u]),
            static_cast<float>(hr[b + 2u]),
            static_cast<float>(hr[b + 3u])
        );
        const float4 wv = make_float4(
            static_cast<float>(wr[b]),
            static_cast<float>(wr[b + 1u]),
            static_cast<float>(wr[b + 2u]),
            static_cast<float>(wr[b + 3u])
        );
        acc += tensa_dot4(hv, wv);
    }
    for (uint i = d4 * 4u; i < d_enc; ++i) {
        acc = fmaf(static_cast<float>(hr[i]), static_cast<float>(wr[i]), acc);
    }
    out[static_cast<ulong>(t) * static_cast<ulong>(vocab) + static_cast<ulong>(v)] = acc;
}

/// Fused CohereAsrV2AlignmentHeadProjector:
///   out[t_mel, c] = (enc_proj(h18[t_mel / 8])[c] + sub[t_mel % 8, c])  [if t_mel / 8 < T_enc else 0]
///                 + mel_proj_conv1d(mel, k=5, p=2)[t_mel, c]
/// Layout: out is [T_mel, C_align] (row-major, FP32).
TENSA_KERNEL boundary_projector_f32(
    TENSA_GRID_PARAM,
    const bfloat* h18,       // [T_enc, D_enc]
    const bfloat* enc_w,     // [C_align, D_enc]
    const bfloat* enc_b,     // [C_align]
    const bfloat* sub,       // [subsampling_factor, C_align]
    const float* mel,        // [T_mel, num_mel_bins]
    const bfloat* mel_w,     // [C_align, num_mel_bins, 5]
    const bfloat* mel_b,     // [C_align]
    float* out,              // [T_mel, C_align]
    uint t_mel,
    uint t_enc,
    uint d_enc,
    uint num_mel,
    uint c_align,
    uint sub_factor
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint tm = gid.y;
    if (c >= c_align || tm >= t_mel) return;

    // 1. Encoder projection + subframe embedding
    const uint te = tm / sub_factor;
    const uint sf = tm % sub_factor;
    float enc_val = 0.0f;
    if (te < t_enc) {
        const bfloat* hr = h18 + static_cast<ulong>(te) * static_cast<ulong>(d_enc);
        const bfloat* wr = enc_w + static_cast<ulong>(c) * static_cast<ulong>(d_enc);
        enc_val = static_cast<float>(enc_b[c]) + static_cast<float>(sub[static_cast<ulong>(sf) * static_cast<ulong>(c_align) + static_cast<ulong>(c)]);
        for (uint d = 0; d < d_enc; ++d) {
            enc_val = fmaf(static_cast<float>(hr[d]), static_cast<float>(wr[d]), enc_val);
        }
    }

    // 2. Mel Conv1d (in=num_mel, out=c_align, k=5, pad=2)
    float mel_val = static_cast<float>(mel_b[c]);
    const bfloat* mw_c = mel_w + static_cast<ulong>(c) * static_cast<ulong>(num_mel) * 5u;
    for (int k = 0; k < 5; ++k) {
        const int ti = static_cast<int>(tm) + k - 2;
        if (ti < 0 || ti >= static_cast<int>(t_mel)) continue;
        const float* mr = mel + static_cast<ulong>(ti) * static_cast<ulong>(num_mel);
        for (uint m = 0; m < num_mel; ++m) {
            mel_val = fmaf(mr[m], static_cast<float>(mw_c[static_cast<ulong>(m) * 5u + static_cast<ulong>(k)]), mel_val);
        }
    }

    out[static_cast<ulong>(tm) * static_cast<ulong>(c_align) + static_cast<ulong>(c)] = enc_val + mel_val;
}

/// Exact MaskedGroupNorm(num_groups=1) over [0 .. valid_t) x [0 .. C).
/// Single threadgroup (256 threads) computes global mean & unbiased=False var, then normalizes.
/// Input/Output layout: [T_mel, C] (FP32). Masked frames (t >= valid_t) are set to 0.
TENSA_KERNEL masked_groupnorm1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* weight,
    const bfloat* bias,
    float* out,
    uint t_mel,
    uint valid_t,
    uint c_dim
) {
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    const ulong total_valid = static_cast<ulong>(valid_t) * static_cast<ulong>(c_dim);
    float local_sum = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        local_sum += x[i];
    }
    s_sum[tid] = local_sum;
    __syncthreads();
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    const float mean = (total_valid > 0u) ? (s_sum[0] / static_cast<float>(total_valid)) : 0.0f;

    float local_sq = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        const float d = x[i] - mean;
        local_sq = fmaf(d, d, local_sq);
    }
    s_sq[tid] = local_sq;
    __syncthreads();
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        __syncthreads();
    }
    const float var = (total_valid > 0u) ? (s_sq[0] / static_cast<float>(total_valid)) : 0.0f;
    const float inv_std = rsqrtf(var + 1e-5f);

    const ulong total_all = static_cast<ulong>(t_mel) * static_cast<ulong>(c_dim);
    for (ulong i = tid; i < total_all; i += tg_size) {
        const uint t = static_cast<uint>(i / c_dim);
        const uint c = static_cast<uint>(i % c_dim);
        if (t >= valid_t) {
            out[i] = 0.0f;
        } else {
            out[i] = fmaf((x[i] - mean) * inv_std, static_cast<float>(weight[c]), static_cast<float>(bias[c]));
        }
    }
}

/// Dilated Conv1d(C -> C, k=5, dilation=d, padding=2*d) + exact GELU.
/// Input/Output: [T_mel, C] (FP32), Weight: [C, C, 5] (bf16), Bias: [C] (bf16).
TENSA_KERNEL boundary_dilated_conv_gelu_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* w,
    const bfloat* bias,
    float* out,
    uint t_mel,
    uint c_dim,
    uint dilation
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint tm = gid.y;
    if (co >= c_dim || tm >= t_mel) return;

    const bfloat* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(c_dim) * 5u;
    float acc = static_cast<float>(bias[co]);
    const int pad = static_cast<int>(2u * dilation);
    for (int k = 0; k < 5; ++k) {
        const int ti = static_cast<int>(tm) + k * static_cast<int>(dilation) - pad;
        if (ti < 0 || ti >= static_cast<int>(t_mel)) continue;
        const float* xr = x + static_cast<ulong>(ti) * static_cast<ulong>(c_dim);
        for (uint ci = 0; ci < c_dim; ++ci) {
            acc = fmaf(xr[ci], static_cast<float>(w_co[static_cast<ulong>(ci) * 5u + static_cast<ulong>(k)]), acc);
        }
    }
    out[static_cast<ulong>(tm) * static_cast<ulong>(c_dim) + static_cast<ulong>(co)] = tensa_gelu_exact_f32(acc);
}

/// Pointwise 1x1 Conv1d(C_in -> C_out) with optional residual addition and optional valid_t mask.
/// Input: [T_mel, C_in] (FP32), Weight: [C_out, C_in, 1] (bf16), Bias: [C_out] (bf16),
/// Residual: [T_mel, C_out] (FP32), Output: [T_mel, C_out] (FP32).
TENSA_KERNEL boundary_pw_conv_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* w,
    const bfloat* bias,
    const float* residual,
    float* out,
    uint t_mel,
    uint valid_t,
    uint c_in,
    uint c_out,
    uint add_residual,
    uint apply_mask
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint tm = gid.y;
    if (co >= c_out || tm >= t_mel) return;

    const ulong out_idx = static_cast<ulong>(tm) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
    if (apply_mask != 0u && tm >= valid_t) {
        out[out_idx] = 0.0f;
        return;
    }

    const float* xr = x + static_cast<ulong>(tm) * static_cast<ulong>(c_in);
    const bfloat* wr = w + static_cast<ulong>(co) * static_cast<ulong>(c_in);
    float acc = static_cast<float>(bias[co]);
    for (uint ci = 0; ci < c_in; ++ci) {
        acc = fmaf(xr[ci], static_cast<float>(wr[ci]), acc);
    }
    if (add_residual != 0u) {
        acc += residual[out_idx];
    }
    out[out_idx] = acc;
}
