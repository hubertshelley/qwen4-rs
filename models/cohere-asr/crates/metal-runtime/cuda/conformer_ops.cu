#include "common.cuh"

// ============================================================================
// FastConformer Subsampler (8x Conv2d) + Conformer Conv Module + Encoder Attn
// ============================================================================

/// Standard 2D Conv (layer 0 of subsampler):
/// Input: [1, T_in, F_in] (row-major [T_in, F_in]), Output: [C_out, T_out, F_out] (NCHW)
/// with k=3, s=2, p=1, SiLU activation, and zeroing for t_out >= valid_t_out.
TENSA_KERNEL subsampler_conv0_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    const bfloat* w,     // [C_out, 1, 3, 3]
    const bfloat* bias,  // [C_out]
    bfloat* out,         // [C_out, T_out, F_out]
    uint t_in,
    uint f_in,
    uint c_out,
    uint t_out,
    uint f_out,
    uint valid_t_out
) {
    const uint3 gid = thread_position_in_grid();
    const uint fo = gid.x;
    const uint to = gid.y;
    const uint co = gid.z;
    if (fo >= f_out || to >= t_out || co >= c_out) return;

    const ulong out_idx = (static_cast<ulong>(co) * static_cast<ulong>(t_out) + static_cast<ulong>(to)) * static_cast<ulong>(f_out) + static_cast<ulong>(fo);
    if (to >= valid_t_out) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    const bfloat* w_c = w + static_cast<ulong>(co) * 9u;
    float acc = static_cast<float>(bias[co]);
    const int ti0 = static_cast<int>(to) * 2 - 1;
    const int fi0 = static_cast<int>(fo) * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        const int ti = ti0 + kt;
        if (ti < 0 || ti >= static_cast<int>(t_in)) continue;
        for (int kf = 0; kf < 3; ++kf) {
            const int fi = fi0 + kf;
            if (fi < 0 || fi >= static_cast<int>(f_in)) continue;
            acc = fmaf(
                static_cast<float>(x[static_cast<ulong>(ti) * static_cast<ulong>(f_in) + static_cast<ulong>(fi)]),
                static_cast<float>(w_c[kt * 3 + kf]),
                acc
            );
        }
    }
    out[out_idx] = bfloat(tensa_silu_f32(acc));
}

/// Depthwise 2D Conv (subsampler layers 2 and 5):
/// Input: [C, T_in, F_in], Weight: [C, 1, 3, 3], Output: [C, T_out, F_out], k=3, s=2, p=1.
/// Zeroes t_out >= valid_t_out (matches NeMo masking after each Conv2d).
TENSA_KERNEL subsampler_dw_conv2d_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    const bfloat* w,
    const bfloat* bias,
    bfloat* out,
    uint channels,
    uint t_in,
    uint f_in,
    uint t_out,
    uint f_out,
    uint valid_t_out
) {
    const uint3 gid = thread_position_in_grid();
    const uint fo = gid.x;
    const uint to = gid.y;
    const uint c = gid.z;
    if (fo >= f_out || to >= t_out || c >= channels) return;

    const ulong out_idx = (static_cast<ulong>(c) * static_cast<ulong>(t_out) + static_cast<ulong>(to)) * static_cast<ulong>(f_out) + static_cast<ulong>(fo);
    if (to >= valid_t_out) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    const bfloat* x_c = x + static_cast<ulong>(c) * static_cast<ulong>(t_in) * static_cast<ulong>(f_in);
    const bfloat* w_c = w + static_cast<ulong>(c) * 9u;
    float acc = static_cast<float>(bias[c]);
    const int ti0 = static_cast<int>(to) * 2 - 1;
    const int fi0 = static_cast<int>(fo) * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        const int ti = ti0 + kt;
        if (ti < 0 || ti >= static_cast<int>(t_in)) continue;
        for (int kf = 0; kf < 3; ++kf) {
            const int fi = fi0 + kf;
            if (fi < 0 || fi >= static_cast<int>(f_in)) continue;
            acc = fmaf(
                static_cast<float>(x_c[static_cast<ulong>(ti) * static_cast<ulong>(f_in) + static_cast<ulong>(fi)]),
                static_cast<float>(w_c[kt * 3 + kf]),
                acc
            );
        }
    }
    out[out_idx] = bfloat(acc);
}

/// Pointwise 1x1 2D Conv + SiLU + mask (subsampler layers 3 and 6):
/// Input: [C, T, F], Weight: [C, C, 1, 1], Output: [C, T, F].
TENSA_KERNEL subsampler_pw_conv2d_silu_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    const bfloat* w,
    const bfloat* bias,
    bfloat* out,
    uint channels,
    uint t_dim,
    uint f_dim,
    uint valid_t
) {
    const uint3 gid = thread_position_in_grid();
    const uint f = gid.x;
    const uint t = gid.y;
    const uint co = gid.z;
    if (f >= f_dim || t >= t_dim || co >= channels) return;

    const ulong spatial = static_cast<ulong>(t_dim) * static_cast<ulong>(f_dim);
    const ulong tf = static_cast<ulong>(t) * static_cast<ulong>(f_dim) + static_cast<ulong>(f);
    const ulong out_idx = static_cast<ulong>(co) * spatial + tf;
    if (t >= valid_t) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    const bfloat* w_row = w + static_cast<ulong>(co) * static_cast<ulong>(channels);
    float acc = static_cast<float>(bias[co]);
    for (uint ci = 0; ci < channels; ++ci) {
        acc = fmaf(static_cast<float>(x[static_cast<ulong>(ci) * spatial + tf]), static_cast<float>(w_row[ci]), acc);
    }
    out[out_idx] = bfloat(tensa_silu_f32(acc));
}

/// Transposes [C, T, F] -> [T, C * F] for `encoder.pre_encode.out` linear projection.
TENSA_KERNEL subsampler_flatten_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    bfloat* out,
    uint channels,
    uint t_dim,
    uint f_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint f = gid.x;
    const uint c = gid.y;
    const uint t = gid.z;
    if (f >= f_dim || c >= channels || t >= t_dim) return;

    const ulong src_idx = (static_cast<ulong>(c) * static_cast<ulong>(t_dim) + static_cast<ulong>(t)) * static_cast<ulong>(f_dim) + static_cast<ulong>(f);
    const ulong dst_idx = (static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)) * static_cast<ulong>(f_dim) + static_cast<ulong>(f);
    out[dst_idx] = x[src_idx];
}

/// GLU along channel dim (C = half of 2C) + zeroing padded frames `t >= valid_t`.
/// Input: [T, 2*C], Output: [T, C].
TENSA_KERNEL conformer_glu_mask_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    bfloat* out,
    uint t_dim,
    uint c_dim,
    uint valid_t
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= c_dim || t >= t_dim) return;

    const ulong dst_idx = static_cast<ulong>(t) * static_cast<ulong>(c_dim) + static_cast<ulong>(c);
    if (t >= valid_t) {
        out[dst_idx] = bfloat(0.0f);
        return;
    }
    const ulong base = static_cast<ulong>(t) * static_cast<ulong>(2u * c_dim);
    const float a = static_cast<float>(x[base + c]);
    const float b = static_cast<float>(x[base + c_dim + c]);
    out[dst_idx] = bfloat(a * tensa_sigmoid_f32(b));
}

/// Depthwise 1D Conv (BatchNorm folded into weight & bias at load time) + SiLU.
/// Input: [T, C], Weight: [C, K], Bias: [C], Output: [T, C].
TENSA_KERNEL conformer_dw_conv1d_silu_bf16(
    TENSA_GRID_PARAM,
    const bfloat* x,
    const bfloat* w,
    const bfloat* bias,
    bfloat* out,
    uint t_dim,
    uint c_dim,
    uint kernel_size
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= c_dim || t >= t_dim) return;

    const int pad = static_cast<int>(kernel_size / 2u);
    const bfloat* w_c = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = static_cast<float>(bias[c]);
    for (uint k = 0; k < kernel_size; ++k) {
        const int ti = static_cast<int>(t) + static_cast<int>(k) - pad;
        if (ti < 0 || ti >= static_cast<int>(t_dim)) continue;
        acc = fmaf(
            static_cast<float>(x[static_cast<ulong>(ti) * static_cast<ulong>(c_dim) + static_cast<ulong>(c)]),
            static_cast<float>(w_c[k]),
            acc
        );
    }
    out[static_cast<ulong>(t) * static_cast<ulong>(c_dim) + static_cast<ulong>(c)] = bfloat(tensa_silu_f32(acc));
}

/// Per-head RMSNorm + standard half-split RoPE in-place on [T, H, D].
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1) (1 warp per (t, h)).
TENSA_KERNEL qk_norm_rope_bf16(
    TENSA_GRID_PARAM,
    bfloat* buf,
    const bfloat* norm_w,
    uint num_heads,
    uint head_dim,
    uint pos_offset,
    float rope_theta,
    float eps
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= num_heads) return;

    bfloat* ptr = buf + (static_cast<ulong>(t) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

    // 1. Per-head RMSNorm
    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        const float v = static_cast<float>(ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

    // 2. Apply weight and half-split RoPE (pairs (i, i + half))
    const uint half_d = head_dim / 2u;
    const float pos = static_cast<float>(t + pos_offset);
    const float log_theta = logf(rope_theta);
    for (uint i = lane; i < half_d; i += 32u) {
        const float x1 = static_cast<float>(bfloat(static_cast<float>(ptr[i]) * inv_rms)) * static_cast<float>(norm_w[i]);
        const float x2 = static_cast<float>(bfloat(static_cast<float>(ptr[i + half_d]) * inv_rms)) * static_cast<float>(norm_w[i + half_d]);
        const float inv_freq = expf((-static_cast<float>(2u * i) / static_cast<float>(head_dim)) * log_theta);
        const float angle = pos * inv_freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        ptr[i] = bfloat(fmaf(x1, c, -x2 * s));
        ptr[i + half_d] = bfloat(fmaf(x2, c, x1 * s));
    }
}

/// Bidirectional online-softmax FlashAttention for FastConformer Encoder.
/// Q, K, V, O: [T, H, D]. Valid keys are [0 .. valid_t).
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1) (1 warp per query (t, h)).
TENSA_KERNEL encoder_flash_attn_bf16(
    TENSA_GRID_PARAM,
    const bfloat* q,
    const bfloat* k,
    const bfloat* v,
    bfloat* out,
    uint t_dim,
    uint valid_t,
    uint num_heads,
    uint head_dim
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tgid.x;
    const uint tq = tgid.y;
    if (h >= num_heads || tq >= t_dim) return;

    const bfloat* q_ptr = q + (static_cast<ulong>(tq) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    bfloat* o_ptr = out + (static_cast<ulong>(tq) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

    const float scale = rsqrtf(static_cast<float>(head_dim));

    // Cache Q slice in registers (head_dim <= 128 -> at most 4 elements per lane).
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_el = (head_dim + 31u) / 32u;
    for (uint j = 0; j < n_el; ++j) {
        const uint d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? static_cast<float>(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const uint kv_end = (valid_t < t_dim) ? valid_t : t_dim;

    for (uint tk = 0; tk < kv_end; ++tk) {
        const bfloat* k_ptr = k + (static_cast<ulong>(tk) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
        const bfloat* v_ptr = v + (static_cast<ulong>(tk) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                dot_qk = fmaf(q_reg[j], static_cast<float>(k_ptr[d]), dot_qk);
            }
        }
        dot_qk = simd_sum(dot_qk) * scale;

        const float m_new = fmaxf(m_max, dot_qk);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot_qk - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, beta * static_cast<float>(v_ptr[d]));
            }
        }
    }

    const float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        const uint d = lane + j * 32u;
        if (d < head_dim) {
            o_ptr[d] = bfloat(acc[j] * inv_l);
        }
    }
}
