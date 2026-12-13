#include <metal_stdlib>
using namespace metal;

// ============================================================================
// FastConformer Subsampler (8x Conv2d) + Conformer Conv Module + Encoder Attn
// ============================================================================

/// Standard 2D Conv (layer 0 of subsampler):
/// Input: [1, T_in, F_in] (row-major [T_in, F_in]), Output: [C_out, T_out, F_out] (NCHW)
/// with k=3, s=2, p=1, SiLU activation, and zeroing for t_out >= valid_t_out.
kernel void subsampler_conv0_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],     // [C_out, 1, 3, 3]
    device const bfloat* bias [[buffer(2)]],  // [C_out]
    device bfloat* out [[buffer(3)]],         // [C_out, T_out, F_out]
    constant uint& t_in [[buffer(4)]],
    constant uint& f_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& t_out [[buffer(7)]],
    constant uint& f_out [[buffer(8)]],
    constant uint& valid_t_out [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint fo = gid.x;
    uint to = gid.y;
    uint co = gid.z;
    if (fo >= f_out || to >= t_out || co >= c_out) return;

    ulong out_idx = ((ulong)co * (ulong)t_out + (ulong)to) * (ulong)f_out + (ulong)fo;
    if (to >= valid_t_out) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    device const bfloat* w_c = w + (ulong)co * 9;
    float acc = float(bias[co]);
    int ti0 = int(to) * 2 - 1;
    int fi0 = int(fo) * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        int ti = ti0 + kt;
        if (ti < 0 || ti >= int(t_in)) continue;
        for (int kf = 0; kf < 3; ++kf) {
            int fi = fi0 + kf;
            if (fi < 0 || fi >= int(f_in)) continue;
            acc += float(x[(ulong)ti * (ulong)f_in + (ulong)fi]) * float(w_c[kt * 3 + kf]);
        }
    }
    // SiLU
    float y = acc / (1.0f + exp(-acc));
    out[out_idx] = bfloat(y);
}

/// Depthwise 2D Conv (subsampler layers 2 and 5):
/// Input: [C, T_in, F_in], Weight: [C, 1, 3, 3], Output: [C, T_out, F_out], k=3, s=2, p=1.
/// Zeroes t_out >= valid_t_out (matches NeMo masking after each Conv2d).
kernel void subsampler_dw_conv2d_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& t_in [[buffer(5)]],
    constant uint& f_in [[buffer(6)]],
    constant uint& t_out [[buffer(7)]],
    constant uint& f_out [[buffer(8)]],
    constant uint& valid_t_out [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint fo = gid.x;
    uint to = gid.y;
    uint c = gid.z;
    if (fo >= f_out || to >= t_out || c >= channels) return;

    ulong out_idx = ((ulong)c * (ulong)t_out + (ulong)to) * (ulong)f_out + (ulong)fo;
    if (to >= valid_t_out) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    device const bfloat* x_c = x + (ulong)c * (ulong)t_in * (ulong)f_in;
    device const bfloat* w_c = w + (ulong)c * 9;
    float acc = float(bias[c]);
    int ti0 = int(to) * 2 - 1;
    int fi0 = int(fo) * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        int ti = ti0 + kt;
        if (ti < 0 || ti >= int(t_in)) continue;
        for (int kf = 0; kf < 3; ++kf) {
            int fi = fi0 + kf;
            if (fi < 0 || fi >= int(f_in)) continue;
            acc += float(x_c[(ulong)ti * (ulong)f_in + (ulong)fi]) * float(w_c[kt * 3 + kf]);
        }
    }
    out[out_idx] = bfloat(acc);
}

/// Pointwise 1x1 2D Conv + SiLU + mask (subsampler layers 3 and 6):
/// Input: [C, T, F], Weight: [C, C, 1, 1], Output: [C, T, F].
kernel void subsampler_pw_conv2d_silu_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& t_dim [[buffer(5)]],
    constant uint& f_dim [[buffer(6)]],
    constant uint& valid_t [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint f = gid.x;
    uint t = gid.y;
    uint co = gid.z;
    if (f >= f_dim || t >= t_dim || co >= channels) return;

    ulong spatial = (ulong)t_dim * (ulong)f_dim;
    ulong tf = (ulong)t * (ulong)f_dim + (ulong)f;
    ulong out_idx = (ulong)co * spatial + tf;
    if (t >= valid_t) {
        out[out_idx] = bfloat(0.0f);
        return;
    }

    device const bfloat* w_row = w + (ulong)co * (ulong)channels;
    float acc = float(bias[co]);
    for (uint ci = 0; ci < channels; ++ci) {
        acc += float(x[(ulong)ci * spatial + tf]) * float(w_row[ci]);
    }
    float y = acc / (1.0f + exp(-acc));
    out[out_idx] = bfloat(y);
}

/// Transposes [C, T, F] -> [T, C * F] for `encoder.pre_encode.out` linear projection.
kernel void subsampler_flatten_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& t_dim [[buffer(3)]],
    constant uint& f_dim [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint f = gid.x;
    uint c = gid.y;
    uint t = gid.z;
    if (f >= f_dim || c >= channels || t >= t_dim) return;

    ulong src_idx = ((ulong)c * (ulong)t_dim + (ulong)t) * (ulong)f_dim + (ulong)f;
    ulong dst_idx = ((ulong)t * (ulong)channels + (ulong)c) * (ulong)f_dim + (ulong)f;
    out[dst_idx] = x[src_idx];
}

/// GLU along channel dim (C = half of 2C) + zeroing padded frames `t >= valid_t`.
/// Input: [T, 2*C], Output: [T, C].
kernel void conformer_glu_mask_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& t_dim [[buffer(2)]],
    constant uint& c_dim [[buffer(3)]],
    constant uint& valid_t [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= c_dim || t >= t_dim) return;

    ulong dst_idx = (ulong)t * (ulong)c_dim + (ulong)c;
    if (t >= valid_t) {
        out[dst_idx] = bfloat(0.0f);
        return;
    }
    ulong base = (ulong)t * (ulong)(2 * c_dim);
    float a = float(x[base + c]);
    float b = float(x[base + c_dim + c]);
    out[dst_idx] = bfloat(a / (1.0f + exp(-b)));
}

/// Depthwise 1D Conv (BatchNorm folded into weight & bias at load time) + SiLU.
/// Input: [T, C], Weight: [C, K], Bias: [C], Output: [T, C].
kernel void conformer_dw_conv1d_silu_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& c_dim [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= c_dim || t >= t_dim) return;

    int pad = int(kernel_size / 2);
    device const bfloat* w_c = w + (ulong)c * (ulong)kernel_size;
    float acc = float(bias[c]);
    for (uint k = 0; k < kernel_size; ++k) {
        int ti = int(t) + int(k) - pad;
        if (ti < 0 || ti >= int(t_dim)) continue;
        acc += float(x[(ulong)ti * (ulong)c_dim + (ulong)c]) * float(w_c[k]);
    }
    float y = acc / (1.0f + exp(-acc));
    out[(ulong)t * (ulong)c_dim + (ulong)c] = bfloat(y);
}

/// Per-head RMSNorm + standard half-split RoPE in-place on [T, H, D].
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1) (1 simdgroup per (t, h)).
kernel void qk_norm_rope_bf16(
    device bfloat* buf [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    constant uint& num_heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& pos_offset [[buffer(4)]],
    constant float& rope_theta [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    device bfloat* ptr = buf + ((ulong)t * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    // 1. Per-head RMSNorm
    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32) {
        float v = float(ptr[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);

    // 2. Apply weight and half-split RoPE (pairs (i, i + half))
    uint half_d = head_dim / 2;
    float pos = float(t + pos_offset);
    for (uint i = lane; i < half_d; i += 32) {
        float x1 = float(bfloat(float(ptr[i]) * inv_rms)) * float(norm_w[i]);
        float x2 = float(bfloat(float(ptr[i + half_d]) * inv_rms)) * float(norm_w[i + half_d]);
        float inv_freq = pow(rope_theta, -float(2 * i) / float(head_dim));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        ptr[i] = bfloat(x1 * c - x2 * s);
        ptr[i + half_d] = bfloat(x2 * c + x1 * s);
    }
}

/// Bidirectional online-softmax FlashAttention for FastConformer Encoder.
/// Q, K, V, O: [T, H, D]. Valid keys are [0 .. valid_t).
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1) (1 simdgroup per query (t, h)).
kernel void encoder_flash_attn_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& valid_t [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint tq = tgid.y;
    if (h >= num_heads || tq >= t_dim) return;

    device const bfloat* q_ptr = q + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    float scale = rsqrt(float(head_dim));

    // Cache Q slice in registers (head_dim <= 128 -> at most 4 elements per lane).
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_el = (head_dim + 31) / 32;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    uint kv_end = min(valid_t, t_dim);

    for (uint tk = 0; tk < kv_end; ++tk) {
        device const bfloat* k_ptr = k + ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
        device const bfloat* v_ptr = v + ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) {
                dot_qk += q_reg[j] * float(k_ptr[d]);
            }
        }
        dot_qk = simd_sum(dot_qk) * scale;

        float m_new = max(m_max, dot_qk);
        float alpha = exp(m_max - m_new);
        float beta = exp(dot_qk - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) {
                acc[j] = acc[j] * alpha + beta * float(v_ptr[d]);
            }
        }
    }

    float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        if (d < head_dim) {
            o_ptr[d] = bfloat(acc[j] * inv_l);
        }
    }
}
