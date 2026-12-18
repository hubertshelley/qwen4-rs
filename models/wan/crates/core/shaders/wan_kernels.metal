#include <metal_stdlib>
using namespace metal;

typedef ushort bf16_t;

static inline float bf16_to_f32(bf16_t v) {
    return as_type<float>(uint(v) << 16);
}

static inline bf16_t f32_to_bf16(float v) {
    uint bits = as_type<uint>(v);
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return bf16_t(bits >> 16);
}

static inline float gelu_tanh_f32(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float k = 0.7978845608028654f;
    float inner = k * (x + 0.044715f * x * x * x);
    inner = clamp(inner, -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

/// LayerNorm over rows `[M, D]` with optional affine weight/bias (`has_affine`: 0 or 1).
/// Grid: (M, 1, 1), Threadgroup: (256, 1, 1).
kernel void wan_layernorm_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& d_dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& has_affine [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_sum[256];
    threadgroup float s_sq[256];
    ulong base = ulong(row) * ulong(d_dim);

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        local_sum += v;
        local_sq += v * v;
    }
    s_sum[tid] = local_sum;
    s_sq[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sq[tid] += s_sq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_d = 1.0f / float(d_dim);
    float mean = s_sum[0] * inv_d;
    float var = max(s_sq[0] * inv_d - mean * mean, 0.0f);
    float inv_std = rsqrt(var + eps);

    for (uint c = tid; c < d_dim; c += 256u) {
        float v = (bf16_to_f32(x[base + c]) - mean) * inv_std;
        if (has_affine != 0u) {
            v = v * bf16_to_f32(weight[c]) + bf16_to_f32(bias[c]);
        }
        out[base + c] = f32_to_bf16(v);
    }
}

/// Fused AdaLN-Zero modulation: `out[r, c] = LayerNorm(x[r, c]) * (1 + scale[c]) + shift[c]`.
/// Grid: (M, 1, 1), Threadgroup: (256, 1, 1).
kernel void wan_adaln_modulate_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const float* shift [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& d_dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_sum[256];
    threadgroup float s_sq[256];
    ulong base = ulong(row) * ulong(d_dim);

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        local_sum += v;
        local_sq += v * v;
    }
    s_sum[tid] = local_sum;
    s_sq[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sq[tid] += s_sq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_d = 1.0f / float(d_dim);
    float mean = s_sum[0] * inv_d;
    float var = max(s_sq[0] * inv_d - mean * mean, 0.0f);
    float inv_std = rsqrt(var + eps);

    for (uint c = tid; c < d_dim; c += 256u) {
        float n = (bf16_to_f32(x[base + c]) - mean) * inv_std;
        float v = n * (1.0f + scale[c]) + shift[c];
        out[base + c] = f32_to_bf16(v);
    }
}

/// Fused gated residual: `x[r, c] += gate[c] * h[r, c]`.
kernel void wan_gate_residual_bf16(
    device bf16_t* x [[buffer(0)]],
    device const bf16_t* h [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    constant uint& d_dim [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint c = gid % d_dim;
    float v = bf16_to_f32(x[gid]) + gate[c] * bf16_to_f32(h[gid]);
    x[gid] = f32_to_bf16(v);
}

/// RMSNorm over rows `[M, D]` with BF16 weight `[D]` (Wan QK-norm across full dim & UMT5 norm).
/// Grid: (M, 1, 1), Threadgroup: (256, 1, 1).
kernel void wan_rmsnorm_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& d_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_sq[256];
    ulong base = ulong(row) * ulong(d_dim);

    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]);
        local_sq += v * v;
    }
    s_sq[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_rms = rsqrt(s_sq[0] / float(d_dim) + eps);
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(x[base + c]) * inv_rms * bf16_to_f32(weight[c]);
        out[base + c] = f32_to_bf16(v);
    }
}

/// In-place Wan 3D Factorized RoPE on `[L, H, D_h]` using `(cos, sin)` of shape `[L, D_h / 2]`.
/// Grid: (L * H * (D_h / 2), 1, 1).
kernel void wan_rope_3d_bf16(
    device bf16_t* x [[buffer(0)]],
    device const float* cos_tbl [[buffer(1)]],
    device const float* sin_tbl [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant uint& total_pairs [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_pairs) return;
    uint half_d = head_dim >> 1;
    uint pair_idx = gid % half_d;
    uint rem = gid / half_d;
    uint tok = rem / num_heads;
    ulong tbl_idx = ulong(tok) * ulong(half_d) + ulong(pair_idx);
    float c = cos_tbl[tbl_idx];
    float s = sin_tbl[tbl_idx];
    ulong elem = ulong(gid) << 1;
    float x0 = bf16_to_f32(x[elem]);
    float x1 = bf16_to_f32(x[elem + 1u]);
    x[elem]      = f32_to_bf16(x0 * c - x1 * s);
    x[elem + 1u] = f32_to_bf16(x1 * c + x0 * s);
}

/// Warp-parallel online-softmax SDPA for `[L_q, H, D_h]` x `[L_k, H, D_h]` (supports both Wan DiT
/// self/cross attention and UMT5 attention with optional `key_mask[L_k]` and `rel_bias[H, L_q, L_k]`).
/// Each simdgroup (32 lanes) owns one query row with 4 dims/lane (`D_h <= 128`), using hardware
/// `simd_sum` with ZERO threadgroup barriers inside the key loop!
/// Grid: (H, ceil(L_q / 4), 1), Threadgroup: (128, 1, 1) (4 simdgroups per threadgroup).
kernel void wan_sdpa_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device const float* key_mask [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device bf16_t* out [[buffer(5)]],
    constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& has_mask [[buffer(11)]],
    constant uint& has_rel_bias [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y * 4u + sgitg;
    if (h >= num_heads || qi >= l_q) return;

    ulong q_off = (ulong(qi) * ulong(num_heads) + ulong(h)) * ulong(head_dim);
    uint d0 = lane;
    uint d1 = lane + 32u;
    uint d2 = lane + 64u;
    uint d3 = lane + 96u;

    float q0 = (d0 < head_dim) ? bf16_to_f32(q[q_off + d0]) * scale : 0.0f;
    float q1 = (d1 < head_dim) ? bf16_to_f32(q[q_off + d1]) * scale : 0.0f;
    float q2 = (d2 < head_dim) ? bf16_to_f32(q[q_off + d2]) * scale : 0.0f;
    float q3 = (d3 < head_dim) ? bf16_to_f32(q[q_off + d3]) * scale : 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    ulong rb_row = (ulong(h) * ulong(l_q) + ulong(qi)) * ulong(l_k);
    ulong kv_stride = ulong(num_heads) * ulong(head_dim);
    ulong kv_off = ulong(h) * ulong(head_dim);

    for (uint ki = 0u; ki < l_k; ++ki, kv_off += kv_stride) {
        if (has_mask != 0u && key_mask[ki] <= 0.0f) {
            continue;
        }
        float k0 = (d0 < head_dim) ? bf16_to_f32(k[kv_off + d0]) : 0.0f;
        float k1 = (d1 < head_dim) ? bf16_to_f32(k[kv_off + d1]) : 0.0f;
        float k2 = (d2 < head_dim) ? bf16_to_f32(k[kv_off + d2]) : 0.0f;
        float k3 = (d3 < head_dim) ? bf16_to_f32(k[kv_off + d3]) : 0.0f;

        float dot = fma(q0, k0, fma(q1, k1, fma(q2, k2, q3 * k3)));
        float score = simd_sum(dot);
        if (has_rel_bias != 0u) {
            score += rel_bias[rb_row + ki];
        }

        float m_new = max(m_i, score);
        float alpha = (m_i > -1e20f) ? precise::exp(m_i - m_new) : 0.0f;
        float p = precise::exp(score - m_new);

        float v0 = (d0 < head_dim) ? bf16_to_f32(v[kv_off + d0]) : 0.0f;
        float v1 = (d1 < head_dim) ? bf16_to_f32(v[kv_off + d1]) : 0.0f;
        float v2 = (d2 < head_dim) ? bf16_to_f32(v[kv_off + d2]) : 0.0f;
        float v3 = (d3 < head_dim) ? bf16_to_f32(v[kv_off + d3]) : 0.0f;

        acc0 = fma(p, v0, acc0 * alpha);
        acc1 = fma(p, v1, acc1 * alpha);
        acc2 = fma(p, v2, acc2 * alpha);
        acc3 = fma(p, v3, acc3 * alpha);
        l_i = fma(l_i, alpha, p);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (d0 < head_dim) out[q_off + d0] = f32_to_bf16(acc0 * inv_l);
    if (d1 < head_dim) out[q_off + d1] = f32_to_bf16(acc1 * inv_l);
    if (d2 < head_dim) out[q_off + d2] = f32_to_bf16(acc2 * inv_l);
    if (d3 < head_dim) out[q_off + d3] = f32_to_bf16(acc3 * inv_l);
}

/// Elementwise `GELU(approximate="tanh")` in BF16.
kernel void wan_gelu_tanh_bf16(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = f32_to_bf16(gelu_tanh_f32(bf16_to_f32(x[gid])));
}

/// Elementwise UMT5 gated GELU: `GELU(tanh)(a) * b` in BF16.
kernel void wan_gated_gelu_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = f32_to_bf16(gelu_tanh_f32(bf16_to_f32(a[gid])) * bf16_to_f32(b[gid]));
}

/// Elementwise `dst = a + b` in BF16.
kernel void wan_add_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(bf16_to_f32(a[gid]) + bf16_to_f32(b[gid]));
}

// ============================================================================
// Wan 3D Causal Video VAE FP32 Kernels (`[C, T, H, W]` layout)
// ============================================================================

/// Wan VAE Channel RMSNorm: normalizes across `C` at every `(t, h, w)` location and multiplies
/// by `gamma[c]`. Grid: (T * H * W, 1, 1), Threadgroup: (256, 1, 1).
kernel void wan_vae_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& spatial_total [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (pos >= spatial_total) return;
    threadgroup float s_sq[256];
    float local_sq = 0.0f;
    for (uint c = tid; c < channels; c += 256u) {
        float v = x[ulong(c) * ulong(spatial_total) + ulong(pos)];
        local_sq += v * v;
    }
    s_sq[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Wan VAE RMSNorm uses L2 norm scaled by sqrt(C) (equivalent to standard RMSNorm `1/sqrt(mean(x^2)+eps)`).
    float inv_rms = rsqrt(s_sq[0] / float(channels) + eps);
    for (uint c = tid; c < channels; c += 256u) {
        ulong idx = ulong(c) * ulong(spatial_total) + ulong(pos);
        out[idx] = x[idx] * inv_rms * gamma[c];
    }
}

/// Elementwise FP32 SiLU for Wan 3D VAE.
kernel void wan_vae_silu_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = x[gid];
    float s = (v >= -80.0f) ? (v / (1.0f + precise::exp(-v))) : 0.0f;
    out[gid] = s;
}

/// Elementwise FP32 addition `dst = a + b` for Wan 3D VAE residual skips.
kernel void wan_vae_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = a[gid] + b[gid];
}

/// 2x spatial nearest-neighbor upsampling `[C, T, H, W] -> [C, T, 2H, 2W]`.
kernel void wan_vae_upsample2d_nearest_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& t_dim [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h_out = h_in * 2u;
    uint w_out = w_in * 2u;
    ulong total = ulong(channels) * ulong(t_dim) * ulong(h_out) * ulong(w_out);
    if (ulong(gid) >= total) return;
    uint ow = gid % w_out;
    uint rem = gid / w_out;
    uint oh = rem % h_out;
    rem /= h_out;
    uint ot = rem % t_dim;
    uint oc = rem / t_dim;
    ulong in_idx = (((ulong(oc) * t_dim + ot) * h_in + (oh >> 1)) * w_in) + (ow >> 1);
    out[gid] = x[in_idx];
}

/// Causal 3D convolution `[C_in, T_in, H_in, W_in] -> [C_out, T_out, H_out, W_out]` with optional
/// temporal prefix cache `[C_in, cache_t, H_in, W_in]` (causal temporal padding = `kt - 1` on left).
struct WanConv3dParams {
    uint c_in;
    uint c_out;
    uint t_in;
    uint h_in;
    uint w_in;
    uint t_out;
    uint h_out;
    uint w_out;
    uint kt;
    uint kh;
    uint kw;
    uint st;
    uint sh;
    uint sw;
    uint pad_h;
    uint pad_w;
    uint pad_t_left;
    uint cache_t;
    uint has_bias;
};

kernel void wan_vae_conv3d_causal_f32(
    device const float* x [[buffer(0)]],
    device const float* cache [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant WanConv3dParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.c_out) * ulong(p.t_out) * ulong(p.h_out) * ulong(p.w_out);
    if (ulong(gid) >= total) return;

    uint ow = gid % p.w_out;
    uint rem = gid / p.w_out;
    uint oh = rem % p.h_out;
    rem /= p.h_out;
    uint ot = rem % p.t_out;
    uint oc = rem / p.t_out;

    float acc = (p.has_bias != 0u) ? bias[oc] : 0.0f;
    ulong w_oc_base = ulong(oc) * ulong(p.c_in) * ulong(p.kt) * ulong(p.kh) * ulong(p.kw);
    ulong in_hw = ulong(p.h_in) * ulong(p.w_in);
    ulong in_thw = ulong(p.t_in) * in_hw;
    ulong cache_thw = ulong(p.cache_t) * in_hw;

    int t_base = int(ot * p.st) - int(p.pad_t_left);
    int h_base = int(oh * p.sh) - int(p.pad_h);
    int w_base = int(ow * p.sw) - int(p.pad_w);

    for (uint ic = 0u; ic < p.c_in; ++ic) {
        ulong w_ic_base = w_oc_base + ulong(ic) * ulong(p.kt * p.kh * p.kw);
        ulong x_ic_base = ulong(ic) * in_thw;
        ulong c_ic_base = ulong(ic) * cache_thw;
        for (uint dt = 0u; dt < p.kt; ++dt) {
            int it = t_base + int(dt);
            bool from_cache = false;
            uint t_idx = 0u;
            if (it < 0) {
                int ci = int(p.cache_t) + it;
                if (ci < 0 || uint(ci) >= p.cache_t) continue;
                from_cache = true;
                t_idx = uint(ci);
            } else if (uint(it) >= p.t_in) {
                continue;
            } else {
                t_idx = uint(it);
            }
            for (uint dh = 0u; dh < p.kh; ++dh) {
                int ih = h_base + int(dh);
                if (ih < 0 || uint(ih) >= p.h_in) continue;
                for (uint dw = 0u; dw < p.kw; ++dw) {
                    int iw = w_base + int(dw);
                    if (iw < 0 || uint(iw) >= p.w_in) continue;
                    float xv = from_cache
                        ? cache[c_ic_base + ulong(t_idx) * in_hw + ulong(ih) * p.w_in + ulong(iw)]
                        : x[x_ic_base + ulong(t_idx) * in_hw + ulong(ih) * p.w_in + ulong(iw)];
                    ulong w_idx = w_ic_base + ulong((dt * p.kh + dh) * p.kw + dw);
                    acc = fma(xv, weight[w_idx], acc);
                }
            }
        }
    }
    out[gid] = acc;
}

/// Parameters for channel-last (`[T, H, W, C]` BF16) causal 3D im2col gather.
struct WanIm2Col3dParams {
    uint c_in;
    uint t_in;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint t_out_start;
    uint h_out_start;
    uint strip_rows;
    uint kt;
    uint kh;
    uint kw;
    uint st;
    uint sh;
    uint sw;
    uint pad_t_left;
    uint pad_h_top;
    uint pad_w_left;
    uint cache_t;
};

/// Channel-last causal 3D im2col gather `[T_in, H_in, W_in, C_in]` + optional `[cache_t, H_in, W_in, C_in]`
/// -> `[strip_rows, kt * kh * kw * C_in]` BF16 for tiled GPU GEMM convolution.
kernel void wan_im2col_3d_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* cache [[buffer(1)]],
    device ushort* cols [[buffer(2)]],
    constant WanIm2Col3dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint k_taps = p.kt * p.kh * p.kw;
    ulong k_total = ulong(k_taps) * ulong(p.c_in);
    ulong total = ulong(p.strip_rows) * k_total;
    if (ulong(gid) >= total) return;

    uint ic = uint(ulong(gid) % ulong(p.c_in));
    ulong rem = ulong(gid) / ulong(p.c_in);
    uint tap = uint(rem % ulong(k_taps));
    ulong row_local = rem / ulong(k_taps);

    uint dw = tap % p.kw;
    uint rem_t = tap / p.kw;
    uint dh = rem_t % p.kh;
    uint dt = rem_t / p.kh;

    ulong row_global = (ulong(p.t_out_start) * p.h_out + ulong(p.h_out_start)) * p.w_out + row_local;
    uint ow = uint(row_global % ulong(p.w_out));
    ulong row_hw = row_global / ulong(p.w_out);
    uint oh = uint(row_hw % ulong(p.h_out));
    uint ot = uint(row_hw / ulong(p.h_out));

    int it = int(ot * p.st) + int(dt) - int(p.pad_t_left);
    int ih = int(oh * p.sh) + int(dh) - int(p.pad_h_top);
    int iw = int(ow * p.sw) + int(dw) - int(p.pad_w_left);

    if (ih < 0 || uint(ih) >= p.h_in || iw < 0 || uint(iw) >= p.w_in) {
        cols[gid] = 0u;
        return;
    }

    if (it < 0) {
        int ci = int(p.cache_t) + it;
        if (ci < 0 || uint(ci) >= p.cache_t) {
            cols[gid] = 0u;
            return;
        }
        ulong idx = ((ulong(ci) * p.h_in + ulong(ih)) * p.w_in + ulong(iw)) * p.c_in + ic;
        cols[gid] = cache[idx];
    } else if (uint(it) >= p.t_in) {
        cols[gid] = 0u;
    } else {
        ulong idx = ((ulong(it) * p.h_in + ulong(ih)) * p.w_in + ulong(iw)) * p.c_in + ic;
        cols[gid] = x[idx];
    }
}

/// Nearest-neighbor 2x spatial upsample in channel-last `[T, H, W, C]` BF16.
kernel void wan_upsample_2x_nhwc_bf16(
    device const ushort* x [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint& t_dim [[buffer(2)]],
    constant uint& h_in [[buffer(3)]],
    constant uint& w_in [[buffer(4)]],
    constant uint& c_dim [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h_out = h_in * 2u;
    uint w_out = w_in * 2u;
    ulong total = ulong(t_dim) * h_out * w_out * c_dim;
    if (ulong(gid) >= total) return;
    uint ic = uint(ulong(gid) % c_dim);
    ulong rem = ulong(gid) / c_dim;
    uint ow = uint(rem % w_out);
    rem /= w_out;
    uint oh = uint(rem % h_out);
    uint ot = uint(rem / h_out);
    ulong src = ((ulong(ot) * h_in + (oh >> 1)) * w_in + (ow >> 1)) * c_dim + ic;
    out[gid] = x[src];
}

/// Temporal 2x unshuffle `[T, H, W, 2*C] -> [2*T, H, W, C]` matching Wan `Resample::upsample3d`.
kernel void wan_time_unshuffle_2x_nhwc_bf16(
    device const ushort* x [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint& t_in [[buffer(2)]],
    constant uint& hw [[buffer(3)]],
    constant uint& c_dim [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(t_in) * 2u * hw * c_dim;
    if (ulong(gid) >= total) return;
    uint ic = uint(ulong(gid) % c_dim);
    ulong rem = ulong(gid) / c_dim;
    uint pos = uint(rem % hw);
    uint ot = uint(rem / hw);
    uint it = ot >> 1;
    uint half_sel = ot & 1u;
    ulong src = (ulong(it) * hw + pos) * (2u * c_dim) + ulong(half_sel) * c_dim + ic;
    out[gid] = x[src];
}

/// Single-head spatial self-attention for Wan 3D VAE middle block (`c <= 1024`).
/// `qkv` is `[hw, 3 * c]` BF16, `out` is `[hw, c]` BF16.
kernel void wan_vae_attn_bf16(
    device const ushort* qkv [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint& hw [[buffer(2)]],
    constant uint& c_dim [[buffer(3)]],
    constant float& scale [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_id >= hw) return;
    ulong stride = ulong(3u * c_dim);
    device const ushort* q_row = qkv + ulong(tg_id) * stride;

    float q_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < 4u; ++k) {
        uint d = tid + k * 256u;
        if (d < c_dim) {
            q_loc[k] = bf16_to_f32(q_row[d]) * scale;
        }
    }

    threadgroup float s_red[256];
    float m_val = -3.402823466e+38f;
    float l_val = 0.0f;

    for (uint ki = 0u; ki < hw; ++ki) {
        device const ushort* k_row = qkv + ulong(ki) * stride + c_dim;
        device const ushort* v_row = k_row + c_dim;
        float dot = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            uint d = tid + k * 256u;
            if (d < c_dim) {
                dot = fma(q_loc[k], bf16_to_f32(k_row[d]), dot);
            }
        }
        s_red[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = s_red[0];
        float new_m = max(m_val, score);
        float alpha = (m_val > -1.0e30f) ? precise::exp(m_val - new_m) : 0.0f;
        float w = precise::exp(score - new_m);
        l_val = l_val * alpha + w;
        for (uint k = 0u; k < 4u; ++k) {
            uint d = tid + k * 256u;
            if (d < c_dim) {
                acc[k] = fma(w, bf16_to_f32(v_row[d]), acc[k] * alpha);
            }
        }
        m_val = new_m;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device ushort* o_row = out + ulong(tg_id) * ulong(c_dim);
    for (uint k = 0u; k < 4u; ++k) {
        uint d = tid + k * 256u;
        if (d < c_dim) {
            o_row[d] = f32_to_bf16(acc[k] * inv_l);
        }
    }
}
