// Wan 2.2 DiT, UMT5-XXL, and 3D Causal Video VAE CUDA kernels (mirrors `wan_kernels.metal` 1:1).

__device__ __forceinline__ float wan_gelu_tanh_f32(float x) {
    const float k = 0.7978845608028654f;
    float inner = k * (x + 0.044715f * x * x * x);
    if (inner > 10.0f) inner = 10.0f;
    if (inner < -10.0f) inner = -10.0f;
    return 0.5f * x * (1.0f + tanhf(inner));
}

TENSA_KERNEL wan_layernorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* out,
    uint d_dim,
    float eps,
    uint has_affine
) {
    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(__ldg(x + base + c));
        local_sum += v;
        local_sq += v * v;
    }
    s_sum[tid] = local_sum;
    s_sq[tid] = local_sq;
    __syncthreads();

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sq[tid] += s_sq[tid + stride];
        }
        __syncthreads();
    }

    const float inv_d = 1.0f / static_cast<float>(d_dim);
    const float mean = s_sum[0] * inv_d;
    const float var = fmaxf(s_sq[0] * inv_d - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + eps);

    for (uint c = tid; c < d_dim; c += 256u) {
        float v = (bf16_to_f32(__ldg(x + base + c)) - mean) * inv_std;
        if (has_affine != 0u) {
            v = v * bf16_to_f32(__ldg(weight + c)) + bf16_to_f32(__ldg(bias + c));
        }
        out[base + c] = f32_to_bf16(v);
    }
}

TENSA_KERNEL wan_adaln_modulate_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* shift,
    const float* scale,
    bf16_t* out,
    uint d_dim,
    float eps
) {
    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(__ldg(x + base + c));
        local_sum += v;
        local_sq += v * v;
    }
    s_sum[tid] = local_sum;
    s_sq[tid] = local_sq;
    __syncthreads();

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sq[tid] += s_sq[tid + stride];
        }
        __syncthreads();
    }

    const float inv_d = 1.0f / static_cast<float>(d_dim);
    const float mean = s_sum[0] * inv_d;
    const float var = fmaxf(s_sq[0] * inv_d - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + eps);

    for (uint c = tid; c < d_dim; c += 256u) {
        float n = (bf16_to_f32(__ldg(x + base + c)) - mean) * inv_std;
        float v = n * (1.0f + __ldg(scale + c)) + __ldg(shift + c);
        out[base + c] = f32_to_bf16(v);
    }
}

TENSA_KERNEL wan_gate_residual_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const bf16_t* h,
    const float* gate,
    uint d_dim,
    uint total
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;
    const uint c = gid % d_dim;
    float v = bf16_to_f32(x[gid]) + __ldg(gate + c) * bf16_to_f32(__ldg(h + gid));
    x[gid] = f32_to_bf16(v);
}

TENSA_KERNEL wan_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* out,
    uint d_dim,
    float eps
) {
    __shared__ float s_sq[256];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);

    float local_sq = 0.0f;
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(__ldg(x + base + c));
        local_sq += v * v;
    }
    s_sq[tid] = local_sq;
    __syncthreads();

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        __syncthreads();
    }

    const float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(d_dim) + eps);
    for (uint c = tid; c < d_dim; c += 256u) {
        float v = bf16_to_f32(__ldg(x + base + c)) * inv_rms * bf16_to_f32(__ldg(weight + c));
        out[base + c] = f32_to_bf16(v);
    }
}

TENSA_KERNEL wan_rope_3d_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const float* cos_tbl,
    const float* sin_tbl,
    uint num_heads,
    uint head_dim,
    uint total_pairs
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_pairs) return;
    const uint half_d = head_dim >> 1;
    const uint pair_idx = gid % half_d;
    const uint rem = gid / half_d;
    const uint tok = rem / num_heads;
    const ulong tbl_idx = static_cast<ulong>(tok) * static_cast<ulong>(half_d) + pair_idx;
    const float c = __ldg(cos_tbl + tbl_idx);
    const float s = __ldg(sin_tbl + tbl_idx);
    const ulong elem = static_cast<ulong>(gid) << 1;
    const float x0 = bf16_to_f32(x[elem]);
    const float x1 = bf16_to_f32(x[elem + 1u]);
    x[elem]      = f32_to_bf16(x0 * c - x1 * s);
    x[elem + 1u] = f32_to_bf16(x1 * c + x0 * s);
}

TENSA_KERNEL wan_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const float* key_mask,
    const float* rel_bias,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint head_dim,
    float scale,
    uint has_mask,
    uint has_rel_bias
) {
    const uint h = threadgroup_position_in_grid().x;
    const uint warp_id = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint qi = threadgroup_position_in_grid().y * 4u + warp_id;
    if (h >= num_heads || qi >= l_q) return;

    const ulong q_off = (static_cast<ulong>(qi) * num_heads + h) * head_dim;
    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const uint d2 = lane + 64u;
    const uint d3 = lane + 96u;

    const float q0 = (d0 < head_dim) ? bf16_to_f32(__ldg(q + q_off + d0)) * scale : 0.0f;
    const float q1 = (d1 < head_dim) ? bf16_to_f32(__ldg(q + q_off + d1)) * scale : 0.0f;
    const float q2 = (d2 < head_dim) ? bf16_to_f32(__ldg(q + q_off + d2)) * scale : 0.0f;
    const float q3 = (d3 < head_dim) ? bf16_to_f32(__ldg(q + q_off + d3)) * scale : 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const ulong rb_row = (static_cast<ulong>(h) * l_q + qi) * l_k;
    const ulong kv_stride = static_cast<ulong>(num_heads) * head_dim;
    ulong kv_off = static_cast<ulong>(h) * head_dim;

    for (uint ki = 0u; ki < l_k; ++ki, kv_off += kv_stride) {
        if (has_mask != 0u && __ldg(key_mask + ki) <= 0.0f) {
            continue;
        }
        const float k0 = (d0 < head_dim) ? bf16_to_f32(__ldg(k + kv_off + d0)) : 0.0f;
        const float k1 = (d1 < head_dim) ? bf16_to_f32(__ldg(k + kv_off + d1)) : 0.0f;
        const float k2 = (d2 < head_dim) ? bf16_to_f32(__ldg(k + kv_off + d2)) : 0.0f;
        const float k3 = (d3 < head_dim) ? bf16_to_f32(__ldg(k + kv_off + d3)) : 0.0f;

        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);

        float score = dot;
        if (has_rel_bias != 0u) {
            score += __ldg(rel_bias + rb_row + ki);
        }

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i > -1e20f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);

        const float v0 = (d0 < head_dim) ? bf16_to_f32(__ldg(v + kv_off + d0)) : 0.0f;
        const float v1 = (d1 < head_dim) ? bf16_to_f32(__ldg(v + kv_off + d1)) : 0.0f;
        const float v2 = (d2 < head_dim) ? bf16_to_f32(__ldg(v + kv_off + d2)) : 0.0f;
        const float v3 = (d3 < head_dim) ? bf16_to_f32(__ldg(v + kv_off + d3)) : 0.0f;

        acc0 = fmaf(p, v0, acc0 * alpha);
        acc1 = fmaf(p, v1, acc1 * alpha);
        acc2 = fmaf(p, v2, acc2 * alpha);
        acc3 = fmaf(p, v3, acc3 * alpha);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    if (d0 < head_dim) out[q_off + d0] = f32_to_bf16(acc0 * inv_l);
    if (d1 < head_dim) out[q_off + d1] = f32_to_bf16(acc1 * inv_l);
    if (d2 < head_dim) out[q_off + d2] = f32_to_bf16(acc2 * inv_l);
    if (d3 < head_dim) out[q_off + d3] = f32_to_bf16(acc3 * inv_l);
}

TENSA_KERNEL wan_gelu_tanh_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = f32_to_bf16(wan_gelu_tanh_f32(bf16_to_f32(__ldg(x + gid))));
}

TENSA_KERNEL wan_gated_gelu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = f32_to_bf16(wan_gelu_tanh_f32(bf16_to_f32(__ldg(a + gid))) * bf16_to_f32(__ldg(b + gid)));
}

TENSA_KERNEL wan_add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(bf16_to_f32(__ldg(a + gid)) + bf16_to_f32(__ldg(b + gid)));
}

TENSA_KERNEL wan_vae_rmsnorm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* gamma,
    float* out,
    uint channels,
    uint spatial_total,
    float eps
) {
    const uint pos = threadgroup_position_in_grid().x;
    const uint tid = threadIdx.x;
    if (pos >= spatial_total) return;

    __shared__ float s_sq[256];
    float local_sq = 0.0f;
    for (uint c = tid; c < channels; c += 256u) {
        float v = __ldg(x + static_cast<ulong>(c) * spatial_total + pos);
        local_sq += v * v;
    }
    s_sq[tid] = local_sq;
    __syncthreads();
    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(channels) + eps);
    for (uint c = tid; c < channels; c += 256u) {
        const ulong idx = static_cast<ulong>(c) * spatial_total + pos;
        out[idx] = __ldg(x + idx) * inv_rms * __ldg(gamma + c);
    }
}

TENSA_KERNEL wan_vae_silu_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = tensa_silu_f32(__ldg(x + gid));
}

TENSA_KERNEL wan_vae_add_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = __ldg(a + gid) + __ldg(b + gid);
}

TENSA_KERNEL wan_vae_upsample2d_nearest_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* out,
    uint channels,
    uint t_dim,
    uint h_in,
    uint w_in
) {
    const uint gid = thread_position_in_grid().x;
    const uint h_out = h_in * 2u;
    const uint w_out = w_in * 2u;
    const ulong total = static_cast<ulong>(channels) * t_dim * h_out * w_out;
    if (static_cast<ulong>(gid) >= total) return;
    uint ow = gid % w_out;
    uint rem = gid / w_out;
    uint oh = rem % h_out;
    rem /= h_out;
    uint ot = rem % t_dim;
    uint oc = rem / t_dim;
    const ulong in_idx = (((static_cast<ulong>(oc) * t_dim + ot) * h_in + (oh >> 1)) * w_in) + (ow >> 1);
    out[gid] = __ldg(x + in_idx);
}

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

TENSA_KERNEL wan_vae_conv3d_causal_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cache,
    const float* weight,
    const float* bias,
    float* out,
    WanConv3dParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.c_out) * p.t_out * p.h_out * p.w_out;
    if (static_cast<ulong>(gid) >= total) return;

    uint ow = gid % p.w_out;
    uint rem = gid / p.w_out;
    uint oh = rem % p.h_out;
    rem /= p.h_out;
    uint ot = rem % p.t_out;
    uint oc = rem / p.t_out;

    float acc = (p.has_bias != 0u) ? __ldg(bias + oc) : 0.0f;
    const ulong w_oc_base = static_cast<ulong>(oc) * p.c_in * p.kt * p.kh * p.kw;
    const ulong in_hw = static_cast<ulong>(p.h_in) * p.w_in;
    const ulong in_thw = static_cast<ulong>(p.t_in) * in_hw;
    const ulong cache_thw = static_cast<ulong>(p.cache_t) * in_hw;

    const int t_base = static_cast<int>(ot * p.st) - static_cast<int>(p.pad_t_left);
    const int h_base = static_cast<int>(oh * p.sh) - static_cast<int>(p.pad_h);
    const int w_base = static_cast<int>(ow * p.sw) - static_cast<int>(p.pad_w);

    for (uint ic = 0u; ic < p.c_in; ++ic) {
        const ulong w_ic_base = w_oc_base + static_cast<ulong>(ic) * (p.kt * p.kh * p.kw);
        const ulong x_ic_base = static_cast<ulong>(ic) * in_thw;
        const ulong c_ic_base = static_cast<ulong>(ic) * cache_thw;
        for (uint dt = 0u; dt < p.kt; ++dt) {
            const int it = t_base + static_cast<int>(dt);
            bool from_cache = false;
            uint t_idx = 0u;
            if (it < 0) {
                const int ci = static_cast<int>(p.cache_t) + it;
                if (ci < 0 || static_cast<uint>(ci) >= p.cache_t) continue;
                from_cache = true;
                t_idx = static_cast<uint>(ci);
            } else if (static_cast<uint>(it) >= p.t_in) {
                continue;
            } else {
                t_idx = static_cast<uint>(it);
            }
            for (uint dh = 0u; dh < p.kh; ++dh) {
                const int ih = h_base + static_cast<int>(dh);
                if (ih < 0 || static_cast<uint>(ih) >= p.h_in) continue;
                for (uint dw = 0u; dw < p.kw; ++dw) {
                    const int iw = w_base + static_cast<int>(dw);
                    if (iw < 0 || static_cast<uint>(iw) >= p.w_in) continue;
                    const float xv = from_cache
                        ? __ldg(cache + c_ic_base + static_cast<ulong>(t_idx) * in_hw + static_cast<ulong>(ih) * p.w_in + iw)
                        : __ldg(x + x_ic_base + static_cast<ulong>(t_idx) * in_hw + static_cast<ulong>(ih) * p.w_in + iw);
                    const ulong w_idx = w_ic_base + static_cast<ulong>((dt * p.kh + dh) * p.kw + dw);
                    acc = fmaf(xv, __ldg(weight + w_idx), acc);
                }
            }
        }
    }
    out[gid] = acc;
}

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

TENSA_KERNEL wan_im2col_3d_bf16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* cache,
    ushort* cols,
    WanIm2Col3dParams p
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const uint k_taps = p.kt * p.kh * p.kw;
    const ulong k_total = static_cast<ulong>(k_taps) * p.c_in;
    const ulong total = static_cast<ulong>(p.strip_rows) * k_total;
    if (gid >= total) return;

    const uint ic = static_cast<uint>(gid % p.c_in);
    const ulong rem = gid / p.c_in;
    const uint tap = static_cast<uint>(rem % k_taps);
    const ulong row_local = rem / k_taps;

    const uint dw = tap % p.kw;
    const uint rem_t = tap / p.kw;
    const uint dh = rem_t % p.kh;
    const uint dt = rem_t / p.kh;

    const ulong row_global = (static_cast<ulong>(p.t_out_start) * p.h_out + p.h_out_start) * p.w_out + row_local;
    const uint ow = static_cast<uint>(row_global % p.w_out);
    const ulong row_hw = row_global / p.w_out;
    const uint oh = static_cast<uint>(row_hw % p.h_out);
    const uint ot = static_cast<uint>(row_hw / p.h_out);

    const int it = static_cast<int>(ot * p.st) + static_cast<int>(dt) - static_cast<int>(p.pad_t_left);
    const int ih = static_cast<int>(oh * p.sh) + static_cast<int>(dh) - static_cast<int>(p.pad_h_top);
    const int iw = static_cast<int>(ow * p.sw) + static_cast<int>(dw) - static_cast<int>(p.pad_w_left);

    if (ih < 0 || static_cast<uint>(ih) >= p.h_in || iw < 0 || static_cast<uint>(iw) >= p.w_in) {
        cols[gid] = 0u;
        return;
    }

    if (it < 0) {
        const int ci = static_cast<int>(p.cache_t) + it;
        if (ci < 0 || static_cast<uint>(ci) >= p.cache_t) {
            cols[gid] = 0u;
            return;
        }
        const ulong idx = ((static_cast<ulong>(ci) * p.h_in + ih) * p.w_in + iw) * p.c_in + ic;
        cols[gid] = __ldg(cache + idx);
    } else if (static_cast<uint>(it) >= p.t_in) {
        cols[gid] = 0u;
    } else {
        const ulong idx = ((static_cast<ulong>(it) * p.h_in + ih) * p.w_in + iw) * p.c_in + ic;
        cols[gid] = __ldg(x + idx);
    }
}

TENSA_KERNEL wan_upsample_2x_nhwc_bf16(
    TENSA_GRID_PARAM,
    const ushort* x,
    ushort* out,
    uint t_dim,
    uint h_in,
    uint w_in,
    uint c_dim
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const uint h_out = h_in * 2u;
    const uint w_out = w_in * 2u;
    const ulong total = static_cast<ulong>(t_dim) * h_out * w_out * c_dim;
    if (gid >= total) return;
    const uint ic = static_cast<uint>(gid % c_dim);
    ulong rem = gid / c_dim;
    const uint ow = static_cast<uint>(rem % w_out);
    rem /= w_out;
    const uint oh = static_cast<uint>(rem % h_out);
    const uint ot = static_cast<uint>(rem / h_out);
    const ulong src = ((static_cast<ulong>(ot) * h_in + (oh >> 1)) * w_in + (ow >> 1)) * c_dim + ic;
    out[gid] = __ldg(x + src);
}

TENSA_KERNEL wan_time_unshuffle_2x_nhwc_bf16(
    TENSA_GRID_PARAM,
    const ushort* x,
    ushort* out,
    uint t_in,
    uint hw,
    uint c_dim
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const ulong total = static_cast<ulong>(t_in) * 2u * hw * c_dim;
    if (gid >= total) return;
    const uint ic = static_cast<uint>(gid % c_dim);
    ulong rem = gid / c_dim;
    const uint pos = static_cast<uint>(rem % hw);
    const uint ot = static_cast<uint>(rem / hw);
    const uint it = ot >> 1;
    const uint half_sel = ot & 1u;
    const ulong src = (static_cast<ulong>(it) * hw + pos) * (2u * c_dim) + static_cast<ulong>(half_sel) * c_dim + ic;
    out[gid] = __ldg(x + src);
}

TENSA_KERNEL wan_vae_attn_bf16(
    TENSA_GRID_PARAM,
    const ushort* qkv,
    ushort* out,
    uint hw,
    uint c_dim,
    float scale
) {
    const uint tg_id = blockIdx.x;
    const uint tid = threadIdx.x;
    if (tg_id >= hw) return;
    const ulong stride = static_cast<ulong>(3u * c_dim);
    const ushort* q_row = qkv + static_cast<ulong>(tg_id) * stride;

    float q_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = tid + k * 256u;
        if (d < c_dim) {
            q_loc[k] = bf16_to_f32(__ldg(q_row + d)) * scale;
        }
    }

    __shared__ float s_red[256];
    float m_val = -3.402823466e+38f;
    float l_val = 0.0f;

    for (uint ki = 0u; ki < hw; ++ki) {
        const ushort* k_row = qkv + static_cast<ulong>(ki) * stride + c_dim;
        const ushort* v_row = k_row + c_dim;
        float dot = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = tid + k * 256u;
            if (d < c_dim) {
                dot = fmaf(q_loc[k], bf16_to_f32(__ldg(k_row + d)), dot);
            }
        }
        s_red[tid] = dot;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float score = s_red[0];
        const float new_m = fmaxf(m_val, score);
        const float alpha = (m_val > -1.0e30f) ? expf(m_val - new_m) : 0.0f;
        const float w = expf(score - new_m);
        l_val = l_val * alpha + w;
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = tid + k * 256u;
            if (d < c_dim) {
                acc[k] = fmaf(w, bf16_to_f32(__ldg(v_row + d)), acc[k] * alpha);
            }
        }
        m_val = new_m;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    ushort* o_row = out + static_cast<ulong>(tg_id) * c_dim;
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = tid + k * 256u;
        if (d < c_dim) {
            o_row[d] = f32_to_bf16(acc[k] * inv_l);
        }
    }
}
