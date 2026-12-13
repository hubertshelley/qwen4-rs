#include "common.cuh"

// ============================================================================
// Unlimited-SVG DeepEncoder Vision Kernels (SAM-ViT-B, CLIP-L-14, Projector)
// ============================================================================

struct PatchEmbedParams {
    uint img_size;
    uint patch_size;
    uint grid_size;
    uint out_chans;
};

struct LayerNormParams {
    uint rows;
    uint dim;
    float eps;
};

struct WindowParams {
    uint H;
    uint W;
    uint Hp;
    uint Wp;
    uint ws;
    uint C;
};

struct SamAttnParams {
    uint B;
    uint H;
    uint W;
    uint num_heads;
    uint head_dim;
    float scale;
};

struct Conv2dParams {
    uint in_h;
    uint in_w;
    uint in_c;
    uint out_h;
    uint out_w;
    uint out_c;
    uint k;
    uint stride;
    uint pad;
};

struct ClipEmbedParams {
    uint num_patches;
    uint dim;
};

struct ClipAttnParams {
    uint seq;
    uint num_heads;
    uint head_dim;
    float scale;
};

struct PackVisParams {
    uint grid;
    uint dim;
};

TENSA_KERNEL sam_patch_embed_bf16(
    TENSA_GRID_PARAM,
    const float* img_chw,
    const bf16_t* weight,
    const bf16_t* bias,
    const bf16_t* pos_embed,
    bf16_t* out_hwc,
    PatchEmbedParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint oc = gid.x;
    const uint ow = gid.y;
    const uint oh = gid.z;
    if (oc >= p.out_chans || ow >= p.grid_size || oh >= p.grid_size) return;

    const uint ps = p.patch_size;
    const uint plane = p.img_size * p.img_size;
    const uint y0 = oh * ps;
    const uint x0 = ow * ps;
    const bf16_t* w_oc = weight + static_cast<ulong>(oc) * static_cast<ulong>(3u * ps * ps);

    float acc = bf16_to_f32(bias[oc]);
    for (uint c = 0u; c < 3u; ++c) {
        const float* img_c = img_chw + static_cast<ulong>(c) * static_cast<ulong>(plane);
        const bf16_t* w_c = w_oc + static_cast<ulong>(c) * static_cast<ulong>(ps * ps);
        for (uint ky = 0u; ky < ps; ++ky) {
            const float* row_in = img_c + static_cast<ulong>(y0 + ky) * static_cast<ulong>(p.img_size) + static_cast<ulong>(x0);
            const bf16_t* row_w = w_c + static_cast<ulong>(ky) * static_cast<ulong>(ps);
            for (uint kx = 0u; kx < ps; ++kx) {
                acc = fmaf(__ldg(row_in + kx), bf16_to_f32(__ldg(row_w + kx)), acc);
            }
        }
    }

    const ulong out_idx = (static_cast<ulong>(oh) * static_cast<ulong>(p.grid_size) + static_cast<ulong>(ow))
        * static_cast<ulong>(p.out_chans) + static_cast<ulong>(oc);
    out_hwc[out_idx] = f32_to_bf16(acc + bf16_to_f32(pos_embed[out_idx]));
}

TENSA_KERNEL layernorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* out,
    LayerNormParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (row >= p.rows) return;

    const bf16_t* xr = x + static_cast<ulong>(row) * static_cast<ulong>(p.dim);
    bf16_t* yr = out + static_cast<ulong>(row) * static_cast<ulong>(p.dim);

    const bool vec8 = ((p.dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(bias) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(yr) & 15u) == 0u);

    float local_sum = 0.0f;
    if (vec8) {
        const uint d8 = p.dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        for (uint i = tid; i < d8; i += 256u) {
            uint4 v = __ldg(xv4 + i);
            local_sum += (bf16_to_f32(v.x & 0xffffu) + bf16_to_f32(v.x >> 16))
                       + (bf16_to_f32(v.y & 0xffffu) + bf16_to_f32(v.y >> 16))
                       + (bf16_to_f32(v.z & 0xffffu) + bf16_to_f32(v.z >> 16))
                       + (bf16_to_f32(v.w & 0xffffu) + bf16_to_f32(v.w >> 16));
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256u) {
            local_sum += bf16_to_f32(__ldg(xr + d));
        }
    }
    const float sg_sum = simd_sum(local_sum);
    __shared__ float s_buf[8];
    if (lane == 0u) s_buf[sgitg] = sg_sum;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? s_buf[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) s_buf[0] = tot / float(p.dim);
    }
    __syncthreads();
    const float mean = s_buf[0];

    float local_var = 0.0f;
    if (vec8) {
        const uint d8 = p.dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        for (uint i = tid; i < d8; i += 256u) {
            uint4 v = __ldg(xv4 + i);
            float d0 = bf16_to_f32(v.x & 0xffffu) - mean, d1 = bf16_to_f32(v.x >> 16) - mean;
            float d2 = bf16_to_f32(v.y & 0xffffu) - mean, d3 = bf16_to_f32(v.y >> 16) - mean;
            float d4 = bf16_to_f32(v.z & 0xffffu) - mean, d5 = bf16_to_f32(v.z >> 16) - mean;
            float d6 = bf16_to_f32(v.w & 0xffffu) - mean, d7 = bf16_to_f32(v.w >> 16) - mean;
            local_var = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                        fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, fmaf(d7, d7, local_var))))))));
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256u) {
            const float diff = bf16_to_f32(__ldg(xr + d)) - mean;
            local_var = fmaf(diff, diff, local_var);
        }
    }
    const float sg_var = simd_sum(local_var);
    if (lane == 0u) s_buf[sgitg] = sg_var;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? s_buf[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) s_buf[0] = rsqrtf(tot / float(p.dim) + p.eps);
    }
    __syncthreads();
    const float inv_std = s_buf[0];

    if (vec8) {
        const uint d8 = p.dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        const uint4* wv4 = reinterpret_cast<const uint4*>(weight);
        const uint4* bv4 = reinterpret_cast<const uint4*>(bias);
        uint4* yv4 = reinterpret_cast<uint4*>(yr);
        auto pack2 = [](float a, float b) -> uint {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            return tensa_f32x2_to_bf16x2(a, b);
#else
            return static_cast<uint>(f32_to_bf16(a)) | (static_cast<uint>(f32_to_bf16(b)) << 16);
#endif
        };
        for (uint i = tid; i < d8; i += 256u) {
            uint4 xv = __ldg(xv4 + i), wv = __ldg(wv4 + i), bv = __ldg(bv4 + i);
            yv4[i] = make_uint4(
                pack2(fmaf((bf16_to_f32(xv.x & 0xffffu) - mean) * inv_std, bf16_to_f32(wv.x & 0xffffu), bf16_to_f32(bv.x & 0xffffu)),
                      fmaf((bf16_to_f32(xv.x >> 16)     - mean) * inv_std, bf16_to_f32(wv.x >> 16),     bf16_to_f32(bv.x >> 16))),
                pack2(fmaf((bf16_to_f32(xv.y & 0xffffu) - mean) * inv_std, bf16_to_f32(wv.y & 0xffffu), bf16_to_f32(bv.y & 0xffffu)),
                      fmaf((bf16_to_f32(xv.y >> 16)     - mean) * inv_std, bf16_to_f32(wv.y >> 16),     bf16_to_f32(bv.y >> 16))),
                pack2(fmaf((bf16_to_f32(xv.z & 0xffffu) - mean) * inv_std, bf16_to_f32(wv.z & 0xffffu), bf16_to_f32(bv.z & 0xffffu)),
                      fmaf((bf16_to_f32(xv.z >> 16)     - mean) * inv_std, bf16_to_f32(wv.z >> 16),     bf16_to_f32(bv.z >> 16))),
                pack2(fmaf((bf16_to_f32(xv.w & 0xffffu) - mean) * inv_std, bf16_to_f32(wv.w & 0xffffu), bf16_to_f32(bv.w & 0xffffu)),
                      fmaf((bf16_to_f32(xv.w >> 16)     - mean) * inv_std, bf16_to_f32(wv.w >> 16),     bf16_to_f32(bv.w >> 16)))
            );
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256u) {
            const float norm = (bf16_to_f32(__ldg(xr + d)) - mean) * inv_std;
            yr[d] = f32_to_bf16(fmaf(norm, bf16_to_f32(__ldg(weight + d)), bf16_to_f32(__ldg(bias + d))));
        }
    }
}

TENSA_KERNEL window_partition_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* windows,
    WindowParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint wp = gid.y;
    const uint hp = gid.z;
    if (c >= p.C || wp >= p.Wp || hp >= p.Hp) return;

    const bf16_t val = (hp < p.H && wp < p.W)
        ? x[(static_cast<ulong>(hp) * static_cast<ulong>(p.W) + static_cast<ulong>(wp)) * static_cast<ulong>(p.C) + static_cast<ulong>(c)]
        : 0u;

    const uint nw_w = p.Wp / p.ws;
    const uint win_h = hp / p.ws;
    const uint win_w = wp / p.ws;
    const uint lh = hp % p.ws;
    const uint lw = wp % p.ws;
    const uint win_idx = win_h * nw_w + win_w;
    const ulong dst_tok = static_cast<ulong>(win_idx) * static_cast<ulong>(p.ws * p.ws) + static_cast<ulong>(lh * p.ws + lw);
    windows[dst_tok * static_cast<ulong>(p.C) + static_cast<ulong>(c)] = val;
}

TENSA_KERNEL window_unpartition_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* windows,
    bf16_t* out,
    WindowParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint w = gid.y;
    const uint h = gid.z;
    if (c >= p.C || w >= p.W || h >= p.H) return;

    const uint nw_w = p.Wp / p.ws;
    const uint win_h = h / p.ws;
    const uint win_w = w / p.ws;
    const uint lh = h % p.ws;
    const uint lw = w % p.ws;
    const uint win_idx = win_h * nw_w + win_w;
    const ulong src_tok = static_cast<ulong>(win_idx) * static_cast<ulong>(p.ws * p.ws) + static_cast<ulong>(lh * p.ws + lw);
    out[(static_cast<ulong>(h) * static_cast<ulong>(p.W) + static_cast<ulong>(w)) * static_cast<ulong>(p.C) + static_cast<ulong>(c)] =
        windows[src_tok * static_cast<ulong>(p.C) + static_cast<ulong>(c)];
}

TENSA_KERNEL sam_flash_attn_relpos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    const bf16_t* rel_pos_h,
    const bf16_t* rel_pos_w,
    bf16_t* out,
    SamAttnParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint q_tok = tgid.x;
    const uint head = tgid.y;
    const uint b = tgid.z;
    const uint seq = p.H * p.W;
    if (q_tok >= seq || head >= p.num_heads || b >= p.B) return;

    const uint dim = p.num_heads * p.head_dim;
    const uint qkv_stride = 3u * dim;
    const ulong batch_base = static_cast<ulong>(b) * static_cast<ulong>(seq) * static_cast<ulong>(qkv_stride);

    const uint qh = q_tok / p.W;
    const uint qw = q_tok % p.W;

    const ulong q_off = batch_base + static_cast<ulong>(q_tok) * static_cast<ulong>(qkv_stride)
        + static_cast<ulong>(head * p.head_dim);
    const float q0 = bf16_to_f32(__ldg(qkv + q_off + lane));
    const float q1 = bf16_to_f32(__ldg(qkv + q_off + lane + 32u));

    __shared__ float s_rel_h[128];
    __shared__ float s_rel_w[128];

    for (uint kh = 0u; kh < p.H; ++kh) {
        const uint rh_idx = qh + (p.H - 1u) - kh;
        const bf16_t* rp = rel_pos_h + static_cast<ulong>(rh_idx) * 64ull;
        const float dot = simd_sum(fmaf(q0, bf16_to_f32(__ldg(rp + lane)), q1 * bf16_to_f32(__ldg(rp + lane + 32u))));
        if (lane == 0u) s_rel_h[kh] = dot;
    }
    for (uint kw = 0u; kw < p.W; ++kw) {
        const uint rw_idx = qw + (p.W - 1u) - kw;
        const bf16_t* rp = rel_pos_w + static_cast<ulong>(rw_idx) * 64ull;
        const float dot = simd_sum(fmaf(q0, bf16_to_f32(__ldg(rp + lane)), q1 * bf16_to_f32(__ldg(rp + lane + 32u))));
        if (lane == 0u) s_rel_w[kw] = dot;
    }
    __syncthreads();

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    const float qs0 = q0 * p.scale;
    const float qs1 = q1 * p.scale;

    for (uint kh = 0u; kh < p.H; ++kh) {
        const float rh_val = s_rel_h[kh];
        const uint row_tok_base = kh * p.W;
        for (uint kw = 0u; kw < p.W; ++kw) {
            const uint k_tok = row_tok_base + kw;
            const ulong k_off = batch_base + static_cast<ulong>(k_tok) * static_cast<ulong>(qkv_stride)
                + static_cast<ulong>(dim) + static_cast<ulong>(head * p.head_dim);
            const ulong v_off = k_off + static_cast<ulong>(dim);

            const float k0 = bf16_to_f32(__ldg(qkv + k_off + lane));
            const float k1 = bf16_to_f32(__ldg(qkv + k_off + lane + 32u));
            const float score = simd_sum(fmaf(qs0, k0, qs1 * k1)) + rh_val + s_rel_w[kw];

            const float m_new = fmaxf(m_i, score);
            const float alpha = __expf(m_i - m_new);
            const float p_val = __expf(score - m_new);
            l_i = fmaf(l_i, alpha, p_val);
            o0 = fmaf(o0, alpha, p_val * bf16_to_f32(__ldg(qkv + v_off + lane)));
            o1 = fmaf(o1, alpha, p_val * bf16_to_f32(__ldg(qkv + v_off + lane + 32u)));
            m_i = m_new;
        }
    }

    const float inv_l = 1.0f / l_i;
    const ulong out_off = (static_cast<ulong>(b) * static_cast<ulong>(seq) + static_cast<ulong>(q_tok))
        * static_cast<ulong>(dim) + static_cast<ulong>(head * p.head_dim);
    out[out_off + lane] = f32_to_bf16(o0 * inv_l);
    out[out_off + lane + 32u] = f32_to_bf16(o1 * inv_l);
}

TENSA_KERNEL conv2d_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight_oihw,
    bf16_t* out,
    Conv2dParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint oc = gid.x;
    const uint ow = gid.y;
    const uint oh = gid.z;
    if (oc >= p.out_c || ow >= p.out_w || oh >= p.out_h) return;

    const uint kk = p.k * p.k;
    const bf16_t* w_oc = weight_oihw + static_cast<ulong>(oc) * static_cast<ulong>(p.in_c) * static_cast<ulong>(kk);
    float acc = 0.0f;

    for (uint ky = 0u; ky < p.k; ++ky) {
        const int ih = int(oh * p.stride + ky) - int(p.pad);
        if (ih < 0 || ih >= int(p.in_h)) continue;
        for (uint kx = 0u; kx < p.k; ++kx) {
            const int iw = int(ow * p.stride + kx) - int(p.pad);
            if (iw < 0 || iw >= int(p.in_w)) continue;
            const bf16_t* x_px = x + (static_cast<ulong>(ih) * static_cast<ulong>(p.in_w) + static_cast<ulong>(iw))
                * static_cast<ulong>(p.in_c);
            const uint k_off = ky * p.k + kx;
            for (uint ic = 0u; ic < p.in_c; ++ic) {
                acc = fmaf(
                    bf16_to_f32(__ldg(x_px + ic)),
                    bf16_to_f32(__ldg(w_oc + static_cast<ulong>(ic) * static_cast<ulong>(kk) + static_cast<ulong>(k_off))),
                    acc
                );
            }
        }
    }

    out[(static_cast<ulong>(oh) * static_cast<ulong>(p.out_w) + static_cast<ulong>(ow)) * static_cast<ulong>(p.out_c)
        + static_cast<ulong>(oc)] = f32_to_bf16(acc);
}

TENSA_KERNEL clip_embeddings_prep_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* sam_hwc,
    const bf16_t* cls_embed,
    const bf16_t* pos_embed,
    bf16_t* out,
    ClipEmbedParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint tok = gid.y;
    if (d >= p.dim || tok > p.num_patches) return;

    const bf16_t base_val = (tok == 0u)
        ? cls_embed[d]
        : sam_hwc[static_cast<ulong>(tok - 1u) * static_cast<ulong>(p.dim) + static_cast<ulong>(d)];
    const ulong out_idx = static_cast<ulong>(tok) * static_cast<ulong>(p.dim) + static_cast<ulong>(d);
    out[out_idx] = f32_to_bf16(bf16_to_f32(base_val) + bf16_to_f32(pos_embed[out_idx]));
}

TENSA_KERNEL clip_flash_attn_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    bf16_t* out,
    ClipAttnParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint q_tok = tgid.x;
    const uint head = tgid.y;
    if (q_tok >= p.seq || head >= p.num_heads) return;

    const uint dim = p.num_heads * p.head_dim;
    const uint qkv_stride = 3u * dim;
    const ulong q_off = static_cast<ulong>(q_tok) * static_cast<ulong>(qkv_stride) + static_cast<ulong>(head * p.head_dim);
    const float qs0 = bf16_to_f32(__ldg(qkv + q_off + lane)) * p.scale;
    const float qs1 = bf16_to_f32(__ldg(qkv + q_off + lane + 32u)) * p.scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (uint k_tok = 0u; k_tok < p.seq; ++k_tok) {
        const ulong k_off = static_cast<ulong>(k_tok) * static_cast<ulong>(qkv_stride)
            + static_cast<ulong>(dim) + static_cast<ulong>(head * p.head_dim);
        const ulong v_off = k_off + static_cast<ulong>(dim);
        const float score = simd_sum(fmaf(
            qs0, bf16_to_f32(__ldg(qkv + k_off + lane)),
            qs1 * bf16_to_f32(__ldg(qkv + k_off + lane + 32u))
        ));
        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float pv = __expf(score - m_new);
        l_i = fmaf(l_i, alpha, pv);
        o0 = fmaf(o0, alpha, pv * bf16_to_f32(__ldg(qkv + v_off + lane)));
        o1 = fmaf(o1, alpha, pv * bf16_to_f32(__ldg(qkv + v_off + lane + 32u)));
        m_i = m_new;
    }

    const float inv_l = 1.0f / l_i;
    const ulong out_off = static_cast<ulong>(q_tok) * static_cast<ulong>(dim) + static_cast<ulong>(head * p.head_dim);
    out[out_off + lane] = f32_to_bf16(o0 * inv_l);
    out[out_off + lane + 32u] = f32_to_bf16(o1 * inv_l);
}

TENSA_KERNEL gelu_exact_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    x[gid] = f32_to_bf16(tensa_gelu_exact_f32(bf16_to_f32(x[gid])));
}

TENSA_KERNEL quick_gelu_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    x[gid] = f32_to_bf16(tensa_quick_gelu_f32(bf16_to_f32(x[gid])));
}

TENSA_KERNEL residual_add_bf16(
    TENSA_GRID_PARAM,
    bf16_t* dst,
    const bf16_t* src,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    dst[gid] = f32_to_bf16(bf16_to_f32(dst[gid]) + bf16_to_f32(src[gid]));
}

TENSA_KERNEL concat_clip_sam_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* clip_out,
    const bf16_t* sam_hwc,
    bf16_t* out,
    uint num_patches
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint tok = gid.y;
    if (d >= 2048u || tok >= num_patches) return;

    const bf16_t v = (d < 1024u)
        ? clip_out[static_cast<ulong>(tok + 1u) * 1024ull + static_cast<ulong>(d)]
        : sam_hwc[static_cast<ulong>(tok) * 1024ull + static_cast<ulong>(d - 1024u)];
    out[static_cast<ulong>(tok) * 2048ull + static_cast<ulong>(d)] = v;
}

TENSA_KERNEL pack_vis_tokens_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* proj,
    const bf16_t* image_newline,
    const bf16_t* view_sep,
    bf16_t* vis_tokens,
    PackVisParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint tok = gid.y;
    const uint row_stride = p.grid + 1u;
    const uint total = p.grid * row_stride + 1u;
    if (d >= p.dim || tok >= total) return;

    bf16_t v;
    if (tok == total - 1u) {
        v = view_sep[d];
    } else {
        const uint r = tok / row_stride;
        const uint c = tok % row_stride;
        if (c == p.grid) {
            v = image_newline[d];
        } else {
            v = proj[static_cast<ulong>(r * p.grid + c) * static_cast<ulong>(p.dim) + static_cast<ulong>(d)];
        }
    }
    vis_tokens[static_cast<ulong>(tok) * static_cast<ulong>(p.dim) + static_cast<ulong>(d)] = v;
}
