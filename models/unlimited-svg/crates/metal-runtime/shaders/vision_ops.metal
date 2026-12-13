// Native Metal 4 DeepEncoder vision kernels for Unlimited-SVG (`clade:DES-401`):
//   - SAM-ViT-B: PatchEmbed (16x16), LayerNorm/LayerNorm2d, Window partition/unpartition,
//                Zero-materialization Online-Softmax FlashAttention with decomposed rel_pos_h/w,
//                Exact erf GELU, Conv2d (k=1, k=3 s=1/2)
//   - CLIP-L-14: Embeddings prep (prepend CLS + add pre-interpolated pos_embed),
//                Online-Softmax FlashAttention (16 heads x 64 dim), QuickGELU
//   - Projector: Concat CLIP[1..] + SAM, pack 32x32 + image_newline + view_seperator -> [1057, 1280]

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ---------------------------------------------------------------------------
// 1. SAM PatchEmbed: CHW f32 [3, 2048, 2048] -> NHWC bf16 [128, 128, 768] + pos_embed
//    Weight layout: [768, 3, 16, 16] bf16 (exact safetensors PyTorch layout!).
//    Grid: (768, 128, 128), Threadgroup: (64, 1, 1) -> each thread computes 1 (oh, ow, oc).
// ---------------------------------------------------------------------------

struct PatchEmbedParams {
    uint img_size;   // 2048
    uint patch_size; // 16
    uint grid_size;  // 128
    uint out_chans;  // 768
};

kernel void sam_patch_embed_bf16(
    const device float* img_chw [[buffer(0)]],
    const device bfloat* weight [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    const device bfloat* pos_embed [[buffer(3)]],
    device bfloat* out_hwc [[buffer(4)]],
    constant PatchEmbedParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint oc = gid.x;
    uint ow = gid.y;
    uint oh = gid.z;
    if (oc >= p.out_chans || ow >= p.grid_size || oh >= p.grid_size) {
        return;
    }

    uint ps = p.patch_size;
    uint plane = p.img_size * p.img_size;
    uint y0 = oh * ps;
    uint x0 = ow * ps;
    const device bfloat* w_oc = weight + size_t(oc) * size_t(3 * ps * ps);

    float acc = float(bias[oc]);
    for (uint c = 0; c < 3; ++c) {
        const device float* img_c = img_chw + size_t(c) * size_t(plane);
        const device bfloat* w_c = w_oc + size_t(c) * size_t(ps * ps);
        for (uint ky = 0; ky < ps; ++ky) {
            const device float* row_in = img_c + size_t(y0 + ky) * size_t(p.img_size) + size_t(x0);
            const device bfloat* row_w = w_c + size_t(ky) * size_t(ps);
            for (uint kx = 0; kx < ps; ++kx) {
                acc = fma(row_in[kx], float(row_w[kx]), acc);
            }
        }
    }

    size_t out_idx = (size_t(oh) * size_t(p.grid_size) + size_t(ow)) * size_t(p.out_chans) + size_t(oc);
    out_hwc[out_idx] = bfloat(acc + float(pos_embed[out_idx]));
}

// ---------------------------------------------------------------------------
// 2. LayerNorm (per-row over D, FP32 mean/variance, works for both 1D tokens & NHWC LayerNorm2d)
//    Grid (threadgroups): (rows, 1, 1), TG: (256, 1, 1) -> 8 simdgroups cooperatively reduce D.
// ---------------------------------------------------------------------------

struct LayerNormParams {
    uint rows;
    uint dim;
    float eps;
};

kernel void layernorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* weight [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LayerNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.rows) {
        return;
    }
    const device bfloat* xr = x + size_t(tgid) * size_t(p.dim);
    device bfloat* yr = out + size_t(tgid) * size_t(p.dim);

    float local_sum = 0.0f;
    for (uint d = tid; d < p.dim; d += 256) {
        local_sum += float(xr[d]);
    }
    float sg_sum = simd_sum(local_sum);
    threadgroup float s_buf[8];
    if (lane == 0) {
        s_buf[sgitg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = 0.0f;
    if (sgitg == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0) {
            s_buf[0] = tot / float(p.dim);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mean = s_buf[0];

    float local_var = 0.0f;
    for (uint d = tid; d < p.dim; d += 256) {
        float diff = float(xr[d]) - mean;
        local_var = fma(diff, diff, local_var);
    }
    float sg_var = simd_sum(local_var);
    if (lane == 0) {
        s_buf[sgitg] = sg_var;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0) {
            s_buf[0] = rsqrt(tot / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = s_buf[0];

    for (uint d = tid; d < p.dim; d += 256) {
        float norm = (float(xr[d]) - mean) * inv_std;
        yr[d] = bfloat(fma(norm, float(weight[d]), float(bias[d])));
    }
}

// ---------------------------------------------------------------------------
// 3. SAM Window Partition & Unpartition (H=128, W=128, ws=14 -> Hp=140, Wp=140, 100 windows)
//    Grid: (C, Wp, Hp) for partition, (C, W, H) for unpartition.
// ---------------------------------------------------------------------------

struct WindowParams {
    uint H;
    uint W;
    uint Hp;
    uint Wp;
    uint ws;
    uint C;
};

kernel void window_partition_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat* windows [[buffer(1)]],
    constant WindowParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint wp = gid.y;
    uint hp = gid.z;
    if (c >= p.C || wp >= p.Wp || hp >= p.Hp) {
        return;
    }

    bfloat val = (hp < p.H && wp < p.W)
        ? x[(size_t(hp) * size_t(p.W) + size_t(wp)) * size_t(p.C) + size_t(c)]
        : bfloat(0.0f);

    uint nw_w = p.Wp / p.ws;
    uint win_h = hp / p.ws;
    uint win_w = wp / p.ws;
    uint lh = hp % p.ws;
    uint lw = wp % p.ws;
    uint win_idx = win_h * nw_w + win_w;
    size_t dst_tok = size_t(win_idx) * size_t(p.ws * p.ws) + size_t(lh * p.ws + lw);
    windows[dst_tok * size_t(p.C) + size_t(c)] = val;
}

kernel void window_unpartition_bf16(
    const device bfloat* windows [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant WindowParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint w = gid.y;
    uint h = gid.z;
    if (c >= p.C || w >= p.W || h >= p.H) {
        return;
    }

    uint nw_w = p.Wp / p.ws;
    uint win_h = h / p.ws;
    uint win_w = w / p.ws;
    uint lh = h % p.ws;
    uint lw = w % p.ws;
    uint win_idx = win_h * nw_w + win_w;
    size_t src_tok = size_t(win_idx) * size_t(p.ws * p.ws) + size_t(lh * p.ws + lw);
    out[(size_t(h) * size_t(p.W) + size_t(w)) * size_t(p.C) + size_t(c)] =
        windows[src_tok * size_t(p.C) + size_t(c)];
}

// ---------------------------------------------------------------------------
// 4. SAM Zero-Materialization Online-Softmax FlashAttention with Decomposed rel_pos_h/w!
//    Input `qkv`: [B, H*W, 3 * num_heads * head_dim] (exact Linear(768 -> 2304) output layout:
//                 for each token: [Q(768), K(768), V(768)], each split into 12 heads x 64 dim).
//    `rel_pos_h`: [2*H - 1, 64] bf16, `rel_pos_w`: [2*W - 1, 64] bf16.
//    Output `out`: [B, H*W, 768] bf16.
//
//    Each simdgroup (32 lanes, 2 dims/lane for head_dim=64) computes ONE (b, head, q_tok) row:
//      1. Precomputes `rel_h[kh] = dot(q, rel_pos_h[qh - kh + H - 1])` (only H <= 128 values!)
//         and `rel_w[kw] = dot(q, rel_pos_w[qw - kw + W - 1])` (only W <= 128 values!) into registers/TG!
//      2. Streams all K/V tokens with online softmax (m, l, acc[2]) — ZERO H*W x H*W matrix allocation!
//    Grid (threadgroups): (H*W, num_heads, B), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

struct SamAttnParams {
    uint B;
    uint H;
    uint W;
    uint num_heads; // 12
    uint head_dim;  // 64
    float scale;    // 1 / sqrt(64) = 0.125
};

kernel void sam_flash_attn_relpos_bf16(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* rel_pos_h [[buffer(1)]],
    const device bfloat* rel_pos_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant SamAttnParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_tok = tgid.x;
    uint head = tgid.y;
    uint b = tgid.z;
    uint seq = p.H * p.W;
    if (q_tok >= seq || head >= p.num_heads || b >= p.B) {
        return;
    }

    uint dim = p.num_heads * p.head_dim; // 768
    uint qkv_stride = 3 * dim;           // 2304
    size_t batch_base = size_t(b) * size_t(seq) * size_t(qkv_stride);

    uint qh = q_tok / p.W;
    uint qw = q_tok % p.W;

    // Load Q[b, q_tok, head, 0..64] into 2 registers per lane (d0 = lane, d1 = lane + 32)
    size_t q_off = batch_base + size_t(q_tok) * size_t(qkv_stride) + size_t(head * p.head_dim);
    float q0 = float(qkv[q_off + lane]);
    float q1 = float(qkv[q_off + lane + 32]);

    // Precompute decomposed relative positional bias vectors: rel_h[0..H] and rel_w[0..W]
    // Stored in threadgroup memory (max 128 + 128 = 256 floats = 1 KB per TG!)
    threadgroup float s_rel_h[128];
    threadgroup float s_rel_w[128];

    for (uint kh = 0; kh < p.H; ++kh) {
        uint rh_idx = qh + (p.H - 1) - kh;
        const device bfloat* rp = rel_pos_h + size_t(rh_idx) * 64;
        float dot = simd_sum(fma(q0, float(rp[lane]), q1 * float(rp[lane + 32])));
        if (lane == 0) {
            s_rel_h[kh] = dot;
        }
    }
    for (uint kw = 0; kw < p.W; ++kw) {
        uint rw_idx = qw + (p.W - 1) - kw;
        const device bfloat* rp = rel_pos_w + size_t(rw_idx) * 64;
        float dot = simd_sum(fma(q0, float(rp[lane]), q1 * float(rp[lane + 32])));
        if (lane == 0) {
            s_rel_w[kw] = dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax over all K/V tokens in (0..H, 0..W)
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    float qs0 = q0 * p.scale;
    float qs1 = q1 * p.scale;

    for (uint kh = 0; kh < p.H; ++kh) {
        float rh_val = s_rel_h[kh];
        uint row_tok_base = kh * p.W;
        for (uint kw = 0; kw < p.W; ++kw) {
            uint k_tok = row_tok_base + kw;
            size_t k_off = batch_base + size_t(k_tok) * size_t(qkv_stride) + size_t(dim) + size_t(head * p.head_dim);
            size_t v_off = k_off + size_t(dim);

            float k0 = float(qkv[k_off + lane]);
            float k1 = float(qkv[k_off + lane + 32]);
            float score = simd_sum(fma(qs0, k0, qs1 * k1)) + rh_val + s_rel_w[kw];

            float m_new = max(m_i, score);
            float alpha = exp(m_i - m_new);
            float p_val = exp(score - m_new);
            l_i = fma(l_i, alpha, p_val);
            o0 = fma(o0, alpha, p_val * float(qkv[v_off + lane]));
            o1 = fma(o1, alpha, p_val * float(qkv[v_off + lane + 32]));
            m_i = m_new;
        }
    }

    float inv_l = 1.0f / l_i;
    size_t out_off = (size_t(b) * size_t(seq) + size_t(q_tok)) * size_t(dim) + size_t(head * p.head_dim);
    out[out_off + lane] = bfloat(o0 * inv_l);
    out[out_off + lane + 32] = bfloat(o1 * inv_l);
}

// ---------------------------------------------------------------------------
// 5. Generic NHWC Conv2d (BF16, no bias — covers SAM neck.0 k=1, neck.2 k=3 s=1 p=1,
//    net_2 k=3 s=2 p=1, net_3 k=3 s=2 p=1).
//    Weight layout: PyTorch OIHW [out_c, in_c, k, k] bf16!
//    Grid: (out_c, out_w, out_h), TG: (64, 1, 1).
// ---------------------------------------------------------------------------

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

kernel void conv2d_nhwc_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* weight_oihw [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Conv2dParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint oc = gid.x;
    uint ow = gid.y;
    uint oh = gid.z;
    if (oc >= p.out_c || ow >= p.out_w || oh >= p.out_h) {
        return;
    }

    uint kk = p.k * p.k;
    const device bfloat* w_oc = weight_oihw + size_t(oc) * size_t(p.in_c) * size_t(kk);
    float acc = 0.0f;

    for (uint ky = 0; ky < p.k; ++ky) {
        int ih = int(oh * p.stride + ky) - int(p.pad);
        if (ih < 0 || ih >= int(p.in_h)) {
            continue;
        }
        for (uint kx = 0; kx < p.k; ++kx) {
            int iw = int(ow * p.stride + kx) - int(p.pad);
            if (iw < 0 || iw >= int(p.in_w)) {
                continue;
            }
            const device bfloat* x_px = x + (size_t(ih) * size_t(p.in_w) + size_t(iw)) * size_t(p.in_c);
            uint k_off = ky * p.k + kx;
            for (uint ic = 0; ic < p.in_c; ++ic) {
                acc = fma(float(x_px[ic]), float(w_oc[size_t(ic) * size_t(kk) + size_t(k_off)]), acc);
            }
        }
    }

    out[(size_t(oh) * size_t(p.out_w) + size_t(ow)) * size_t(p.out_c) + size_t(oc)] = bfloat(acc);
}

// ---------------------------------------------------------------------------
// 6. CLIP-L-14 Embeddings Prep & Online-Softmax Bidirectional FlashAttention
// ---------------------------------------------------------------------------

struct ClipEmbedParams {
    uint num_patches; // 1024
    uint dim;         // 1024
};

kernel void clip_embeddings_prep_bf16(
    const device bfloat* sam_hwc [[buffer(0)]],     // [1024, 1024]
    const device bfloat* cls_embed [[buffer(1)]],   // [1024]
    const device bfloat* pos_embed [[buffer(2)]],   // [1025, 1024] pre-interpolated
    device bfloat* out [[buffer(3)]],               // [1025, 1024]
    constant ClipEmbedParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint tok = gid.y;
    if (d >= p.dim || tok > p.num_patches) {
        return;
    }
    bfloat base_val = (tok == 0)
        ? cls_embed[d]
        : sam_hwc[size_t(tok - 1) * size_t(p.dim) + size_t(d)];
    size_t out_idx = size_t(tok) * size_t(p.dim) + size_t(d);
    out[out_idx] = bfloat(float(base_val) + float(pos_embed[out_idx]));
}

struct ClipAttnParams {
    uint seq;       // 1025
    uint num_heads; // 16
    uint head_dim;  // 64
    float scale;    // 0.125
};

// Grid (threadgroups): (seq, num_heads, 1), Threadgroup: (32, 1, 1).
kernel void clip_flash_attn_bf16(
    const device bfloat* qkv [[buffer(0)]], // [seq, 3 * 1024]
    device bfloat* out [[buffer(1)]],       // [seq, 1024]
    constant ClipAttnParams& p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint q_tok = tgid.x;
    uint head = tgid.y;
    if (q_tok >= p.seq || head >= p.num_heads) {
        return;
    }

    uint dim = p.num_heads * p.head_dim; // 1024
    uint qkv_stride = 3 * dim;           // 3072
    size_t q_off = size_t(q_tok) * size_t(qkv_stride) + size_t(head * p.head_dim);
    float qs0 = float(qkv[q_off + lane]) * p.scale;
    float qs1 = float(qkv[q_off + lane + 32]) * p.scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (uint k_tok = 0; k_tok < p.seq; ++k_tok) {
        size_t k_off = size_t(k_tok) * size_t(qkv_stride) + size_t(dim) + size_t(head * p.head_dim);
        size_t v_off = k_off + size_t(dim);
        float score = simd_sum(fma(qs0, float(qkv[k_off + lane]), qs1 * float(qkv[k_off + lane + 32])));
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float pv = exp(score - m_new);
        l_i = fma(l_i, alpha, pv);
        o0 = fma(o0, alpha, pv * float(qkv[v_off + lane]));
        o1 = fma(o1, alpha, pv * float(qkv[v_off + lane + 32]));
        m_i = m_new;
    }

    float inv_l = 1.0f / l_i;
    size_t out_off = size_t(q_tok) * size_t(dim) + size_t(head * p.head_dim);
    out[out_off + lane] = bfloat(o0 * inv_l);
    out[out_off + lane + 32] = bfloat(o1 * inv_l);
}

// ---------------------------------------------------------------------------
// 7. Activations & Residual / Vision Token Packing
// ---------------------------------------------------------------------------

inline float erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
                 + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - poly * exp(-ax * ax));
}

kernel void gelu_exact_bf16(
    device bfloat* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    float v = float(x[gid]);
    x[gid] = bfloat(0.5f * v * (1.0f + erf_approx(v * 0.7071067811865475f)));
}

kernel void quick_gelu_bf16(
    device bfloat* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    float v = float(x[gid]);
    x[gid] = bfloat(v / (1.0f + exp(-1.702f * v)));
}

kernel void residual_add_bf16(
    device bfloat* dst [[buffer(0)]],
    const device bfloat* src [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    dst[gid] = bfloat(float(dst[gid]) + float(src[gid]));
}

// Concatenates clip_out[1..1025, 1024] and sam_out[0..1024, 1024] -> [1024, 2048].
kernel void concat_clip_sam_bf16(
    const device bfloat* clip_out [[buffer(0)]], // [1025, 1024]
    const device bfloat* sam_hwc [[buffer(1)]],  // [1024, 1024]
    device bfloat* out [[buffer(2)]],            // [1024, 2048]
    constant uint& num_patches [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;   // 0..2048
    uint tok = gid.y; // 0..1024
    if (d >= 2048 || tok >= num_patches) {
        return;
    }
    bfloat v = (d < 1024)
        ? clip_out[size_t(tok + 1) * 1024 + size_t(d)]
        : sam_hwc[size_t(tok) * 1024 + size_t(d - 1024)];
    out[size_t(tok) * 2048 + size_t(d)] = v;
}

// Packs projector output [32, 32, 1280] + image_newline [1280] per row + view_seperator [1280]
// -> vis_tokens [1057, 1280]. Grid: (1280, 1057, 1).
struct PackVisParams {
    uint grid; // 32
    uint dim;  // 1280
};

kernel void pack_vis_tokens_bf16(
    const device bfloat* proj [[buffer(0)]],           // [1024, 1280]
    const device bfloat* image_newline [[buffer(1)]],  // [1280]
    const device bfloat* view_sep [[buffer(2)]],       // [1280]
    device bfloat* vis_tokens [[buffer(3)]],           // [1057, 1280]
    constant PackVisParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint tok = gid.y;
    uint row_stride = p.grid + 1; // 33
    uint total = p.grid * row_stride + 1; // 1057
    if (d >= p.dim || tok >= total) {
        return;
    }

    bfloat v;
    if (tok == total - 1) {
        v = view_sep[d];
    } else {
        uint r = tok / row_stride;
        uint c = tok % row_stride;
        if (c == p.grid) {
            v = image_newline[d];
        } else {
            v = proj[size_t(r * p.grid + c) * size_t(p.dim) + size_t(d)];
        }
    }
    vis_tokens[size_t(tok) * size_t(p.dim) + size_t(d)] = v;
}
