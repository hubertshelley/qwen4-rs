// CUDA port of crates/metal-runtime/shaders/hc_ops.metal: quantized embedding tile,
// Hyper-Connections (HC) norm / mix / inject kernels, SwiGLU split-last, and the fused S=1..4
// HC up-projection + post-mix kernels. Algorithms, work decomposition and reduction order mirror
// the Metal kernels; launch geometry is identical (see crates/metal-runtime/src/ops.rs).
#include "common.cuh"

namespace hc_detail {

struct EmbedParams {
    uint S;
    uint D;
    uint HC;
    uint bits;  // 0 = dense bf16, 4/6/8 = affine quantized
    uint G;
};

struct HcNormParams {
    uint S;
    uint HC;
    uint D;
    float eps;
};

struct HcMixParams {
    uint S;
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint emit_inject;
};

struct SwigluParams {
    uint S;
    uint I;
};

struct HcUpFusedParams {
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint G;
    uint emit_inject;
};

struct F4 {
    float x, y, z, w;
};

// Metal bfloat4 load/store: one 8-byte access, same alignment Metal relies on.
__device__ __forceinline__ F4 load_bf4(const bfloat* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return F4{q4_bf16_to_f32(static_cast<ushort>(u.x & 0xffffu)), q4_bf16_to_f32(static_cast<ushort>(u.x >> 16)),
              q4_bf16_to_f32(static_cast<ushort>(u.y & 0xffffu)), q4_bf16_to_f32(static_cast<ushort>(u.y >> 16))};
}

__device__ __forceinline__ void store_bf4(bfloat* p, const F4 v) {
    uint2 u;
    u.x = static_cast<uint>(q4_f32_to_bf16(v.x)) | (static_cast<uint>(q4_f32_to_bf16(v.y)) << 16);
    u.y = static_cast<uint>(q4_f32_to_bf16(v.z)) | (static_cast<uint>(q4_f32_to_bf16(v.w)) << 16);
    *reinterpret_cast<uint2*>(p) = u;
}

// Rounds through bf16 storage, like Metal's bfloat4 -> float4 round trip.
__device__ __forceinline__ float round_bf16(float x) { return q4_bf16_to_f32(q4_f32_to_bf16(x)); }

__device__ __forceinline__ float sum_sq4(const F4 v, float acc) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, acc))));
}

// Metal ctz: count of trailing zero bits, 32 for zero.
__device__ __forceinline__ uint ctz(uint x) { return x == 0u ? 32u : static_cast<uint>(__ffs(static_cast<int>(x)) - 1); }

// Block-wide (256 threads, 8 warps) reduction of sum of squares into inv_rms, exactly the Metal
// two-level simd_sum structure. Every thread of the block must call it.
__device__ __forceinline__ float block256_inv_rms(float sq, float d, float eps) {
    __shared__ float sg_sums[8];
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const float sg_sq = simd_sum(sq);
    if (lane == 0) sg_sums[sg_id] = sg_sq;
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float tot = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrtf(tot / d + eps);
    }
    threadgroup_barrier_all();
    return sg_sums[0];
}

// Loads 8 consecutive quantized weights starting at element k_idx of a packed row.
template <int BITS> __device__ __forceinline__ void hc_load_8(const uchar* row_bytes, uint k_idx, float (&w)[8]);

template <> __device__ __forceinline__ void hc_load_8<8>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uchar4* p = reinterpret_cast<const uchar4*>(row_bytes + k_idx);
    const uchar4 a = p[0];
    const uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <> __device__ __forceinline__ void hc_load_8<4>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uint packed = *reinterpret_cast<const uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed) & 0xFu);       w[1] = float((packed >> 4) & 0xFu);
    w[2] = float((packed >> 8) & 0xFu);  w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu); w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu); w[7] = float((packed >> 28) & 0xFu);
}

template <> __device__ __forceinline__ void hc_load_8<6>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const ushort* p16 = reinterpret_cast<const ushort*>(row_bytes + (k_idx >> 2) * 3);
    const uint w0 = uint(p16[0]);
    const uint w1 = uint(p16[1]);
    const uint w2 = uint(p16[2]);
    w[0] = float(w0 & 0x3Fu);
    w[1] = float((w0 >> 6) & 0x3Fu);
    w[2] = float(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = float((w1 >> 2) & 0x3Fu);
    w[4] = float((w1 >> 8) & 0x3Fu);
    w[5] = float(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = float((w2 >> 4) & 0x3Fu);
    w[7] = float((w2 >> 10) & 0x3Fu);
}

// Loads 8 bf16 down values at k, scales by inv_hc and applies SiLU; returns their sum.
__device__ __forceinline__ float load_scaled_silu_8(const bfloat* down, float inv_hc, float (&x)[8]) {
    const F4 a = load_bf4(down);
    const F4 b = load_bf4(down + 4);
    x[0] = a.x * inv_hc; x[1] = a.y * inv_hc; x[2] = a.z * inv_hc; x[3] = a.w * inv_hc;
    x[4] = b.x * inv_hc; x[5] = b.y * inv_hc; x[6] = b.z * inv_hc; x[7] = b.w * inv_hc;
    float xs = 0.0f;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        x[i] = x[i] / (1.0f + expf(-x[i]));
        xs += x[i];
    }
    return xs;
}

// S=1 fused scale_silu + up_proj + post_mix + inject. One warp computes NR=4 output columns
// across all HC streams; sg_id is the warp's grid row (thread_position_in_grid.y).
template <int BITS>
__device__ __forceinline__ void hc_up_post_mix_qmv_impl(const bfloat* __restrict__ down,
                                                        const bfloat* __restrict__ normed,
                                                        const uchar* __restrict__ up_w,
                                                        const bfloat* __restrict__ up_s,
                                                        const bfloat* __restrict__ up_b,
                                                        bfloat* __restrict__ mixed_out,
                                                        bfloat* __restrict__ inject_out, const HcUpFusedParams& p,
                                                        uint lane, uint sg_id) {
    constexpr uint NR = 4;
    const uint d0 = sg_id * NR;
    // Warp-uniform: every lane of the warp shares sg_id, so the simd_sum below stays convergent.
    if (d0 >= p.D) return;

    const float inv_hc = 1.0f / float(p.HC);
    if (sg_id == 0 && p.emit_inject != 0 && lane < p.HC) {
        const float dv = float(down[p.lowrank + lane]) * inv_hc;
        inject_out[lane] = bfloat(2.0f / (1.0f + expf(-dv)));
    }

    const uint K = p.lowrank;
    const uint g_shift = ctz(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;

    // Fast path for K == 256: down is scaled + SiLU'd once into registers.
    float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float x_sum = 0.0f;
    const uint k0 = lane * 8;
    if (K == 256) x_sum = load_scaled_silu_8(down + k0, inv_hc, xv);

    float mix_acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint g_idx0 = k0 >> g_shift;

    for (uint c = 0; c < p.HC; ++c) {
        const size_t c_row_base = size_t(c) * size_t(p.D);
#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            const uint col = min(d0 + r, p.D - 1);
            const size_t row = c_row_base + size_t(col);
            const uchar* wr = up_w + row * row_bytes;
            float acc = 0.0f;
            if (K == 256) {
                float wv[8];
                hc_load_8<BITS>(wr, k0, wv);
                const float dot = fmaf(wv[0], xv[0], fmaf(wv[1], xv[1], fmaf(wv[2], xv[2],
                                  fmaf(wv[3], xv[3], fmaf(wv[4], xv[4], fmaf(wv[5], xv[5],
                                  fmaf(wv[6], xv[6], wv[7] * xv[7])))))));
                const float sc = float(up_s[row * size_t(n_groups) + g_idx0]);
                const float bi = float(up_b[row * size_t(n_groups) + g_idx0]);
                acc = fmaf(dot, sc, x_sum * bi);
            } else {
                for (uint kb = 0; kb < K; kb += 256) {
                    const uint ki = kb + lane * 8;
                    if (ki < K) {
                        float rv[8];
                        const float xs = load_scaled_silu_8(down + ki, inv_hc, rv);
                        float wv[8];
                        hc_load_8<BITS>(wr, ki, wv);
                        const float dot = fmaf(wv[0], rv[0], fmaf(wv[1], rv[1], fmaf(wv[2], rv[2],
                                          fmaf(wv[3], rv[3], fmaf(wv[4], rv[4], fmaf(wv[5], rv[5],
                                          fmaf(wv[6], rv[6], wv[7] * rv[7])))))));
                        const uint gi = ki >> g_shift;
                        const float sc = float(up_s[row * size_t(n_groups) + gi]);
                        const float bi = float(up_b[row * size_t(n_groups) + gi]);
                        acc = fmaf(dot, sc, fmaf(xs, bi, acc));
                    }
                }
            }
            const float up_val = simd_sum(acc);
            if (lane == 0 && (d0 + r) < p.D) {
                const float sig = 1.0f / (1.0f + expf(-up_val));
                mix_acc[r] = fmaf(sig, float(normed[row]), mix_acc[r]);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            if ((d0 + r) < p.D) mixed_out[d0 + r] = bfloat(mix_acc[r] * inv_hc);
        }
    }
}

// Small-M (M = 2, 3, 4) variant: each up_w row is read once for all M_FIXED tokens.
template <int BITS, uint M_FIXED, uint NR>
__device__ __forceinline__ void hc_up_post_mix_qmm_impl(const bfloat* __restrict__ down,
                                                        const bfloat* __restrict__ normed,
                                                        const uchar* __restrict__ up_w,
                                                        const bfloat* __restrict__ up_s,
                                                        const bfloat* __restrict__ up_b,
                                                        bfloat* __restrict__ mixed_out,
                                                        bfloat* __restrict__ inject_out, const HcUpFusedParams& p,
                                                        uint lane, uint sg_id) {
    const uint d0 = sg_id * NR;
    // Warp-uniform early exit (see hc_up_post_mix_qmv_impl).
    if (d0 >= p.D) return;

    const float inv_hc = 1.0f / float(p.HC);
    if (sg_id == 0 && p.emit_inject != 0 && lane < p.HC) {
#pragma unroll
        for (uint m = 0; m < M_FIXED; ++m) {
            const float dv = float(down[size_t(m) * size_t(p.down_dim) + p.lowrank + lane]) * inv_hc;
            inject_out[size_t(m) * size_t(p.HC) + lane] = bfloat(2.0f / (1.0f + expf(-dv)));
        }
    }

    const uint K = p.lowrank;
    const uint g_shift = ctz(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;
    const uint k0 = lane * 8;
    const uint g_idx0 = k0 >> g_shift;

    float xv[M_FIXED][8];
    float x_sum[M_FIXED];
#pragma unroll
    for (uint m = 0; m < M_FIXED; ++m) {
        x_sum[m] = 0.0f;
#pragma unroll
        for (uint i = 0; i < 8; ++i) xv[m][i] = 0.0f;
    }
    if (K == 256) {
#pragma unroll
        for (uint m = 0; m < M_FIXED; ++m) {
            x_sum[m] = load_scaled_silu_8(down + size_t(m) * size_t(p.down_dim) + k0, inv_hc, xv[m]);
        }
    }

    float mix_acc[NR][M_FIXED];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M_FIXED; ++m) mix_acc[r][m] = 0.0f;
    }

    const size_t hc_d = size_t(p.HC) * size_t(p.D);
    for (uint c = 0; c < p.HC; ++c) {
        const size_t c_row_base = size_t(c) * size_t(p.D);
#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            const uint col = min(d0 + r, p.D - 1);
            const size_t row = c_row_base + size_t(col);
            const uchar* wr = up_w + row * row_bytes;
            float acc[M_FIXED];
#pragma unroll
            for (uint m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;
            if (K == 256) {
                float wv[8];
                hc_load_8<BITS>(wr, k0, wv);
                const float sc = float(up_s[row * size_t(n_groups) + g_idx0]);
                const float bi = float(up_b[row * size_t(n_groups) + g_idx0]);
#pragma unroll
                for (uint m = 0; m < M_FIXED; ++m) {
                    const float d0_p = fmaf(wv[0], xv[m][0], fmaf(wv[2], xv[m][2], fmaf(wv[4], xv[m][4], wv[6] * xv[m][6])));
                    const float d1_p = fmaf(wv[1], xv[m][1], fmaf(wv[3], xv[m][3], fmaf(wv[5], xv[m][5], wv[7] * xv[m][7])));
                    acc[m] = fmaf(d0_p + d1_p, sc, x_sum[m] * bi);
                }
            } else {
                for (uint kb = 0; kb < K; kb += 256) {
                    const uint ki = kb + lane * 8;
                    if (ki < K) {
                        float wv[8];
                        hc_load_8<BITS>(wr, ki, wv);
                        const uint gi = ki >> g_shift;
                        const float sc = float(up_s[row * size_t(n_groups) + gi]);
                        const float bi = float(up_b[row * size_t(n_groups) + gi]);
#pragma unroll
                        for (uint m = 0; m < M_FIXED; ++m) {
                            float rv[8];
                            const float xs = load_scaled_silu_8(down + size_t(m) * size_t(p.down_dim) + ki, inv_hc, rv);
                            const float d0_p = fmaf(wv[0], rv[0], fmaf(wv[2], rv[2], fmaf(wv[4], rv[4], wv[6] * rv[6])));
                            const float d1_p = fmaf(wv[1], rv[1], fmaf(wv[3], rv[3], fmaf(wv[5], rv[5], wv[7] * rv[7])));
                            acc[m] = fmaf(d0_p + d1_p, sc, fmaf(xs, bi, acc[m]));
                        }
                    }
                }
            }
#pragma unroll
            for (uint m = 0; m < M_FIXED; ++m) {
                const float up_val = simd_sum(acc[m]);
                if (lane == 0 && (d0 + r) < p.D) {
                    const float sig = 1.0f / (1.0f + expf(-up_val));
                    mix_acc[r][m] = fmaf(sig, float(normed[size_t(m) * hc_d + row]), mix_acc[r][m]);
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (uint m = 0; m < M_FIXED; ++m) {
            bfloat* mo = mixed_out + size_t(m) * size_t(p.D);
#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                if ((d0 + r) < p.D) mo[d0 + r] = bfloat(mix_acc[r][m] * inv_hc);
            }
        }
    }
}

}  // namespace hc_detail

// 1. Quantized embedding lookup + HC tile ([S] -> [S, HC * D]).
//    dispatch_threads grid (D, S, 1), threadgroup (min(D, 256), 1, 1).
Q4_KERNEL embedding_affine_tile(Q4_GRID_PARAM, const int* __restrict__ token_ids, const uchar* __restrict__ w_q,
                                const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                bfloat* __restrict__ h_out, const hc_detail::EmbedParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= p.D || s >= p.S) return;

    const uint tok = uint(token_ids[s]);
    bfloat val;
    if (p.bits == 0) {
        const bfloat* wb = reinterpret_cast<const bfloat*>(w_q);
        val = wb[size_t(tok) * size_t(p.D) + d];
    } else {
        const size_t row_bytes = (size_t(p.D) * size_t(p.bits)) >> 3;
        const uchar* row = w_q + size_t(tok) * row_bytes;
        uint q = 0;
        if (p.bits == 8) {
            q = uint(row[d]);
        } else if (p.bits == 4) {
            const uchar bv = row[d >> 1];
            q = (d & 1) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
        } else {
            const uint grp = d >> 2;
            const uint rem = d & 3;
            const uchar* gp = row + grp * 3;
            const uint b0 = uint(gp[0]), b1 = uint(gp[1]), b2 = uint(gp[2]);
            if (rem == 0) q = b0 & 0x3Fu;
            else if (rem == 1) q = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
            else if (rem == 2) q = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
            else q = (b2 >> 2) & 0x3Fu;
        }
        const uint n_groups = p.D / p.G;
        const uint g_idx = d / p.G;
        const float sc = float(scales[size_t(tok) * size_t(n_groups) + g_idx]);
        const float bi = float(biases[size_t(tok) * size_t(n_groups) + g_idx]);
        val = bfloat(fmaf(float(q), sc, bi));
    }

    bfloat* dst = h_out + size_t(s) * size_t(p.HC * p.D);
    for (uint c = 0; c < p.HC; ++c) dst[c * p.D + d] = val;
}

// 2. HC grouped RMSNorm ([S, HC * D] -> [S, HC * D]), 256 threads per (s, c) stream.
//    dispatch_threadgroups (1, HC, S), threadgroup (256, 1, 1).
Q4_KERNEL hc_grouped_rms_norm_native(Q4_GRID_PARAM, const bfloat* __restrict__ h, const bfloat* __restrict__ w,
                                     bfloat* __restrict__ out, const hc_detail::HcNormParams p) {
    using namespace hc_detail;
    const uint tid = thread_index_in_threadgroup();
    const uint3 tgid = threadgroup_position_in_grid();
    const uint c = tgid.y;
    const uint s = tgid.z;
    // Block-uniform exit: the whole block leaves before any barrier.
    if (c >= p.HC || s >= p.S) return;

    const size_t base = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    const size_t w_base = size_t(c) * size_t(p.D);
    const bfloat* h_row = h + base;
    const bfloat* w_row = w + w_base;
    bfloat* out_row = out + base;
    const uint d4 = p.D >> 2;

    F4 regs[4];
    float sq = 0.0f;
    uint r = 0;
    for (uint i = tid; i < d4; i += 256) {
        const F4 v = load_bf4(h_row + 4 * i);
        if (r < 4) regs[r] = v;
        ++r;
        sq = sum_sq4(v, sq);
    }
    const float inv_rms = block256_inv_rms(sq, float(p.D), p.eps);

    r = 0;
    for (uint i = tid; i < d4; i += 256) {
        const F4 v = (r < 4) ? regs[r] : load_bf4(h_row + 4 * i);
        ++r;
        const F4 wv = load_bf4(w_row + 4 * i);
        store_bf4(out_row + 4 * i, F4{v.x * inv_rms * wv.x, v.y * inv_rms * wv.y, v.z * inv_rms * wv.z,
                                      v.w * inv_rms * wv.w});
    }
}

// 3. Fused HC deferred inject (h += inject * prev_x) + next grouped RMSNorm.
//    dispatch_threadgroups (1, HC, S), threadgroup (256, 1, 1).
Q4_KERNEL hc_inject_and_norm_native(Q4_GRID_PARAM, bfloat* __restrict__ h, const bfloat* __restrict__ prev_x,
                                    const bfloat* __restrict__ inject, const bfloat* __restrict__ w,
                                    bfloat* __restrict__ normed, const hc_detail::HcNormParams p) {
    using namespace hc_detail;
    const uint tid = thread_index_in_threadgroup();
    const uint3 tgid = threadgroup_position_in_grid();
    const uint c = tgid.y;
    const uint s = tgid.z;
    // Block-uniform exit: the whole block leaves before any barrier.
    if (c >= p.HC || s >= p.S) return;

    const size_t h_base = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    const size_t x_base = size_t(s) * size_t(p.D);
    const size_t w_base = size_t(c) * size_t(p.D);
    const float inj = float(inject[size_t(s) * size_t(p.HC) + size_t(c)]);

    bfloat* h_row = h + h_base;
    const bfloat* x_row = prev_x + x_base;
    const bfloat* w_row = w + w_base;
    bfloat* n_row = normed + h_base;
    const uint d4 = p.D >> 2;

    F4 regs[4];
    float sq = 0.0f;
    uint r = 0;
    for (uint i = tid; i < d4; i += 256) {
        const F4 xv = load_bf4(x_row + 4 * i);
        const F4 hv = load_bf4(h_row + 4 * i);
        const F4 u{fmaf(inj, xv.x, hv.x), fmaf(inj, xv.y, hv.y), fmaf(inj, xv.z, hv.z), fmaf(inj, xv.w, hv.w)};
        store_bf4(h_row + 4 * i, u);
        const F4 uf{round_bf16(u.x), round_bf16(u.y), round_bf16(u.z), round_bf16(u.w)};
        if (r < 4) regs[r] = uf;
        ++r;
        sq = sum_sq4(uf, sq);
    }
    const float inv_rms = block256_inv_rms(sq, float(p.D), p.eps);

    r = 0;
    for (uint i = tid; i < d4; i += 256) {
        // Re-reading h is safe: this thread wrote these elements itself in the first pass.
        const F4 uf = (r < 4) ? regs[r] : load_bf4(h_row + 4 * i);
        ++r;
        const F4 wv = load_bf4(w_row + 4 * i);
        store_bf4(n_row + 4 * i, F4{uf.x * inv_rms * wv.x, uf.y * inv_rms * wv.y, uf.z * inv_rms * wv.z,
                                    uf.w * inv_rms * wv.w});
    }
}

// 4. HC scale + SiLU (down[S, down_dim] -> w[S, lowrank]).
//    dispatch_threads grid (lowrank, S, 1), threadgroup (min(lowrank, 256), 1, 1).
Q4_KERNEL hc_scale_silu_native(Q4_GRID_PARAM, const bfloat* __restrict__ down, bfloat* __restrict__ w_out,
                               const hc_detail::HcMixParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint s = gid.y;
    if (col >= p.lowrank || s >= p.S) return;
    const float inv_hc = 1.0f / float(p.HC);
    const float v = float(down[size_t(s) * size_t(p.down_dim) + col]) * inv_hc;
    w_out[size_t(s) * size_t(p.lowrank) + col] = bfloat(v / (1.0f + expf(-v)));
}

// 5. HC post-mix: mixed[s, d] = (1/HC) * sum_c sigmoid(up[s, c, d]) * normed[s, c, d], plus the
//    optional inject[s, c] = 2 * sigmoid(down[s, lowrank + c] / HC).
//    dispatch_threads grid (D, S, 1), threadgroup (min(D, 256), 1, 1).
Q4_KERNEL hc_post_mix_native(Q4_GRID_PARAM, const bfloat* __restrict__ up, const bfloat* __restrict__ normed,
                             const bfloat* __restrict__ down, bfloat* __restrict__ mixed,
                             bfloat* __restrict__ inject, const hc_detail::HcMixParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    const float inv_hc = 1.0f / float(p.HC);
    const size_t base = size_t(s) * size_t(p.HC * p.D);
    float acc = 0.0f;
    for (uint c = 0; c < p.HC; ++c) {
        const size_t idx = base + size_t(c) * size_t(p.D) + d;
        const float u = float(up[idx]);
        const float sig = 1.0f / (1.0f + expf(-u));
        acc = fmaf(sig, float(normed[idx]), acc);
    }
    mixed[size_t(s) * size_t(p.D) + d] = bfloat(acc * inv_hc);

    if (p.emit_inject != 0 && d < p.HC) {
        const float dv = float(down[size_t(s) * size_t(p.down_dim) + p.lowrank + d]) * inv_hc;
        inject[size_t(s) * size_t(p.HC) + d] = bfloat(2.0f / (1.0f + expf(-dv)));
    }
}

// 6. HC standalone in-place inject add (h[s, c, d] += inject[s, c] * x[s, d]).
//    dispatch_threads grid (D, HC, S), threadgroup (min(D, 256), 1, 1).
Q4_KERNEL hc_inject_add_native(Q4_GRID_PARAM, bfloat* __restrict__ h, const bfloat* __restrict__ x,
                               const bfloat* __restrict__ inject, const hc_detail::HcMixParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint c = gid.y;
    const uint s = gid.z;
    if (d >= p.D || c >= p.HC || s >= p.S) return;
    const size_t h_idx = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D) + d;
    const float inj = float(inject[size_t(s) * size_t(p.HC) + c]);
    const float xv = float(x[size_t(s) * size_t(p.D) + d]);
    h[h_idx] = bfloat(fmaf(inj, xv, float(h[h_idx])));
}

// 7. Fused SwiGLU split-last (gate_up[S, 2*I] -> out[S, I]).
//    dispatch_threads grid (I, S, 1), threadgroup (min(I, 256), 1, 1).
Q4_KERNEL swiglu_split_last_native(Q4_GRID_PARAM, const bfloat* __restrict__ gate_up, bfloat* __restrict__ out,
                                   const hc_detail::SwigluParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint s = gid.y;
    if (col >= p.I || s >= p.S) return;
    const size_t row = size_t(s) * size_t(2 * p.I);
    const float g = float(gate_up[row + col]);
    const float u = float(gate_up[row + p.I + col]);
    out[size_t(s) * size_t(p.I) + col] = bfloat((g / (1.0f + expf(-g))) * u);
}

// 8./9. Fused HC scale_silu + up_proj + post_mix + inject for S = 1 (qmv) and S = 2..4 (mM).
//    dispatch_threads grid (32, ceil(ceil(D / NR) / 4) * 4, 1), threadgroup (32, 4, 1): the grid
//    is padded to whole threadgroups, so every launched thread is inside the Metal grid and each
//    warp is one grid row.
#define HC_OPS_UP_FUSED_ARGS                                                                          \
    Q4_GRID_PARAM, const bfloat* __restrict__ down, const bfloat* __restrict__ normed,               \
        const uchar* __restrict__ up_w, const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b, \
        bfloat* __restrict__ mixed_out, bfloat* __restrict__ inject_out, const hc_detail::HcUpFusedParams p

#define HC_OPS_DEFINE_UP_FUSED(BITS)                                                                       \
    Q4_KERNEL hc_up_post_mix_qmv_##BITS##b(HC_OPS_UP_FUSED_ARGS) {                                       \
        hc_detail::hc_up_post_mix_qmv_impl<BITS>(down, normed, up_w, up_s, up_b, mixed_out, inject_out, p, \
                                                 thread_index_in_simdgroup(), thread_position_in_grid().y); \
    }                                                                                                    \
    Q4_KERNEL hc_up_post_mix_m2_##BITS##b(HC_OPS_UP_FUSED_ARGS) {                                        \
        hc_detail::hc_up_post_mix_qmm_impl<BITS, 2, 4>(down, normed, up_w, up_s, up_b, mixed_out,         \
                                                       inject_out, p, thread_index_in_simdgroup(),       \
                                                       thread_position_in_grid().y);                     \
    }                                                                                                    \
    Q4_KERNEL hc_up_post_mix_m3_##BITS##b(HC_OPS_UP_FUSED_ARGS) {                                        \
        hc_detail::hc_up_post_mix_qmm_impl<BITS, 3, 4>(down, normed, up_w, up_s, up_b, mixed_out,         \
                                                       inject_out, p, thread_index_in_simdgroup(),       \
                                                       thread_position_in_grid().y);                     \
    }                                                                                                    \
    Q4_KERNEL hc_up_post_mix_m4_##BITS##b(HC_OPS_UP_FUSED_ARGS) {                                        \
        hc_detail::hc_up_post_mix_qmm_impl<BITS, 4, 2>(down, normed, up_w, up_s, up_b, mixed_out,         \
                                                       inject_out, p, thread_index_in_simdgroup(),       \
                                                       thread_position_in_grid().y);                     \
    }

HC_OPS_DEFINE_UP_FUSED(8)
HC_OPS_DEFINE_UP_FUSED(6)
HC_OPS_DEFINE_UP_FUSED(4)

#undef HC_OPS_DEFINE_UP_FUSED
#undef HC_OPS_UP_FUSED_ARGS
