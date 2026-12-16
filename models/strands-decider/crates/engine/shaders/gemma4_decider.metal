// Native Metal 3/4 compute shaders for Gemma 4 Strands Decider v2 (E2B / E4B / 12B / 31B)
// (`clade:RFC-135`).
//
// Features:
//   - 32x32x32 simdgroup_float8x8 BF16 GEMM + BM=8 register-tiled BF16 GEMV
//   - Gemma 4 RMSNorm (weighted and parameter-free `v_norm`)
//   - 64-bit indexed scaled embedding gather (supports 4.4 GiB PLE tables cleanly)
//   - Fused PLE projection norm + token combine + layer-major transpose
//   - Half-rotated RoPE (`rotate_half`) with arbitrary per-token `pos_ids`
//   - Exact `gelu_pytorch_tanh(gate) * up` (shared by GeGLU MLP & PLE gating)
//   - GQA-native `prefix_bidir` SDPA (single `StateSplit` & zero-copy multi-question shared-prefix)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

using namespace metal;

struct GemmParams {
    uint m;
    uint n;
    uint k;
    float scale;
};

struct RmsNormParams {
    uint s;
    uint d;
    uint has_weight;
    float eps;
};

struct EmbedGatherParams {
    uint s;
    uint d;
    uint vocab;
    float scale;
};

struct PleCombineParams {
    uint s;
    uint num_layers;
    uint ple_dim;
    float eps;
};

struct RopeParamsGpu {
    uint s;
    uint heads;
    uint head_dim;
    uint _pad;
};

struct PrefixBidirSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint split;
    float scale;
    uint _pad;
};

struct SharedPrefixSdpaParams {
    uint total_q_tokens;
    uint state_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    float scale;
    uint _pad0;
    uint _pad1;
};

struct ElemParams {
    uint count;
    float scalar;
    uint _pad0;
    uint _pad1;
};

struct GatherRowsParams {
    uint num_rows;
    uint width;
    uint src_layer_stride;
    uint dst_layer_stride;
};

inline float gelu_pytorch_tanh(float x) {
    float x3 = x * x * x;
    float inner = clamp(fma(0.044715f, x3, x) * 0.7978845608028654f, -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

// ---------------------------------------------------------------------------
// 1. 32x32x32 Simdgroup Matrix BF16 GEMM: out[m, n] = (x[m, k] @ w[n, k]^T) * scale
//    Threadgroup: (128, 1, 1) (4 simdgroups in 2x2 layout, each computing 16x16).
//    Grid (threadgroups): (ceil(N / 32), ceil(M / 32), 1)
// ---------------------------------------------------------------------------

kernel void bf16_gemm_sg(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 36u;

    uint col0 = tgid.x * BN;
    uint row0 = tgid.y * BM;
    if (row0 >= p.m || col0 >= p.n) {
        return;
    }

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    uint sg_m = sg_id >> 1;
    uint sg_n = sg_id & 1u;

    simdgroup_float8x8 acc00(0.0f);
    simdgroup_float8x8 acc01(0.0f);
    simdgroup_float8x8 acc10(0.0f);
    simdgroup_float8x8 acc11(0.0f);

    bool k_vec = ((p.k & 3u) == 0u);
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        bool full_k = (k0 + BK <= p.k);
        for (uint idx = tid; idx < (BM * BK) / 4u; idx += 128u) {
            uint r = idx >> 3;
            uint c = (idx & 7u) << 2;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < p.m) {
                const device bfloat* xp = x + size_t(gr) * size_t(p.k) + size_t(k0 + c);
                if (full_k && k_vec) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) =
                        float4(*reinterpret_cast<const device bfloat4*>(xp));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < p.k) ? float(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < p.n) {
                const device bfloat* wp = w + size_t(gc) * size_t(p.k) + size_t(k0 + c);
                if (full_k && k_vec) {
                    *reinterpret_cast<threadgroup float4*>(dst_b) =
                        float4(*reinterpret_cast<const device bfloat4*>(wp));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c + i;
                        dst_b[i] = (gk < p.k) ? float(wp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16u + 0u) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16u + 8u) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16u + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16u + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < p.m && gc < p.n) {
            out[size_t(gr) * size_t(p.n) + size_t(gc)] = bfloat(sA[idx] * p.scale);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// ---------------------------------------------------------------------------
// 1b. Direct-Device Metal 4 NAX BF16 GEMM (zero threadgroup staging, zero K-loop barriers!)
//     Threadgroup: (128, 1, 1) (4 simdgroups), Grid: (ceil(N / BN), ceil(M / BM), 1)
// ---------------------------------------------------------------------------

template <uint BM, uint BN, uint BK>
static inline void bf16_gemm_nax_impl(
    const device bfloat* x,
    const device bfloat* w,
    device bfloat* out,
    constant GemmParams& p,
    uint3 tgid
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) {
        return;
    }

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // transpose_left
        true,  // transpose_right: W is [N, K] row-major
        true,  // relaxed_precision for full-rate M5 NAX throughput
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(p.k);
    device bfloat* w_base = const_cast<device bfloat*>(w) + size_t(col0) * size_t(p.k);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = DevBf16Tensor(x_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.k)});
        auto tB = DevBf16Tensor(w_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.k)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                out[size_t(gm) * size_t(p.n) + size_t(gn)] = bfloat(cT[i] * p.scale);
            }
        }
    }
}

kernel void bf16_gemm_nax_64x64(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    bf16_gemm_nax_impl<64u, 64u, 32u>(x, w, out, p, tgid);
}

kernel void bf16_gemm_nax_32x64(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    bf16_gemm_nax_impl<32u, 64u, 32u>(x, w, out, p, tgid);
}
#endif

// ---------------------------------------------------------------------------
// 2. Register-Tiled BM=8 BF16 GEMV (for small M < 16, e.g., sliced KV-shared layers!)
//    Threadgroup: (32, 4, 1), Grid (threadgroups): (ceil(N / 4), ceil(M / 8), 1)
// ---------------------------------------------------------------------------

kernel void bf16_gemv(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint n = tgid.x * 4u + sg_id;
    uint m0 = tgid.y * 8u;
    if (n >= p.n || m0 >= p.m) {
        return;
    }
    uint bm = min(8u, p.m - m0);

    const device bfloat* w_row = w + size_t(n) * size_t(p.k);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint k4 = p.k >> 2;
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w_row);
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = float4(w4[i]);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < bm) {
                const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(
                    x + size_t(m0 + r) * size_t(p.k)
                );
                float4 xv = float4(x4[i]);
                acc[r] = fma(xv.x, wv.x, acc[r]);
                acc[r] = fma(xv.y, wv.y, acc[r]);
                acc[r] = fma(xv.z, wv.z, acc[r]);
                acc[r] = fma(xv.w, wv.w, acc[r]);
            }
        }
    }
    for (uint i = (k4 << 2) + lane; i < p.k; i += 32u) {
        float wv = float(w_row[i]);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < bm) {
                float xv = float(x[size_t(m0 + r) * size_t(p.k) + i]);
                acc[r] = fma(xv, wv, acc[r]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        if (r < bm) {
            float total = simd_sum(acc[r]);
            if (lane == 0u) {
                out[size_t(m0 + r) * size_t(p.n) + size_t(n)] = bfloat(total * p.scale);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Gemma 4 RMSNorm (weighted or parameter-free `v_norm`; safe in-place)
//    Threadgroup: (256, 1, 1), Grid (threadgroups): (1, S, 1)
// ---------------------------------------------------------------------------

kernel void rmsnorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) {
        return;
    }

    size_t base = size_t(s) * size_t(p.d);
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x + base);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + base);
    uint d4 = p.d >> 2;

    float sq = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 vf = float4(x4[i]);
        sq = fma(vf.x, vf.x, fma(vf.y, vf.y, fma(vf.z, vf.z, fma(vf.w, vf.w, sq))));
    }

    threadgroup float sg_sums[8];
    float sg_sq = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms_shared;
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms_shared = rsqrt(tot / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = inv_rms_shared;

    if (p.has_weight != 0u) {
        const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w);
        for (uint i = tid; i < d4; i += 256u) {
            float4 vf = float4(x4[i]) * inv_rms * float4(w4[i]);
            o4[i] = bfloat4(vf);
        }
    } else {
        for (uint i = tid; i < d4; i += 256u) {
            float4 vf = float4(x4[i]) * inv_rms;
            o4[i] = bfloat4(vf);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Scaled BF16 Embedding Gather (64-bit indexed for large PLE tables)
//    Grid (threads): (D, S, 1), Threadgroup: (min(256, D), 1, 1)
// ---------------------------------------------------------------------------

kernel void embed_gather_scaled_bf16(
    const device uint* token_ids [[buffer(0)]],
    const device bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant EmbedGatherParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint tok = token_ids[s];
    if (tok >= p.vocab) {
        out[size_t(s) * size_t(p.d) + size_t(d)] = bfloat(0.0f);
        return;
    }
    float v = float(table[size_t(tok) * size_t(p.d) + size_t(d)]) * p.scale;
    out[size_t(s) * size_t(p.d) + size_t(d)] = bfloat(v);
}

// ---------------------------------------------------------------------------
// 5. Fused PLE Combine + RMSNorm + Layer-Major Transpose:
//    out[l, s, p] = (bfloat(RMSNorm(ctx[s, l*P+p], norm_w)) + tok[s, l*P+p]) * inv_sqrt2
//    Threadgroup: (256, 1, 1), Grid (threadgroups): (1, num_layers, S)
// ---------------------------------------------------------------------------

kernel void ple_combine_bf16(
    const device bfloat* ctx_ple [[buffer(0)]],
    const device bfloat* tok_ple [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* out_layer_major [[buffer(3)]],
    constant PleCombineParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint l = tgid.y;
    uint s = tgid.z;
    if (l >= p.num_layers || s >= p.s) {
        return;
    }

    size_t in_base = (size_t(s) * size_t(p.num_layers) + size_t(l)) * size_t(p.ple_dim);
    size_t out_base = (size_t(l) * size_t(p.s) + size_t(s)) * size_t(p.ple_dim);

    float sq = 0.0f;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = float(ctx_ple[in_base + i]);
        sq = fma(c, c, sq);
    }

    threadgroup float sg_sums[8];
    float sg_sq = simd_sum(sq);
    if (lane == 0u) {
        sg_sums[sg_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms_shared;
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms_shared = rsqrt(tot / float(p.ple_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = inv_rms_shared;

    constexpr float INV_SQRT2 = 0.7071067811865476f;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        bfloat normed = bfloat(float(ctx_ple[in_base + i]) * inv_rms * float(norm_w[i]));
        float combined = (float(normed) + float(tok_ple[in_base + i])) * INV_SQRT2;
        out_layer_major[out_base + i] = bfloat(combined);
    }
}

// ---------------------------------------------------------------------------
// 6. Half-Rotated RoPE (`rotate_half`) in-place on [S, H, D] using `pos_ids[s]`
//    Grid (threads): (head_dim / 2, heads, S)
// ---------------------------------------------------------------------------

kernel void rope_half_bf16(
    device bfloat* x [[buffer(0)]],
    const device uint* pos_ids [[buffer(1)]],
    const device float* cos_tbl [[buffer(2)]],
    const device float* sin_tbl [[buffer(3)]],
    constant RopeParamsGpu& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint i = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    if (i >= half_d || h >= p.heads || s >= p.s) {
        return;
    }
    uint pos = pos_ids[s];
    float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    size_t base = (size_t(s) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    float x0 = float(x[base + i]);
    float x1 = float(x[base + half_d + i]);
    x[base + i] = bfloat(x0 * c - x1 * sn);
    x[base + half_d + i] = bfloat(x1 * c + x0 * sn);
}

// ---------------------------------------------------------------------------
// 7. Fused GeGLU / PLE-Gate: out[i] = gelu_pytorch_tanh(gate[i]) * up[i]
// ---------------------------------------------------------------------------

kernel void geglu_mul_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    float g = gelu_pytorch_tanh(float(gate[gid]));
    out[gid] = bfloat(g * float(up[gid]));
}

// ---------------------------------------------------------------------------
// 8. Residual Add & Layer Scalar: hidden[i] = (hidden[i] + delta[i]) * scalar
// ---------------------------------------------------------------------------

kernel void residual_add_scaled_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    float v = (float(hidden[gid]) + float(delta[gid])) * p.scalar;
    hidden[gid] = bfloat(v);
}

kernel void scale_inplace_bf16(
    device bfloat* x [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    x[gid] = bfloat(float(x[gid]) * p.scalar);
}

// ---------------------------------------------------------------------------
// 9. Gather Selected Rows (exact last-token slice before KV-shared layers)
//    Grid (threads): (width, num_rows, num_slices)
// ---------------------------------------------------------------------------

kernel void gather_rows_bf16(
    const device bfloat* src [[buffer(0)]],
    const device uint* row_indices [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant GatherRowsParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint r = gid.y;
    uint slice = gid.z;
    if (col >= p.width || r >= p.num_rows) {
        return;
    }
    uint src_row = row_indices[r];
    size_t src_idx = size_t(slice) * size_t(p.src_layer_stride) + size_t(src_row) * size_t(p.width) + size_t(col);
    size_t dst_idx = size_t(slice) * size_t(p.dst_layer_stride) + size_t(r) * size_t(p.width) + size_t(col);
    dst[dst_idx] = src[src_idx];
}

// ---------------------------------------------------------------------------
// 10. GQA-Native `prefix_bidir` SDPA (single pass / StateSplit / sliced KV-shared)
//     Supports head_dim up to 512 (elems_per_lane <= 16), scale = 1.0, NO window.
//     Threadgroup: (32, 4, 1), Grid (threadgroups): (1, ceil(q_len / 4), n_heads)
// ---------------------------------------------------------------------------

kernel void prefix_bidir_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant PrefixBidirSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_idx = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (q_idx >= p.q_len || h >= p.n_heads) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5; // 2 for D=256, 4 for D=512

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    uint k_end = (p.split > 0u && q_idx < p.split) ? p.split : p.kv_len;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint ki = 0u; ki < k_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = (ki == 0u) ? score : max(m_max, score);
        float alpha = (ki == 0u) ? 0.0f : exp(m_max - m_new);
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 11. Zero-Copy Multi-Question Shared-Prefix Bidirectional SDPA
//     Each query `t` belongs to question `r = q_owner[t]` and attends bidirectionally to:
//       (a) shared `k_state[0..state_len)` / `v_state[0..state_len)` (ZERO state KV copy!)
//       (b) its own `k_q[q_starts[r] .. q_starts[r] + q_lens[r])` / `v_q[...]`
//     Threadgroup: (32, 4, 1), Grid (threadgroups): (1, ceil(total_q_tokens / 4), n_heads)
// ---------------------------------------------------------------------------

kernel void shared_prefix_sdpa_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_state [[buffer(1)]],
    const device bfloat* v_state [[buffer(2)]],
    const device bfloat* k_q [[buffer(3)]],
    const device bfloat* v_q [[buffer(4)]],
    const device uint* q_owner [[buffer(5)]],
    const device uint* q_starts [[buffer(6)]],
    const device uint* q_lens [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant SharedPrefixSdpaParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint q_idx = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (q_idx >= p.total_q_tokens || h >= p.n_heads) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    uint d4 = p.head_dim >> 2;
    uint v4_per_lane = d4 >> 5;

    const device bfloat4* q_ptr = reinterpret_cast<const device bfloat4*>(
        q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    float4 q_reg[4];
    float4 acc[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = float4(q_ptr[lane + j * 32u]);
        acc[j] = float4(0.0f);
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    bool has_any = false;

    // Part A: Shared state prefix keys & values `[0..state_len)`
    for (uint ki = 0u; ki < p.state_len; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_state + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_state + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = has_any ? max(m_max, score) : score;
        float alpha = has_any ? exp(m_max - m_new) : 0.0f;
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;
        has_any = true;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    // Part B: This question's own keys & values `[q_start .. q_start + q_len)`
    uint owner = q_owner[q_idx];
    uint q_start = q_starts[owner];
    uint q_end = q_start + q_lens[owner];
    for (uint ki = q_start; ki < q_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const device bfloat4* k_ptr = reinterpret_cast<const device bfloat4*>(k_q + kv_off);
        const device bfloat4* v_ptr = reinterpret_cast<const device bfloat4*>(v_q + kv_off);

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 kv = float4(k_ptr[lane + j * 32u]);
            dot_val = fma(q_reg[j].x, kv.x, dot_val);
            dot_val = fma(q_reg[j].y, kv.y, dot_val);
            dot_val = fma(q_reg[j].z, kv.z, dot_val);
            dot_val = fma(q_reg[j].w, kv.w, dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = has_any ? max(m_max, score) : score;
        float alpha = has_any ? exp(m_max - m_new) : 0.0f;
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        m_max = m_new;
        has_any = true;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            float4 vv = float4(v_ptr[lane + j * 32u]);
            acc[j] = fma(acc[j], alpha, w * vv);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(
        out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim)
    );
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = bfloat4(acc[j] * inv_l);
    }
}
