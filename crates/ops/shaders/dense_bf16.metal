#include "tensa_bf16_compat.h"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Dense BF16 GEMV / GEMM (Metal 2.4 & 3.1 simdgroup_matrix + Metal 4 NAX)
// ============================================================================

/// BF16 matrix-vector multiply: y[n] = dot(x[0..K], W[n, 0..K]) + bias[n] (optional).
/// Grid: (ceil(N / 4), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups = 4 rows/tg).
kernel void bf16_gemv(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const bf16_t* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;

    bool vec_aligned = ((k_dim & 7u) == 0u) &&
        ((((ulong)x | (ulong)w_row) & 7ul) == 0ul);
    if (vec_aligned) {
        uint k8 = k_dim >> 3;
        for (uint i = tiisg; i < k8; i += 32) {
            uint base = i << 3;
            float4 xa = bf16x4_to_f32x4(x + base);
            float4 xb = bf16x4_to_f32x4(x + base + 4);
            float4 wa = bf16x4_to_f32x4(w_row + base);
            float4 wb = bf16x4_to_f32x4(w_row + base + 4);
            acc += dot(xa, wa) + dot(xb, wb);
        }
    } else if (((k_dim & 3u) == 0u) && ((((ulong)x | (ulong)w_row) & 7ul) == 0ul)) {
        uint k4 = k_dim >> 2;
        for (uint i = tiisg; i < k4; i += 32) {
            uint base = i << 2;
            float4 xv = bf16x4_to_f32x4(x + base);
            float4 wv = bf16x4_to_f32x4(w_row + base);
            acc += dot(xv, wv);
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32) {
            acc = fma(bf16_to_f32(x[i]), bf16_to_f32(w_row[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        if (has_bias != 0) acc += bf16_to_f32(bias[row]);
        y[row] = f32_to_bf16(acc);
    }
}

/// Hardware-accelerated portable BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`) using
/// 32x32x32 threadgroup tiling and Apple Silicon `simdgroup_float8x8` matrix multiply
/// (works on M1–M5 across Metal 2.4, Metal 3.1, and Metal 4.0).
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);
    bool w_aligned = ((k_dim & 3u) == 0u) && ((((ulong)w) & 7ul) == 0ul);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                device const bf16_t* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = bf16x4_to_f32x4(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? bf16_to_f32(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                device const bf16_t* wp = w + ulong(gc) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && w_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_b) = bf16x4_to_f32x4(wp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_b[i] = (gk < k_dim) ? bf16_to_f32(wp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse `sA` (`BM * BK_PAD >= BM * BN`) as output staging buffer.
    simdgroup_store(acc00, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float v = sA[idx];
            if (has_bias != 0) v += bf16_to_f32(bias[gc]);
            y[ulong(gr) * ulong(n_dim) + ulong(gc)] = f32_to_bf16(v);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Tiled Metal 4 NAX BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`) using
/// 32x64x32 threadgroup tiling (two 32x32 `mpp::tensor_ops::matmul2d` tiles sharing `sA`).
/// Grid: (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN_HALF = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB0[BN_HALF * BK];
    threadgroup bfloat sB1[BN_HALF * BK];

    if ((k_dim % BK) == 0) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN_HALF), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB0, dextents<int, 2>(BK, BN_HALF));
        auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB1, dextents<int, 2>(BK, BN_HALF));
        auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
        auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) {
                cT0[i] = 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT1.get_capacity(); ++i) {
            if (cT1.is_valid_element(i)) {
                cT1[i] = 0.0f;
            }
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n0 = (col0 + BN_HALF <= n_dim);
        bool has_n1 = (col0 + BN_HALF < n_dim);
        bool full_n1 = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc0 = col0 + r;
                uint gc1 = col0 + BN_HALF + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n0 || gc0 < n_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sB0 + idx) =
                        *reinterpret_cast<device const bfloat4*>(w + ulong(gc0) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB0 + idx) = bfloat4(bfloat(0.0f));
                }
                if (has_n1) {
                    if (full_n1 || gc1 < n_dim) {
                        *reinterpret_cast<threadgroup bfloat4*>(sB1 + idx) =
                            *reinterpret_cast<device const bfloat4*>(w + ulong(gc1) * ulong(k_dim) + ulong(k0 + c));
                    } else {
                        *reinterpret_cast<threadgroup bfloat4*>(sB1 + idx) = bfloat4(bfloat(0.0f));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB0, cT0);
            if (has_n1) {
                mm.run(tA, tB1, cT1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sC[BM * BN_HALF];
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN_HALF, BM));
        cT0.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BM * BN_HALF; idx += 128) {
            uint r = idx / BN_HALF;
            uint c = idx % BN_HALF;
            uint gr = row0 + r;
            uint gc = col0 + c;
            if (gr < m_dim && gc < n_dim) {
                float v = sC[idx];
                if (has_bias != 0) v += float(bias[gc]);
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
            }
        }
        if (has_n1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cT1.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < BM * BN_HALF; idx += 128) {
                uint r = idx / BN_HALF;
                uint c = idx % BN_HALF;
                uint gr = row0 + r;
                uint gc = col0 + BN_HALF + c;
                if (gr < m_dim && gc < n_dim) {
                    float v = sC[idx];
                    if (has_bias != 0) v += float(bias[gc]);
                    y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
                }
            }
        }
        return;
    }

    // Boundary-safe fallback when k_dim is not a multiple of 32 (process both 32-col halves).
    for (uint sub = 0; sub < 2; ++sub) {
        uint hcol0 = col0 + sub * BN_HALF;
        if (hcol0 >= n_dim) break;
        uint sg_row = sgitg * 8;
        uint c = lane;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint k = idx % BK;
                uint gr = row0 + r;
                uint gk = k0 + k;
                sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
                uint gc = hcol0 + r;
                sB0[idx] = (gc < n_dim && gk < k_dim) ? w[ulong(gc) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hcol0 + c < n_dim) {
                for (uint k = 0; k < BK; ++k) {
                    float bv = float(sB0[c * BK + k]);
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; ++r) {
                        acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (hcol0 + c < n_dim) {
            float bval = (has_bias != 0) ? float(bias[hcol0 + c]) : 0.0f;
            for (uint r = 0; r < 8; ++r) {
                uint gr = row0 + sg_row + r;
                if (gr < m_dim) {
                    y[ulong(gr) * ulong(n_dim) + ulong(hcol0 + c)] = bfloat(acc[r] + bval);
                }
            }
        }
    }
}
#endif

// ============================================================================
// MLX Affine Quantized QMV / QMM (4-bit and 8-bit, group_size in {32, 64, 128})
// ============================================================================

/// M == 1 8-bit MLX affine quantized matvec: y[n] = dot(x, dequant(W[n])) + bias[n].
/// Vectorized uchar4/bf16x4 loads + 4 rows/simdgroup (`NR = 4`, 16 rows/TG) reading `x` once.
/// Grid: (ceil(N / 16), 1, 1), Threadgroup: (128, 1, 1).
kernel void qmv_affine_8b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4 + sgitg) * 4;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim / group_size;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint r0 = row0;
    uint r1 = min(row0 + 1, n_dim - 1);
    uint r2 = min(row0 + 2, n_dim - 1);
    uint r3 = min(row0 + 3, n_dim - 1);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)k_dim;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)k_dim;
    device const uchar* w2_row = wq + (ulong)r2 * (ulong)k_dim;
    device const uchar* w3_row = wq + (ulong)r3 * (ulong)k_dim;

    device const bf16_t* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* s2_row = scales + (ulong)r2 * (ulong)num_groups;
    device const bf16_t* s3_row = scales + (ulong)r3 * (ulong)num_groups;

    device const bf16_t* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* z1_row = zeros + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* z2_row = zeros + (ulong)r2 * (ulong)num_groups;
    device const bf16_t* z3_row = zeros + (ulong)r3 * (ulong)num_groups;

    // Parallel-across-groups fast path (100% active lanes, 8 elements/lane, 4 rows/simdgroup).
    // For group_size == 64: 8 lanes/group => 4 groups/step across 32 lanes (zero idle lanes!).
    // For group_size == 32: 4 lanes/group => 8 groups/step across 32 lanes.
    // For group_size == 128: 16 lanes/group => 2 groups/step across 32 lanes.
    bool ptrs_aligned = ((((ulong)x) & 7ul) == 0ul) && ((((ulong)wq) & 3ul) == 0ul);
    if (ptrs_aligned && (group_size == 64u || group_size == 32u || group_size == 128u)) {
        uint lanes_per_grp = group_size >> 3;
        uint grps_per_step = 32u / lanes_per_grp;
        uint g_sub = tiisg / lanes_per_grp;
        uint l_off = (tiisg & (lanes_per_grp - 1u)) << 3;
        for (uint g = g_sub; g < num_groups; g += grps_per_step) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            float sc2 = bf16_to_f32(s2_row[g]), zr2 = bf16_to_f32(z2_row[g]);
            float sc3 = bf16_to_f32(s3_row[g]), zr3 = bf16_to_f32(z3_row[g]);
            uint idx = g * group_size + l_off;
            float4 xa = bf16x4_to_f32x4(x + idx);
            float4 xb = bf16x4_to_f32x4(x + idx + 4);
            float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);

            uchar4 q0a = *reinterpret_cast<device const uchar4*>(w0_row + idx);
            uchar4 q0b = *reinterpret_cast<device const uchar4*>(w0_row + idx + 4);
            uchar4 q1a = *reinterpret_cast<device const uchar4*>(w1_row + idx);
            uchar4 q1b = *reinterpret_cast<device const uchar4*>(w1_row + idx + 4);
            uchar4 q2a = *reinterpret_cast<device const uchar4*>(w2_row + idx);
            uchar4 q2b = *reinterpret_cast<device const uchar4*>(w2_row + idx + 4);
            uchar4 q3a = *reinterpret_cast<device const uchar4*>(w3_row + idx);
            uchar4 q3b = *reinterpret_cast<device const uchar4*>(w3_row + idx + 4);

            acc0 = fma(dot(xa, float4(q0a)) + dot(xb, float4(q0b)), sc0, fma(xsum, zr0, acc0));
            acc1 = fma(dot(xa, float4(q1a)) + dot(xb, float4(q1b)), sc1, fma(xsum, zr1, acc1));
            acc2 = fma(dot(xa, float4(q2a)) + dot(xb, float4(q2b)), sc2, fma(xsum, zr2, acc2));
            acc3 = fma(dot(xa, float4(q3a)) + dot(xb, float4(q3b)), sc3, fma(xsum, zr3, acc3));
        }
    } else {
        for (uint g = 0; g < num_groups; ++g) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            float sc2 = bf16_to_f32(s2_row[g]), zr2 = bf16_to_f32(z2_row[g]);
            float sc3 = bf16_to_f32(s3_row[g]), zr3 = bf16_to_f32(z3_row[g]);
            uint k0 = g * group_size;
            for (uint kk = tiisg; kk < group_size; kk += 32) {
                uint idx = k0 + kk;
                float xv = bf16_to_f32(x[idx]);
                acc0 = fma(xv, fma(float(w0_row[idx]), sc0, zr0), acc0);
                acc1 = fma(xv, fma(float(w1_row[idx]), sc1, zr1), acc1);
                acc2 = fma(xv, fma(float(w2_row[idx]), sc2, zr2), acc2);
                acc3 = fma(xv, fma(float(w3_row[idx]), sc3, zr3), acc3);
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0) {
        if (has_bias != 0) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
            acc2 += bf16_to_f32(bias[r2]);
            acc3 += bf16_to_f32(bias[r3]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1 < n_dim) y[row0 + 1] = f32_to_bf16(acc1);
        if (row0 + 2 < n_dim) y[row0 + 2] = f32_to_bf16(acc2);
        if (row0 + 3 < n_dim) y[row0 + 3] = f32_to_bf16(acc3);
    }
}

/// M == 1 4-bit MLX affine quantized matvec: y[n] = dot(x, dequant(W[n])) + bias[n].
/// 4 rows/simdgroup (`NR = 4`, 16 rows/TG) reading `x` once.
/// Grid: (ceil(N / 16), 1, 1), Threadgroup: (128, 1, 1).
kernel void qmv_affine_4b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4 + sgitg) * 4;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;
    uint packed_group = group_size >> 1;

    uint r0 = row0;
    uint r1 = min(row0 + 1, n_dim - 1);
    uint r2 = min(row0 + 2, n_dim - 1);
    uint r3 = min(row0 + 3, n_dim - 1);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)packed_cols;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)packed_cols;
    device const uchar* w2_row = wq + (ulong)r2 * (ulong)packed_cols;
    device const uchar* w3_row = wq + (ulong)r3 * (ulong)packed_cols;

    device const bf16_t* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* s2_row = scales + (ulong)r2 * (ulong)num_groups;
    device const bf16_t* s3_row = scales + (ulong)r3 * (ulong)num_groups;

    device const bf16_t* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* z1_row = zeros + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* z2_row = zeros + (ulong)r2 * (ulong)num_groups;
    device const bf16_t* z3_row = zeros + (ulong)r3 * (ulong)num_groups;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    // Parallel-across-groups fast path (100% active lanes, 4 packed bytes = 8 nibbles/lane).
    bool ptrs_aligned = ((((ulong)x) & 7ul) == 0ul) && ((((ulong)wq) & 3ul) == 0ul);
    if (ptrs_aligned && (group_size == 64u || group_size == 32u || group_size == 128u)) {
        uint lanes_per_grp = group_size >> 3;
        uint grps_per_step = 32u / lanes_per_grp;
        uint g_sub = tiisg / lanes_per_grp;
        uint p_off = (tiisg & (lanes_per_grp - 1u)) << 2;
        for (uint g = g_sub; g < num_groups; g += grps_per_step) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            float sc2 = bf16_to_f32(s2_row[g]), zr2 = bf16_to_f32(z2_row[g]);
            float sc3 = bf16_to_f32(s3_row[g]), zr3 = bf16_to_f32(z3_row[g]);
            uint p_idx = g * packed_group + p_off;
            uint k_idx = p_idx << 1;
            float4 xa = bf16x4_to_f32x4(x + k_idx);
            float4 xb = bf16x4_to_f32x4(x + k_idx + 4);
            float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);

            uchar4 p0 = *reinterpret_cast<device const uchar4*>(w0_row + p_idx);
            uchar4 p1 = *reinterpret_cast<device const uchar4*>(w1_row + p_idx);
            uchar4 p2 = *reinterpret_cast<device const uchar4*>(w2_row + p_idx);
            uchar4 p3 = *reinterpret_cast<device const uchar4*>(w3_row + p_idx);

            float d0 = dot(xa, float4(float(p0.x & 0xFu), float(p0.x >> 4), float(p0.y & 0xFu), float(p0.y >> 4)))
                     + dot(xb, float4(float(p0.z & 0xFu), float(p0.z >> 4), float(p0.w & 0xFu), float(p0.w >> 4)));
            float d1 = dot(xa, float4(float(p1.x & 0xFu), float(p1.x >> 4), float(p1.y & 0xFu), float(p1.y >> 4)))
                     + dot(xb, float4(float(p1.z & 0xFu), float(p1.z >> 4), float(p1.w & 0xFu), float(p1.w >> 4)));
            float d2 = dot(xa, float4(float(p2.x & 0xFu), float(p2.x >> 4), float(p2.y & 0xFu), float(p2.y >> 4)))
                     + dot(xb, float4(float(p2.z & 0xFu), float(p2.z >> 4), float(p2.w & 0xFu), float(p2.w >> 4)));
            float d3 = dot(xa, float4(float(p3.x & 0xFu), float(p3.x >> 4), float(p3.y & 0xFu), float(p3.y >> 4)))
                     + dot(xb, float4(float(p3.z & 0xFu), float(p3.z >> 4), float(p3.w & 0xFu), float(p3.w >> 4)));

            acc0 = fma(d0, sc0, fma(xsum, zr0, acc0));
            acc1 = fma(d1, sc1, fma(xsum, zr1, acc1));
            acc2 = fma(d2, sc2, fma(xsum, zr2, acc2));
            acc3 = fma(d3, sc3, fma(xsum, zr3, acc3));
        }
    } else {
        for (uint g = 0; g < num_groups; ++g) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            float sc2 = bf16_to_f32(s2_row[g]), zr2 = bf16_to_f32(z2_row[g]);
            float sc3 = bf16_to_f32(s3_row[g]), zr3 = bf16_to_f32(z3_row[g]);
            uint p0 = g * packed_group;
            for (uint pp = tiisg; pp < packed_group; pp += 32) {
                uint p_idx = p0 + pp;
                uint k_idx = p_idx << 1;
                float x0 = bf16_to_f32(x[k_idx]);
                float x1 = bf16_to_f32(x[k_idx + 1]);
                float xsum = x0 + x1;
                uchar b0 = w0_row[p_idx];
                uchar b1 = w1_row[p_idx];
                uchar b2 = w2_row[p_idx];
                uchar b3 = w3_row[p_idx];
                acc0 = fma(fma(x0, float(b0 & 0xFu), x1 * float(b0 >> 4)), sc0, fma(xsum, zr0, acc0));
                acc1 = fma(fma(x0, float(b1 & 0xFu), x1 * float(b1 >> 4)), sc1, fma(xsum, zr1, acc1));
                acc2 = fma(fma(x0, float(b2 & 0xFu), x1 * float(b2 >> 4)), sc2, fma(xsum, zr2, acc2));
                acc3 = fma(fma(x0, float(b3 & 0xFu), x1 * float(b3 >> 4)), sc3, fma(xsum, zr3, acc3));
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0) {
        if (has_bias != 0) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
            acc2 += bf16_to_f32(bias[r2]);
            acc3 += bf16_to_f32(bias[r3]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1 < n_dim) y[row0 + 1] = f32_to_bf16(acc1);
        if (row0 + 2 < n_dim) y[row0 + 2] = f32_to_bf16(acc2);
        if (row0 + 3 < n_dim) y[row0 + 3] = f32_to_bf16(acc3);
    }
}

/// Hardware-accelerated portable 8-bit MLX affine quantized GEMM using 32x32x32 threadgroup
/// tiling and Apple Silicon `simdgroup_float8x8` (works on M1–M5 across Metal 2.4 & 3.1).
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void qmm_affine_8b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;
    uint num_groups = k_dim / group_size;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);
    bool w_aligned = ((k_dim & 3u) == 0u) && ((((ulong)wq) & 3ul) == 0ul);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        uint g_tile = k0 / group_size;
        for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                device const bf16_t* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = bf16x4_to_f32x4(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? bf16_to_f32(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                if (full_k && w_aligned && group_size >= BK) {
                    float sc = bf16_to_f32(scales[ulong(gc) * ulong(num_groups) + ulong(g_tile)]);
                    float zr = bf16_to_f32(zeros[ulong(gc) * ulong(num_groups) + ulong(g_tile)]);
                    uchar4 qv = *reinterpret_cast<device const uchar4*>(
                        wq + ulong(gc) * ulong(k_dim) + ulong(k0 + c)
                    );
                    *reinterpret_cast<threadgroup float4*>(dst_b) = fma(float4(qv), sc, zr);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        if (gk < k_dim) {
                            uint g = gk / group_size;
                            float sc = bf16_to_f32(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                            float zr = bf16_to_f32(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                            dst_b[i] = fma(float(wq[ulong(gc) * ulong(k_dim) + ulong(gk)]), sc, zr);
                        } else {
                            dst_b[i] = 0.0f;
                        }
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float v = sA[idx];
            if (has_bias != 0) v += bf16_to_f32(bias[gc]);
            y[ulong(gr) * ulong(n_dim) + ulong(gc)] = f32_to_bf16(v);
        }
    }
}

/// Hardware-accelerated portable 4-bit MLX affine quantized GEMM using 32x32x32 threadgroup
/// tiling and Apple Silicon `simdgroup_float8x8` (works on M1–M5 across Metal 2.4 & 3.1).
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void qmm_affine_4b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;
    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        uint g_tile = k0 / group_size;
        for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                device const bf16_t* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = bf16x4_to_f32x4(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? bf16_to_f32(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                if (full_k && group_size >= BK) {
                    float sc = bf16_to_f32(scales[ulong(gc) * ulong(num_groups) + ulong(g_tile)]);
                    float zr = bf16_to_f32(zeros[ulong(gc) * ulong(num_groups) + ulong(g_tile)]);
                    device const uchar* wp =
                        wq + ulong(gc) * ulong(packed_cols) + ulong((k0 + c) >> 1);
                    uchar b0 = wp[0];
                    uchar b1 = wp[1];
                    *reinterpret_cast<threadgroup float4*>(dst_b) = fma(
                        float4(float(b0 & 0xFu), float(b0 >> 4), float(b1 & 0xFu), float(b1 >> 4)),
                        sc,
                        zr
                    );
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        if (gk < k_dim) {
                            uint g = gk / group_size;
                            float sc = bf16_to_f32(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                            float zr = bf16_to_f32(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                            uchar bv = wq[ulong(gc) * ulong(packed_cols) + ulong(gk >> 1)];
                            uint q = ((gk & 1u) == 0u) ? uint(bv & 0xFu) : uint(bv >> 4);
                            dst_b[i] = fma(float(q), sc, zr);
                        } else {
                            dst_b[i] = 0.0f;
                        }
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float v = sA[idx];
            if (has_bias != 0) v += bf16_to_f32(bias[gc]);
            y[ulong(gr) * ulong(n_dim) + ulong(gc)] = f32_to_bf16(v);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX 8-bit affine quantized GEMM (32x64x32 tiles, dequantized into threadgroup BF16).
/// Grid: (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void qmm_nax_8b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN_HALF = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint num_groups = k_dim / group_size;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB0[BN_HALF * BK];
    threadgroup bfloat sB1[BN_HALF * BK];

    if ((k_dim % BK) == 0 && group_size >= BK) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN_HALF), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB0, dextents<int, 2>(BK, BN_HALF));
        auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB1, dextents<int, 2>(BK, BN_HALF));
        auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
        auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) cT0[i] = 0.0f;
            if (cT1.is_valid_element(i)) cT1[i] = 0.0f;
        }

        bool full_m = (row0 + BM <= m_dim);
        bool has_right = (col0 + BN_HALF < n_dim);
        bool full_n0 = (col0 + BN_HALF <= n_dim);
        bool full_n1 = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            uint g = k0 / group_size;
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc0 = col0 + r;
                uint gc1 = col0 + BN_HALF + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n0 || gc0 < n_dim) {
                    float sc = float(scales[ulong(gc0) * ulong(num_groups) + ulong(g)]);
                    float zr = float(zeros[ulong(gc0) * ulong(num_groups) + ulong(g)]);
                    uchar4 qv = *reinterpret_cast<device const uchar4*>(wq + ulong(gc0) * ulong(k_dim) + ulong(k0 + c));
                    *reinterpret_cast<threadgroup bfloat4*>(sB0 + idx) = bfloat4(float4(
                        fma(float(qv.x), sc, zr),
                        fma(float(qv.y), sc, zr),
                        fma(float(qv.z), sc, zr),
                        fma(float(qv.w), sc, zr)
                    ));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB0 + idx) = bfloat4(bfloat(0.0f));
                }
                if (has_right) {
                    if (full_n1 || gc1 < n_dim) {
                        float sc = float(scales[ulong(gc1) * ulong(num_groups) + ulong(g)]);
                        float zr = float(zeros[ulong(gc1) * ulong(num_groups) + ulong(g)]);
                        uchar4 qv = *reinterpret_cast<device const uchar4*>(wq + ulong(gc1) * ulong(k_dim) + ulong(k0 + c));
                        *reinterpret_cast<threadgroup bfloat4*>(sB1 + idx) = bfloat4(float4(
                            fma(float(qv.x), sc, zr),
                            fma(float(qv.y), sc, zr),
                            fma(float(qv.z), sc, zr),
                            fma(float(qv.w), sc, zr)
                        ));
                    } else {
                        *reinterpret_cast<threadgroup bfloat4*>(sB1 + idx) = bfloat4(bfloat(0.0f));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB0, cT0);
            if (has_right) {
                mm.run(tA, tB1, cT1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sC[BM * BN_HALF];
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN_HALF, BM));
        cT0.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN_HALF; idx += 128) {
            uint r = idx / BN_HALF;
            uint c = idx % BN_HALF;
            uint gr = row0 + r;
            uint gc = col0 + c;
            if (gr < m_dim && gc < n_dim) {
                float v = sC[idx];
                if (has_bias != 0) v += float(bias[gc]);
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
            }
        }
        if (has_right) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cT1.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < BM * BN_HALF; idx += 128) {
                uint r = idx / BN_HALF;
                uint c = idx % BN_HALF;
                uint gr = row0 + r;
                uint gc = col0 + BN_HALF + c;
                if (gr < m_dim && gc < n_dim) {
                    float v = sC[idx];
                    if (has_bias != 0) v += float(bias[gc]);
                    y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
                }
            }
        }
        return;
    }

    // Boundary-safe fallback for trailing partial K or tiny group_size.
    for (uint sub = 0; sub < 2; ++sub) {
        uint hcol0 = col0 + sub * BN_HALF;
        if (hcol0 >= n_dim) break;
        uint sg_row = sgitg * 8;
        uint c = lane;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint k = idx % BK;
                uint gr = row0 + r;
                uint gk = k0 + k;
                sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
                uint gc = hcol0 + r;
                if (gc < n_dim && gk < k_dim) {
                    uint g = gk / group_size;
                    float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    sB0[idx] = bfloat(fma(float(wq[ulong(gc) * ulong(k_dim) + ulong(gk)]), sc, zr));
                } else {
                    sB0[idx] = bfloat(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hcol0 + c < n_dim) {
                for (uint k = 0; k < BK; ++k) {
                    float bv = float(sB0[c * BK + k]);
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; ++r) {
                        acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (hcol0 + c < n_dim) {
            float bval = (has_bias != 0) ? float(bias[hcol0 + c]) : 0.0f;
            for (uint r = 0; r < 8; ++r) {
                uint gr = row0 + sg_row + r;
                if (gr < m_dim) {
                    y[ulong(gr) * ulong(n_dim) + ulong(hcol0 + c)] = bfloat(acc[r] + bval);
                }
            }
        }
    }
}

/// Metal 4 NAX 4-bit affine quantized GEMM (32x64x32 tiles).
/// Grid: (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void qmm_nax_4b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN_HALF = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB0[BN_HALF * BK];
    threadgroup bfloat sB1[BN_HALF * BK];

    if ((k_dim % BK) == 0 && group_size >= BK) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN_HALF), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB0, dextents<int, 2>(BK, BN_HALF));
        auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB1, dextents<int, 2>(BK, BN_HALF));
        auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
        auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) cT0[i] = 0.0f;
            if (cT1.is_valid_element(i)) cT1[i] = 0.0f;
        }

        bool full_m = (row0 + BM <= m_dim);
        bool has_right = (col0 + BN_HALF < n_dim);
        bool full_n0 = (col0 + BN_HALF <= n_dim);
        bool full_n1 = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            uint g = k0 / group_size;
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc0 = col0 + r;
                uint gc1 = col0 + BN_HALF + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n0 || gc0 < n_dim) {
                    float sc = float(scales[ulong(gc0) * ulong(num_groups) + ulong(g)]);
                    float zr = float(zeros[ulong(gc0) * ulong(num_groups) + ulong(g)]);
                    device const uchar* wp = wq + ulong(gc0) * ulong(packed_cols) + ulong((k0 + c) >> 1);
                    uchar b0 = wp[0];
                    uchar b1 = wp[1];
                    *reinterpret_cast<threadgroup bfloat4*>(sB0 + idx) = bfloat4(float4(
                        fma(float(b0 & 0xFu), sc, zr),
                        fma(float(b0 >> 4), sc, zr),
                        fma(float(b1 & 0xFu), sc, zr),
                        fma(float(b1 >> 4), sc, zr)
                    ));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB0 + idx) = bfloat4(bfloat(0.0f));
                }
                if (has_right) {
                    if (full_n1 || gc1 < n_dim) {
                        float sc = float(scales[ulong(gc1) * ulong(num_groups) + ulong(g)]);
                        float zr = float(zeros[ulong(gc1) * ulong(num_groups) + ulong(g)]);
                        device const uchar* wp = wq + ulong(gc1) * ulong(packed_cols) + ulong((k0 + c) >> 1);
                        uchar b0 = wp[0];
                        uchar b1 = wp[1];
                        *reinterpret_cast<threadgroup bfloat4*>(sB1 + idx) = bfloat4(float4(
                            fma(float(b0 & 0xFu), sc, zr),
                            fma(float(b0 >> 4), sc, zr),
                            fma(float(b1 & 0xFu), sc, zr),
                            fma(float(b1 >> 4), sc, zr)
                        ));
                    } else {
                        *reinterpret_cast<threadgroup bfloat4*>(sB1 + idx) = bfloat4(bfloat(0.0f));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB0, cT0);
            if (has_right) {
                mm.run(tA, tB1, cT1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sC[BM * BN_HALF];
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN_HALF, BM));
        cT0.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN_HALF; idx += 128) {
            uint r = idx / BN_HALF;
            uint c = idx % BN_HALF;
            uint gr = row0 + r;
            uint gc = col0 + c;
            if (gr < m_dim && gc < n_dim) {
                float v = sC[idx];
                if (has_bias != 0) v += float(bias[gc]);
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
            }
        }
        if (has_right) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cT1.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < BM * BN_HALF; idx += 128) {
                uint r = idx / BN_HALF;
                uint c = idx % BN_HALF;
                uint gr = row0 + r;
                uint gc = col0 + BN_HALF + c;
                if (gr < m_dim && gc < n_dim) {
                    float v = sC[idx];
                    if (has_bias != 0) v += float(bias[gc]);
                    y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
                }
            }
        }
        return;
    }

    for (uint sub = 0; sub < 2; ++sub) {
        uint hcol0 = col0 + sub * BN_HALF;
        if (hcol0 >= n_dim) break;
        uint sg_row = sgitg * 8;
        uint c = lane;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                uint r = idx / BK;
                uint k = idx % BK;
                uint gr = row0 + r;
                uint gk = k0 + k;
                sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
                uint gc = hcol0 + r;
                if (gc < n_dim && gk < k_dim) {
                    uint g = gk / group_size;
                    float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    uchar bv = wq[ulong(gc) * ulong(packed_cols) + ulong(gk >> 1)];
                    uint q = ((gk & 1u) == 0u) ? uint(bv & 0xFu) : uint(bv >> 4);
                    sB0[idx] = bfloat(fma(float(q), sc, zr));
                } else {
                    sB0[idx] = bfloat(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hcol0 + c < n_dim) {
                for (uint k = 0; k < BK; ++k) {
                    float bv = float(sB0[c * BK + k]);
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; ++r) {
                        acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (hcol0 + c < n_dim) {
            float bval = (has_bias != 0) ? float(bias[hcol0 + c]) : 0.0f;
            for (uint r = 0; r < 8; ++r) {
                uint gr = row0 + sg_row + r;
                if (gr < m_dim) {
                    y[ulong(gr) * ulong(n_dim) + ulong(hcol0 + c)] = bfloat(acc[r] + bval);
                }
            }
        }
    }
}
#endif

// ============================================================================
// Embedding Lookups (Dense BF16 + MLX Affine 8-bit / 4-bit)
// ============================================================================

kernel void embed_lookup_bf16(
    device const int* ids [[buffer(0)]],
    device const bf16_t* table [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& embed_dim [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    float v = bf16_to_f32(table[(ulong)id * (ulong)embed_dim + (ulong)col]) * scale;
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = f32_to_bf16(v);
}

kernel void embed_lookup_q8(
    device const int* ids [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device bf16_t* out [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& embed_dim [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint g = col / group_size;
    float sc = bf16_to_f32(scales[(ulong)id * (ulong)num_groups + (ulong)g]);
    float zr = bf16_to_f32(zeros[(ulong)id * (ulong)num_groups + (ulong)g]);
    uchar q = wq[(ulong)id * (ulong)embed_dim + (ulong)col];
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = f32_to_bf16(fma(float(q), sc, zr) * scale);
}

kernel void embed_lookup_q4(
    device const int* ids [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device bf16_t* out [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& embed_dim [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint packed_cols = embed_dim >> 1;
    uint g = col / group_size;
    float sc = bf16_to_f32(scales[(ulong)id * (ulong)num_groups + (ulong)g]);
    float zr = bf16_to_f32(zeros[(ulong)id * (ulong)num_groups + (ulong)g]);
    uchar bv = wq[(ulong)id * (ulong)packed_cols + (ulong)(col >> 1)];
    uint q = ((col & 1u) == 0u) ? uint(bv & 0xFu) : uint(bv >> 4);
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = f32_to_bf16(fma(float(q), sc, zr) * scale);
}

// ============================================================================
// Normalization, Activations, Elementwise, Layout & CFM Helpers
// ============================================================================

/// Per-row RMSNorm: y = weight * (x * rsqrt(mean(x^2) + eps)).
kernel void rmsnorm_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device bf16_t* y [[buffer(2)]],
    constant uint& d_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float partial[8];
    uint sg = tid / 32;
    uint lane = tid % 32;

    device const bf16_t* xr = x + (ulong)row * (ulong)d_dim;
    device bf16_t* yr = y + (ulong)row * (ulong)d_dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) partial[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31) / 32;
    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrt(total / float(d_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];

    for (uint i = tid; i < d_dim; i += tg_size) {
        yr[i] = f32_to_bf16(bf16_to_f32(weight[i]) * (bf16_to_f32(xr[i]) * inv_rms));
    }
}

kernel void swiglu_bf16(
    device const bf16_t* gate [[buffer(0)]],
    device const bf16_t* up [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = bf16_to_f32(gate[gid]);
    // Clamp negative exponent input so exp(-g) never overflows to +inf under -ffast-math.
    float s = (g >= -80.0f) ? (g / (1.0f + precise::exp(-g))) : 0.0f;
    out[gid] = f32_to_bf16(s * bf16_to_f32(up[gid]));
}

kernel void silu_bf16(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = bf16_to_f32(x[gid]);
    float s = (v >= -80.0f) ? (v / (1.0f + precise::exp(-v))) : 0.0f;
    out[gid] = f32_to_bf16(s);
}

/// Finite Scalar Quantization nonlinearity: round(tanh(x) * scale) / scale.

kernel void add_scaled_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(fma(scale, bf16_to_f32(b[gid]), bf16_to_f32(a[gid])));
}

/// Row-wise masked blend: dst[r, c] = mask_a[r] * a[r, c] + mask_b[r] * b[r, c].

kernel void f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(src[gid]);
}

/// Casts BF16 to F32.
kernel void bf16_to_f32(
    device const bf16_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bf16_to_f32(src[gid]);
}

/// Transposes `[B, D1, D2]` -> `[B, D2, D1]` in BF16.
