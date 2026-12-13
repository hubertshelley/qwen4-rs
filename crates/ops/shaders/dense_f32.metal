#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Shared FP32 Dense, Affine-Q8, Normalization & SwiGLU Kernels (tensa-ops)
// Portable across Metal 2.4 / Metal 3.1+ (simdgroup_matrix) / Metal 4.0 (NAX)
// ============================================================================

inline float tensa_silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// ============================================================================
// Dense FP32 GEMV / GEMM (Metal 2.4 & 3.1 simdgroup_matrix + Metal 4 NAX)
// ============================================================================

/// FP32 matrix-vector multiply: y[n] = dot(x[0..K], W[n, 0..K]) + bias[n] (optional).
/// Grid: (ceil(N / 4), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups = 4 rows/tg).
kernel void f32_gemv(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const float* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;

    bool vec_aligned = ((k_dim & 3u) == 0u) &&
        ((((ulong)x | (ulong)w_row) & 15ul) == 0ul);
    if (vec_aligned) {
        uint k4 = k_dim / 4;
        for (uint i = tiisg; i < k4; i += 32) {
            uint base = i * 4;
            float4 xv = *reinterpret_cast<device const float4*>(x + base);
            float4 wv = *reinterpret_cast<device const float4*>(w_row + base);
            acc += dot(xv, wv);
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32) {
            acc = fma(x[i], w_row[i], acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        if (has_bias != 0) acc += bias[row];
        y[row] = acc;
    }
}

/// Hardware-accelerated portable FP32 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`) using
/// 32x32x32 threadgroup tiling and Apple Silicon `simdgroup_float8x8` matrix multiply.
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void f32_gemm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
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

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 15ul) == 0ul);
    bool w_aligned = ((k_dim & 3u) == 0u) && ((((ulong)w) & 15ul) == 0ul);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                device const float* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) =
                        *reinterpret_cast<device const float4*>(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? xp[i] : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                device const float* wp = w + ulong(gc) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && w_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_b) =
                        *reinterpret_cast<device const float4*>(wp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_b[i] = (gk < k_dim) ? wp[i] : 0.0f;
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
            if (has_bias != 0) v += bias[gc];
            y[ulong(gr) * ulong(n_dim) + ulong(gc)] = v;
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Tiled Metal 4 NAX FP32 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`) using
/// `mpp::tensor_ops::matmul2d` when `K % 32 == 0` with edge-safe fallback.
kernel void f32_gemm_nax(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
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

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup float sA[BM * BK];
    threadgroup float sB[BN * BK];

    if ((k_dim % BK) == 0 && ((((ulong)x | (ulong)w) & 15ul) == 0ul)) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup float4*>(sA + idx) =
                        *reinterpret_cast<device const float4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup float4*>(sA + idx) = float4(0.0f);
                }
                if (full_n || gc < n_dim) {
                    *reinterpret_cast<threadgroup float4*>(sB + idx) =
                        *reinterpret_cast<device const float4*>(w + ulong(gc) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup float4*>(sB + idx) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sC[BM * BN];
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN; idx += 128) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gr = row0 + r;
            uint gc = col0 + c;
            if (gr < m_dim && gc < n_dim) {
                float v = sC[idx];
                if (has_bias != 0) v += bias[gc];
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = v;
            }
        }
        return;
    }

    // Fallback for unaligned K
    uint sg_row = sgitg * 8;
    uint c = lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : 0.0f;
            uint gc = col0 + r;
            sB[idx] = (gc < n_dim && gk < k_dim) ? w[ulong(gc) * ulong(k_dim) + ulong(gk)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col0 + c < n_dim) {
            for (uint k = 0; k < BK; ++k) {
                float bv = sB[c * BK + k];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; ++r) {
                    acc[r] = fma(sA[(sg_row + r) * BK + k], bv, acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col0 + c < n_dim) {
        float bval = (has_bias != 0) ? bias[col0 + c] : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < m_dim) {
                y[ulong(gr) * ulong(n_dim) + ulong(col0 + c)] = acc[r] + bval;
            }
        }
    }
}
#endif

// ============================================================================
// MLX Affine 8-bit Quantized QMV / QMM in Native FP32
// ============================================================================

/// M == 1 8-bit MLX affine quantized matvec in FP32:
/// `w_f32 = float(wq_u8) * scale_f32 + zero_f32`, 4 rows/simdgroup (16 rows/TG).
/// Grid: (ceil(N / 16), 1, 1), Threadgroup: (128, 1, 1).
kernel void qmv_affine_8b_f32(
    device const float* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zeros [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* y [[buffer(5)]],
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

    device const float* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const float* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const float* s2_row = scales + (ulong)r2 * (ulong)num_groups;
    device const float* s3_row = scales + (ulong)r3 * (ulong)num_groups;

    device const float* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const float* z1_row = zeros + (ulong)r1 * (ulong)num_groups;
    device const float* z2_row = zeros + (ulong)r2 * (ulong)num_groups;
    device const float* z3_row = zeros + (ulong)r3 * (ulong)num_groups;

    bool x_aligned = ((((ulong)x) & 15ul) == 0ul);

    for (uint g = 0; g < num_groups; ++g) {
        float sc0 = s0_row[g], zr0 = z0_row[g];
        float sc1 = s1_row[g], zr1 = z1_row[g];
        float sc2 = s2_row[g], zr2 = z2_row[g];
        float sc3 = s3_row[g], zr3 = z3_row[g];
        uint k0 = g * group_size;
        if (group_size >= 64 && x_aligned) {
            for (uint kk = tiisg * 4; kk < group_size; kk += 128) {
                uint idx = k0 + kk;
                float4 xv = *reinterpret_cast<device const float4*>(x + idx);
                float xsum = xv.x + xv.y + xv.z + xv.w;
                float4 q0 = float4(*reinterpret_cast<device const uchar4*>(w0_row + idx));
                float4 q1 = float4(*reinterpret_cast<device const uchar4*>(w1_row + idx));
                float4 q2 = float4(*reinterpret_cast<device const uchar4*>(w2_row + idx));
                float4 q3 = float4(*reinterpret_cast<device const uchar4*>(w3_row + idx));
                acc0 = fma(dot(xv, q0), sc0, fma(xsum, zr0, acc0));
                acc1 = fma(dot(xv, q1), sc1, fma(xsum, zr1, acc1));
                acc2 = fma(dot(xv, q2), sc2, fma(xsum, zr2, acc2));
                acc3 = fma(dot(xv, q3), sc3, fma(xsum, zr3, acc3));
            }
        } else {
            for (uint kk = tiisg; kk < group_size; kk += 32) {
                uint idx = k0 + kk;
                float xv = x[idx];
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
            acc0 += bias[r0];
            acc1 += bias[r1];
            acc2 += bias[r2];
            acc3 += bias[r3];
        }
        y[row0] = acc0;
        if (row0 + 1 < n_dim) y[row0 + 1] = acc1;
        if (row0 + 2 < n_dim) y[row0 + 2] = acc2;
        if (row0 + 3 < n_dim) y[row0 + 3] = acc3;
    }
}

/// Hardware-accelerated 8-bit MLX affine quantized GEMM in FP32 (`simdgroup_float8x8`).
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void qmm_affine_8b_f32(
    device const float* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zeros [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* y [[buffer(5)]],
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

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 15ul) == 0ul);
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
                device const float* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) =
                        *reinterpret_cast<device const float4*>(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? xp[i] : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                if (full_k && w_aligned && group_size >= BK) {
                    float sc = scales[ulong(gc) * ulong(num_groups) + ulong(g_tile)];
                    float zr = zeros[ulong(gc) * ulong(num_groups) + ulong(g_tile)];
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
                            float sc = scales[ulong(gc) * ulong(num_groups) + ulong(g)];
                            float zr = zeros[ulong(gc) * ulong(num_groups) + ulong(g)];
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
            if (has_bias != 0) v += bias[gc];
            y[ulong(gr) * ulong(n_dim) + ulong(gc)] = v;
        }
    }
}

// ============================================================================
// Normalization Kernels (FP32)
// ============================================================================

/// Row-wise LayerNorm over `[rows, cols]` with optional affine `(weight, bias)`.
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void layernorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& has_affine [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= rows) return;
    device const float* xr = x + ulong(tgid) * ulong(cols);
    device float* yr = y + ulong(tgid) * ulong(cols);

    float local_sum = 0.0f;
    for (uint c = tid; c < cols; c += 128) {
        local_sum += xr[c];
    }
    local_sum = simd_sum(local_sum);
    threadgroup float shared_sum[4];
    threadgroup float shared_var[4];
    if (lane == 0) shared_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]) / float(cols);

    float local_var = 0.0f;
    for (uint c = tid; c < cols; c += 128) {
        float d = xr[c] - mean;
        local_var = fma(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0) shared_var[sgitg] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = (shared_var[0] + shared_var[1] + shared_var[2] + shared_var[3]) / float(cols);
    float inv_std = precise::rsqrt(var + eps);

    if (has_affine != 0) {
        for (uint c = tid; c < cols; c += 128) {
            yr[c] = fma((xr[c] - mean) * inv_std, weight[c], bias[c]);
        }
    } else {
        for (uint c = tid; c < cols; c += 128) {
            yr[c] = (xr[c] - mean) * inv_std;
        }
    }
}

/// Row-wise RMSNorm over `[rows, cols]` with optional `weight` and optional `scale_factor`
/// (`scale_factor = 1.0` for standard RMSNorm, `sqrt(cols)` for Perceiver L2-RMSNorm).
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& has_weight [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= rows) return;
    device const float* xr = x + ulong(tgid) * ulong(cols);
    device float* yr = y + ulong(tgid) * ulong(cols);

    float local_sq = 0.0f;
    for (uint c = tid; c < cols; c += 128) {
        float v = xr[c];
        local_sq = fma(v, v, local_sq);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float shared[4];
    if (lane == 0) shared[sgitg] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ms = (shared[0] + shared[1] + shared[2] + shared[3]) / float(cols);
    float inv_rms = precise::rsqrt(ms + eps);

    if (has_weight != 0) {
        for (uint c = tid; c < cols; c += 128) {
            yr[c] = xr[c] * inv_rms * weight[c];
        }
    } else {
        for (uint c = tid; c < cols; c += 128) {
            yr[c] = xr[c] * inv_rms;
        }
    }
}


/// Split-buffer SwiGLU: `y[i] = silu(gate[i]) * up[i]`.
kernel void swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    y[gid] = tensa_silu_f32(gate[gid]) * up[gid];
}

