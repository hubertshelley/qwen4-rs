// Native Metal 4 high-bandwidth BF16 GEMV/GEMM + affine Q4/Q8 kernels for Unlimited-SVG (`clade:DES-401`).
//
// Kernels:
//   - `bf16_gemv`:            M == 1 high-bandwidth BF16 matrix-vector product (optional bias)
//   - `bf16_gemm`:            M >= 1 tiled BF16 GEMM (uses Metal 4 NAX matmul2d when available,
//                             with Metal 3.2 simdgroup_matrix fallback; optional bias)
//   - `requantize_bf16_q8`:   Load-time GPU affine 8-bit group-64 quantization
//   - `requantize_bf16_q4`:   Load-time GPU affine 4-bit group-64 quantization
//   - `qmv_affine_8b/4b`:     High-bandwidth S == 1 quantized matvec (Q8/Q4, g=64)
//   - `qmm_affine_8b/4b`:     Batched M >= 1 quantized matmul (Q8/Q4, g=64)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

struct DenseParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
};

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G; // group size (64)
};

// ---------------------------------------------------------------------------
// 1. High-bandwidth BF16 GEMV: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    Optimized for M == 1..4 (decode / lm_head). 4 rows/simdgroup, 4 simdgroups/TG.
//    Grid: (32, ceil(N / 4), M), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void bf16_gemv(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DenseParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint n0 = gid.y * NR;
    uint m = gid.z;
    if (n0 >= p.N || m >= p.M) {
        return;
    }

    const device bfloat* xm = X + size_t(m) * size_t(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device bfloat* w_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        w_rows[r] = W + size_t(min(n0 + r, p.N - 1)) * size_t(p.K);
    }

    uint k_vec_end = (p.K / 256) * 256;
    for (uint k = lane * 8; k < k_vec_end; k += 256) {
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xm + k);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            const device bfloat4* wp = reinterpret_cast<const device bfloat4*>(w_rows[r] + k);
            bfloat4 w0 = wp[0];
            bfloat4 w1 = wp[1];
            acc[r] = fma(xv0, float(w0.x), fma(xv1, float(w0.y), fma(xv2, float(w0.z),
                     fma(xv3, float(w0.w), fma(xv4, float(w1.x), fma(xv5, float(w1.y),
                     fma(xv6, float(w1.z), fma(xv7, float(w1.w), acc[r]))))))));
        }
    }

    for (uint k = k_vec_end + lane; k < p.K; k += 32) {
        float xv = float(xm[k]);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            acc[r] = fma(xv, float(w_rows[r][k]), acc[r]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        uint n = n0 + r;
        if (lane == 0 && n < p.N) {
            if (p.has_bias != 0) {
                val += float(bias[n]);
            }
            Y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat(val);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Tiled BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    BM = 32, BN = 32, BK = 32, 4 simdgroups (128 threads/TG).
//    Grid (threadgroups): (ceil(N / 32), ceil(M / 32), 1), TG: (32, 4, 1).
//    Uses Metal 4 NAX tensor_ops::matmul2d when compiled with `-std=metal4.0`,
//    or clean shared-memory tiled FMA on Metal 3.2.
// ---------------------------------------------------------------------------

kernel void bf16_gemm(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DenseParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) {
        return;
    }

    uint tid = sgitg * 32 + lane;

    threadgroup bfloat sA[BM * BK]; // [32, 32]
    threadgroup bfloat sB[BN * BK]; // [32, 32] (transposed layout: row = n, col = k)

#if __METAL_VERSION__ >= 400
    // Metal 4 NAX cooperative 32x32x32 matmul2d across 4 simdgroups
    // Note: use portable FP32 shared-tile accumulator for exact edge handling when M/N < 32
    // and NAX matmul2d for interior full 32x32 tiles.
    if (row0 + BM <= p.M && col0 + BN <= p.N && (p.K % BK) == 0) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }

        for (uint k0 = 0; k0 < p.K; k0 += BK) {
            // 128 threads load 32*32 = 1024 bfloat elements = 8 elements/thread
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                    *reinterpret_cast<const device bfloat4*>(X + size_t(row0 + r) * size_t(p.K) + size_t(k0 + c));
                *reinterpret_cast<threadgroup bfloat4*>(sB + idx) =
                    *reinterpret_cast<const device bfloat4*>(W + size_t(col0 + r) * size_t(p.K) + size_t(k0 + c));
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
            float v = sC[idx];
            if (p.has_bias != 0) {
                v += float(bias[col0 + c]);
            }
            Y[size_t(row0 + r) * size_t(p.N) + size_t(col0 + c)] = bfloat(v);
        }
        return;
    }
#endif

    // General boundary-safe tiled fallback (4 simdgroups each compute 8 rows x 32 cols -> 2x4 tiles per thread)
    uint sg_row = sgitg * 8; // 0, 8, 16, 24
    // Each of 32 lanes handles 1 column (c = lane) across 8 rows of this simdgroup.
    uint c = lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            sA[idx] = (gr < p.M && gk < p.K) ? X[size_t(gr) * size_t(p.K) + size_t(gk)] : bfloat(0.0f);

            uint gn = col0 + r;
            sB[idx] = (gn < p.N && gk < p.K) ? W[size_t(gn) * size_t(p.K) + size_t(gk)] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup bfloat* b_col = sB + c * BK;
        uint k_lim = min(BK, p.K - k0);
        for (uint k = 0; k < k_lim; ++k) {
            float bv = float(b_col[k]);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; ++r) {
                acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint gn = col0 + c;
    if (gn < p.N) {
        float bval = (p.has_bias != 0) ? float(bias[gn]) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < p.M) {
                Y[size_t(gr) * size_t(p.N) + size_t(gn)] = bfloat(acc[r] + bval);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Load-time GPU Affine Quantization (group_size = 64):
//    w_hat = scale * q + bias, q in [0, 2^BITS - 1]
//    Grid: (N_groups, N_rows, 1), Threadgroup: (32, 1, 1) — 1 simdgroup per group of 64.
// ---------------------------------------------------------------------------

struct RequantParams {
    uint rows;
    uint cols; // multiple of 64
};

kernel void requantize_bf16_q8(
    const device bfloat* src [[buffer(0)]],
    device uchar* q_out [[buffer(1)]],
    device bfloat* scales_out [[buffer(2)]],
    device bfloat* biases_out [[buffer(3)]],
    constant RequantParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint g = tgid.x;
    uint r = tgid.y;
    uint n_groups = p.cols / 64;
    if (g >= n_groups || r >= p.rows) {
        return;
    }

    size_t base = size_t(r) * size_t(p.cols) + size_t(g) * 64;
    float v0 = float(src[base + lane * 2]);
    float v1 = float(src[base + lane * 2 + 1]);
    float mn = simd_min(min(v0, v1));
    float mx = simd_max(max(v0, v1));

    float scale = (mx - mn) / 255.0f;
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    uchar q0 = uchar(clamp(rint((v0 - mn) * inv_scale), 0.0f, 255.0f));
    uchar q1 = uchar(clamp(rint((v1 - mn) * inv_scale), 0.0f, 255.0f));

    q_out[base + lane * 2] = q0;
    q_out[base + lane * 2 + 1] = q1;
    if (lane == 0) {
        size_t gidx = size_t(r) * size_t(n_groups) + size_t(g);
        scales_out[gidx] = bfloat(scale);
        biases_out[gidx] = bfloat(mn);
    }
}

kernel void requantize_bf16_q4(
    const device bfloat* src [[buffer(0)]],
    device uchar* q_out [[buffer(1)]],
    device bfloat* scales_out [[buffer(2)]],
    device bfloat* biases_out [[buffer(3)]],
    constant RequantParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint g = tgid.x;
    uint r = tgid.y;
    uint n_groups = p.cols / 64;
    if (g >= n_groups || r >= p.rows) {
        return;
    }

    size_t base = size_t(r) * size_t(p.cols) + size_t(g) * 64;
    float v0 = float(src[base + lane * 2]);
    float v1 = float(src[base + lane * 2 + 1]);
    float mn = simd_min(min(v0, v1));
    float mx = simd_max(max(v0, v1));

    float scale = (mx - mn) / 15.0f;
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    uchar q0 = uchar(clamp(rint((v0 - mn) * inv_scale), 0.0f, 15.0f));
    uchar q1 = uchar(clamp(rint((v1 - mn) * inv_scale), 0.0f, 15.0f));

    // Pack 2 nibbles into 1 byte (low nibble = even index, high nibble = odd index).
    q_out[size_t(r) * size_t(p.cols / 2) + size_t(g) * 32 + lane] = (q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4);
    if (lane == 0) {
        size_t gidx = size_t(r) * size_t(n_groups) + size_t(g);
        scales_out[gidx] = bfloat(scale);
        biases_out[gidx] = bfloat(mn);
    }
}

// ---------------------------------------------------------------------------
// 4. High-bandwidth Affine Quantized GEMV (Q8 & Q4, G = 64):
//    Y[M, N] = X[M, K] @ dequant(W_q[N, K])^T
//    Grid: (32, ceil(N / 4), M), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void qmv_affine_8b(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint n0 = gid.y * NR;
    uint m = gid.z;
    if (n0 >= p.N || m >= p.M) {
        return;
    }

    uint n_groups = p.K / 64;
    const device bfloat* xm = X + size_t(m) * size_t(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4) {
        uint sub = (lane & 7u) * 8; // 0, 8, ..., 56 inside the 64-element group
        uint k = g * 64 + sub;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xm + k);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
        float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            uint row = min(n0 + r, p.N - 1);
            const device uchar4* wp = reinterpret_cast<const device uchar4*>(W_q + size_t(row) * size_t(p.K) + size_t(k));
            uchar4 a = wp[0];
            uchar4 b = wp[1];
            float dot = fma(xv0, float(a.x), fma(xv1, float(a.y), fma(xv2, float(a.z),
                        fma(xv3, float(a.w), fma(xv4, float(b.x), fma(xv5, float(b.y),
                        fma(xv6, float(b.z), xv7 * float(b.w))))))));
            size_t gidx = size_t(row) * size_t(n_groups) + size_t(g);
            acc[r] = fma(float(scales[gidx]), dot, fma(float(biases[gidx]), xsum, acc[r]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        uint n = n0 + r;
        if (lane == 0 && n < p.N) {
            Y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat(val);
        }
    }
}

kernel void qmv_affine_4b(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint n0 = gid.y * NR;
    uint m = gid.z;
    if (n0 >= p.N || m >= p.M) {
        return;
    }

    uint n_groups = p.K / 64;
    uint k_bytes = p.K / 2;
    const device bfloat* xm = X + size_t(m) * size_t(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4) {
        uint sub = (lane & 7u) * 8;
        uint k = g * 64 + sub;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xm + k);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
        float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            uint row = min(n0 + r, p.N - 1);
            uint packed = *reinterpret_cast<const device uint*>(W_q + size_t(row) * size_t(k_bytes) + size_t(k >> 1));
            float dot = fma(xv0, float( packed        & 0xFu),
                        fma(xv1, float((packed >>  4) & 0xFu),
                        fma(xv2, float((packed >>  8) & 0xFu),
                        fma(xv3, float((packed >> 12) & 0xFu),
                        fma(xv4, float((packed >> 16) & 0xFu),
                        fma(xv5, float((packed >> 20) & 0xFu),
                        fma(xv6, float((packed >> 24) & 0xFu),
                            xv7 * float((packed >> 28) & 0xFu))))))));
            size_t gidx = size_t(row) * size_t(n_groups) + size_t(g);
            acc[r] = fma(float(scales[gidx]), dot, fma(float(biases[gidx]), xsum, acc[r]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        uint n = n0 + r;
        if (lane == 0 && n < p.N) {
            Y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat(val);
        }
    }
}
