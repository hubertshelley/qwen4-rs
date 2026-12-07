// Native Metal 4 high-bandwidth affine quantized matrix kernels (`clade:DES-398` Phase M0).
//
// Tuned for Apple M5 Pro (20 GPU cores, 307 GB/s LPDDR5X, Metal 4 NAX `mpp::tensor_ops::matmul2d`):
//   - `qmv_affine_{3,4,6,8}b`:          S == 1 high-bandwidth QMV (NR=4, 16 rows/TG, K_STEP=256)
//   - `qmv_affine_nr2_{3,4,6,8}b`:      S == 1 narrow-N QMV (NR=2, 8 rows/TG for N <= 1024)
//   - `qmm_m{2,3,4}_{3,4,6,8}b`:        Compile-time specialized MTP Verify (M = 2, 3, 4; NR=4, x_sum trick)
//   - `qmm_small_m_{3,4,6,8}b`:         Generic 5 <= M <= 8 batched decode
//   - `qmm_nax_{3,4,6,8}b`:             M >= 16 Prefill (BM=64, BN=64, BK=64, 2x(16x32) NAX/simdgroup)

#include <metal_stdlib>
#include <metal_simdgroup>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G; // group_size (64 or 128)
};

// ---------------------------------------------------------------------------
// Bit-exact vectorized MLX affine dequantizers for 8 consecutive weights at `k_idx`
// (`k_idx` is always a multiple of 8, `BITS in {3, 4, 6, 8}`).
// ---------------------------------------------------------------------------

template <int BITS>
inline void load_8_weights(
    const device uchar* row_bytes,
    uint k_idx,
    thread float (&w)[8]
);

template <>
inline void load_8_weights<8>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0];
    uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <>
inline void load_8_weights<4>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<const device uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed      ) & 0xFu);
    w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu);
    w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu);
    w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu);
    w[7] = float((packed >> 28) & 0xFu);
}

template <>
inline void load_8_weights<6>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    // 8 weights * 6 bits = 48 bits = 6 bytes, ALWAYS 2-byte aligned since k_idx % 8 == 0!
    // 3 aligned ushort loads (halves load instruction count vs 6 uchar loads).
    const device ushort* p16 = reinterpret_cast<const device ushort*>(row_bytes + (k_idx >> 2) * 3);
    uint w0 = uint(p16[0]);
    uint w1 = uint(p16[1]);
    uint w2 = uint(p16[2]);
    w[0] = float( w0 & 0x3Fu);
    w[1] = float((w0 >> 6) & 0x3Fu);
    w[2] = float(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = float((w1 >> 2) & 0x3Fu);
    w[4] = float((w1 >> 8) & 0x3Fu);
    w[5] = float(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = float((w2 >> 4) & 0x3Fu);
    w[7] = float((w2 >> 10) & 0x3Fu);
}

template <>
inline void load_8_weights<3>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    // 8 weights * 3 bits = 24 bits = 3 bytes (LSB-first).
    const device uchar* p = row_bytes + (k_idx >> 3) * 3;
    uint bits24 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    w[0] = float((bits24      ) & 0x7u);
    w[1] = float((bits24 >>  3) & 0x7u);
    w[2] = float((bits24 >>  6) & 0x7u);
    w[3] = float((bits24 >>  9) & 0x7u);
    w[4] = float((bits24 >> 12) & 0x7u);
    w[5] = float((bits24 >> 15) & 0x7u);
    w[6] = float((bits24 >> 18) & 0x7u);
    w[7] = float((bits24 >> 21) & 0x7u);
}

// ---------------------------------------------------------------------------
// 1. S == 1 High-Bandwidth QMV (templated on NR = 2 or 4 rows/simdgroup)
// ---------------------------------------------------------------------------

template <int BITS, uint NR>
inline void qmv_affine_impl(
    const device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint lane,
    uint sg_id
) {
    uint row0 = sg_id * NR;
    if (row0 >= p.N) {
        return;
    }

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    float acc[NR];
    const device uchar* w_rows[NR];
    const device bfloat* s_rows[NR];
    const device bfloat* b_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        acc[r] = 0.0f;
        uint row = min(row0 + r, p.N - 1);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + k_idx);
            bfloat4 x0 = xp[0];
            bfloat4 x1 = xp[1];
            float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
            float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
            float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
            uint g_idx = k_idx / G;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float wv[8];
                load_8_weights<BITS>(w_rows[r], k_idx, wv);
                float dot = fma(wv[0], xv0,
                            fma(wv[1], xv1,
                            fma(wv[2], xv2,
                            fma(wv[3], xv3,
                            fma(wv[4], xv4,
                            fma(wv[5], xv5,
                            fma(wv[6], xv6, wv[7] * xv7)))))));
                float sc = float(s_rows[r][g_idx]);
                float bi = float(b_rows[r][g_idx]);
                acc[r] = fma(dot, sc, fma(x_sum, bi, acc[r]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float total = simd_sum(acc[r]);
        if (lane == 0 && (row0 + r) < p.N) {
            y[row0 + r] = bfloat(total);
        }
    }
}

#define DEFINE_QMV_KERNELS(BITS)                                                  \
    kernel void qmv_affine_##BITS##b(                                             \
        const device bfloat* x [[buffer(0)]],                                     \
        const device uchar* w_q [[buffer(1)]],                                    \
        const device bfloat* scales [[buffer(2)]],                                \
        const device bfloat* biases [[buffer(3)]],                                \
        device bfloat* y [[buffer(4)]],                                           \
        constant QuantParams& p [[buffer(5)]],                                    \
        uint lane [[thread_index_in_simdgroup]],                                  \
        uint2 gid [[thread_position_in_grid]]                                     \
    ) {                                                                           \
        qmv_affine_impl<BITS, 4>(x, w_q, scales, biases, y, p, lane, gid.y);      \
    }                                                                             \
    kernel void qmv_narrow_##BITS##b(                                             \
        const device bfloat* x [[buffer(0)]],                                     \
        const device uchar* w_q [[buffer(1)]],                                    \
        const device bfloat* scales [[buffer(2)]],                                \
        const device bfloat* biases [[buffer(3)]],                                \
        device bfloat* y [[buffer(4)]],                                           \
        constant QuantParams& p [[buffer(5)]],                                    \
        uint lane [[thread_index_in_simdgroup]],                                  \
        uint2 gid [[thread_position_in_grid]]                                     \
    ) {                                                                           \
        qmv_affine_impl<BITS, 2>(x, w_q, scales, biases, y, p, lane, gid.y);      \
    }

DEFINE_QMV_KERNELS(8)
DEFINE_QMV_KERNELS(6)
DEFINE_QMV_KERNELS(4)
DEFINE_QMV_KERNELS(3)

// ---------------------------------------------------------------------------
// 2. Compile-time Specialized Small-M Multi-Row QMM (`M = 2, 3, 4` MTP Verify!)
//    Zero register spill: caches `M` input vectors + `x_sum[M]` once, then streams
//    `NR = 4` weight rows using the `dot * sc + x_sum * bi` trick (8x fewer bias FMAs!).
// ---------------------------------------------------------------------------

template <int BITS, uint M_FIXED, uint NR>
inline void qmm_fixed_m_impl(
    const device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint lane,
    uint sg_id
) {
    uint row0 = sg_id * NR;
    if (row0 >= p.N) {
        return;
    }
    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    float acc[NR][M_FIXED];
    const device uchar* w_rows[NR];
    const device bfloat* s_rows[NR];
    const device bfloat* b_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            acc[r][m] = 0.0f;
        }
        uint row = min(row0 + r, p.N - 1);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            float xv[M_FIXED][8];
            float x_sum[M_FIXED];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xp =
                    reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K) + k_idx);
                bfloat4 x0 = xp[0];
                bfloat4 x1 = xp[1];
                xv[m][0] = float(x0.x); xv[m][1] = float(x0.y);
                xv[m][2] = float(x0.z); xv[m][3] = float(x0.w);
                xv[m][4] = float(x1.x); xv[m][5] = float(x1.y);
                xv[m][6] = float(x1.z); xv[m][7] = float(x1.w);
                x_sum[m] = (xv[m][0] + xv[m][1]) + (xv[m][2] + xv[m][3])
                         + (xv[m][4] + xv[m][5]) + (xv[m][6] + xv[m][7]);
            }
            uint g_idx = k_idx / G;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float wv[8];
                load_8_weights<BITS>(w_rows[r], k_idx, wv);
                float sc = float(s_rows[r][g_idx]);
                float bi = float(b_rows[r][g_idx]);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    float dot = fma(wv[0], xv[m][0],
                                fma(wv[1], xv[m][1],
                                fma(wv[2], xv[m][2],
                                fma(wv[3], xv[m][3],
                                fma(wv[4], xv[m][4],
                                fma(wv[5], xv[m][5],
                                fma(wv[6], xv[m][6], wv[7] * xv[m][7])))))));
                    acc[r][m] = fma(dot, sc, fma(x_sum[m], bi, acc[r][m]));
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = row0 + r;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            float total = simd_sum(acc[r][m]);
            if (lane == 0 && row < p.N) {
                y[size_t(m) * size_t(p.N) + row] = bfloat(total);
            }
        }
    }
}

// Generic 5 <= M <= 8 fallback (NR = 2).
template <int BITS>
inline void qmm_small_m_impl(
    const device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint lane,
    uint sg_id
) {
    constexpr uint NR = 2;
    uint row0 = sg_id * NR;
    if (row0 >= p.N) {
        return;
    }
    uint M = min(p.M, 8u);
    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    float acc[NR][8];
    const device uchar* w_rows[NR];
    const device bfloat* s_rows[NR];
    const device bfloat* b_rows[NR];
    for (uint r = 0; r < NR; ++r) {
        for (uint m = 0; m < 8; ++m) {
            acc[r][m] = 0.0f;
        }
        uint row = min(row0 + r, p.N - 1);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            uint g_idx = k_idx / G;
            float wv[NR][8];
            float sc[NR];
            float bi[NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                load_8_weights<BITS>(w_rows[r], k_idx, wv[r]);
                sc[r] = float(s_rows[r][g_idx]);
                bi[r] = float(b_rows[r][g_idx]);
            }
            for (uint m = 0; m < M; ++m) {
                const device bfloat4* xp =
                    reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K) + k_idx);
                bfloat4 x0 = xp[0];
                bfloat4 x1 = xp[1];
                float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                float xs = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
                #pragma clang loop unroll(full)
                for (uint r = 0; r < NR; ++r) {
                    float dot = fma(wv[r][0], xv0,
                                fma(wv[r][1], xv1,
                                fma(wv[r][2], xv2,
                                fma(wv[r][3], xv3,
                                fma(wv[r][4], xv4,
                                fma(wv[r][5], xv5,
                                fma(wv[r][6], xv6, wv[r][7] * xv7)))))));
                    acc[r][m] = fma(dot, sc[r], fma(xs, bi[r], acc[r][m]));
                }
            }
        }
    }

    for (uint r = 0; r < NR; ++r) {
        uint row = row0 + r;
        for (uint m = 0; m < M; ++m) {
            float total = simd_sum(acc[r][m]);
            if (lane == 0 && row < p.N) {
                y[size_t(m) * size_t(p.N) + row] = bfloat(total);
            }
        }
    }
}

#define DEFINE_SMALL_M_KERNELS(BITS)                                               \
    kernel void qmm_m2_##BITS##b(                                                  \
        const device bfloat* x [[buffer(0)]],                                      \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device bfloat* scales [[buffer(2)]],                                 \
        const device bfloat* biases [[buffer(3)]],                                 \
        device bfloat* y [[buffer(4)]],                                            \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint2 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_m_impl<BITS, 2, 4>(x, w_q, scales, biases, y, p, lane, gid.y);   \
    }                                                                              \
    kernel void qmm_m3_##BITS##b(                                                  \
        const device bfloat* x [[buffer(0)]],                                      \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device bfloat* scales [[buffer(2)]],                                 \
        const device bfloat* biases [[buffer(3)]],                                 \
        device bfloat* y [[buffer(4)]],                                            \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint2 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_m_impl<BITS, 3, 4>(x, w_q, scales, biases, y, p, lane, gid.y);   \
    }                                                                              \
    kernel void qmm_m4_##BITS##b(                                                  \
        const device bfloat* x [[buffer(0)]],                                      \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device bfloat* scales [[buffer(2)]],                                 \
        const device bfloat* biases [[buffer(3)]],                                 \
        device bfloat* y [[buffer(4)]],                                            \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint2 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_m_impl<BITS, 4, 2>(x, w_q, scales, biases, y, p, lane, gid.y);   \
    }                                                                              \
    kernel void qmm_small_m_##BITS##b(                                             \
        const device bfloat* x [[buffer(0)]],                                      \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device bfloat* scales [[buffer(2)]],                                 \
        const device bfloat* biases [[buffer(3)]],                                 \
        device bfloat* y [[buffer(4)]],                                            \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint2 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_small_m_impl<BITS>(x, w_q, scales, biases, y, p, lane, gid.y);         \
    }

DEFINE_SMALL_M_KERNELS(8)
DEFINE_SMALL_M_KERNELS(6)
DEFINE_SMALL_M_KERNELS(4)
DEFINE_SMALL_M_KERNELS(3)

// ---------------------------------------------------------------------------
// 3. Large-M Metal 4 NAX Quantized MatMul (`M >= 9`, Prefill)
//    High-throughput tile: BM = 64, BN = 64, BK = 64; 4 simdgroups (2x2 of 32x32).
//    Each simdgroup owns TWO 16x32 NAX accumulators (32x32 output) -> 8 NAX matmul2d
//    ops per barrier (4x compute intensity per barrier vs 32x64x32!).
//    Grid (threadgroups): (ceil(N / 64), ceil(M / 64), 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

constant constexpr uint NAX_BM = 64;
constant constexpr uint NAX_BN = 64;
constant constexpr uint NAX_BK = 32;
constant constexpr uint NAX_A_STRIDE = NAX_BK + 8; // 40 bf16 = 80B (10.2 KB total -> 2x occupancy!)
constant constexpr uint NAX_B_STRIDE = NAX_BK + 8;

template <int BITS>
inline void qmm_nax_impl(
    const device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint2 tgid,
    uint lane,
    uint sg_idx,
    threadgroup bfloat* As,
    threadgroup bfloat* Bs
) {
    constexpr uint BM = NAX_BM;
    constexpr uint BN = NAX_BN;
    constexpr uint BK = NAX_BK;
    constexpr uint A_STRIDE = NAX_A_STRIDE;
    constexpr uint B_STRIDE = NAX_B_STRIDE;

    uint m_block = tgid.y * BM;
    uint n_block = tgid.x * BN;
    uint tid = sg_idx * 32 + lane; // 0..127

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    // 2x2 simdgroup partition of the 64x64 output tile -> each simdgroup owns 32x32 (2x 16x32).
    uint sg_m = (sg_idx >> 1) * 32; // 0 or 32
    uint sg_n = (sg_idx & 1) * 32;  // 0 or 32

#if __METAL_VERSION__ >= 400
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16,
        false, // transpose_left
        true,  // transpose_right: B is [32, 16] row-major (N x K)
        true,  // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm_op;
    auto c0 = mm_op.get_destination_cooperative_tensor<TgBf16Tensor, TgBf16Tensor, float>();
    auto c1 = mm_op.get_destination_cooperative_tensor<TgBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            c0[i] = 0.0f;
            c1[i] = 0.0f;
        }
    }
#else
    // Metal 3.2 portable fallback (M1-M4 / older SDKs): each lane owns 32 outputs across `sg_m..sg_m+32`.
    float acc_fb[32];
    for (uint m = 0; m < 32; ++m) {
        acc_fb[m] = 0.0f;
    }
#endif

    for (uint k_base = 0; k_base < K; k_base += BK) {
        // 1. Cooperatively load A[64, 32] = 2048 bf16 (128 threads * 16 elems = 2 rows/thread).
        {
            uint a_col = (tid & 3) * 8;      // 0, 8, 16, 24 (4 threads per row)
            uint a_row0 = tid >> 2;          // 0..31
            #pragma clang loop unroll(full)
            for (uint rep = 0; rep < 2; ++rep) {
                uint a_row = a_row0 + rep * 32;
                uint gm = m_block + a_row;
                uint gk = k_base + a_col;
                threadgroup bfloat4* dst4 =
                    reinterpret_cast<threadgroup bfloat4*>(As + a_row * A_STRIDE + a_col);
                if (gm < p.M && gk + 7 < K) {
                    const device bfloat4* src =
                        reinterpret_cast<const device bfloat4*>(x + size_t(gm) * size_t(K) + gk);
                    dst4[0] = src[0];
                    dst4[1] = src[1];
                } else {
                    threadgroup bfloat* dst = As + a_row * A_STRIDE + a_col;
                    for (uint j = 0; j < 8; ++j) {
                        dst[j] = (gm < p.M && gk + j < K)
                            ? x[size_t(gm) * size_t(K) + gk + j]
                            : bfloat(0.0f);
                    }
                }
            }
        }

        // 2. Cooperatively dequantize B[64, 32] = 2048 bf16 (128 threads * 16 elems = 2 chunks of 8).
        {
            uint b_row = tid >> 1;          // 0..63
            uint b_col0 = (tid & 1) * 16;   // 0 or 16
            uint gn = n_block + b_row;
            threadgroup bfloat4* dst4 =
                reinterpret_cast<threadgroup bfloat4*>(Bs + b_row * B_STRIDE + b_col0);
            if (gn < p.N) {
                const device uchar* wr = w_q + size_t(gn) * row_stride_bytes;
                const device bfloat* sr = scales + size_t(gn) * size_t(n_groups);
                const device bfloat* br = biases + size_t(gn) * size_t(n_groups);
                uint g_idx = (k_base + b_col0) / G;
                float sc = float(sr[g_idx]);
                float bi = float(br[g_idx]);
                #pragma clang loop unroll(full)
                for (uint ch = 0; ch < 2; ++ch) {
                    uint gk = k_base + b_col0 + ch * 8;
                    if (gk < K) {
                        float q[8];
                        load_8_weights<BITS>(wr, gk, q);
                        dst4[ch * 2] = bfloat4(
                            bfloat(fma(q[0], sc, bi)),
                            bfloat(fma(q[1], sc, bi)),
                            bfloat(fma(q[2], sc, bi)),
                            bfloat(fma(q[3], sc, bi))
                        );
                        dst4[ch * 2 + 1] = bfloat4(
                            bfloat(fma(q[4], sc, bi)),
                            bfloat(fma(q[5], sc, bi)),
                            bfloat(fma(q[6], sc, bi)),
                            bfloat(fma(q[7], sc, bi))
                        );
                    } else {
                        dst4[ch * 2] = bfloat4(bfloat(0.0f));
                        dst4[ch * 2 + 1] = bfloat4(bfloat(0.0f));
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    dst4[j] = bfloat4(bfloat(0.0f));
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Execute 4 NAX matmul2d<16, 32, 16> steps per simdgroup (2 along K=32 x 2 along M=32).
#if __METAL_VERSION__ >= 400
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 16) {
            auto b_sub = TgBf16Tensor(
                Bs + sg_n * B_STRIDE + kk,
                dextents<int, 2>(16, 32),
                array<int, 2>{1, int(B_STRIDE)}
            );
            auto a_sub0 = TgBf16Tensor(
                As + sg_m * A_STRIDE + kk,
                dextents<int, 2>(16, 16),
                array<int, 2>{1, int(A_STRIDE)}
            );
            mm_op.run(a_sub0, b_sub, c0);
            auto a_sub1 = TgBf16Tensor(
                As + (sg_m + 16) * A_STRIDE + kk,
                dextents<int, 2>(16, 16),
                array<int, 2>{1, int(A_STRIDE)}
            );
            mm_op.run(a_sub1, b_sub, c1);
        }
#else
        uint bn_local = sg_n + lane;
        for (uint m = 0; m < 32; ++m) {
            float s = acc_fb[m];
            const threadgroup bfloat* ar = As + (sg_m + m) * A_STRIDE;
            const threadgroup bfloat* br = Bs + bn_local * B_STRIDE;
            for (uint kk = 0; kk < BK; ++kk) {
                s = fma(float(ar[kk]), float(br[kk]), s);
            }
            acc_fb[m] = s;
        }
#endif

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Direct register-to-global scatter with exact bounds (zero staging SRAM, zero extra barrier!).
#if __METAL_VERSION__ >= 400
    #pragma clang loop unroll(full)
    for (int i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto coord = c0.get_multidimensional_index(i);
            uint gn = n_block + sg_n + uint(coord[0]);
            uint gm0 = m_block + sg_m + uint(coord[1]);
            if (gm0 < p.M && gn < p.N) {
                y[size_t(gm0) * size_t(p.N) + gn] = bfloat(c0[i]);
            }
            uint gm1 = gm0 + 16;
            if (gm1 < p.M && gn < p.N) {
                y[size_t(gm1) * size_t(p.N) + gn] = bfloat(c1[i]);
            }
        }
    }
#else
    uint gn = n_block + sg_n + lane;
    if (gn < p.N) {
        for (uint m = 0; m < 32; ++m) {
            uint gm = m_block + sg_m + m;
            if (gm < p.M) {
                y[size_t(gm) * size_t(p.N) + gn] = bfloat(acc_fb[m]);
            }
        }
    }
#endif
}

#define DEFINE_QMM_NAX_KERNEL(BITS)                                                    \
    kernel void qmm_nax_##BITS##b(                                                     \
        const device bfloat* x [[buffer(0)]],                                          \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        threadgroup bfloat As[NAX_BM * NAX_A_STRIDE];                                  \
        threadgroup bfloat Bs[NAX_BN * NAX_B_STRIDE];                                  \
        qmm_nax_impl<BITS>(                                                            \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, As, Bs                   \
        );                                                                             \
    }

DEFINE_QMM_NAX_KERNEL(8)
DEFINE_QMM_NAX_KERNEL(6)
DEFINE_QMM_NAX_KERNEL(4)
DEFINE_QMM_NAX_KERNEL(3)
