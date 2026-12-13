#include "common.cuh"

// CUDA port of crates/metal-runtime/shaders/qmv_affine.metal: affine (MLX layout) quantized
// matrix-vector / small-M matrix-matrix products y = x @ dequant(W)^T, BITS in {3, 4, 6, 8},
// group size G in {64, 128}.
//
//   - qmv_affine_{8,6,4,3}b / qmv_narrow_{8,6,4,3}b: M == 1, NR = 4 / NR = 1 rows per warp.
//   - qmm_m{2,3,4}_{8,6,4,3}b:                     M fixed at compile time (2, 3, 4).
//   - qmm_small_m_{8,6,4,3}b:                      generic 5 <= M <= 8.
//     All of the above: dispatch_threads((32, grid_y, 1), (32, 4, 1)); thread_position_in_grid.y
//     is the global warp index, each lane covers 8 consecutive K elements per 256-wide K step.
//   - qmm_tiled_{8,6,4,3}b: M >= 9 prefill. Replaces the Apple-only NAX qmm_nax_* kernels with a
//     SIMT shared-memory tiled GEMM: dispatch_threadgroups((ceil(N/64), ceil(M/64), 1), (32, 4, 1)),
//     128 threads per 64x64 output tile, BK = 64.

namespace qmv_detail {

// Byte-identical to QuantParams in crates/metal-runtime/src/quant.rs (#[repr(C)] m, n, k, g).
struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G;  // group size (64 or 128)
};

// log2(G) for the power-of-two group size (Metal: ctz(p.G)).
__device__ __forceinline__ uint group_shift(uint g) { return static_cast<uint>(__ffs(static_cast<int>(g)) - 1); }

// Unpacks 8 quantized weights starting at k_idx (k_idx % 8 == 0). The load widths match the Metal
// kernel, so the same buffer alignment requirements apply.
template <int BITS> __device__ __forceinline__ void load_8_weights(const uchar* row_bytes, uint k_idx, float (&w)[8]);

template <> __device__ __forceinline__ void load_8_weights<8>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    // Metal reads two uchar4 (4-byte aligned): two little-endian 32-bit words.
    const uint* p = reinterpret_cast<const uint*>(row_bytes + k_idx);
    const uint a = p[0];
    const uint b = p[1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = static_cast<float>((a >> (8 * i)) & 0xFFu);
        w[i + 4] = static_cast<float>((b >> (8 * i)) & 0xFFu);
    }
}

template <> __device__ __forceinline__ void load_8_weights<4>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uint packed = *reinterpret_cast<const uint*>(row_bytes + (k_idx >> 1));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>((packed >> (4 * i)) & 0xFu);
    }
}

template <> __device__ __forceinline__ void load_8_weights<6>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const ushort* p16 = reinterpret_cast<const ushort*>(row_bytes + (k_idx >> 2) * 3);
    const uint w0 = static_cast<uint>(p16[0]);
    const uint w1 = static_cast<uint>(p16[1]);
    const uint w2 = static_cast<uint>(p16[2]);
    w[0] = static_cast<float>(w0 & 0x3Fu);
    w[1] = static_cast<float>((w0 >> 6) & 0x3Fu);
    w[2] = static_cast<float>(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = static_cast<float>((w1 >> 2) & 0x3Fu);
    w[4] = static_cast<float>((w1 >> 8) & 0x3Fu);
    w[5] = static_cast<float>(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = static_cast<float>((w2 >> 4) & 0x3Fu);
    w[7] = static_cast<float>((w2 >> 10) & 0x3Fu);
}

template <> __device__ __forceinline__ void load_8_weights<3>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uchar* p = row_bytes + (k_idx >> 3) * 3;
    const uint bits24 = static_cast<uint>(p[0]) | (static_cast<uint>(p[1]) << 8) | (static_cast<uint>(p[2]) << 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>((bits24 >> (3 * i)) & 0x7u);
    }
}

// Loads 8 consecutive bf16 activations as two 8-byte words (Metal: two bfloat4 loads).
__device__ __forceinline__ void load_x8(const bfloat* src, float (&xv)[8]) {
    const uint2* p = reinterpret_cast<const uint2*>(src);
    const uint2 lo = p[0];
    const uint2 hi = p[1];
    const uint words[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xv[2 * i] = q4_bf16_to_f32(static_cast<ushort>(words[i] & 0xFFFFu));
        xv[2 * i + 1] = q4_bf16_to_f32(static_cast<ushort>(words[i] >> 16));
    }
}

__device__ __forceinline__ float sum8(const float (&xv)[8]) {
    return ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
}

// 2-way ILP dot product (same association order as the Metal dot8_ilp).
__device__ __forceinline__ float dot8_ilp(const float (&w)[8], const float (&x)[8]) {
    const float d0 = fmaf(w[0], x[0], fmaf(w[2], x[2], fmaf(w[4], x[4], w[6] * x[6])));
    const float d1 = fmaf(w[1], x[1], fmaf(w[3], x[3], fmaf(w[5], x[5], w[7] * x[7])));
    return d0 + d1;
}

// Per-row base pointers into W, scales and biases (rows past N clamp to N - 1, never written).
template <int BITS> struct RowPtrs {
    const uchar* w;
    const bfloat* s;
    const bfloat* b;

    __device__ __forceinline__ void init(const uchar* w_q, const bfloat* scales, const bfloat* biases,
                                         const QuantParams& p, uint row, uint n_groups) {
        const size_t row_stride_bytes = (static_cast<size_t>(p.K) * static_cast<size_t>(BITS)) >> 3;
        const uint r = min(row, p.N - 1);
        w = w_q + static_cast<size_t>(r) * row_stride_bytes;
        s = scales + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
        b = biases + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
    }
};

// 1. M == 1 QMV and 2. compile-time small-M QMM (M = 2, 3, 4) ------------------------------------
//
// One warp owns NR consecutive output rows; every lane walks K in q4q chunks (16 bytes for 8/4-bit,
// 12 bytes for 6/3-bit) with U chunks in flight per row, so a warp keeps NR * U wide loads
// outstanding instead of one 8-byte load per K step. M activation rows share each weight load.

template <int BITS, uint M, uint NR>
__device__ __forceinline__ void qmv_rows_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                              const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                              bfloat* __restrict__ y, const QuantParams& p, uint lane, uint sg_id) {
    const uint row0 = sg_id * NR;
    // Warp-uniform exit: the whole warp shares sg_id, so the reductions below stay convergent.
    if (row0 >= p.N) {
        return;
    }
    const uint K = p.K;
    const uint g_shift = group_shift(p.G);

    q4q::Row rows[NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        rows[r] = q4q::row_of<BITS>(w_q, scales, biases, min(row0 + r, p.N - 1), K, g_shift);
    }
    q4q::XBf16 xs[M];
#pragma unroll
    for (uint m = 0; m < M; ++m) {
        xs[m] = q4q::XBf16{x + static_cast<size_t>(m) * static_cast<size_t>(K)};
    }
    float acc[NR][M];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            acc[r][m] = 0.0f;
        }
    }
    q4q::rows_dot_multi<BITS, q4q::DefaultCw<BITS>::value, NR, M, q4q::WarpUnroll<BITS, NR>::value, 32>(rows, xs, K, g_shift,
                                                                                              lane, acc);
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float total = q4q::subgroup_sum<32>(acc[r][m]);
            if (lane == 0 && (row0 + r) < p.N) {
                y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + row0 + r] = bfloat(total);
            }
        }
    }
}

template <int BITS, uint NR>
__device__ __forceinline__ void qmv_affine_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                                const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                                bfloat* __restrict__ y, const QuantParams& p, uint lane, uint sg_id) {
    qmv_rows_impl<BITS, 1, NR>(x, w_q, scales, biases, y, p, lane, sg_id);
}

// 1b. Split-K QMV/QMM for M = 1..4 tokens (LaunchTuning::qmv_split_k_warps): one output row per
// block, the block's W warps each covering K / W consecutive inputs (a whole number of quantization
// groups, checked by the launcher), combined through shared memory. Every token's sum runs in the
// same order for every M, so MTP verification (M > 1) reproduces single-token decode bit for bit.
// Launched with dispatch_threadgroups((N, 1, 1), (32, W, 1)), so every thread is inside the grid
// and reaches the barrier.
template <int BITS, uint M>
__device__ __forceinline__ void qmv_splitk_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                                const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                                bfloat* __restrict__ y, const QuantParams& p, uint row) {
    constexpr uint CW = q4q::DefaultCw<BITS>::value;
    __shared__ float partial[M][32];
    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint warps = simdgroups_per_threadgroup();
    const uint g_shift = group_shift(p.G);
    const uint k_len = p.K / warps;
    const uint k0 = warp * k_len;

    q4q::Row rows[1] = {q4q::row_of<BITS>(w_q, scales, biases, row, p.K, g_shift)};
    rows[0].w += (static_cast<size_t>(k0) * BITS) >> 3;
    rows[0].s += k0 >> g_shift;
    rows[0].b += k0 >> g_shift;
    q4q::XBf16 xs[M];
    float acc[1][M];
#pragma unroll
    for (uint m = 0; m < M; ++m) {
        xs[m] = q4q::XBf16{x + static_cast<size_t>(m) * static_cast<size_t>(p.K) + k0};
        acc[0][m] = 0.0f;
    }
    // With 2048+ blocks x 4 warps = 8192+ warps in flight, U = 1 minimizes register pressure and
    // loop overhead while keeping SMs saturated.
    q4q::rows_dot_multi<BITS, CW, 1, M, 1, 32>(rows, xs, k_len, g_shift, lane, acc);
#pragma unroll
    for (uint m = 0; m < M; ++m) {
        const float total = q4q::subgroup_sum<32>(acc[0][m]);
        if (lane == 0) {
            partial[m][warp] = total;
        }
    }
    threadgroup_barrier_all();
    if (warp == 0) {
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float sum = simd_sum(lane < warps ? partial[m][lane] : 0.0f);
            if (lane == 0) {
                y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + row] = bfloat(sum);
            }
        }
    }
}

template <int BITS, uint M_FIXED, uint NR>
__device__ __forceinline__ void qmm_fixed_m_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                                 const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                                 bfloat* __restrict__ y, const QuantParams& p, uint lane, uint sg_id) {
    qmv_rows_impl<BITS, M_FIXED, NR>(x, w_q, scales, biases, y, p, lane, sg_id);
}

// Generic 5 <= M <= 8 fallback (NR = 2).
template <int BITS>
__device__ __forceinline__ void qmm_small_m_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                                 const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                                 bfloat* __restrict__ y, const QuantParams& p, uint lane, uint sg_id) {
    constexpr uint NR = 2;
    const uint row0 = sg_id * NR;
    if (row0 >= p.N) {
        return;
    }
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint g_shift = group_shift(p.G);
    const uint n_groups = K >> g_shift;

    float acc[NR][8];
    RowPtrs<BITS> rows[NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < 8; ++m) {
            acc[r][m] = 0.0f;
        }
        rows[r].init(w_q, scales, biases, p, row0 + r, n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        const uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            const uint g_idx = k_idx >> g_shift;
            float wv[NR][8];
            float sc[NR];
            float bi[NR];
#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                load_8_weights<BITS>(rows[r].w, k_idx, wv[r]);
                sc[r] = rows[r].s[g_idx];
                bi[r] = rows[r].b[g_idx];
            }
            // Fully unrolled with a guard so acc stays in registers (M <= 8).
#pragma unroll
            for (uint m = 0; m < 8; ++m) {
                if (m < M) {
                    float xv[8];
                    load_x8(x + static_cast<size_t>(m) * static_cast<size_t>(K) + k_idx, xv);
                    const float xs = sum8(xv);
#pragma unroll
                    for (uint r = 0; r < NR; ++r) {
                        const float dot = dot8_ilp(wv[r], xv);
                        acc[r][m] = fmaf(dot, sc[r], fmaf(xs, bi[r], acc[r][m]));
                    }
                }
            }
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const uint row = row0 + r;
#pragma unroll
        for (uint m = 0; m < 8; ++m) {
            // M is warp-uniform, so the collective below is convergent.
            if (m < M) {
                const float total = simd_sum(acc[r][m]);
                if (lane == 0 && row < p.N) {
                    y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + row] = bfloat(total);
                }
            }
        }
    }
}

// 3. M >= 9 SIMT tiled QMM (portable replacement for the Apple NAX kernel) ----------------------
//
// Each 128-thread block computes a 64x64 tile of y. Per BK = 64 slice of K:
//   - W: thread t dequantizes 32 consecutive weights of tile row t / 2 (columns (t % 2) * 32 ..),
//     one scale/bias pair since G >= 64, rounded to bf16 like the Metal kernel's threadgroup tile.
//   - x: 64 rows x 64 bf16, loaded as 8-byte words (rows >= M are zero).
// Both tiles are stored k-major in shared memory as f32; each thread accumulates a 8 x 4
// micro-tile (rows tm + 8 i, columns tn + 16 j) in f32.

constexpr uint TILE_BM = 64;
constexpr uint TILE_BN = 64;
constexpr uint TILE_BK = 64;
constexpr uint TILE_THREADS = 128;
// Odd stride keeps the transposed shared-memory stores at most 2-way bank conflicted.
constexpr uint TILE_STRIDE = 65;
constexpr uint MICRO_M = TILE_BM / 8;  // 8 rows per thread
constexpr uint MICRO_N = TILE_BN / 16;  // 4 columns per thread

template <int BITS>
__device__ __forceinline__ void qmm_tiled_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                               const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                               bfloat* __restrict__ y, const QuantParams& p,
                                               uint3 tgid) {
    __shared__ float As[TILE_BK * TILE_STRIDE];  // As[k][m]
    __shared__ float Bs[TILE_BK * TILE_STRIDE];  // Bs[k][n]

    const uint tid = thread_index_in_threadgroup();  // 0..127
    const uint m_block = tgid.y * TILE_BM;
    const uint n_block = tgid.x * TILE_BN;
    const uint K = p.K;
    const uint g_shift = group_shift(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_stride_bytes = (static_cast<size_t>(K) * static_cast<size_t>(BITS)) >> 3;

    // W loader mapping (hoisted out of the K loop).
    const uint b_row = tid >> 1;
    const uint b_col0 = (tid & 1u) * 32;
    const uint gn_b = n_block + b_row;
    const bool b_valid = gn_b < p.N;
    const uchar* b_wr = b_valid ? w_q + static_cast<size_t>(gn_b) * row_stride_bytes : w_q;
    const bfloat* b_sr = b_valid ? scales + static_cast<size_t>(gn_b) * static_cast<size_t>(n_groups) : scales;
    const bfloat* b_br = b_valid ? biases + static_cast<size_t>(gn_b) * static_cast<size_t>(n_groups) : biases;

    // Compute mapping.
    const uint tn = tid & 15u;
    const uint tm = tid >> 4;

    float acc[MICRO_M][MICRO_N];
#pragma unroll
    for (uint i = 0; i < MICRO_M; ++i) {
#pragma unroll
        for (uint j = 0; j < MICRO_N; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (uint k_base = 0; k_base < K; k_base += TILE_BK) {
        // Dequantized W tile.
        const uint gk_b = k_base + b_col0;
        if (b_valid && gk_b < K) {
            const uint g_idx = gk_b >> g_shift;
            const float sc = b_sr[g_idx];
            const float bi = b_br[g_idx];
#pragma unroll
            for (uint c8 = 0; c8 < 32; c8 += 8) {
                float wv[8];
                load_8_weights<BITS>(b_wr, gk_b + c8, wv);
#pragma unroll
                for (uint e = 0; e < 8; ++e) {
                    Bs[(b_col0 + c8 + e) * TILE_STRIDE + b_row] = static_cast<float>(bfloat(fmaf(wv[e], sc, bi)));
                }
            }
        } else {
#pragma unroll
            for (uint c = 0; c < 32; ++c) {
                Bs[(b_col0 + c) * TILE_STRIDE + b_row] = 0.0f;
            }
        }

        // Activation tile: 64 rows x 16 words of 4 bf16, 8 words per thread.
#pragma unroll
        for (uint it = 0; it < (TILE_BM * TILE_BK / 4) / TILE_THREADS; ++it) {
            const uint e = tid + it * TILE_THREADS;
            const uint r = e >> 4;
            const uint c4 = (e & 15u) * 4;
            const uint gm = m_block + r;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gm < p.M && k_base + c4 < K) {
                const uint2 u = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(gm) * static_cast<size_t>(K) +
                                                                k_base + c4);
                v[0] = q4_bf16_to_f32(static_cast<ushort>(u.x & 0xFFFFu));
                v[1] = q4_bf16_to_f32(static_cast<ushort>(u.x >> 16));
                v[2] = q4_bf16_to_f32(static_cast<ushort>(u.y & 0xFFFFu));
                v[3] = q4_bf16_to_f32(static_cast<ushort>(u.y >> 16));
            }
#pragma unroll
            for (uint q = 0; q < 4; ++q) {
                As[(c4 + q) * TILE_STRIDE + r] = v[q];
            }
        }

        threadgroup_barrier_all();

#pragma unroll 8
        for (uint kk = 0; kk < TILE_BK; ++kk) {
            float a[MICRO_M];
            float b[MICRO_N];
#pragma unroll
            for (uint i = 0; i < MICRO_M; ++i) {
                a[i] = As[kk * TILE_STRIDE + tm + 8 * i];
            }
#pragma unroll
            for (uint j = 0; j < MICRO_N; ++j) {
                b[j] = Bs[kk * TILE_STRIDE + tn + 16 * j];
            }
#pragma unroll
            for (uint i = 0; i < MICRO_M; ++i) {
#pragma unroll
                for (uint j = 0; j < MICRO_N; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier_all();
    }

#pragma unroll
    for (uint i = 0; i < MICRO_M; ++i) {
        const uint gm = m_block + tm + 8 * i;
        if (gm < p.M) {
#pragma unroll
            for (uint j = 0; j < MICRO_N; ++j) {
                const uint gn = n_block + tn + 16 * j;
                if (gn < p.N) {
                    y[static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn] = bfloat(acc[i][j]);
                }
            }
        }
    }
}

}  // namespace qmv_detail

// Entry points ----------------------------------------------------------------------------------
// The warp-per-row kernels are launched with blockDim (32, 4, 1) and a Metal grid whose x extent
// is exactly 32, so a thread outside the grid always belongs to a whole out-of-grid warp: the
// early return is warp-uniform and no barrier is used.

#define QMV_AFFINE_ARGS                                                                                         \
    Q4_GRID_PARAM, const bfloat *__restrict__ x, const uchar *__restrict__ w_q, const bfloat *__restrict__ scales, \
        const bfloat *__restrict__ biases, bfloat *__restrict__ y, const qmv_detail::QuantParams p

#define QMV_AFFINE_WARP_KERNEL(NAME, ...)                                                    \
    Q4_KERNEL NAME(QMV_AFFINE_ARGS) {                                                        \
        if (!q4_in_grid(q4_threads_per_grid)) {                                              \
            return;                                                                          \
        }                                                                                    \
        __VA_ARGS__(x, w_q, scales, biases, y, p, thread_index_in_simdgroup(),               \
                    thread_position_in_grid().y);                                            \
    }

#define QMV_AFFINE_BOUNDED_KERNEL(NAME, ...)                                                 \
    Q4_KERNEL_BOUNDS(128, 8) NAME(QMV_AFFINE_ARGS) {                                         \
        if (!q4_in_grid(q4_threads_per_grid)) {                                              \
            return;                                                                          \
        }                                                                                    \
        __VA_ARGS__(x, w_q, scales, biases, y, p, thread_index_in_simdgroup(),               \
                    thread_position_in_grid().y);                                            \
    }

#define QMV_AFFINE_SPLITK_KERNEL(NAME, BITS, M)                                                    \
    Q4_KERNEL NAME(QMV_AFFINE_ARGS) {                                                              \
        qmv_detail::qmv_splitk_impl<BITS, M>(x, w_q, scales, biases, y, p,                         \
                                             threadgroup_position_in_grid().x);                    \
    }

#define QMV_AFFINE_DEFINE_KERNELS(BITS)                                                            \
    QMV_AFFINE_BOUNDED_KERNEL(qmv_affine_##BITS##b, qmv_detail::qmv_affine_impl<BITS, 4>)          \
    QMV_AFFINE_WARP_KERNEL(qmv_narrow_##BITS##b, qmv_detail::qmv_affine_impl<BITS, 1>)             \
    QMV_AFFINE_WARP_KERNEL(qmm_m2_##BITS##b, qmv_detail::qmm_fixed_m_impl<BITS, 2, 4>)             \
    QMV_AFFINE_WARP_KERNEL(qmm_m3_##BITS##b, qmv_detail::qmm_fixed_m_impl<BITS, 3, 4>)             \
    QMV_AFFINE_WARP_KERNEL(qmm_m4_##BITS##b, qmv_detail::qmm_fixed_m_impl<BITS, 4, 2>)             \
    QMV_AFFINE_WARP_KERNEL(qmm_small_m_##BITS##b, qmv_detail::qmm_small_m_impl<BITS>)              \
    /* dispatch_threadgroups launches: every thread is inside the Metal grid. */                   \
    QMV_AFFINE_SPLITK_KERNEL(qmv_splitk_##BITS##b, BITS, 1)                                        \
    QMV_AFFINE_SPLITK_KERNEL(qmm_splitk_m2_##BITS##b, BITS, 2)                                     \
    QMV_AFFINE_SPLITK_KERNEL(qmm_splitk_m3_##BITS##b, BITS, 3)                                     \
    QMV_AFFINE_SPLITK_KERNEL(qmm_splitk_m4_##BITS##b, BITS, 4)                                     \
    Q4_KERNEL qmm_tiled_##BITS##b(QMV_AFFINE_ARGS) {                                               \
        qmv_detail::qmm_tiled_impl<BITS>(x, w_q, scales, biases, y, p,                             \
                                         threadgroup_position_in_grid());                         \
    }

QMV_AFFINE_DEFINE_KERNELS(8)
QMV_AFFINE_DEFINE_KERNELS(6)
QMV_AFFINE_DEFINE_KERNELS(4)
QMV_AFFINE_DEFINE_KERNELS(3)

#undef QMV_AFFINE_DEFINE_KERNELS
#undef QMV_AFFINE_SPLITK_KERNEL
#undef QMV_AFFINE_BOUNDED_KERNEL
#undef QMV_AFFINE_WARP_KERNEL
#undef QMV_AFFINE_ARGS
