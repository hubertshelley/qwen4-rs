// Shared CUDA prelude for the qwen4-rs kernels (clade:DES-439 §8).
//
// The CUDA kernels are line-by-line ports of crates/metal-runtime/shaders/*.metal, so this
// header provides the subset of the Metal Shading Language vocabulary they use: bf16/f16
// storage types with implicit float conversion, SIMD-group (warp) collectives, threadgroup
// position helpers, and the launch ABI shared with crates/backend-cuda/src/batch.rs.
//
// Launch ABI: every kernel's FIRST parameter is Q4_GRID_PARAM, which expands to two uint3
// parameters: q4_threads_per_grid (the exact Metal threads-per-grid, which matters for
// dispatch_threads launches whose last blocks are only partially inside the grid) and
// q4_block_offset (CUDA caps gridDim.y/z at 65535, so the launcher splits larger Metal grids into
// several launches and passes each launch's first block). They are followed by the Metal
// [[buffer(i)]] arguments in index order: device buffers as pointers, set_bytes uniforms by value.
//
// The grid-position helpers below are macros reading q4_block_offset / q4_threads_per_grid, so
// call them in the kernel body (like Metal attributes) and pass the values to helper functions;
// never read blockIdx directly.
//
// The loader concatenates this header with every kernel file into one NVRTC translation unit,
// so file-local helpers live in a per-file namespace and file-local macros are #undef'd.
#ifndef QWEN4_COMMON_CUH
#define QWEN4_COMMON_CUH

typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;

#define Q4_GRID_PARAM const uint3 q4_threads_per_grid, const uint3 q4_block_offset
#define Q4_KERNEL extern "C" __global__ void

// NVRTC compiles without host headers, so <cmath>'s INFINITY is not available.
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

// Scalar storage types ------------------------------------------------------------------------

__device__ __forceinline__ float q4_bf16_to_f32(ushort bits) {
    return __uint_as_float(static_cast<uint>(bits) << 16);
}

// Round-to-nearest-even, NaN-preserving (matches Metal's float -> bfloat conversion).
__device__ __forceinline__ ushort q4_f32_to_bf16(float f) {
    uint u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<ushort>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<ushort>(u >> 16);
}

__device__ __forceinline__ float q4_f16_to_f32(ushort bits) {
    float f;
    asm("{ .reg .b16 h; mov.b16 h, %1; cvt.f32.f16 %0, h; }" : "=f"(f) : "h"(bits));
    return f;
}

__device__ __forceinline__ ushort q4_f32_to_f16(float f) {
    ushort bits;
    asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(bits) : "f"(f));
    return bits;
}

// Metal bfloat: 16-bit storage, arithmetic in f32 through the implicit conversions.
struct bfloat {
    ushort bits;
    bfloat() = default;
    __device__ __forceinline__ bfloat(float f) : bits(q4_f32_to_bf16(f)) {}
    __device__ __forceinline__ operator float() const { return q4_bf16_to_f32(bits); }
};

// Metal half: 16-bit IEEE storage, arithmetic in f32 through the implicit conversions.
struct half {
    ushort bits;
    half() = default;
    __device__ __forceinline__ half(float f) : bits(q4_f32_to_f16(f)) {}
    __device__ __forceinline__ operator float() const { return q4_f16_to_f32(bits); }
};

// Thread / threadgroup positions (Metal attribute equivalents) --------------------------------

namespace q4_detail {
__device__ __forceinline__ uint3 block_position(const uint3 offset) {
    return make_uint3(offset.x + blockIdx.x, offset.y + blockIdx.y, offset.z + blockIdx.z);
}
__device__ __forceinline__ uint3 grid_position(const uint3 offset) {
    const uint3 b = block_position(offset);
    return make_uint3(b.x * blockDim.x + threadIdx.x, b.y * blockDim.y + threadIdx.y,
                      b.z * blockDim.z + threadIdx.z);
}
__device__ __forceinline__ uint3 group_count(const uint3 threads) {
    return make_uint3((threads.x + blockDim.x - 1u) / blockDim.x, (threads.y + blockDim.y - 1u) / blockDim.y,
                      (threads.z + blockDim.z - 1u) / blockDim.z);
}
__device__ __forceinline__ bool in_grid(const uint3 offset, const uint3 threads) {
    const uint3 p = grid_position(offset);
    return p.x < threads.x && p.y < threads.y && p.z < threads.z;
}
}  // namespace q4_detail

// Metal [[thread_position_in_grid]], [[threadgroup_position_in_grid]], [[threadgroups_per_grid]]
// and [[threads_per_grid]]; valid inside a Q4_KERNEL body.
#define thread_position_in_grid() q4_detail::grid_position(q4_block_offset)
#define threadgroup_position_in_grid() q4_detail::block_position(q4_block_offset)
#define threadgroups_per_grid() q4_detail::group_count(q4_threads_per_grid)
#define threads_per_grid() (q4_threads_per_grid)
// True when this thread lies inside the exact Metal grid (always true for dispatch_threadgroups).
#define q4_in_grid(grid) q4_detail::in_grid(q4_block_offset, (grid))

__device__ __forceinline__ uint3 thread_position_in_threadgroup() {
    return make_uint3(threadIdx.x, threadIdx.y, threadIdx.z);
}
__device__ __forceinline__ uint3 threads_per_threadgroup() {
    return make_uint3(blockDim.x, blockDim.y, blockDim.z);
}
__device__ __forceinline__ uint thread_index_in_threadgroup() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}
__device__ __forceinline__ uint thread_index_in_simdgroup() { return thread_index_in_threadgroup() & 31u; }
__device__ __forceinline__ uint simdgroup_index_in_threadgroup() { return thread_index_in_threadgroup() >> 5; }
__device__ __forceinline__ uint simdgroups_per_threadgroup() {
    return (blockDim.x * blockDim.y * blockDim.z + 31u) >> 5;
}

#define threadgroup_barrier_all() __syncthreads()
#define simdgroup_barrier_all() __syncwarp()

// SIMD-group (warp) collectives ---------------------------------------------------------------
// All 32 lanes of the warp must execute them, exactly like Metal's simd_* functions require every
// active lane: keep lanes alive with an "active" flag instead of returning early before a
// collective or a barrier.

#define Q4_FULL_MASK 0xffffffffu

template <typename T> __device__ __forceinline__ T simd_shuffle(T v, uint lane) {
    return __shfl_sync(Q4_FULL_MASK, v, static_cast<int>(lane));
}
template <typename T> __device__ __forceinline__ T simd_broadcast(T v, uint lane) {
    return __shfl_sync(Q4_FULL_MASK, v, static_cast<int>(lane));
}
template <typename T> __device__ __forceinline__ T simd_broadcast_first(T v) {
    return __shfl_sync(Q4_FULL_MASK, v, 0);
}
template <typename T> __device__ __forceinline__ T simd_shuffle_xor(T v, uint mask) {
    return __shfl_xor_sync(Q4_FULL_MASK, v, static_cast<int>(mask));
}
template <typename T> __device__ __forceinline__ T simd_shuffle_down(T v, uint delta) {
    return __shfl_down_sync(Q4_FULL_MASK, v, delta);
}
template <typename T> __device__ __forceinline__ T simd_shuffle_up(T v, uint delta) {
    return __shfl_up_sync(Q4_FULL_MASK, v, delta);
}
template <typename T> __device__ __forceinline__ T simd_sum(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(Q4_FULL_MASK, v, o);
    return v;
}
template <typename T> __device__ __forceinline__ T simd_max(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const T other = __shfl_xor_sync(Q4_FULL_MASK, v, o);
        v = other > v ? other : v;
    }
    return v;
}
template <typename T> __device__ __forceinline__ T simd_min(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const T other = __shfl_xor_sync(Q4_FULL_MASK, v, o);
        v = other < v ? other : v;
    }
    return v;
}
template <typename T> __device__ __forceinline__ T simd_prefix_inclusive_sum(T v) {
    const uint lane = thread_index_in_simdgroup();
#pragma unroll
    for (uint o = 1; o < 32; o <<= 1) {
        const T other = __shfl_up_sync(Q4_FULL_MASK, v, o);
        if (lane >= o) v += other;
    }
    return v;
}
template <typename T> __device__ __forceinline__ T simd_prefix_exclusive_sum(T v) {
    return simd_prefix_inclusive_sum(v) - v;
}
__device__ __forceinline__ uint simd_ballot(bool p) { return __ballot_sync(Q4_FULL_MASK, p); }
__device__ __forceinline__ bool simd_any(bool p) { return __any_sync(Q4_FULL_MASK, p) != 0; }
__device__ __forceinline__ bool simd_all(bool p) { return __all_sync(Q4_FULL_MASK, p) != 0; }

// Small math helpers shared by several kernel families ----------------------------------------

__device__ __forceinline__ float q4_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Affine-quantized (MLX layout) row dot products ---------------------------------------------
//
// Decode is a long chain of small matrix-vector products, so the kernels are bound by memory
// latency rather than bandwidth unless every lane keeps several wide loads in flight. These
// primitives give each lane a run of CW consecutive weights per step (a "chunk": 8, 12 or 16
// bytes), unroll U steps into straight-line code with masked tails (so the compiler can issue
// every load of a step up front), and let one warp split into 32 / LPR sub-groups that each own
// different rows (short rows such as K = 256 then still use the whole warp).
//
// Packing: weights are a little-endian bit stream, BITS bits each (MLX affine layout). A chunk
// starts at a multiple of CW weights, so it never straddles a quantization group (G is 64 or
// 128) and needs exactly one scale and one bias.
namespace q4q {

template <int BITS, uint CW> struct ChunkSpec {
    static constexpr uint BYTES = CW * BITS / 8;
    static_assert(BYTES == 8 || BYTES == 12 || BYTES == 16, "chunk must be 8, 12 or 16 bytes");
};

// Up to 16 raw bytes of one chunk; w[3] is zero for 12-byte chunks so 6/3-bit extraction can
// read one word past the last field.
struct Raw {
    uint w[4];
};

__device__ __forceinline__ uint ldg_u32(const uchar* p) { return __ldg(reinterpret_cast<const uint*>(p)); }

// Loads one chunk. 16- and 8-byte chunks use one vector load when the address allows it and fall
// back to 4-byte loads otherwise (rows are always 4-byte aligned: K is a multiple of 64).
template <int BITS, uint CW> __device__ __forceinline__ Raw load_raw(const uchar* p) {
    constexpr uint BYTES = ChunkSpec<BITS, CW>::BYTES;
    Raw r;
    const size_t addr = reinterpret_cast<size_t>(p);
    if constexpr (BYTES == 16) {
        if ((addr & 15u) == 0) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
            r.w[0] = v.x; r.w[1] = v.y; r.w[2] = v.z; r.w[3] = v.w;
        } else {
            r.w[0] = ldg_u32(p); r.w[1] = ldg_u32(p + 4); r.w[2] = ldg_u32(p + 8); r.w[3] = ldg_u32(p + 12);
        }
    } else if constexpr (BYTES == 8) {
        if ((addr & 7u) == 0) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
            r.w[0] = v.x; r.w[1] = v.y;
        } else {
            r.w[0] = ldg_u32(p); r.w[1] = ldg_u32(p + 4);
        }
        r.w[2] = 0u; r.w[3] = 0u;
    } else {
        r.w[0] = ldg_u32(p); r.w[1] = ldg_u32(p + 4); r.w[2] = ldg_u32(p + 8); r.w[3] = 0u;
    }
    return r;
}

// Integer weight i of a chunk.
template <int BITS> __device__ __forceinline__ float weight_at(const Raw& r, uint i) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if constexpr (BITS == 8 || BITS == 4) {
        constexpr uint PER_WORD = 32 / BITS;
        return static_cast<float>((r.w[i / PER_WORD] >> (BITS * (i % PER_WORD))) & MASK);
    } else {
        const uint bit = BITS * i;
        return static_cast<float>(__funnelshift_r(r.w[bit >> 5], r.w[(bit >> 5) + 1], bit & 31u) & MASK);
    }
}

// sum_i q_i * x_i over the chunk's integer weights, with four independent accumulators.
template <int BITS, uint CW> __device__ __forceinline__ float dot_raw(const Raw& r, const float (&x)[CW]) {
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint i = 0; i < CW; ++i) {
        a[i & 3u] = fmaf(weight_at<BITS>(r, i), x[i], a[i & 3u]);
    }
    return (a[0] + a[1]) + (a[2] + a[3]);
}

__device__ __forceinline__ float ldg_bf16(const bfloat* p) {
    return q4_bf16_to_f32(__ldg(reinterpret_cast<const ushort*>(p)));
}

// Activation source reading CW bf16 values and their sum: 16-byte loads when the address allows it
// (chunk offsets are multiples of 16 elements, so only the base pointer decides), 8-byte loads
// otherwise.
struct XBf16 {
    const bfloat* p;
    template <uint CW> __device__ __forceinline__ float load(uint k, float (&x)[CW]) const {
        static_assert(CW % 8 == 0, "chunk width must be a multiple of 8");
        uint w[CW / 2];
        if ((reinterpret_cast<size_t>(p) & 15u) == 0) {
            const uint4* q = reinterpret_cast<const uint4*>(p + k);
#pragma unroll
            for (uint j = 0; j < CW / 8; ++j) {
                const uint4 v = q[j];
                w[4 * j] = v.x;
                w[4 * j + 1] = v.y;
                w[4 * j + 2] = v.z;
                w[4 * j + 3] = v.w;
            }
        } else {
            const uint2* q = reinterpret_cast<const uint2*>(p + k);
#pragma unroll
            for (uint j = 0; j < CW / 4; ++j) {
                const uint2 v = q[j];
                w[2 * j] = v.x;
                w[2 * j + 1] = v.y;
            }
        }
        float s = 0.0f;
#pragma unroll
        for (uint j = 0; j < CW / 2; ++j) {
            x[2 * j] = __uint_as_float(w[j] << 16);
            x[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        }
#pragma unroll
        for (uint j = 0; j < CW; ++j) s += x[j];
        return s;
    }
};

// Activation source over a 16-byte aligned f32 array (typically a transformed activation staged in
// shared memory), read as float4 vectors; chunk offsets are multiples of 4.
struct XF32 {
    const float* p;
    template <uint CW> __device__ __forceinline__ float load(uint k, float (&x)[CW]) const {
        static_assert(CW % 4 == 0, "chunk width must be a multiple of 4");
        const float4* q = reinterpret_cast<const float4*>(p + k);
        float s = 0.0f;
#pragma unroll
        for (uint j = 0; j < CW / 4; ++j) {
            const float4 v = q[j];
            x[4 * j] = v.x;
            x[4 * j + 1] = v.y;
            x[4 * j + 2] = v.z;
            x[4 * j + 3] = v.w;
        }
#pragma unroll
        for (uint j = 0; j < CW; ++j) s += x[j];
        return s;
    }
};

// One quantized row as seen by a lane: weight bytes, scales and biases of the row.
struct Row {
    const uchar* w;
    const bfloat* s;
    const bfloat* b;
};

// Builds the Row for row index `row` of a [rows, K] quantized matrix.
template <int BITS> __device__ __forceinline__ Row row_of(const uchar* w_q, const bfloat* scales, const bfloat* biases,
                                                          size_t row, uint K, uint g_shift) {
    const size_t n_groups = static_cast<size_t>(K >> g_shift);
    return Row{w_q + row * ((static_cast<size_t>(K) * BITS) >> 3), scales + row * n_groups, biases + row * n_groups};
}

// Per-lane partial dot products of NR rows with M activation vectors (M > 1 shares each weight
// load between tokens: MTP verify, small-M products): acc[r][m] += the terms of row r . x[m] owned
// by this lane (sub-lane `sl` of an LPR-lane sub-group). Reduce with subgroup_sum<LPR>.
//
// Each step first issues the weight, scale and bias loads of all U chunks, then reads the
// activations (cache-resident: every warp shares them) and computes, so a warp keeps NR * U
// independent DRAM loads in flight instead of exposing their latency chunk by chunk.
template <int BITS, uint CW, uint NR, uint M, uint U, uint LPR, class X>
__device__ __forceinline__ void rows_dot_multi(const Row (&rows)[NR], const X (&x)[M], uint K, uint g_shift, uint sl,
                                               float (&acc)[NR][M]) {
    constexpr uint STEP = LPR * CW;
    for (uint kb = 0; kb < K; kb += STEP * U) {
        Raw raw[U][NR];
        float sc[U][NR];
        float bi[U][NR];
        uint kk[U];
        bool valid[U];
#pragma unroll
        for (uint u = 0; u < U; ++u) {
            const uint k = kb + u * STEP + sl * CW;
            valid[u] = k < K;
            kk[u] = valid[u] ? k : 0u;  // in-bounds and branch-free; masked below
            const uint g = kk[u] >> g_shift;
            const size_t byte = (static_cast<size_t>(kk[u]) * BITS) >> 3;
#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                raw[u][r] = load_raw<BITS, CW>(rows[r].w + byte);
                sc[u][r] = ldg_bf16(rows[r].s + g);
                bi[u][r] = ldg_bf16(rows[r].b + g);
            }
        }
#pragma unroll
        for (uint u = 0; u < U; ++u) {
#pragma unroll
            for (uint m = 0; m < M; ++m) {
                float xv[CW];
                const float xs = x[m].template load<CW>(kk[u], xv);
#pragma unroll
                for (uint r = 0; r < NR; ++r) {
                    const float c = fmaf(dot_raw<BITS, CW>(raw[u][r], xv), sc[u][r], xs * bi[u][r]);
                    acc[r][m] += valid[u] ? c : 0.0f;
                }
            }
        }
    }
}

// rows_dot_multi for a single activation vector: acc[r] += row r . x over this lane's terms.
template <int BITS, uint CW, uint NR, uint U, uint LPR, class X>
__device__ __forceinline__ void rows_dot(const Row (&rows)[NR], const X& x, uint K, uint g_shift, uint sl, float (&acc)[NR]) {
    const X xs[1] = {x};
    float a[NR][1];
#pragma unroll
    for (uint r = 0; r < NR; ++r) a[r][0] = acc[r];
    rows_dot_multi<BITS, CW, NR, 1, U, LPR>(rows, xs, K, g_shift, sl, a);
#pragma unroll
    for (uint r = 0; r < NR; ++r) acc[r] = a[r][0];
}

// Sum over the LPR lanes of an aligned sub-group (all 32 lanes must participate).
template <uint LPR> __device__ __forceinline__ float subgroup_sum(float v) {
#pragma unroll
    for (uint o = LPR / 2; o > 0; o >>= 1) {
        v += __shfl_xor_sync(Q4_FULL_MASK, v, o);
    }
    return v;
}

// Default chunk width per bit width: 16 bytes for 8/4-bit, 12 bytes for 6/3-bit.
template <int BITS> struct DefaultCw {
    static constexpr uint value = (BITS == 8 || BITS == 6) ? 16u : 32u;
};

// Chunks per row a full warp keeps in flight: enough to cover a 2048-wide row in one pass, capped
// so a lane holds at most 8 outstanding chunk loads across its ROWS rows (register budget).
template <int BITS, uint ROWS> struct WarpUnroll {
    static constexpr uint cover = 2048u / (32u * DefaultCw<BITS>::value);
    static constexpr uint cap = ROWS >= 8u ? 1u : 8u / ROWS;
    static constexpr uint value = cover < cap ? cover : cap;
};

}  // namespace q4q

#endif  // QWEN4_COMMON_CUH
