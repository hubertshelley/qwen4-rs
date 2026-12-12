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

#endif  // QWEN4_COMMON_CUH
