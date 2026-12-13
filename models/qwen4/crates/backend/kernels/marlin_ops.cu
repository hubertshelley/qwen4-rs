#include "common.cuh"

// SM80+ Marlin-style 3-Stage cp.async Register-Direct Quantized Tensor Core Kernels (4-bit & 8-bit):
//
// 1. GPU-side load-time weight repacking (~50 ms total for 35B on A100, zero extra VRAM):
//    - marlin_repack_{4,8}b:         [N, K] MLX affine -> [ceil(N/16), K/64, 32 lanes] MMA-order tiles
//    - marlin_repack_gate_up_{4,8}b: paired (gate[E,I,K], up[E,I,K]) -> [E, I/8, K/64, 32 lanes]
//                                    where n0=gate[8] and n1=up[8] live in the SAME uint4 load!
// 2. Dense 3-Stage cp.async Marlin GEMM (handles M=1..512 with deterministic Split-K):
//    - qmm_marlin{16,32}_{4,8}b:        BN=64, BK=64, 3-stage cp.async on A + compressed W + SB
//    - qmm_marlin_swiglu{16,32}_{4,8}b: fused shared_gate_up + SwiGLU (eliminates 40 swiglu launches)
// 3. Fused HC Up + Post-Mix + Inject Marlin:
//    - hc_up_post_mix_marlin{16,32}_{4,8}b: 128 blocks (4 warps = 4 HC streams), single-pass sA +
//                                           3-stage cp.async compressed W
// 4. Dynamic Non-Empty Task Queue + Persistent 2-Warp Fine-Grained Marlin MoE:
//    - moe_build_marlin_tasks_native:    bucket-sort + flat BM=16 non-empty task queue
//    - moe_marlin_gate_up_swiglu_4b:     persistent 864-CTA 2-warp loop, BN_OUT=16, 3-stage cp.async
//    - moe_marlin_down_4b:               persistent 864-CTA 2-warp loop, BN=32, 3-stage cp.async

namespace marlin_detail {

struct MarlinRepackParams {
    uint N;
    uint K;
    uint G;
    uint E;
};

struct MarlinGemmParams {
    uint M;
    uint N;
    uint K;
    uint split_k;
};

struct MarlinHcUpParams {
    uint S;
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint emit_inject;
};

struct MarlinMoeParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint grid_x;
};

__device__ __forceinline__ uint ctz_u32(uint x) {
    return x == 0u ? 32u : static_cast<uint>(__ffs(static_cast<int>(x)) - 1);
}

__device__ __forceinline__ uint swizzle_c4(uint row, uint c4) {
    return (row << 2) | (c4 ^ (row & 3u));
}

__device__ __forceinline__ uint read_nibble_mlx(const uchar* row_w, uint k) {
    const uchar bv = row_w[k >> 1];
    return (k & 1u) ? static_cast<uint>(bv >> 4) : static_cast<uint>(bv & 0xFu);
}

__device__ __forceinline__ uint pack_4_nibbles_row(const uchar* row_w, uint k_off, uint tid4) {
    const uint k0 = k_off + tid4 * 2u;
    const uint k8 = k0 + 8u;
    const uint v0 = read_nibble_mlx(row_w, k0);
    const uint v1 = read_nibble_mlx(row_w, k0 + 1u);
    const uint v2 = read_nibble_mlx(row_w, k8);
    const uint v3 = read_nibble_mlx(row_w, k8 + 1u);
    return v0 | (v1 << 4) | (v2 << 8) | (v3 << 12);
}

__device__ __forceinline__ uint pack_4_bytes_row(const uchar* row_w, uint k_off, uint tid4) {
    const uint k0 = k_off + tid4 * 2u;
    const uint k8 = k0 + 8u;
    const uint v0 = static_cast<uint>(row_w[k0]);
    const uint v1 = static_cast<uint>(row_w[k0 + 1u]);
    const uint v2 = static_cast<uint>(row_w[k8]);
    const uint v3 = static_cast<uint>(row_w[k8 + 1u]);
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

// -----------------------------------------------------------------------------------------------
// 1. GPU-side Repack Kernels (1 warp = 32 lanes per (n_tile=16, k_tile=64) tile)
// -----------------------------------------------------------------------------------------------

__device__ __forceinline__ void repack_4b_tile(
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint n_tile,
    uint k_tile,
    uint e,
    uint N,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint n_tiles = (N + 15u) >> 4;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = static_cast<size_t>(K) >> 1;
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + static_cast<size_t>(n_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r0 = n_tile * 16u + gid;
    const uint r1 = r0 + 8u;
    const uchar* w0 = (r0 < N) ? (w_q + (e_row_base + static_cast<size_t>(r0)) * row_bytes) : nullptr;
    const uchar* w1 = (r1 < N) ? (w_q + (e_row_base + static_cast<size_t>(r1)) * row_bytes) : nullptr;

    uint words[4];
    const uint k_base = k_tile * 64u;
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u;
        const uint lo = (w0 != nullptr) ? pack_4_nibbles_row(w0, k_off, tid4) : 0u;
        const uint hi = (w1 != nullptr) ? pack_4_nibbles_row(w1, k_off, tid4) : 0u;
        words[ks] = lo | (hi << 16);
    }
    out_w[tile_idx * 32u + lane] = make_uint4(words[0], words[1], words[2], words[3]);

    if (lane < 16u) {
        const uint r = n_tile * 16u + lane;
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r < N) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r)) * static_cast<size_t>(n_groups) + g_idx;
            packed_sb = static_cast<uint>(scales[sb_off].bits) | (static_cast<uint>(biases[sb_off].bits) << 16);
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

__device__ __forceinline__ void repack_8b_tile(
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint n_tile,
    uint k_tile,
    uint e,
    uint N,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint n_tiles = (N + 15u) >> 4;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = static_cast<size_t>(K);
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + static_cast<size_t>(n_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r0 = n_tile * 16u + gid;
    const uint r1 = r0 + 8u;
    const uchar* w0 = (r0 < N) ? (w_q + (e_row_base + static_cast<size_t>(r0)) * row_bytes) : nullptr;
    const uchar* w1 = (r1 < N) ? (w_q + (e_row_base + static_cast<size_t>(r1)) * row_bytes) : nullptr;

    const uint k_base = k_tile * 64u;
    uint w_n0[4];
    uint w_n1[4];
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u;
        w_n0[ks] = (w0 != nullptr) ? pack_4_bytes_row(w0, k_off, tid4) : 0u;
        w_n1[ks] = (w1 != nullptr) ? pack_4_bytes_row(w1, k_off, tid4) : 0u;
    }
    out_w[(tile_idx * 2u + 0u) * 32u + lane] = make_uint4(w_n0[0], w_n1[0], w_n0[1], w_n1[1]);
    out_w[(tile_idx * 2u + 1u) * 32u + lane] = make_uint4(w_n0[2], w_n1[2], w_n0[3], w_n1[3]);

    if (lane < 16u) {
        const uint r = n_tile * 16u + lane;
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r < N) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r)) * static_cast<size_t>(n_groups) + g_idx;
            packed_sb = static_cast<uint>(scales[sb_off].bits) | (static_cast<uint>(biases[sb_off].bits) << 16);
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

__device__ __forceinline__ uint read_6b_mlx(const uchar* row_w, uint k) {
    const uint bit_off = k * 6u;
    const uint b_off = bit_off >> 3;
    const uint sh = bit_off & 7u;
    uint raw = static_cast<uint>(row_w[b_off]);
    if (sh > 2u) {
        raw |= static_cast<uint>(row_w[b_off + 1u]) << 8;
    }
    return (raw >> sh) & 0x3Fu;
}

__device__ __forceinline__ uint pack_4_6b_as_8b_row(const uchar* row_w, uint k_off, uint tid4) {
    const uint k0 = k_off + tid4 * 2u;
    const uint k8 = k0 + 8u;
    const uint v0 = read_6b_mlx(row_w, k0);
    const uint v1 = read_6b_mlx(row_w, k0 + 1u);
    const uint v2 = read_6b_mlx(row_w, k8);
    const uint v3 = read_6b_mlx(row_w, k8 + 1u);
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

__device__ __forceinline__ void repack_6b_to_8b_tile(
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint n_tile,
    uint k_tile,
    uint e,
    uint N,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint n_tiles = (N + 15u) >> 4;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (static_cast<size_t>(K) * 6u) >> 3;
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + static_cast<size_t>(n_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r0 = n_tile * 16u + gid;
    const uint r1 = r0 + 8u;
    const uchar* w0 = (r0 < N) ? (w_q + (e_row_base + static_cast<size_t>(r0)) * row_bytes) : nullptr;
    const uchar* w1 = (r1 < N) ? (w_q + (e_row_base + static_cast<size_t>(r1)) * row_bytes) : nullptr;

    const uint k_base = k_tile * 64u;
    uint w_n0[4];
    uint w_n1[4];
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u;
        w_n0[ks] = (w0 != nullptr) ? pack_4_6b_as_8b_row(w0, k_off, tid4) : 0u;
        w_n1[ks] = (w1 != nullptr) ? pack_4_6b_as_8b_row(w1, k_off, tid4) : 0u;
    }
    out_w[(tile_idx * 2u + 0u) * 32u + lane] = make_uint4(w_n0[0], w_n1[0], w_n0[1], w_n1[1]);
    out_w[(tile_idx * 2u + 1u) * 32u + lane] = make_uint4(w_n0[2], w_n1[2], w_n0[3], w_n1[3]);

    if (lane < 16u) {
        const uint r = n_tile * 16u + lane;
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r < N) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r)) * static_cast<size_t>(n_groups) + g_idx;
            packed_sb = static_cast<uint>(scales[sb_off].bits) | (static_cast<uint>(biases[sb_off].bits) << 16);
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

template <int BITS>
__device__ __forceinline__ void repack_gate_up_tile(
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint pair_tile,
    uint k_tile,
    uint e,
    uint I,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint pair_tiles = (I + 7u) >> 3;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (static_cast<size_t>(K) * static_cast<size_t>(BITS)) >> 3;
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(I);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(pair_tiles) + static_cast<size_t>(pair_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r = pair_tile * 8u + gid;
    const uchar* wg = (r < I) ? (gate_w + (e_row_base + static_cast<size_t>(r)) * row_bytes) : nullptr;
    const uchar* wu = (r < I) ? (up_w + (e_row_base + static_cast<size_t>(r)) * row_bytes) : nullptr;
    const uint k_base = k_tile * 64u;

    if constexpr (BITS == 4) {
        uint words[4];
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u;
            const uint lo = (wg != nullptr) ? pack_4_nibbles_row(wg, k_off, tid4) : 0u;
            const uint hi = (wu != nullptr) ? pack_4_nibbles_row(wu, k_off, tid4) : 0u;
            words[ks] = lo | (hi << 16);
        }
        out_w[tile_idx * 32u + lane] = make_uint4(words[0], words[1], words[2], words[3]);
    } else {
        uint w_g[4];
        uint w_u[4];
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u;
            w_g[ks] = (wg != nullptr) ? pack_4_bytes_row(wg, k_off, tid4) : 0u;
            w_u[ks] = (wu != nullptr) ? pack_4_bytes_row(wu, k_off, tid4) : 0u;
        }
        out_w[(tile_idx * 2u + 0u) * 32u + lane] = make_uint4(w_g[0], w_u[0], w_g[1], w_u[1]);
        out_w[(tile_idx * 2u + 1u) * 32u + lane] = make_uint4(w_g[2], w_u[2], w_g[3], w_u[3]);
    }

    if (lane < 16u) {
        const uint is_up = lane >> 3;
        const uint r_sb = pair_tile * 8u + (lane & 7u);
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r_sb < I) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r_sb)) * static_cast<size_t>(n_groups) + g_idx;
            if (is_up == 0u) {
                packed_sb = static_cast<uint>(gate_s[sb_off].bits) | (static_cast<uint>(gate_b[sb_off].bits) << 16);
            } else {
                packed_sb = static_cast<uint>(up_s[sb_off].bits) | (static_cast<uint>(up_b[sb_off].bits) << 16);
            }
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// -----------------------------------------------------------------------------------------------
// 2. SM80+ Register-Direct Dequantization & Compressed SMEM Staging Helpers
// -----------------------------------------------------------------------------------------------

__device__ __forceinline__ void dequant_4b_k16(
    uint w,
    float sc0,
    float bi0_adj,
    float sc1,
    float bi1_adj,
    uint (&b0)[2],
    uint (&b1)[2]
) {
    const float f00 = __uint_as_float(0x41800000u | ((w & 0x0000000Fu) << 19));
    const float f01 = __uint_as_float(0x41800000u | ((w & 0x000000F0u) << 15));
    const float f02 = __uint_as_float(0x41800000u | ((w & 0x00000F00u) << 11));
    const float f03 = __uint_as_float(0x41800000u | ((w & 0x0000F000u) << 7));
    const float f10 = __uint_as_float(0x41800000u | ((w & 0x000F0000u) << 3));
    const float f11 = __uint_as_float(0x41800000u | ((w & 0x00F00000u) >> 1));
    const float f12 = __uint_as_float(0x41800000u | ((w & 0x0F000000u) >> 5));
    const float f13 = __uint_as_float(0x41800000u | ((w & 0xF0000000u) >> 9));
    b0[0] = q4_f32x2_to_bf16x2(fmaf(f00, sc0, bi0_adj), fmaf(f01, sc0, bi0_adj));
    b0[1] = q4_f32x2_to_bf16x2(fmaf(f02, sc0, bi0_adj), fmaf(f03, sc0, bi0_adj));
    b1[0] = q4_f32x2_to_bf16x2(fmaf(f10, sc1, bi1_adj), fmaf(f11, sc1, bi1_adj));
    b1[1] = q4_f32x2_to_bf16x2(fmaf(f12, sc1, bi1_adj), fmaf(f13, sc1, bi1_adj));
}

__device__ __forceinline__ void dequant_8b_row_k16(uint w, float sc, float bi_adj, uint (&b)[2]) {
    const float f0 = __uint_as_float(0x43800000u | ((w & 0x000000FFu) << 15));
    const float f1 = __uint_as_float(0x43800000u | ((w & 0x0000FF00u) << 7));
    const float f2 = __uint_as_float(0x43800000u | ((w & 0x00FF0000u) >> 1));
    const float f3 = __uint_as_float(0x43800000u | ((w & 0xFF000000u) >> 9));
    b[0] = q4_f32x2_to_bf16x2(fmaf(f0, sc, bi_adj), fmaf(f1, sc, bi_adj));
    b[1] = q4_f32x2_to_bf16x2(fmaf(f2, sc, bi_adj), fmaf(f3, sc, bi_adj));
}

__device__ __forceinline__ float2 marlin_ldcg_f32x2(const float* p) {
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
    return v;
}

template <int BITS, bool USE_LDG = true>
__device__ __forceinline__ void marlin_dot_k64_1row(
    const bfloat* __restrict__ x_row,
    uint k_base,
    const uint4* w_tile,
    const uint* sb_tile,
    uint lane,
    float& acc0,
    float& acc1
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint sb0 = sb_tile[gid];
    const uint sb1 = sb_tile[8u + gid];
    const float sc0 = __uint_as_float(sb0 << 16);
    const float bi0 = __uint_as_float(sb0 & 0xffff0000u);
    const float sc1 = __uint_as_float(sb1 << 16);
    const float bi1 = __uint_as_float(sb1 & 0xffff0000u);

    auto load_x2 = [&](uint k_off) -> uint {
        const uint* p = reinterpret_cast<const uint*>(x_row + k_off);
        if constexpr (USE_LDG) {
            return __ldg(p);
        } else {
            return *p;
        }
    };

    float sum_x = 0.0f;
    float d0 = 0.0f;
    float d1 = 0.0f;
    if constexpr (BITS == 4) {
        const uint4 q = w_tile[lane];
        const uint qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u + tid4 * 2u;
            const uint xp0 = load_x2(k_off);
            const uint xp1 = load_x2(k_off + 8u);
            const float x0 = __uint_as_float(xp0 << 16);
            const float x1 = __uint_as_float(xp0 & 0xffff0000u);
            const float x2 = __uint_as_float(xp1 << 16);
            const float x3 = __uint_as_float(xp1 & 0xffff0000u);
            sum_x += (x0 + x1) + (x2 + x3);
            const uint w = qw[ks];
            const float f00 = __uint_as_float(0x41800000u | ((w & 0x0000000Fu) << 19));
            const float f01 = __uint_as_float(0x41800000u | ((w & 0x000000F0u) << 15));
            const float f02 = __uint_as_float(0x41800000u | ((w & 0x00000F00u) << 11));
            const float f03 = __uint_as_float(0x41800000u | ((w & 0x0000F000u) << 7));
            const float f10 = __uint_as_float(0x41800000u | ((w & 0x000F0000u) << 3));
            const float f11 = __uint_as_float(0x41800000u | ((w & 0x00F00000u) >> 1));
            const float f12 = __uint_as_float(0x41800000u | ((w & 0x0F000000u) >> 5));
            const float f13 = __uint_as_float(0x41800000u | ((w & 0xF0000000u) >> 9));
            d0 = fmaf(f00, x0, fmaf(f01, x1, fmaf(f02, x2, fmaf(f03, x3, d0))));
            d1 = fmaf(f10, x0, fmaf(f11, x1, fmaf(f12, x2, fmaf(f13, x3, d1))));
        }
        acc0 = fmaf(sc0, d0, fmaf(fmaf(-16.0f, sc0, bi0), sum_x, acc0));
        acc1 = fmaf(sc1, d1, fmaf(fmaf(-16.0f, sc1, bi1), sum_x, acc1));
    } else {
        const uint4 q0 = w_tile[lane];
        const uint4 q1 = w_tile[32u + lane];
        const uint q_n0[4] = {q0.x, q0.z, q1.x, q1.z};
        const uint q_n1[4] = {q0.y, q0.w, q1.y, q1.w};
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u + tid4 * 2u;
            const uint xp0 = load_x2(k_off);
            const uint xp1 = load_x2(k_off + 8u);
            const float x0 = __uint_as_float(xp0 << 16);
            const float x1 = __uint_as_float(xp0 & 0xffff0000u);
            const float x2 = __uint_as_float(xp1 << 16);
            const float x3 = __uint_as_float(xp1 & 0xffff0000u);
            sum_x += (x0 + x1) + (x2 + x3);
            const uint w0 = q_n0[ks];
            const uint w1 = q_n1[ks];
            const float f00 = __uint_as_float(0x43800000u | ((w0 & 0x000000FFu) << 15));
            const float f01 = __uint_as_float(0x43800000u | ((w0 & 0x0000FF00u) << 7));
            const float f02 = __uint_as_float(0x43800000u | ((w0 & 0x00FF0000u) >> 1));
            const float f03 = __uint_as_float(0x43800000u | ((w0 & 0xFF000000u) >> 9));
            const float f10 = __uint_as_float(0x43800000u | ((w1 & 0x000000FFu) << 15));
            const float f11 = __uint_as_float(0x43800000u | ((w1 & 0x0000FF00u) << 7));
            const float f12 = __uint_as_float(0x43800000u | ((w1 & 0x00FF0000u) >> 1));
            const float f13 = __uint_as_float(0x43800000u | ((w1 & 0xFF000000u) >> 9));
            d0 = fmaf(f00, x0, fmaf(f01, x1, fmaf(f02, x2, fmaf(f03, x3, d0))));
            d1 = fmaf(f10, x0, fmaf(f11, x1, fmaf(f12, x2, fmaf(f13, x3, d1))));
        }
        acc0 = fmaf(sc0, d0, fmaf(fmaf(-256.0f, sc0, bi0), sum_x, acc0));
        acc1 = fmaf(sc1, d1, fmaf(fmaf(-256.0f, sc1, bi1), sum_x, acc1));
    }
}

template <int BITS, bool USE_LDG = true>
__device__ __forceinline__ void marlin_dot_k64_2row(
    const bfloat* __restrict__ x_row0,
    const bfloat* __restrict__ x_row1,
    uint k_base,
    const uint4* w_tile,
    const uint* sb_tile,
    uint lane,
    float& a00,
    float& a01,
    float& a10,
    float& a11
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint sb0 = sb_tile[gid];
    const uint sb1 = sb_tile[8u + gid];
    const float sc0 = __uint_as_float(sb0 << 16);
    const float bi0 = __uint_as_float(sb0 & 0xffff0000u);
    const float sc1 = __uint_as_float(sb1 << 16);
    const float bi1 = __uint_as_float(sb1 & 0xffff0000u);

    auto load_x2 = [](const bfloat* row, uint k_off) -> uint {
        const uint* p = reinterpret_cast<const uint*>(row + k_off);
        if constexpr (USE_LDG) {
            return __ldg(p);
        } else {
            return *p;
        }
    };

    float sx0 = 0.0f, sx1 = 0.0f;
    float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
    if constexpr (BITS == 4) {
        const uint4 q = w_tile[lane];
        const uint qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u + tid4 * 2u;
            const uint p00 = load_x2(x_row0, k_off);
            const uint p01 = load_x2(x_row0, k_off + 8u);
            const float x00 = __uint_as_float(p00 << 16);
            const float x01 = __uint_as_float(p00 & 0xffff0000u);
            const float x02 = __uint_as_float(p01 << 16);
            const float x03 = __uint_as_float(p01 & 0xffff0000u);
            sx0 += (x00 + x01) + (x02 + x03);

            const uint p10 = load_x2(x_row1, k_off);
            const uint p11 = load_x2(x_row1, k_off + 8u);
            const float x10 = __uint_as_float(p10 << 16);
            const float x11 = __uint_as_float(p10 & 0xffff0000u);
            const float x12 = __uint_as_float(p11 << 16);
            const float x13 = __uint_as_float(p11 & 0xffff0000u);
            sx1 += (x10 + x11) + (x12 + x13);

            const uint w = qw[ks];
            const float f00 = __uint_as_float(0x41800000u | ((w & 0x0000000Fu) << 19));
            const float f01 = __uint_as_float(0x41800000u | ((w & 0x000000F0u) << 15));
            const float f02 = __uint_as_float(0x41800000u | ((w & 0x00000F00u) << 11));
            const float f03 = __uint_as_float(0x41800000u | ((w & 0x0000F000u) << 7));
            const float f10 = __uint_as_float(0x41800000u | ((w & 0x000F0000u) << 3));
            const float f11 = __uint_as_float(0x41800000u | ((w & 0x00F00000u) >> 1));
            const float f12 = __uint_as_float(0x41800000u | ((w & 0x0F000000u) >> 5));
            const float f13 = __uint_as_float(0x41800000u | ((w & 0xF0000000u) >> 9));
            d00 = fmaf(f00, x00, fmaf(f01, x01, fmaf(f02, x02, fmaf(f03, x03, d00))));
            d01 = fmaf(f10, x00, fmaf(f11, x01, fmaf(f12, x02, fmaf(f13, x03, d01))));
            d10 = fmaf(f00, x10, fmaf(f01, x11, fmaf(f02, x12, fmaf(f03, x13, d10))));
            d11 = fmaf(f10, x10, fmaf(f11, x11, fmaf(f12, x12, fmaf(f13, x13, d11))));
        }
        const float b0a = fmaf(-16.0f, sc0, bi0);
        const float b1a = fmaf(-16.0f, sc1, bi1);
        a00 = fmaf(sc0, d00, fmaf(b0a, sx0, a00));
        a01 = fmaf(sc1, d01, fmaf(b1a, sx0, a01));
        a10 = fmaf(sc0, d10, fmaf(b0a, sx1, a10));
        a11 = fmaf(sc1, d11, fmaf(b1a, sx1, a11));
    } else {
        const uint4 q0 = w_tile[lane];
        const uint4 q1 = w_tile[32u + lane];
        const uint q_n0[4] = {q0.x, q0.z, q1.x, q1.z};
        const uint q_n1[4] = {q0.y, q0.w, q1.y, q1.w};
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u + tid4 * 2u;
            const uint p00 = load_x2(x_row0, k_off);
            const uint p01 = load_x2(x_row0, k_off + 8u);
            const float x00 = __uint_as_float(p00 << 16);
            const float x01 = __uint_as_float(p00 & 0xffff0000u);
            const float x02 = __uint_as_float(p01 << 16);
            const float x03 = __uint_as_float(p01 & 0xffff0000u);
            sx0 += (x00 + x01) + (x02 + x03);

            const uint p10 = load_x2(x_row1, k_off);
            const uint p11 = load_x2(x_row1, k_off + 8u);
            const float x10 = __uint_as_float(p10 << 16);
            const float x11 = __uint_as_float(p10 & 0xffff0000u);
            const float x12 = __uint_as_float(p11 << 16);
            const float x13 = __uint_as_float(p11 & 0xffff0000u);
            sx1 += (x10 + x11) + (x12 + x13);

            const uint w0 = q_n0[ks];
            const uint w1 = q_n1[ks];
            const float f00 = __uint_as_float(0x43800000u | ((w0 & 0x000000FFu) << 15));
            const float f01 = __uint_as_float(0x43800000u | ((w0 & 0x0000FF00u) << 7));
            const float f02 = __uint_as_float(0x43800000u | ((w0 & 0x00FF0000u) >> 1));
            const float f03 = __uint_as_float(0x43800000u | ((w0 & 0xFF000000u) >> 9));
            const float f10 = __uint_as_float(0x43800000u | ((w1 & 0x000000FFu) << 15));
            const float f11 = __uint_as_float(0x43800000u | ((w1 & 0x0000FF00u) << 7));
            const float f12 = __uint_as_float(0x43800000u | ((w1 & 0x00FF0000u) >> 1));
            const float f13 = __uint_as_float(0x43800000u | ((w1 & 0xFF000000u) >> 9));
            d00 = fmaf(f00, x00, fmaf(f01, x01, fmaf(f02, x02, fmaf(f03, x03, d00))));
            d01 = fmaf(f10, x00, fmaf(f11, x01, fmaf(f12, x02, fmaf(f13, x03, d01))));
            d10 = fmaf(f00, x10, fmaf(f01, x11, fmaf(f02, x12, fmaf(f03, x13, d10))));
            d11 = fmaf(f10, x10, fmaf(f11, x11, fmaf(f12, x12, fmaf(f13, x13, d11))));
        }
        const float b0a = fmaf(-256.0f, sc0, bi0);
        const float b1a = fmaf(-256.0f, sc1, bi1);
        a00 = fmaf(sc0, d00, fmaf(b0a, sx0, a00));
        a01 = fmaf(sc1, d01, fmaf(b1a, sx0, a01));
        a10 = fmaf(sc0, d10, fmaf(b0a, sx1, a10));
        a11 = fmaf(sc1, d11, fmaf(b1a, sx1, a11));
    }
}

__device__ __forceinline__ float reduce_tid4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

template <int BITS>
__device__ __forceinline__ void cp_async_compressed_w_sb(
    uint4* sW_warp,
    uint* sSB_warp,
    const uint4* __restrict__ w_tile_ptr,
    const uint* __restrict__ sb_tile_ptr,
    uint lane,
    bool warp_valid
) {
    if constexpr (BITS == 4) {
        q4_cp_async_16(sW_warp + lane, warp_valid ? (w_tile_ptr + lane) : w_tile_ptr, warp_valid);
    } else {
        q4_cp_async_16(sW_warp + lane, warp_valid ? (w_tile_ptr + lane) : w_tile_ptr, warp_valid);
        q4_cp_async_16(sW_warp + 32u + lane, warp_valid ? (w_tile_ptr + 32u + lane) : w_tile_ptr, warp_valid);
    }
    if (lane < 4u) {
        q4_cp_async_16(sSB_warp + lane * 4u, warp_valid ? (sb_tile_ptr + lane * 4u) : sb_tile_ptr, warp_valid);
    }
}

template <int BITS, uint M_TILES>
__device__ __forceinline__ void marlin_smem_mma_k64(
    const uint4 (&sA_cur)[2][M_TILES * 16u * 4u],
    const uint4* sW_warp,
    const uint* sSB_warp,
    uint lane,
    uint a_row_off,
    uint a_c4_off,
    float (&c)[M_TILES][2][4]
) {
    const uint gid = lane >> 2;
    const uint sb0 = sSB_warp[gid];
    const uint sb1 = sSB_warp[8u + gid];
    const float sc0 = __uint_as_float(sb0 << 16);
    const float bi0 = __uint_as_float(sb0 & 0xffff0000u);
    const float sc1 = __uint_as_float(sb1 << 16);
    const float bi1 = __uint_as_float(sb1 & 0xffff0000u);

    if constexpr (BITS == 4) {
        const float bi0_adj = fmaf(-16.0f, sc0, bi0);
        const float bi1_adj = fmaf(-16.0f, sc1, bi1);
        const uint4 q = sW_warp[lane];
        const uint qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            uint b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            dequant_4b_k16(qw[ks * 2u + 0u], sc0, bi0_adj, sc1, bi1_adj, b0_0, b1_0);
            dequant_4b_k16(qw[ks * 2u + 1u], sc0, bi0_adj, sc1, bi1_adj, b0_1, b1_1);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                uint a0[4], a1[4];
                q4_ldmatrix_x4(a0, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, a_c4_off));
                q4_ldmatrix_x4(a1, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, 2u + a_c4_off));
                q4_mma_m16n8k16_bf16(c[mi][0], a0, b0_0, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a0, b1_0, c[mi][1]);
                q4_mma_m16n8k16_bf16(c[mi][0], a1, b0_1, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a1, b1_1, c[mi][1]);
            }
        }
    } else {
        const float bi0_adj = fmaf(-256.0f, sc0, bi0);
        const float bi1_adj = fmaf(-256.0f, sc1, bi1);
        const uint4 q0 = sW_warp[lane];
        const uint4 q1 = sW_warp[32u + lane];
        const uint q_n0[4] = {q0.x, q0.z, q1.x, q1.z};
        const uint q_n1[4] = {q0.y, q0.w, q1.y, q1.w};
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            uint b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            dequant_8b_row_k16(q_n0[ks * 2u + 0u], sc0, bi0_adj, b0_0);
            dequant_8b_row_k16(q_n1[ks * 2u + 0u], sc1, bi1_adj, b1_0);
            dequant_8b_row_k16(q_n0[ks * 2u + 1u], sc0, bi0_adj, b0_1);
            dequant_8b_row_k16(q_n1[ks * 2u + 1u], sc1, bi1_adj, b1_1);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                uint a0[4], a1[4];
                q4_ldmatrix_x4(a0, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, a_c4_off));
                q4_ldmatrix_x4(a1, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, 2u + a_c4_off));
                q4_mma_m16n8k16_bf16(c[mi][0], a0, b0_0, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a0, b1_0, c[mi][1]);
                q4_mma_m16n8k16_bf16(c[mi][0], a1, b0_1, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a1, b1_1, c[mi][1]);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 3. Dense 3-Stage cp.async Marlin GEMM (BN=64, BK=64, BM in {16, 32}, deterministic Split-K)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void qmm_marlin_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ w_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    __shared__ uint4 sA[STAGES][2][BM * 4u];
    __shared__ uint4 sW[STAGES][4u][W_STRIDE_U4];
    __shared__ __align__(16) uint sSB[STAGES][4u][16u];
    __shared__ uint s_is_last;

    const uint m_block = tgid.y * BM;
    const uint n_block = tgid.x * BN;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }

    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint kt_start = tgid.z * kt_per_split;
    const uint kt_end = min(kt_start + kt_per_split, k_tiles);
    const uint kt_len = (kt_end > kt_start) ? (kt_end - kt_start) : 0u;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint n_tile_warp = tgid.x * 4u + sg_id;
    const uint n_tiles_total = (p.N + 15u) >> 4;
    const bool warp_valid = n_tile_warp < n_tiles_total;
    const size_t warp_tile_base =
        static_cast<size_t>(warp_valid ? n_tile_warp : 0u) * static_cast<size_t>(k_tiles);

    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_stage = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        if (x_aligned16) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                const bool pred = (gm < p.M);
                const bfloat* src = pred ? (x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a) : x;
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar, a_c4)], src, pred);
            }
        } else {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gm < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a);
                    v = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(ar, a_c4)] = v;
            }
        }
        const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
        cp_async_compressed_w_sb<BITS>(
            sW[stage][sg_id],
            sSB[stage][sg_id],
            w_marlin + tile_idx * W_STRIDE_U4,
            sb_marlin + tile_idx * 16u,
            lane,
            warp_valid
        );
        q4_cp_async_commit();
    };

    if (kt_len > 0u) {
        const uint pre = min(kt_len, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) {
                issue_stage(i, kt_start + i);
            }
        }
        for (uint step = 0u; step < kt_len; ++step) {
            const uint cur = step % STAGES;
            if (step + 1u < kt_len) {
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
            threadgroup_barrier_all();

            if (step + (STAGES - 1u) < kt_len) {
                issue_stage((step + (STAGES - 1u)) % STAGES, kt_start + step + (STAGES - 1u));
            }
            if (warp_valid) {
                marlin_smem_mma_k64<BITS, M_TILES>(
                    sA[cur], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
            }
        }
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint warp_n = sg_id * 16u;

    auto store_pair = [&](uint r_local, uint col_local, float v0, float v1) {
        const uint gm = m_block + r_local;
        const uint gn = n_block + col_local;
        if (gm >= p.M || gn >= p.N) {
            return;
        }
        bfloat* dst = y + static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn;
        if (gn + 1u < p.N) {
            const uint packed = q4_f32x2_to_bf16x2(v0, v1);
            if (y_aligned4) {
                *reinterpret_cast<uint*>(dst) = packed;
            } else {
                dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                dst[1].bits = static_cast<ushort>(packed >> 16);
            }
        } else {
            dst[0] = bfloat(v0);
        }
    };

    if (split_k == 1u) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                store_pair(r0, col_local, c[mi][ni][0], c[mi][ni][1]);
                store_pair(r1, col_local, c[mi][ni][2], c[mi][ni][3]);
            }
        }
        return;
    }

    constexpr uint ELEMS = BM * BN;
    const uint grid_x = (p.N + BN - 1u) / BN;
    const uint tile_id = tgid.y * grid_x + tgid.x;
    const size_t split_base = (static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                              static_cast<size_t>(ELEMS);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint col_local = warp_n + ni * 8u + tid4 * 2u;
            *reinterpret_cast<float2*>(partial + split_base + r0 * BN + col_local) =
                make_float2(c[mi][ni][0], c[mi][ni][1]);
            *reinterpret_cast<float2*>(partial + split_base + r1 * BN + col_local) =
                make_float2(c[mi][ni][2], c[mi][ni][3]);
        }
    }
    threadgroup_barrier_all();
    __threadfence();

    if (tid == 0u) {
        const uint prev = atomicAdd(done + tile_id, 1u);
        const uint last = (prev == split_k - 1u) ? 1u : 0u;
        s_is_last = last;
        if (last != 0u) {
            done[tile_id] = 0u;
        }
    }
    threadgroup_barrier_all();

    if (s_is_last != 0u) {
        const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
                for (uint sp = 0u; sp < split_k; ++sp) {
                    const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS);
                    const float2 v0 = marlin_ldcg_f32x2(partial + base + r0 * BN + col_local);
                    const float2 v1 = marlin_ldcg_f32x2(partial + base + r1 * BN + col_local);
                    s00 += v0.x;
                    s01 += v0.y;
                    s10 += v1.x;
                    s11 += v1.y;
                }
                store_pair(r0, col_local, s00, s01);
                store_pair(r1, col_local, s10, s11);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 4. Fused Shared Gate+Up+SwiGLU 3-Stage cp.async Marlin (BN_OUT=32, 4 warps x 8 pairs, Split-K)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void qmm_marlin_swiglu_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN_OUT = 32u;
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    __shared__ uint4 sA[STAGES][2][BM * 4u];
    __shared__ uint4 sW[STAGES][4u][W_STRIDE_U4];
    __shared__ __align__(16) uint sSB[STAGES][4u][16u];
    __shared__ uint s_is_last;

    const uint m_block = tgid.y * BM;
    const uint n_block = tgid.x * BN_OUT;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }

    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint kt_start = tgid.z * kt_per_split;
    const uint kt_end = min(kt_start + kt_per_split, k_tiles);
    const uint kt_len = (kt_end > kt_start) ? (kt_end - kt_start) : 0u;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint pair_warp = tgid.x * 4u + sg_id;
    const uint pair_total = (p.N + 7u) >> 3;
    const bool warp_valid = pair_warp < pair_total;
    const size_t warp_tile_base =
        static_cast<size_t>(warp_valid ? pair_warp : 0u) * static_cast<size_t>(k_tiles);

    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_stage = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        if (x_aligned16) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                const bool pred = (gm < p.M);
                const bfloat* src = pred ? (x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a) : x;
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar, a_c4)], src, pred);
            }
        } else {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gm < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a);
                    v = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(ar, a_c4)] = v;
            }
        }
        const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
        cp_async_compressed_w_sb<BITS>(
            sW[stage][sg_id],
            sSB[stage][sg_id],
            gu_marlin + tile_idx * W_STRIDE_U4,
            sb_marlin + tile_idx * 16u,
            lane,
            warp_valid
        );
        q4_cp_async_commit();
    };

    if (kt_len > 0u) {
        const uint pre = min(kt_len, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) {
                issue_stage(i, kt_start + i);
            }
        }
        for (uint step = 0u; step < kt_len; ++step) {
            const uint cur = step % STAGES;
            if (step + 1u < kt_len) {
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
            threadgroup_barrier_all();

            if (step + (STAGES - 1u) < kt_len) {
                issue_stage((step + (STAGES - 1u)) % STAGES, kt_start + step + (STAGES - 1u));
            }
            if (warp_valid) {
                marlin_smem_mma_k64<BITS, M_TILES>(
                    sA[cur], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
            }
        }
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint col_local = sg_id * 8u + tid4 * 2u;

    auto store_swiglu_pair = [&](uint r_local, float g0, float u0, float g1, float u1) {
        const uint gm = m_block + r_local;
        const uint gn = n_block + col_local;
        if (gm >= p.M || gn >= p.N) return;
        const float o0 = q4_silu(g0) * u0;
        const float o1 = q4_silu(g1) * u1;
        bfloat* dst = y + static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn;
        if (gn + 1u < p.N) {
            const uint packed = q4_f32x2_to_bf16x2(o0, o1);
            if (y_aligned4) {
                *reinterpret_cast<uint*>(dst) = packed;
            } else {
                dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                dst[1].bits = static_cast<ushort>(packed >> 16);
            }
        } else {
            dst[0] = bfloat(o0);
        }
    };

    if (split_k == 1u) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
            store_swiglu_pair(r0, c[mi][0][0], c[mi][1][0], c[mi][0][1], c[mi][1][1]);
            store_swiglu_pair(r1, c[mi][0][2], c[mi][1][2], c[mi][0][3], c[mi][1][3]);
        }
        return;
    }

    constexpr uint HALF_ELEMS = BM * BN_OUT;
    constexpr uint ELEMS = HALF_ELEMS * 2u;
    const uint grid_x = (p.N + BN_OUT - 1u) / BN_OUT;
    const uint tile_id = tgid.y * grid_x + tgid.x;
    const size_t split_base = (static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                              static_cast<size_t>(ELEMS);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
        *reinterpret_cast<float2*>(partial + split_base + r0 * BN_OUT + col_local) =
            make_float2(c[mi][0][0], c[mi][0][1]);
        *reinterpret_cast<float2*>(partial + split_base + r1 * BN_OUT + col_local) =
            make_float2(c[mi][0][2], c[mi][0][3]);
        *reinterpret_cast<float2*>(partial + split_base + HALF_ELEMS + r0 * BN_OUT + col_local) =
            make_float2(c[mi][1][0], c[mi][1][1]);
        *reinterpret_cast<float2*>(partial + split_base + HALF_ELEMS + r1 * BN_OUT + col_local) =
            make_float2(c[mi][1][2], c[mi][1][3]);
    }
    threadgroup_barrier_all();
    __threadfence();

    if (tid == 0u) {
        const uint prev = atomicAdd(done + tile_id, 1u);
        const uint last = (prev == split_k - 1u) ? 1u : 0u;
        s_is_last = last;
        if (last != 0u) {
            done[tile_id] = 0u;
        }
    }
    threadgroup_barrier_all();

    if (s_is_last != 0u) {
        const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
            float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
            float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
            for (uint sp = 0u; sp < split_k; ++sp) {
                const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS);
                const float2 vg0 = marlin_ldcg_f32x2(partial + base + r0 * BN_OUT + col_local);
                const float2 vg1 = marlin_ldcg_f32x2(partial + base + r1 * BN_OUT + col_local);
                const float2 vu0 = marlin_ldcg_f32x2(partial + base + HALF_ELEMS + r0 * BN_OUT + col_local);
                const float2 vu1 = marlin_ldcg_f32x2(partial + base + HALF_ELEMS + r1 * BN_OUT + col_local);
                g00 += vg0.x;
                g01 += vg0.y;
                g10 += vg1.x;
                g11 += vg1.y;
                u00 += vu0.x;
                u01 += vu0.y;
                u10 += vu1.x;
                u11 += vu1.y;
            }
            store_swiglu_pair(r0, g00, u00, g01, u01);
            store_swiglu_pair(r1, g10, u10, g11, u11);
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 5. Fused HC scale_silu + Marlin up_proj + post_mix + inject (128 blocks, 3-stage cp.async W)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void hc_up_post_mix_marlin_impl(
    const bfloat* __restrict__ down,
    const bfloat* __restrict__ normed,
    const uint4* __restrict__ up_marlin,
    const uint* __restrict__ up_sb,
    bfloat* __restrict__ mixed_out,
    bfloat* __restrict__ inject_out,
    const MarlinHcUpParams& p,
    uint3 tgid
) {
    constexpr uint STAGES = 3u;
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    // Union `s_mix` with the K-loop staging buffers (`sA/sW/sSB` are dead after the K-loop!)
    // cutting SMEM from 36 KiB -> 20 KiB (BM=16 -> 12 KiB) for full occupancy and zero wave tails!
    union HcUpSmem {
        struct {
            uint4 sA[4u][2][BM * 4u];
            uint4 sW[STAGES][4u][W_STRIDE_U4];
            uint sSB[STAGES][4u][16u];
        } pipe;
        float s_mix[4u][BM * 16u];
    };
    __shared__ __align__(16) HcUpSmem smem;
    auto& sA = smem.pipe.sA;
    auto& sW = smem.pipe.sW;
    auto& sSB = smem.pipe.sSB;
    auto& s_mix = smem.s_mix;

    const uint d_block = tgid.x * 16u;
    const uint m_block = tgid.y * BM;
    if (d_block >= p.D || m_block >= p.S) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();  // 0..3 = HC stream c!
    const uint tid = sg_id * 32u + lane;
    const float inv_hc = 1.0f / static_cast<float>(p.HC);

    const uint K = p.lowrank;
    const uint k_tiles = K >> 6;
    const uint n_tile_warp = (sg_id * p.D + d_block) >> 4;
    const size_t warp_tile_base = static_cast<size_t>(n_tile_warp) * static_cast<size_t>(k_tiles);

    // Issue cp.async for the first 2 compressed W tiles IMMEDIATELY so DRAM loads overlap with
    // down SiLU staging and inject emission!
    const uint pre = min(k_tiles, STAGES - 1u);
#pragma unroll
    for (uint i = 0u; i < STAGES - 1u; ++i) {
        if (i < pre) {
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(i);
            cp_async_compressed_w_sb<BITS>(
                sW[i][sg_id], sSB[i][sg_id], up_marlin + tile_idx * W_STRIDE_U4, up_sb + tile_idx * 16u, lane, true);
            q4_cp_async_commit();
        }
    }

    if (tgid.x == 0u && p.emit_inject != 0u && tid < BM * p.HC) {
        const uint r = tid / p.HC;
        const uint cc = tid - r * p.HC;
        const uint gm = m_block + r;
        if (gm < p.S) {
            const float dv =
                static_cast<float>(down[static_cast<size_t>(gm) * static_cast<size_t>(p.down_dim) + p.lowrank + cc]) *
                inv_hc;
            inject_out[static_cast<size_t>(gm) * static_cast<size_t>(p.HC) + cc] = bfloat(2.0f * q4_sigmoid(dv));
        }
    }

    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    // Stage ALL k_tiles (<= 4 for lowrank=256) of SiLU(down * inv_hc) once in parallel!
    const uint staged_k_tiles = min(k_tiles, 4u);
    for (uint kt = 0u; kt < staged_k_tiles; ++kt) {
        const uint gk = kt * BK + (a_c8 << 3);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint ar = mi * 16u + a_r0;
            const uint gm = m_block + ar;
            uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
            if (gm < p.S && gk < K) {
                const bfloat* src = down + static_cast<size_t>(gm) * static_cast<size_t>(p.down_dim) + gk;
                const uint2* p2 = reinterpret_cast<const uint2*>(src);
                const uint2 u0 = __ldg(p2);
                const uint2 u1 = __ldg(p2 + 1);
                const uint raw[4] = {u0.x, u0.y, u1.x, u1.y};
                uint res[4];
#pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const float v0 = __uint_as_float(raw[j] << 16) * inv_hc;
                    const float v1 = __uint_as_float(raw[j] & 0xffff0000u) * inv_hc;
                    res[j] = q4_f32x2_to_bf16x2(q4_silu(v0), q4_silu(v1));
                }
                out_u = make_uint4(res[0], res[1], res[2], res[3]);
            }
            sA[kt][a_ks][swizzle_c4(ar, a_c4)] = out_u;
        }
    }

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    // One barrier makes all of sA visible; each warp only waits on its own cp.async W stages!
    threadgroup_barrier_all();

    for (uint kt = 0u; kt < staged_k_tiles; ++kt) {
        const uint cur = kt % STAGES;
        if (kt + 1u < staged_k_tiles) {
            q4_cp_async_wait1();
        } else {
            q4_cp_async_wait0();
        }
        simdgroup_barrier_all();
        if (kt + (STAGES - 1u) < staged_k_tiles) {
            const uint nxt = (kt + (STAGES - 1u)) % STAGES;
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt + (STAGES - 1u));
            cp_async_compressed_w_sb<BITS>(
                sW[nxt][sg_id], sSB[nxt][sg_id], up_marlin + tile_idx * W_STRIDE_U4, up_sb + tile_idx * 16u, lane, true);
            q4_cp_async_commit();
        }
        marlin_smem_mma_k64<BITS, M_TILES>(
            sA[kt], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
    }
    // Ensure all warps finish reading `smem.pipe` before repurposing the union as `smem.s_mix`!
    threadgroup_barrier_all();

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const size_t hc_d = static_cast<size_t>(p.HC) * static_cast<size_t>(p.D);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
        const uint gm0 = m_block + r0;
        const uint gm1 = m_block + r1;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint cc = ni * 8u + tid4 * 2u;
            const uint gd = d_block + cc;
            if (gm0 < p.S && gd + 1u < p.D) {
                const uint n_pair = *reinterpret_cast<const uint*>(
                    normed + static_cast<size_t>(gm0) * hc_d + static_cast<size_t>(sg_id) * static_cast<size_t>(p.D) + gd);
                const float n0 = __uint_as_float(n_pair << 16);
                const float n1 = __uint_as_float(n_pair & 0xffff0000u);
                s_mix[sg_id][r0 * 16u + cc] = q4_sigmoid(c[mi][ni][0]) * n0;
                s_mix[sg_id][r0 * 16u + cc + 1u] = q4_sigmoid(c[mi][ni][1]) * n1;
            }
            if (gm1 < p.S && gd + 1u < p.D) {
                const uint n_pair = *reinterpret_cast<const uint*>(
                    normed + static_cast<size_t>(gm1) * hc_d + static_cast<size_t>(sg_id) * static_cast<size_t>(p.D) + gd);
                const float n0 = __uint_as_float(n_pair << 16);
                const float n1 = __uint_as_float(n_pair & 0xffff0000u);
                s_mix[sg_id][r1 * 16u + cc] = q4_sigmoid(c[mi][ni][2]) * n0;
                s_mix[sg_id][r1 * 16u + cc + 1u] = q4_sigmoid(c[mi][ni][3]) * n1;
            }
        }
    }
    threadgroup_barrier_all();

    const uint out_r_base = tid >> 3;
    const uint out_c2 = (tid & 7u) * 2u;
    const uint gd = d_block + out_c2;
    if (gd + 1u < p.D) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r = mi * 16u + out_r_base;
            const uint gm = m_block + r;
            if (gm < p.S) {
                const uint idx0 = r * 16u + out_c2;
                const uint idx1 = idx0 + 1u;
                const float sum0 = (s_mix[0][idx0] + s_mix[1][idx0]) + (s_mix[2][idx0] + s_mix[3][idx0]);
                const float sum1 = (s_mix[0][idx1] + s_mix[1][idx1]) + (s_mix[2][idx1] + s_mix[3][idx1]);
                *reinterpret_cast<uint*>(mixed_out + static_cast<size_t>(gm) * static_cast<size_t>(p.D) + gd) =
                    q4_f32x2_to_bf16x2(sum0 * inv_hc, sum1 * inv_hc);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 6. Dynamic Non-Empty Task Queue + Persistent 2-Warp 3-Stage cp.async Marlin MoE
// -----------------------------------------------------------------------------------------------

__device__ __forceinline__ void build_marlin_tasks_impl(
    const int* __restrict__ top_idx,
    uint* __restrict__ expert_offsets,
    uint* __restrict__ sorted_slots,
    uint2* __restrict__ tasks,
    uint* __restrict__ tasks_meta,
    const MarlinMoeParams& p
) {
    constexpr uint CAP = 512u;
    constexpr uint THREADS = 256u;
    __shared__ uint counts[CAP];
    __shared__ uint offsets[CAP];
    __shared__ uint task_cnt[CAP];
    __shared__ uint task_off[CAP];

    const uint tid = thread_index_in_threadgroup();
    const uint total_slots = p.S * p.top_k;

    for (uint e = tid; e < p.E; e += THREADS) {
        counts[e] = 0u;
    }
    threadgroup_barrier_all();

    for (uint slot = tid; slot < total_slots; slot += THREADS) {
        const uint e = static_cast<uint>(top_idx[slot]);
        if (e < p.E) {
            atomicAdd(&counts[e], 1u);
        }
    }
    threadgroup_barrier_all();

    // 8-warp parallel exclusive prefix sum over `counts[0..p.E)` and `task_cnt[0..p.E)`
    // (replaces serial `tid == 0` 256-iteration loop -> ~1 us!).
    __shared__ uint warp_s_sum[8u];
    __shared__ uint warp_t_sum[8u];
    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    if (p.E <= 256u) {
        const uint c = (tid < p.E) ? counts[tid] : 0u;
        const uint tc = (c + 15u) >> 4;
        uint ps = c;
        uint pt = tc;
#pragma unroll
        for (uint off = 1u; off < 32u; off <<= 1) {
            const uint ns = __shfl_up_sync(0xffffffffu, ps, off);
            const uint nt = __shfl_up_sync(0xffffffffu, pt, off);
            if (lane >= off) {
                ps += ns;
                pt += nt;
            }
        }
        if (lane == 31u) {
            warp_s_sum[warp] = ps;
            warp_t_sum[warp] = pt;
        }
        threadgroup_barrier_all();
        if (warp == 0u) {
            uint ws = (lane < 8u) ? warp_s_sum[lane] : 0u;
            uint wt = (lane < 8u) ? warp_t_sum[lane] : 0u;
#pragma unroll
            for (uint off = 1u; off < 8u; off <<= 1) {
                const uint ns = __shfl_up_sync(0xffffffffu, ws, off);
                const uint nt = __shfl_up_sync(0xffffffffu, wt, off);
                if (lane >= off) {
                    ws += ns;
                    wt += nt;
                }
            }
            if (lane < 8u) {
                warp_s_sum[lane] = ws;
                warp_t_sum[lane] = wt;
            }
            if (lane == 7u) {
                expert_offsets[p.E] = ws;
                tasks_meta[0] = wt;
            }
        }
        threadgroup_barrier_all();
        const uint base_s = (warp > 0u) ? warp_s_sum[warp - 1u] : 0u;
        const uint base_t = (warp > 0u) ? warp_t_sum[warp - 1u] : 0u;
        if (tid < p.E) {
            const uint ex_s = base_s + ps - c;
            const uint ex_t = base_t + pt - tc;
            offsets[tid] = ex_s;
            expert_offsets[tid] = ex_s;
            task_cnt[tid] = tc;
            task_off[tid] = ex_t;
        }
    } else if (tid == 0u) {
        uint running_s = 0u;
        uint running_t = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            const uint c = counts[e];
            offsets[e] = running_s;
            expert_offsets[e] = running_s;
            running_s += c;
            const uint tc = (c + 15u) >> 4;
            task_cnt[e] = tc;
            task_off[e] = running_t;
            running_t += tc;
        }
        expert_offsets[p.E] = running_s;
        tasks_meta[0] = running_t;
    }
    threadgroup_barrier_all();

    for (uint slot = tid; slot < total_slots; slot += THREADS) {
        const uint e = static_cast<uint>(top_idx[slot]);
        if (e < p.E) {
            const uint pos = atomicAdd(&offsets[e], 1u);
            sorted_slots[pos] = slot;
        }
    }

    for (uint e = tid; e < p.E; e += THREADS) {
        const uint tc = task_cnt[e];
        if (tc != 0u) {
            const uint base_s = expert_offsets[e];
            const uint c = counts[e];
            const uint base_t = task_off[e];
            for (uint j = 0u; j < tc; ++j) {
                const uint m_start = base_s + j * 16u;
                const uint m_cnt = min(16u, c - j * 16u);
                tasks[base_t + j] = make_uint2(e, (m_start << 16) | m_cnt);
            }
        }
    }
}

// Persistent 2-warp (64-thread) 3-stage cp.async Marlin MoE Gate+Up+SwiGLU:
// BN_OUT=16 SwiGLU cols (2 warps x 8 gate+up pairs -> 32 N-blocks/task -> 256 blocks even at B=1 /
// SamePrompt!), ONLY 9.5 KiB SMEM -> up to 16 CTAs/SM, ZERO empty blocks, ZERO intra-CTA K-reduction!
__device__ __forceinline__ void moe_marlin_gate_up_swiglu_4b_impl(
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN_OUT = 16u;
    constexpr uint BK = 64u;
    __shared__ uint4 sA[STAGES][2][16u * 4u];   // 6 KiB
    __shared__ uint4 sW[STAGES][2u][32u];       // 3 KiB
    __shared__ __align__(16) uint sSB[STAGES][2u][16u];  // 384 B
    __shared__ uint s_slots[16u];
    __shared__ uint s_toks[16u];

    const uint num_tasks = tasks_meta[0];
    const uint n_blocks = (p.I + BN_OUT - 1u) / BN_OUT;
    const uint total_work = num_tasks * n_blocks;
    if (tgid_x >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();  // 0 or 1
    const uint tid = sg_id * 32u + lane;                  // 0..63

    // 64 threads load 16 rows x 8 uint4 = 128 uint4 -> 2 rows per thread (`a_r0` and `a_r0 + 8`).
    const uint a_r0 = tid >> 3;      // 0..7
    const uint a_r1 = a_r0 + 8u;     // 8..15
    const uint a_c8 = tid & 7u;      // 0..7
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.D;
    const uint k_tiles = K >> 6;
    const uint pair_per_expert = (p.I + 7u) >> 3;
    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool out_aligned4 = ((p.I & 1u) == 0u) && ((reinterpret_cast<size_t>(inter_out) & 3u) == 0u);

    for (uint wid = tgid_x; wid < total_work; wid += p.grid_x) {
        const uint task_idx = wid / n_blocks;
        const uint n_blk = wid - task_idx * n_blocks;
        const uint2 tk = tasks[task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;

        if (tid < m_cnt) {
            const uint slot = sorted_slots[m_start + tid];
            s_slots[tid] = slot;
            s_toks[tid] = slot / p.top_k;
        }
        threadgroup_barrier_all();

        const uint pair_warp = n_blk * 2u + sg_id;
        const bool warp_valid = pair_warp < pair_per_expert;
        const size_t warp_tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(pair_per_expert) +
             static_cast<size_t>(warp_valid ? pair_warp : 0u)) *
            static_cast<size_t>(k_tiles);

        const bfloat* a_ptr0 =
            (a_r0 < m_cnt) ? (x + static_cast<size_t>(s_toks[a_r0]) * static_cast<size_t>(K)) : nullptr;
        const bfloat* a_ptr1 =
            (a_r1 < m_cnt) ? (x + static_cast<size_t>(s_toks[a_r1]) * static_cast<size_t>(K)) : nullptr;

        float c[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};

        auto issue_stage = [&](uint stage, uint kt) {
            const uint gk_a = kt * BK + (a_c8 << 3);
            if (x_aligned16) {
                const bool p0 = (a_ptr0 != nullptr);
                const bool p1 = (a_ptr1 != nullptr);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r0, a_c4)], p0 ? (a_ptr0 + gk_a) : x, p0);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r1, a_c4)], p1 ? (a_ptr1 + gk_a) : x, p1);
            } else {
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                if (a_ptr0 != nullptr) {
                    const uint* up = reinterpret_cast<const uint*>(a_ptr0 + gk_a);
                    v0 = make_uint4(up[0], up[1], up[2], up[3]);
                }
                if (a_ptr1 != nullptr) {
                    const uint* up = reinterpret_cast<const uint*>(a_ptr1 + gk_a);
                    v1 = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(a_r0, a_c4)] = v0;
                sA[stage][a_ks][swizzle_c4(a_r1, a_c4)] = v1;
            }
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
            cp_async_compressed_w_sb<4>(
                sW[stage][sg_id],
                sSB[stage][sg_id],
                gu_marlin + tile_idx * 32u,
                sb_marlin + tile_idx * 16u,
                lane,
                warp_valid
            );
            q4_cp_async_commit();
        };

        const uint pre = min(k_tiles, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) {
                issue_stage(i, i);
            }
        }

        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const uint cur = kt % STAGES;
            if (kt + 1u < k_tiles) {
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
            threadgroup_barrier_all();

            if (kt + (STAGES - 1u) < k_tiles) {
                issue_stage((kt + (STAGES - 1u)) % STAGES, kt + (STAGES - 1u));
            }
            if (warp_valid) {
                marlin_smem_mma_k64<4, 1u>(
                    sA[cur], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
            }
        }

        const uint gn = n_blk * BN_OUT + sg_id * 8u + tid4 * 2u;
        if (gn < p.I) {
            const uint r0 = gid;
            const uint r1 = gid + 8u;
            if (r0 < m_cnt) {
                const float o0 = q4_silu(c[0][0][0]) * c[0][1][0];
                const float o1 = q4_silu(c[0][0][1]) * c[0][1][1];
                bfloat* dst = inter_out + static_cast<size_t>(s_slots[r0]) * static_cast<size_t>(p.I) + gn;
                if (gn + 1u < p.I) {
                    const uint packed = q4_f32x2_to_bf16x2(o0, o1);
                    if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                } else {
                    dst[0] = bfloat(o0);
                }
            }
            if (r1 < m_cnt) {
                const float o0 = q4_silu(c[0][0][2]) * c[0][1][2];
                const float o1 = q4_silu(c[0][0][3]) * c[0][1][3];
                bfloat* dst = inter_out + static_cast<size_t>(s_slots[r1]) * static_cast<size_t>(p.I) + gn;
                if (gn + 1u < p.I) {
                    const uint packed = q4_f32x2_to_bf16x2(o0, o1);
                    if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                } else {
                    dst[0] = bfloat(o0);
                }
            }
        }
        threadgroup_barrier_all();
    }
}

// Persistent 2-warp (64-thread) 3-stage cp.async Marlin MoE Down:
// BN=32 output cols (2 warps x 16 cols -> 64 N-blocks/task -> 512 blocks even at B=1 / SamePrompt!),
// ONLY 9.5 KiB SMEM -> up to 16 CTAs/SM, ZERO empty blocks!
__device__ __forceinline__ void moe_marlin_down_4b_impl(
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ expert_out,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    __shared__ uint4 sA[STAGES][2][16u * 4u];   // 6 KiB
    __shared__ uint4 sW[STAGES][2u][32u];       // 3 KiB
    __shared__ __align__(16) uint sSB[STAGES][2u][16u];  // 384 B
    __shared__ uint s_slots[16u];
    __shared__ float s_w[16u];

    const uint num_tasks = tasks_meta[0];
    const uint n_blocks = (p.D + BN - 1u) / BN;
    const uint total_work = num_tasks * n_blocks;
    if (tgid_x >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r0 = tid >> 3;
    const uint a_r1 = a_r0 + 8u;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.I;
    const uint k_tiles = K >> 6;
    const uint n_tiles_expert = (p.D + 15u) >> 4;
    const bool inter_aligned16 = ((reinterpret_cast<size_t>(inter) & 15u) == 0u);
    const bool out_aligned4 = ((p.D & 1u) == 0u) && ((reinterpret_cast<size_t>(expert_out) & 3u) == 0u);

    for (uint wid = tgid_x; wid < total_work; wid += p.grid_x) {
        const uint task_idx = wid / n_blocks;
        const uint n_blk = wid - task_idx * n_blocks;
        const uint2 tk = tasks[task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;

        if (tid < m_cnt) {
            const uint slot = sorted_slots[m_start + tid];
            s_slots[tid] = slot;
            s_w[tid] = top_weights[slot];
        }
        threadgroup_barrier_all();

        const uint n_tile_warp = n_blk * 2u + sg_id;
        const bool warp_valid = n_tile_warp < n_tiles_expert;
        const size_t warp_tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(n_tiles_expert) +
             static_cast<size_t>(warp_valid ? n_tile_warp : 0u)) *
            static_cast<size_t>(k_tiles);

        const bfloat* a_ptr0 =
            (a_r0 < m_cnt) ? (inter + static_cast<size_t>(s_slots[a_r0]) * static_cast<size_t>(K)) : nullptr;
        const bfloat* a_ptr1 =
            (a_r1 < m_cnt) ? (inter + static_cast<size_t>(s_slots[a_r1]) * static_cast<size_t>(K)) : nullptr;

        float c[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};

        auto issue_stage = [&](uint stage, uint kt) {
            const uint gk_a = kt * BK + (a_c8 << 3);
            if (inter_aligned16) {
                const bool p0 = (a_ptr0 != nullptr);
                const bool p1 = (a_ptr1 != nullptr);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r0, a_c4)], p0 ? (a_ptr0 + gk_a) : inter, p0);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r1, a_c4)], p1 ? (a_ptr1 + gk_a) : inter, p1);
            } else {
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                if (a_ptr0 != nullptr) {
                    const uint* up = reinterpret_cast<const uint*>(a_ptr0 + gk_a);
                    v0 = make_uint4(up[0], up[1], up[2], up[3]);
                }
                if (a_ptr1 != nullptr) {
                    const uint* up = reinterpret_cast<const uint*>(a_ptr1 + gk_a);
                    v1 = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(a_r0, a_c4)] = v0;
                sA[stage][a_ks][swizzle_c4(a_r1, a_c4)] = v1;
            }
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
            cp_async_compressed_w_sb<4>(
                sW[stage][sg_id],
                sSB[stage][sg_id],
                down_marlin + tile_idx * 32u,
                sb_marlin + tile_idx * 16u,
                lane,
                warp_valid
            );
            q4_cp_async_commit();
        };

        const uint pre = min(k_tiles, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) {
                issue_stage(i, i);
            }
        }

        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const uint cur = kt % STAGES;
            if (kt + 1u < k_tiles) {
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
            threadgroup_barrier_all();

            if (kt + (STAGES - 1u) < k_tiles) {
                issue_stage((kt + (STAGES - 1u)) % STAGES, kt + (STAGES - 1u));
            }
            if (warp_valid) {
                marlin_smem_mma_k64<4, 1u>(
                    sA[cur], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
            }
        }

        const uint r0 = gid;
        const uint r1 = gid + 8u;
        const uint warp_n = n_blk * BN + sg_id * 16u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint gn = warp_n + ni * 8u + tid4 * 2u;
            if (gn < p.D) {
                if (r0 < m_cnt) {
                    const float wt0 = s_w[r0];
                    bfloat* dst = expert_out + static_cast<size_t>(s_slots[r0]) * static_cast<size_t>(p.D) + gn;
                    if (gn + 1u < p.D) {
                        const uint packed = q4_f32x2_to_bf16x2(c[0][ni][0] * wt0, c[0][ni][1] * wt0);
                        if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                        else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                    } else {
                        dst[0] = bfloat(c[0][ni][0] * wt0);
                    }
                }
                if (r1 < m_cnt) {
                    const float wt1 = s_w[r1];
                    bfloat* dst = expert_out + static_cast<size_t>(s_slots[r1]) * static_cast<size_t>(p.D) + gn;
                    if (gn + 1u < p.D) {
                        const uint packed = q4_f32x2_to_bf16x2(c[0][ni][2] * wt1, c[0][ni][3] * wt1);
                        if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                        else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                    } else {
                        dst[0] = bfloat(c[0][ni][2] * wt1);
                    }
                }
            }
        }
        threadgroup_barrier_all();
    }
}

// -----------------------------------------------------------------------------------------------
// 7. Narrow-N (BN=32, 2-warp) 3-Stage cp.async Marlin GEMM (e.g. hc.down N=260, K=8192)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void qmm_marlin_bn32_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ w_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    __shared__ uint4 sA[STAGES][2][BM * 4u];
    __shared__ uint4 sW[STAGES][2u][W_STRIDE_U4];
    __shared__ __align__(16) uint sSB[STAGES][2u][16u];
    __shared__ uint s_is_last;

    const uint m_block = tgid.y * BM;
    const uint n_block = tgid.x * BN;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }

    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint kt_start = tgid.z * kt_per_split;
    const uint kt_end = min(kt_start + kt_per_split, k_tiles);
    const uint kt_len = (kt_end > kt_start) ? (kt_end - kt_start) : 0u;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();  // 0..1
    const uint tid = sg_id * 32u + lane;                  // 0..63

    const uint a_r0 = tid >> 3;  // 0..7 (each thread loads 2 rows per M_TILE: a_r0 and a_r0+8)
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint n_tile_warp = tgid.x * 2u + sg_id;
    const uint n_tiles_total = (p.N + 15u) >> 4;
    const bool warp_valid = n_tile_warp < n_tiles_total;
    const size_t warp_tile_base =
        static_cast<size_t>(warp_valid ? n_tile_warp : 0u) * static_cast<size_t>(k_tiles);

    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_stage = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        if (x_aligned16) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar0 = mi * 16u + a_r0;
                const uint ar1 = ar0 + 8u;
                const uint gm0 = m_block + ar0;
                const uint gm1 = m_block + ar1;
                const bool p0 = (gm0 < p.M);
                const bool p1 = (gm1 < p.M);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar0, a_c4)],
                               p0 ? (x + static_cast<size_t>(gm0) * static_cast<size_t>(K) + gk_a) : x, p0);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar1, a_c4)],
                               p1 ? (x + static_cast<size_t>(gm1) * static_cast<size_t>(K) + gk_a) : x, p1);
            }
        } else {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar0 = mi * 16u + a_r0;
                const uint ar1 = ar0 + 8u;
                const uint gm0 = m_block + ar0;
                const uint gm1 = m_block + ar1;
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                if (gm0 < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(x + static_cast<size_t>(gm0) * static_cast<size_t>(K) + gk_a);
                    v0 = make_uint4(up[0], up[1], up[2], up[3]);
                }
                if (gm1 < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(x + static_cast<size_t>(gm1) * static_cast<size_t>(K) + gk_a);
                    v1 = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(ar0, a_c4)] = v0;
                sA[stage][a_ks][swizzle_c4(ar1, a_c4)] = v1;
            }
        }
        const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
        cp_async_compressed_w_sb<BITS>(
            sW[stage][sg_id], sSB[stage][sg_id],
            w_marlin + tile_idx * W_STRIDE_U4, sb_marlin + tile_idx * 16u, lane, warp_valid);
        q4_cp_async_commit();
    };

    if (kt_len > 0u) {
        const uint pre = min(kt_len, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) issue_stage(i, kt_start + i);
        }
        for (uint step = 0u; step < kt_len; ++step) {
            const uint cur = step % STAGES;
            if (step + 1u < kt_len) q4_cp_async_wait1();
            else q4_cp_async_wait0();
            threadgroup_barrier_all();
            if (step + (STAGES - 1u) < kt_len) {
                issue_stage((step + (STAGES - 1u)) % STAGES, kt_start + step + (STAGES - 1u));
            }
            if (warp_valid) {
                marlin_smem_mma_k64<BITS, M_TILES>(
                    sA[cur], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
            }
        }
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint warp_n = sg_id * 16u;

    auto store_pair = [&](uint r_local, uint col_local, float v0, float v1) {
        const uint gm = m_block + r_local;
        const uint gn = n_block + col_local;
        if (gm >= p.M || gn >= p.N) return;
        bfloat* dst = y + static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn;
        if (gn + 1u < p.N) {
            const uint packed = q4_f32x2_to_bf16x2(v0, v1);
            if (y_aligned4) *reinterpret_cast<uint*>(dst) = packed;
            else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
        } else {
            dst[0] = bfloat(v0);
        }
    };

    if (split_k == 1u) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                store_pair(r0, col_local, c[mi][ni][0], c[mi][ni][1]);
                store_pair(r1, col_local, c[mi][ni][2], c[mi][ni][3]);
            }
        }
        return;
    }

    constexpr uint ELEMS = BM * BN;
    const uint grid_x = (p.N + BN - 1u) / BN;
    const uint tile_id = tgid.y * grid_x + tgid.x;
    const size_t split_base = (static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                              static_cast<size_t>(ELEMS);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint col_local = warp_n + ni * 8u + tid4 * 2u;
            *reinterpret_cast<float2*>(partial + split_base + r0 * BN + col_local) =
                make_float2(c[mi][ni][0], c[mi][ni][1]);
            *reinterpret_cast<float2*>(partial + split_base + r1 * BN + col_local) =
                make_float2(c[mi][ni][2], c[mi][ni][3]);
        }
    }
    threadgroup_barrier_all();
    __threadfence();

    if (tid == 0u) {
        const uint prev = atomicAdd(done + tile_id, 1u);
        const uint last = (prev == split_k - 1u) ? 1u : 0u;
        s_is_last = last;
        if (last != 0u) done[tile_id] = 0u;
    }
    threadgroup_barrier_all();

    if (s_is_last != 0u) {
        const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
                for (uint sp = 0u; sp < split_k; ++sp) {
                    const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS);
                    const float2 v0 = marlin_ldcg_f32x2(partial + base + r0 * BN + col_local);
                    const float2 v1 = marlin_ldcg_f32x2(partial + base + r1 * BN + col_local);
                    s00 += v0.x; s01 += v0.y; s10 += v1.x; s11 += v1.y;
                }
                store_pair(r0, col_local, s00, s01);
                store_pair(r1, col_local, s10, s11);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 8. Small-M (M = 1..4) Direct Marlin-Layout GEMV Kernels (ZERO MMA waste, same MarlinWeight!)
// -----------------------------------------------------------------------------------------------

template <int BITS, bool IS_SWIGLU>
__device__ __forceinline__ void qmv_marlin_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ w_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;
    constexpr uint TILE_OUT = IS_SWIGLU ? 8u : 16u;

    // Zero sW/sSB SMEM! Direct register `__ldg` of coalesced 512B Marlin tiles -> 16 CTAs/SM!
    __shared__ float s_red[4u][2u][16u];  // [warp][m=0..1][row_in_tile] = 512 B!
    __shared__ uint s_is_last;

    const uint n_tile = tgid.x;
    const uint n_tiles_total = IS_SWIGLU ? ((p.N + 7u) >> 3) : ((p.N + 15u) >> 4);
    if (n_tile >= n_tiles_total || p.M == 0u) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint M = min(p.M, 2u);
    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint split_kt0 = tgid.z * kt_per_split;
    const uint split_kt1 = min(split_kt0 + kt_per_split, k_tiles);
    const size_t tile_base_n = static_cast<size_t>(n_tile) * static_cast<size_t>(k_tiles);

    const bfloat* xr0 = x;
    const bfloat* xr1 = (M == 2u) ? (x + static_cast<size_t>(K)) : x;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (M == 1u) {
        for (uint kt = split_kt0 + sg_id; kt < split_kt1; kt += 4u) {
            const size_t tile_idx = tile_base_n + static_cast<size_t>(kt);
            marlin_dot_k64_1row<BITS>(
                xr0, kt * BK, w_marlin + tile_idx * W_STRIDE_U4, sb_marlin + tile_idx * 16u, lane, a00, a01);
        }
    } else {
        for (uint kt = split_kt0 + sg_id; kt < split_kt1; kt += 4u) {
            const size_t tile_idx = tile_base_n + static_cast<size_t>(kt);
            marlin_dot_k64_2row<BITS>(
                xr0, xr1, kt * BK, w_marlin + tile_idx * W_STRIDE_U4, sb_marlin + tile_idx * 16u, lane,
                a00, a01, a10, a11);
        }
    }

    a00 = reduce_tid4(a00);
    a01 = reduce_tid4(a01);
    if (tid4 == 0u) {
        s_red[sg_id][0][gid] = a00;
        s_red[sg_id][0][8u + gid] = a01;
    }
    if (M == 2u) {
        a10 = reduce_tid4(a10);
        a11 = reduce_tid4(a11);
        if (tid4 == 0u) {
            s_red[sg_id][1][gid] = a10;
            s_red[sg_id][1][8u + gid] = a11;
        }
    }
    threadgroup_barrier_all();

    if (split_k == 1u) {
        if (sg_id == 0u && lane < 16u) {
            if constexpr (IS_SWIGLU) {
                if (lane < 8u) {
                    const uint gn = n_tile * 8u + lane;
                    if (gn < p.N) {
                        for (uint m = 0u; m < M; ++m) {
                            const float g = (s_red[0][m][lane] + s_red[1][m][lane]) + (s_red[2][m][lane] + s_red[3][m][lane]);
                            const float u = (s_red[0][m][8u + lane] + s_red[1][m][8u + lane]) +
                                            (s_red[2][m][8u + lane] + s_red[3][m][8u + lane]);
                            y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + gn] = bfloat(q4_silu(g) * u);
                        }
                    }
                }
            } else {
                const uint gn = n_tile * 16u + lane;
                if (gn < p.N) {
                    for (uint m = 0u; m < M; ++m) {
                        const float sum = (s_red[0][m][lane] + s_red[1][m][lane]) + (s_red[2][m][lane] + s_red[3][m][lane]);
                        y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + gn] = bfloat(sum);
                    }
                }
            }
        }
        return;
    }

    constexpr uint ELEMS = 2u * 16u;
    const size_t split_base = (static_cast<size_t>(n_tile) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                              static_cast<size_t>(ELEMS);
    if (tid < M * 16u) {
        const uint m = tid >> 4;
        const uint r = tid & 15u;
        partial[split_base + m * 16u + r] =
            (s_red[0][m][r] + s_red[1][m][r]) + (s_red[2][m][r] + s_red[3][m][r]);
    }
    threadgroup_barrier_all();
    __threadfence();

    if (tid == 0u) {
        const uint prev = atomicAdd(done + n_tile, 1u);
        const uint last = (prev == split_k - 1u) ? 1u : 0u;
        s_is_last = last;
        if (last != 0u) done[n_tile] = 0u;
    }
    threadgroup_barrier_all();

    if (s_is_last != 0u && sg_id == 0u && lane < TILE_OUT) {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
        const uint gn = n_tile * TILE_OUT + lane;
        if (gn < p.N) {
            for (uint m = 0u; m < M; ++m) {
                if constexpr (IS_SWIGLU) {
                    float g = 0.0f, u = 0.0f;
                    for (uint sp = 0u; sp < split_k; ++sp) {
                        const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS) + m * 16u;
                        g += q4q::q4_ldcg_f32(partial + base + lane);
                        u += q4q::q4_ldcg_f32(partial + base + 8u + lane);
                    }
                    y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + gn] = bfloat(q4_silu(g) * u);
                } else {
                    float sum = 0.0f;
                    for (uint sp = 0u; sp < split_k; ++sp) {
                        const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS) + m * 16u;
                        sum += q4q::q4_ldcg_f32(partial + base + lane);
                    }
                    y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + gn] = bfloat(sum);
                }
            }
        }
    }
}

// Small-M (S = 1..2) fused HC scale_silu + Marlin up + post_mix + inject GEMV (zero sW SMEM!).
template <int BITS>
__device__ __forceinline__ void hc_up_post_mix_marlin_gemv_impl(
    const bfloat* __restrict__ down,
    const bfloat* __restrict__ normed,
    const uint4* __restrict__ up_marlin,
    const uint* __restrict__ up_sb,
    bfloat* __restrict__ mixed_out,
    bfloat* __restrict__ inject_out,
    const MarlinHcUpParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;
    __shared__ bfloat s_silu[2u][256u];  // 1 KiB
    __shared__ float s_mix[4u][2u][16u];  // 512 B

    const uint d_block = tgid.x * 16u;
    const uint S = min(p.S, 2u);
    if (d_block >= p.D || S == 0u) return;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const float inv_hc = 1.0f / static_cast<float>(p.HC);
    const uint K = p.lowrank;
    const uint k_tiles = K >> 6;
    const uint n_tile_warp = (sg_id * p.D + d_block) >> 4;
    const size_t warp_tile_base = static_cast<size_t>(n_tile_warp) * static_cast<size_t>(k_tiles);

    if (tgid.x == 0u && p.emit_inject != 0u && tid < S * p.HC) {
        const uint m = tid / p.HC;
        const uint cc = tid - m * p.HC;
        const float dv = static_cast<float>(down[static_cast<size_t>(m) * static_cast<size_t>(p.down_dim) + K + cc]) * inv_hc;
        inject_out[static_cast<size_t>(m) * static_cast<size_t>(p.HC) + cc] = bfloat(2.0f * q4_sigmoid(dv));
    }

    for (uint idx = tid; idx < S * K; idx += 128u) {
        const uint m = idx / K;
        const uint k = idx - m * K;
        const float v = static_cast<float>(down[static_cast<size_t>(m) * static_cast<size_t>(p.down_dim) + k]) * inv_hc;
        s_silu[m][k] = bfloat(q4_silu(v));
    }
    threadgroup_barrier_all();

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (S == 1u) {
        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
            marlin_dot_k64_1row<BITS, false>(
                s_silu[0], kt * BK, up_marlin + tile_idx * W_STRIDE_U4, up_sb + tile_idx * 16u, lane, a00, a01);
        }
    } else {
        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
            marlin_dot_k64_2row<BITS, false>(
                s_silu[0], s_silu[1], kt * BK, up_marlin + tile_idx * W_STRIDE_U4, up_sb + tile_idx * 16u, lane,
                a00, a01, a10, a11);
        }
    }

    const size_t hc_d = static_cast<size_t>(p.HC) * static_cast<size_t>(p.D);
    a00 = reduce_tid4(a00);
    a01 = reduce_tid4(a01);
    if (tid4 == 0u) {
        const float n0 = static_cast<float>(normed[static_cast<size_t>(sg_id) * p.D + d_block + gid]);
        const float n1 = static_cast<float>(normed[static_cast<size_t>(sg_id) * p.D + d_block + gid + 8u]);
        s_mix[sg_id][0][gid] = q4_sigmoid(a00) * n0;
        s_mix[sg_id][0][8u + gid] = q4_sigmoid(a01) * n1;
    }
    if (S == 2u) {
        a10 = reduce_tid4(a10);
        a11 = reduce_tid4(a11);
        if (tid4 == 0u) {
            const float n0 = static_cast<float>(normed[hc_d + static_cast<size_t>(sg_id) * p.D + d_block + gid]);
            const float n1 = static_cast<float>(normed[hc_d + static_cast<size_t>(sg_id) * p.D + d_block + gid + 8u]);
            s_mix[sg_id][1][gid] = q4_sigmoid(a10) * n0;
            s_mix[sg_id][1][8u + gid] = q4_sigmoid(a11) * n1;
        }
    }
    threadgroup_barrier_all();

    if (tid < S * 16u) {
        const uint m = tid >> 4;
        const uint c = tid & 15u;
        const uint gd = d_block + c;
        if (gd < p.D) {
            const float sum = (s_mix[0][m][c] + s_mix[1][m][c]) + (s_mix[2][m][c] + s_mix[3][m][c]);
            mixed_out[static_cast<size_t>(m) * static_cast<size_t>(p.D) + gd] = bfloat(sum * inv_hc);
        }
    }
}

// Small-S (S = 1..2) Direct Marlin MoE Gate+Up+SwiGLU GEMV (zero sW SMEM -> 16 CTAs/SM!):
__device__ __forceinline__ void moe_marlin_gemv_gate_up_swiglu_4b_impl(
    const bfloat* __restrict__ x,
    const int* __restrict__ top_idx,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const MarlinMoeParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    __shared__ float s_g[4u][8u];
    __shared__ float s_u[4u][8u];

    const uint pair_tile = tgid.x;
    const uint k_slot = tgid.y;
    const uint s = tgid.z;
    const uint pair_per_expert = (p.I + 7u) >> 3;
    if (pair_tile >= pair_per_expert || k_slot >= p.top_k || s >= p.S) return;

    const uint slot = s * p.top_k + k_slot;
    const uint expert = static_cast<uint>(top_idx[slot]);
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.D;
    const uint k_tiles = K >> 6;
    const size_t tile_base =
        (static_cast<size_t>(expert) * static_cast<size_t>(pair_per_expert) + static_cast<size_t>(pair_tile)) *
        static_cast<size_t>(k_tiles);
    const bfloat* xr = x + static_cast<size_t>(s) * static_cast<size_t>(K);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint kt = sg_id; kt < k_tiles; kt += 4u) {
        const size_t tile_idx = tile_base + static_cast<size_t>(kt);
        marlin_dot_k64_1row<4>(xr, kt * BK, gu_marlin + tile_idx * 32u, sb_marlin + tile_idx * 16u, lane, g_acc, u_acc);
    }
    g_acc = reduce_tid4(g_acc);
    u_acc = reduce_tid4(u_acc);
    if (tid4 == 0u) {
        s_g[sg_id][gid] = g_acc;
        s_u[sg_id][gid] = u_acc;
    }
    threadgroup_barrier_all();

    if (sg_id == 0u && lane < 8u) {
        const uint gn = pair_tile * 8u + lane;
        if (gn < p.I) {
            const float g = (s_g[0][lane] + s_g[1][lane]) + (s_g[2][lane] + s_g[3][lane]);
            const float u = (s_u[0][lane] + s_u[1][lane]) + (s_u[2][lane] + s_u[3][lane]);
            inter_out[static_cast<size_t>(slot) * static_cast<size_t>(p.I) + gn] = bfloat(q4_silu(g) * u);
        }
    }
}

// Small-S (S = 1..2) Fused Marlin MoE Down + Weighted Sum + Shared Combine GEMV (zero sW SMEM!):
__device__ __forceinline__ void moe_marlin_gemv_down_combine_4b_impl(
    const bfloat* __restrict__ inter,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weights,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    const bfloat* __restrict__ shared_out,
    const bfloat* __restrict__ shared_gate_logit,
    bfloat* __restrict__ block_out,
    const MarlinMoeParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    __shared__ float s_acc[4u][16u];

    const uint n_tile = tgid.x;
    const uint s = tgid.y;
    const uint n_tiles_expert = (p.D + 15u) >> 4;
    if (n_tile >= n_tiles_expert || s >= p.S) return;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.I;
    const uint k_tiles = K >> 6;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint k_slot = sg_id; k_slot < p.top_k; k_slot += 4u) {
        const uint slot = s * p.top_k + k_slot;
        const uint expert = static_cast<uint>(top_idx[slot]);
        const float wt = top_weights[slot];
        const bfloat* xr = inter + static_cast<size_t>(slot) * static_cast<size_t>(K);
        const size_t tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(n_tiles_expert) + static_cast<size_t>(n_tile)) *
            static_cast<size_t>(k_tiles);

        float a0 = 0.0f, a1 = 0.0f;
        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const size_t tile_idx = tile_base + static_cast<size_t>(kt);
            marlin_dot_k64_1row<4>(xr, kt * BK, down_marlin + tile_idx * 32u, sb_marlin + tile_idx * 16u, lane, a0, a1);
        }
        sum0 = fmaf(a0, wt, sum0);
        sum1 = fmaf(a1, wt, sum1);
    }

    sum0 = reduce_tid4(sum0);
    sum1 = reduce_tid4(sum1);
    if (tid4 == 0u) {
        s_acc[sg_id][gid] = sum0;
        s_acc[sg_id][8u + gid] = sum1;
    }
    threadgroup_barrier_all();

    if (sg_id == 0u && lane < 16u) {
        const uint gn = n_tile * 16u + lane;
        if (gn < p.D) {
            const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
            const float sh = static_cast<float>(shared_out[static_cast<size_t>(s) * static_cast<size_t>(p.D) + gn]);
            const float routed = (s_acc[0][lane] + s_acc[1][lane]) + (s_acc[2][lane] + s_acc[3][lane]);
            block_out[static_cast<size_t>(s) * static_cast<size_t>(p.D) + gn] = bfloat(fmaf(sg, sh, routed));
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

}  // namespace marlin_detail

// -----------------------------------------------------------------------------------------------
// Entry points
// -----------------------------------------------------------------------------------------------

Q4_KERNEL marlin_repack_4b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_4b_tile(w_q, scales, biases, out_w, out_sb, tg.x, tg.y, tg.z, p.N, p.K,
                                  marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_8b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_8b_tile(w_q, scales, biases, out_w, out_sb, tg.x, tg.y, tg.z, p.N, p.K,
                                  marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_6b_to_8b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_6b_to_8b_tile(w_q, scales, biases, out_w, out_sb, tg.x, tg.y, tg.z, p.N, p.K,
                                        marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_gate_up_4b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_gate_up_tile<4>(gate_w, gate_s, gate_b, up_w, up_s, up_b, out_w, out_sb,
                                          tg.x, tg.y, tg.z, p.N, p.K, marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_gate_up_8b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_gate_up_tile<8>(gate_w, gate_s, gate_b, up_w, up_s, up_b, out_w, out_sb,
                                          tg.x, tg.y, tg.z, p.N, p.K, marlin_detail::ctz_u32(p.G));
}

#define MARLIN_GEMM_ARGS                                                                               \
    Q4_GRID_PARAM, const bfloat* __restrict__ x, const uint4* __restrict__ w_marlin,                   \
        const uint* __restrict__ sb_marlin, bfloat* __restrict__ y, float* __restrict__ partial,       \
        uint* __restrict__ done, const marlin_detail::MarlinGemmParams p

#define MARLIN_HC_UP_ARGS                                                                              \
    Q4_GRID_PARAM, const bfloat* __restrict__ down, const bfloat* __restrict__ normed,                 \
        const uint4* __restrict__ up_marlin, const uint* __restrict__ up_sb,                           \
        bfloat* __restrict__ mixed_out, bfloat* __restrict__ inject_out,                               \
        const marlin_detail::MarlinHcUpParams p

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

Q4_KERNEL_BOUNDS(128, 6) qmm_marlin16_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin32_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin16_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<8, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin32_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<8, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 6) qmm_marlin_swiglu16_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_swiglu_impl<4, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin_swiglu32_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_swiglu_impl<4, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin_swiglu16_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_swiglu_impl<8, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin_swiglu32_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_swiglu_impl<8, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 4) hc_up_post_mix_marlin16_4b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<4, 16u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 3) hc_up_post_mix_marlin32_4b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<4, 32u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) hc_up_post_mix_marlin16_8b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<8, 16u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 2) hc_up_post_mix_marlin32_8b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<8, 32u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}

Q4_KERNEL moe_build_marlin_tasks_native(
    Q4_GRID_PARAM,
    const int* __restrict__ top_idx,
    uint* __restrict__ expert_offsets,
    uint* __restrict__ sorted_slots,
    uint2* __restrict__ tasks,
    uint* __restrict__ tasks_meta,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    (void)q4_block_offset;
    marlin_detail::build_marlin_tasks_impl(top_idx, expert_offsets, sorted_slots, tasks, tasks_meta, p);
}

Q4_KERNEL_BOUNDS(64, 10) moe_marlin_gate_up_swiglu_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_gate_up_swiglu_4b_impl(x, sorted_slots, tasks, tasks_meta, gu_marlin, sb_marlin,
                                                     inter_out, p, threadgroup_position_in_grid().x);
}

Q4_KERNEL_BOUNDS(64, 10) moe_marlin_down_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ expert_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_down_4b_impl(inter, sorted_slots, top_weights, tasks, tasks_meta, down_marlin,
                                           sb_marlin, expert_out, p, threadgroup_position_in_grid().x);
}

Q4_KERNEL_BOUNDS(64, 8) qmm_marlin_bn32_16_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_bn32_impl<4, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(64, 6) qmm_marlin_bn32_32_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_bn32_impl<4, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(64, 8) qmm_marlin_bn32_16_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_bn32_impl<8, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(64, 6) qmm_marlin_bn32_32_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_bn32_impl<8, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 6) qmv_marlin_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmv_marlin_impl<4, false>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmv_marlin_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmv_marlin_impl<8, false>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmv_marlin_swiglu_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmv_marlin_impl<4, true>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmv_marlin_swiglu_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmv_marlin_impl<8, true>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_marlin_gemv_4b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_gemv_impl<4>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_marlin_gemv_8b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_gemv_impl<8>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) moe_marlin_gemv_gate_up_swiglu_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const int* __restrict__ top_idx,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_gemv_gate_up_swiglu_4b_impl(x, top_idx, gu_marlin, sb_marlin, inter_out, p,
                                                          threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) moe_marlin_gemv_down_combine_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weights,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    const bfloat* __restrict__ shared_out,
    const bfloat* __restrict__ shared_gate_logit,
    bfloat* __restrict__ block_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_gemv_down_combine_4b_impl(inter, top_idx, top_weights, down_marlin, sb_marlin,
                                                        shared_out, shared_gate_logit, block_out, p,
                                                        threadgroup_position_in_grid());
}

#else
#define MARLIN_STUB_GEMM(NAME) \
    Q4_KERNEL NAME(MARLIN_GEMM_ARGS) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)x; (void)w_marlin; (void)sb_marlin; (void)y; (void)partial; (void)done; (void)p; }
#define MARLIN_STUB_HC(NAME) \
    Q4_KERNEL NAME(MARLIN_HC_UP_ARGS) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)down; (void)normed; (void)up_marlin; (void)up_sb; (void)mixed_out; (void)inject_out; (void)p; }

MARLIN_STUB_GEMM(qmm_marlin16_4b)
MARLIN_STUB_GEMM(qmm_marlin32_4b)
MARLIN_STUB_GEMM(qmm_marlin16_8b)
MARLIN_STUB_GEMM(qmm_marlin32_8b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu16_4b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu32_4b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu16_8b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu32_8b)
MARLIN_STUB_HC(hc_up_post_mix_marlin16_4b)
MARLIN_STUB_HC(hc_up_post_mix_marlin32_4b)
MARLIN_STUB_HC(hc_up_post_mix_marlin16_8b)
MARLIN_STUB_HC(hc_up_post_mix_marlin32_8b)
MARLIN_STUB_GEMM(qmm_marlin_bn32_16_4b)
MARLIN_STUB_GEMM(qmm_marlin_bn32_32_4b)
MARLIN_STUB_GEMM(qmm_marlin_bn32_16_8b)
MARLIN_STUB_GEMM(qmm_marlin_bn32_32_8b)
MARLIN_STUB_GEMM(qmv_marlin_4b)
MARLIN_STUB_GEMM(qmv_marlin_8b)
MARLIN_STUB_GEMM(qmv_marlin_swiglu_4b)
MARLIN_STUB_GEMM(qmv_marlin_swiglu_8b)
MARLIN_STUB_HC(hc_up_post_mix_marlin_gemv_4b)
MARLIN_STUB_HC(hc_up_post_mix_marlin_gemv_8b)

Q4_KERNEL moe_marlin_gemv_gate_up_swiglu_4b(
    Q4_GRID_PARAM, const bfloat* __restrict__ a, const int* __restrict__ b, const uint4* __restrict__ c,
    const uint* __restrict__ d, bfloat* __restrict__ e, const marlin_detail::MarlinMoeParams p
) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)a; (void)b; (void)c; (void)d; (void)e; (void)p; }

Q4_KERNEL moe_marlin_gemv_down_combine_4b(
    Q4_GRID_PARAM, const bfloat* __restrict__ a, const int* __restrict__ b, const float* __restrict__ c,
    const uint4* __restrict__ d, const uint* __restrict__ e, const bfloat* __restrict__ f,
    const bfloat* __restrict__ g, bfloat* __restrict__ h, const marlin_detail::MarlinMoeParams p
) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)p; }

Q4_KERNEL moe_build_marlin_tasks_native(
    Q4_GRID_PARAM, const int* __restrict__ a, uint* __restrict__ b, uint* __restrict__ c,
    uint2* __restrict__ d, uint* __restrict__ e, const marlin_detail::MarlinMoeParams p
) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)a; (void)b; (void)c; (void)d; (void)e; (void)p; }

Q4_KERNEL moe_marlin_gate_up_swiglu_4b(
    Q4_GRID_PARAM, const bfloat* __restrict__ a, const uint* __restrict__ b, const uint2* __restrict__ c,
    const uint* __restrict__ d, const uint4* __restrict__ e, const uint* __restrict__ f,
    bfloat* __restrict__ g, const marlin_detail::MarlinMoeParams p
) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)p; }

Q4_KERNEL moe_marlin_down_4b(
    Q4_GRID_PARAM, const bfloat* __restrict__ a, const uint* __restrict__ b, const float* __restrict__ c,
    const uint2* __restrict__ d, const uint* __restrict__ e, const uint4* __restrict__ f,
    const uint* __restrict__ g, bfloat* __restrict__ h, const marlin_detail::MarlinMoeParams p
) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)p; }

#undef MARLIN_STUB_HC
#undef MARLIN_STUB_GEMM
#endif

#undef MARLIN_HC_UP_ARGS
#undef MARLIN_GEMM_ARGS
