#include "common.cuh"

// ============================================================================
// ACE-Music Dense BF16 & Group-32 Quantized Linear Projections, Norms,
// Activations, and Looped-Transformer Orthogonal Boundary Injection
// (mirrors shaders/dense_ops.metal)
// ============================================================================

namespace ace_dense_detail {

__device__ __forceinline__ float safe_silu(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + expf(-x)));
}

__device__ __forceinline__ void bf16_gemm_32x32_impl(
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 40u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint a_r0 = sg_m * 16u + gid;
    const uint a_r1 = a_r0 + 8u;
    const uint b_r0 = sg_n * 16u + gid;
    const uint b_r1 = b_r0 + 8u;
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#else
    (void)sgitg;
    (void)lane;
    const uint r_base = (tid >> 4) << 2;
    const uint c_base = (tid & 15u) << 1;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#endif

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
        const uint r = tid >> 2;
        const uint c = (tid & 3u) << 3;
        const uint gr = row0 + r;
        const uint gc = col0 + r;

        ushort* dst_a = sA + r * BK_PAD + c;
        if (gr < m_dim) {
            const bf16_t* xp = x + static_cast<ulong>(gr) * static_cast<ulong>(k_dim) + (k0 + c);
            if (full_k && x_vec) {
                *reinterpret_cast<uint4*>(dst_a) = __ldg(reinterpret_cast<const uint4*>(xp));
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
        }

        ushort* dst_b = sB + r * BK_PAD + c;
        if (gc < n_dim) {
            const bf16_t* wp = w + static_cast<ulong>(gc) * static_cast<ulong>(k_dim) + (k0 + c);
            if (full_k && w_vec) {
                *reinterpret_cast<uint4*>(dst_b) = __ldg(reinterpret_cast<const uint4*>(wp));
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dst_b[i] = (k0 + c + i < k_dim) ? __ldg(wp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_b) = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (uint kk = 0u; kk < BK; kk += 16u) {
            const uint k_lo = kk + tid4 * 2u;
            const uint k_hi = k_lo + 8u;

            uint a[4];
            a[0] = tensa_pack_bf16x2(sA[a_r0 * BK_PAD + k_lo], sA[a_r0 * BK_PAD + k_lo + 1u]);
            a[1] = tensa_pack_bf16x2(sA[a_r1 * BK_PAD + k_lo], sA[a_r1 * BK_PAD + k_lo + 1u]);
            a[2] = tensa_pack_bf16x2(sA[a_r0 * BK_PAD + k_hi], sA[a_r0 * BK_PAD + k_hi + 1u]);
            a[3] = tensa_pack_bf16x2(sA[a_r1 * BK_PAD + k_hi], sA[a_r1 * BK_PAD + k_hi + 1u]);

            uint b0[2];
            b0[0] = tensa_pack_bf16x2(sB[b_r0 * BK_PAD + k_lo], sB[b_r0 * BK_PAD + k_lo + 1u]);
            b0[1] = tensa_pack_bf16x2(sB[b_r0 * BK_PAD + k_hi], sB[b_r0 * BK_PAD + k_hi + 1u]);
            tensa_mma_m16n8k16_bf16(c0, a, b0, c0);

            uint b1[2];
            b1[0] = tensa_pack_bf16x2(sB[b_r1 * BK_PAD + k_lo], sB[b_r1 * BK_PAD + k_lo + 1u]);
            b1[1] = tensa_pack_bf16x2(sB[b_r1 * BK_PAD + k_hi], sB[b_r1 * BK_PAD + k_hi + 1u]);
            tensa_mma_m16n8k16_bf16(c1, a, b1, c1);
        }
#else
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = bf16_to_f32(sB[(c_base + 0u) * BK_PAD + kk]);
            const float b1 = bf16_to_f32(sB[(c_base + 1u) * BK_PAD + kk]);
#pragma unroll
            for (uint dr = 0u; dr < 4u; ++dr) {
                const float av = bf16_to_f32(sA[(r_base + dr) * BK_PAD + kk]);
                acc[dr * 2u + 0u] = fmaf(av, b0, acc[dr * 2u + 0u]);
                acc[dr * 2u + 1u] = fmaf(av, b1, acc[dr * 2u + 1u]);
            }
        }
#endif
        __syncthreads();
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint r0 = row0 + a_r0;
    const uint r1 = row0 + a_r1;
    const uint cb0 = col0 + sg_n * 16u + tid4 * 2u;
    const uint cb1 = cb0 + 8u;
    auto write_elem = [&](uint r, uint c, float v) {
        if (r < m_dim && c < n_dim) {
            if (has_bias != 0u) v += bf16_to_f32(bias[c]);
            y[static_cast<ulong>(r) * static_cast<ulong>(n_dim) + static_cast<ulong>(c)] =
                f32_to_bf16(v);
        }
    };
    write_elem(r0, cb0,      c0[0]);
    write_elem(r0, cb0 + 1u, c0[1]);
    write_elem(r1, cb0,      c0[2]);
    write_elem(r1, cb0 + 1u, c0[3]);
    write_elem(r0, cb1,      c1[0]);
    write_elem(r0, cb1 + 1u, c1[1]);
    write_elem(r1, cb1,      c1[2]);
    write_elem(r1, cb1 + 1u, c1[3]);
#else
#pragma unroll
    for (uint dr = 0u; dr < 4u; ++dr) {
        const uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
#pragma unroll
        for (uint dc = 0u; dc < 2u; ++dc) {
            const uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 2u + dc];
            if (has_bias != 0u) v += bf16_to_f32(bias[gc]);
            y[static_cast<ulong>(gr) * static_cast<ulong>(n_dim) + static_cast<ulong>(gc)] =
                f32_to_bf16(v);
        }
    }
#endif
}

__device__ __forceinline__ void bf16_gemm_64x64_impl(
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 40u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto swizzle_c4 = [](uint r, uint c4) -> uint { return (r << 2) | (c4 ^ ((r >> 1) & 3u)); };
    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;
    const uint warp_m_row = sg_m * 32u;
    const uint warp_n_row = sg_n * 32u;
    float acc[2][4][4] = {{{0.f}}};

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint r0 = tid >> 2;
    const uint r1 = r0 + 32u;
    const uint c4 = tid & 3u;
    const uint c_off = c4 << 3;
    const uint sw_0 = swizzle_c4(r0, c4);
    const uint sw_1 = swizzle_c4(r1, c4);

    const uint gr0 = row0 + r0, gr1 = row0 + r1;
    const uint gc0 = col0 + r0, gc1 = col0 + r1;
    const bf16_t* x_row0 = x + static_cast<ulong>(min(gr0, m_dim - 1u)) * static_cast<ulong>(k_dim);
    const bf16_t* x_row1 = x + static_cast<ulong>(min(gr1, m_dim - 1u)) * static_cast<ulong>(k_dim);
    const bf16_t* w_row0 = w + static_cast<ulong>(min(gc0, n_dim - 1u)) * static_cast<ulong>(k_dim);
    const bf16_t* w_row1 = w + static_cast<ulong>(min(gc1, n_dim - 1u)) * static_cast<ulong>(k_dim);

    auto load_scalar_u4 = [&](uint4* dst, const bf16_t* rp, uint k_start, bool valid) {
        ushort tmp[8];
        if (valid) {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) tmp[i] = (k_start + i < k_dim) ? __ldg(rp + k_start + i) : 0u;
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) tmp[i] = 0u;
        }
        *dst = *reinterpret_cast<const uint4*>(tmp);
    };

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < k_dim);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st] + sw_0, x_row0 + safe_kc, (gr0 < m_dim) && k_ok);
            tensa_cp_async_16_z(sA[st] + sw_1, x_row1 + safe_kc, (gr1 < m_dim) && k_ok);
        } else {
            load_scalar_u4(sA[st] + sw_0, x_row0, k0 + c_off, gr0 < m_dim);
            load_scalar_u4(sA[st] + sw_1, x_row1, k0 + c_off, gr1 < m_dim);
        }
        if (w_vec) {
            tensa_cp_async_16_z(sB[st] + sw_0, w_row0 + safe_kc, (gc0 < n_dim) && k_ok);
            tensa_cp_async_16_z(sB[st] + sw_1, w_row1 + safe_kc, (gc1 < n_dim) && k_ok);
        } else {
            load_scalar_u4(sB[st] + sw_0, w_row0, k0 + c_off, gc0 < n_dim);
            load_scalar_u4(sB[st] + sw_1, w_row1, k0 + c_off, gc1 < n_dim);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off  = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c4_off  = mat & 1u;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

#pragma unroll
        for (uint k_sub = 0u; k_sub < 2u; ++k_sub) {
            const uint c4_base = k_sub << 1;
            uint a_frag[2][4];
            tensa_ldmatrix_x4(a_frag[0], sA[st] + swizzle_c4(warp_m_row + 0u  + a_row_off, c4_base + a_c4_off));
            tensa_ldmatrix_x4(a_frag[1], sA[st] + swizzle_c4(warp_m_row + 16u + a_row_off, c4_base + a_c4_off));
            uint b_frag0[4], b_frag1[4];
            tensa_ldmatrix_x4(b_frag0, sB[st] + swizzle_c4(warp_n_row + 0u  + b_row_off, c4_base + b_c4_off));
            tensa_ldmatrix_x4(b_frag1, sB[st] + swizzle_c4(warp_n_row + 16u + b_row_off, c4_base + b_c4_off));
            const uint b0[2] = {b_frag0[0], b_frag0[1]};
            const uint b1[2] = {b_frag0[2], b_frag0[3]};
            const uint b2[2] = {b_frag1[0], b_frag1[1]};
            const uint b3[2] = {b_frag1[2], b_frag1[3]};
#pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                tensa_mma_m16n8k16_bf16(acc[mi][0], a_frag[mi], b0, acc[mi][0]);
                tensa_mma_m16n8k16_bf16(acc[mi][1], a_frag[mi], b1, acc[mi][1]);
                tensa_mma_m16n8k16_bf16(acc[mi][2], a_frag[mi], b2, acc[mi][2]);
                tensa_mma_m16n8k16_bf16(acc[mi][3], a_frag[mi], b3, acc[mi][3]);
            }
        }

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const bool aligned_pairs = ((n_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint rr0 = row0 + warp_m_row + mi * 16u + gid;
        const uint rr1 = rr0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            const uint cb = col0 + warp_n_row + ni * 8u + tid4 * 2u;
            if (cb + 1u < n_dim) {
                float bv0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cb)) : 0.0f;
                float bv1 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cb + 1u)) : 0.0f;
                if (rr0 < m_dim) {
                    uint pk = tensa_f32x2_to_bf16x2(acc[mi][ni][0] + bv0, acc[mi][ni][1] + bv1);
                    bf16_t* dst = y + static_cast<ulong>(rr0) * static_cast<ulong>(n_dim) + cb;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = pk;
                    else { dst[0] = pk & 0xffffu; dst[1] = pk >> 16; }
                }
                if (rr1 < m_dim) {
                    uint pk = tensa_f32x2_to_bf16x2(acc[mi][ni][2] + bv0, acc[mi][ni][3] + bv1);
                    bf16_t* dst = y + static_cast<ulong>(rr1) * static_cast<ulong>(n_dim) + cb;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = pk;
                    else { dst[0] = pk & 0xffffu; dst[1] = pk >> 16; }
                }
            } else if (cb < n_dim) {
                float bv0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cb)) : 0.0f;
                if (rr0 < m_dim) y[static_cast<ulong>(rr0) * static_cast<ulong>(n_dim) + cb] = f32_to_bf16(acc[mi][ni][0] + bv0);
                if (rr1 < m_dim) y[static_cast<ulong>(rr1) * static_cast<ulong>(n_dim) + cb] = f32_to_bf16(acc[mi][ni][2] + bv0);
            }
        }
    }
#else
    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];
    (void)sgitg;
    (void)lane;
    const uint r_base = (tid >> 4) << 3;
    const uint c_base = (tid & 15u) << 2;
    float acc[8][4];
#pragma unroll
    for (uint dr = 0u; dr < 8u; ++dr) {
#pragma unroll
        for (uint dc = 0u; dc < 4u; ++dc) {
            acc[dr][dc] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
#pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = pass * 32u + (tid >> 2);
            const uint c = (tid & 3u) << 3;
            const uint gr = row0 + r;
            const uint gc = col0 + r;

            ushort* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                const bf16_t* xp = x + static_cast<ulong>(gr) * static_cast<ulong>(k_dim) + (k0 + c);
                if (full_k && x_vec) {
                    *reinterpret_cast<uint4*>(dst_a) = __ldg(reinterpret_cast<const uint4*>(xp));
                } else {
#pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0u;
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
            }

            ushort* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                const bf16_t* wp = w + static_cast<ulong>(gc) * static_cast<ulong>(k_dim) + (k0 + c);
                if (full_k && w_vec) {
                    *reinterpret_cast<uint4*>(dst_b) = __ldg(reinterpret_cast<const uint4*>(wp));
                } else {
#pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        dst_b[i] = (k0 + c + i < k_dim) ? __ldg(wp + i) : 0u;
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dst_b) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float bv[4];
#pragma unroll
            for (uint dc = 0u; dc < 4u; ++dc) {
                bv[dc] = bf16_to_f32(sB[(c_base + dc) * BK_PAD + kk]);
            }
#pragma unroll
            for (uint dr = 0u; dr < 8u; ++dr) {
                const float av = bf16_to_f32(sA[(r_base + dr) * BK_PAD + kk]);
#pragma unroll
                for (uint dc = 0u; dc < 4u; ++dc) {
                    acc[dr][dc] = fmaf(av, bv[dc], acc[dr][dc]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint dr = 0u; dr < 8u; ++dr) {
        const uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
#pragma unroll
        for (uint dc = 0u; dc < 4u; ++dc) {
            const uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr][dc];
            if (has_bias != 0u) v += bf16_to_f32(bias[gc]);
            y[static_cast<ulong>(gr) * static_cast<ulong>(n_dim) + static_cast<ulong>(gc)] =
                f32_to_bf16(v);
        }
    }
#endif
}

}  // namespace ace_dense_detail

// Portable 16x16 tiled BF16 GEMM (y[M, N] = x[M, K] @ w[N, K]^T + bias, FP32 accumulate).
// Grid: (ceil(N / 16), ceil(M / 16), 1) blocks, Block: (16, 16, 1).
TENSA_KERNEL bf16_gemm_m3(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    constexpr uint TILE = 16u;
    __shared__ float sm_a[TILE][TILE + 1u];
    __shared__ float sm_b[TILE][TILE + 1u];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint3 tid = thread_position_in_threadgroup();
    const uint row = tgid.y * TILE + tid.y;
    const uint col = tgid.x * TILE + tid.x;
    float acc = 0.0f;

    for (uint k0 = 0u; k0 < k_dim; k0 += TILE) {
        const uint ka = k0 + tid.x;
        const uint kb = k0 + tid.y;
        sm_a[tid.y][tid.x] = (row < m_dim && ka < k_dim)
            ? bf16_to_f32(__ldg(x + static_cast<ulong>(row) * static_cast<ulong>(k_dim) + static_cast<ulong>(ka)))
            : 0.0f;
        sm_b[tid.y][tid.x] = (col < n_dim && kb < k_dim)
            ? bf16_to_f32(__ldg(w + static_cast<ulong>(col) * static_cast<ulong>(k_dim) + static_cast<ulong>(kb)))
            : 0.0f;
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < TILE; ++kk) {
            acc = fmaf(sm_a[tid.y][kk], sm_b[kk][tid.x], acc);
        }
        __syncthreads();
    }

    if (row < m_dim && col < n_dim) {
        if (has_bias != 0u) {
            acc += bf16_to_f32(bias[col]);
        }
        y[static_cast<ulong>(row) * static_cast<ulong>(n_dim) + static_cast<ulong>(col)] = f32_to_bf16(acc);
    }
}

// SM80+ Tensor Core (with tiled fallback) BF16 GEMM (32x32 tile).
// Grid: (ceil(N / 32), ceil(M / 32), 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL bf16_gemm_nax_32(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    ace_dense_detail::bf16_gemm_32x32_impl(
        x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid()
    );
}

// SM80+ Tensor Core (with tiled fallback) BF16 GEMM (64x64 tile).
// Grid: (ceil(N / 64), ceil(M / 64), 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL bf16_gemm_nax_64(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    ace_dense_detail::bf16_gemm_64x64_impl(
        x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid()
    );
}

// Group-32 symmetric INT8 GEMV / multi-row GEMM (w[N, K]: int8, scales[N, K/32]: bf16).
// Grid: (ceil(N / 4), M, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL qmm_int8_g32_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const signed char* w,
    const bf16_t* scales,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint simd_id = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= n_dim || m >= m_dim) return;

    const uint num_groups = k_dim >> 5;
    const bf16_t* x_row = x + static_cast<ulong>(m) * static_cast<ulong>(k_dim);
    const signed char* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    const bf16_t* s_row = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);

    float acc = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
        const uint k = (g << 5) + lane;
        const float sc = bf16_to_f32(__ldg(s_row + g));
        const float wv = static_cast<float>(__ldg(w_row + k)) * sc;
        acc = fmaf(bf16_to_f32(__ldg(x_row + k)), wv, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bf16_to_f32(bias[row]);
        y[static_cast<ulong>(m) * static_cast<ulong>(n_dim) + static_cast<ulong>(row)] = f32_to_bf16(acc);
    }
}

// Group-32 affine INT4 GEMV / multi-row GEMM.
// Grid: (ceil(N / 4), M, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL qmm_int4_g32_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* packed,
    const bf16_t* scales,
    const bf16_t* q_biases,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint simd_id = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= n_dim || m >= m_dim) return;

    const uint num_groups = k_dim >> 5;
    const uint packed_stride = k_dim >> 3;
    const bf16_t* x_row = x + static_cast<ulong>(m) * static_cast<ulong>(k_dim);
    const uint* p_row = packed + static_cast<ulong>(row) * static_cast<ulong>(packed_stride);
    const bf16_t* s_row = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
    const bf16_t* b_row = q_biases + static_cast<ulong>(row) * static_cast<ulong>(num_groups);

    float acc = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
        const uint word_idx = (g << 2) + (lane >> 3);
        const uint shift = (lane & 7u) << 2;
        const uint q = (__ldg(p_row + word_idx) >> shift) & 0xFu;
        const float sc = bf16_to_f32(__ldg(s_row + g));
        const float qb = bf16_to_f32(__ldg(b_row + g));
        const float wv = fmaf(static_cast<float>(q), sc, qb);
        acc = fmaf(bf16_to_f32(__ldg(x_row + ((g << 5) + lane))), wv, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bf16_to_f32(bias[row]);
        y[static_cast<ulong>(m) * static_cast<ulong>(n_dim) + static_cast<ulong>(row)] = f32_to_bf16(acc);
    }
}

// BF16 embedding table lookup: out[l, d] = table[token_ids[l], d].
// Grid: (D, L, 1).
TENSA_KERNEL embed_lookup_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* table,
    const uint* token_ids,
    bf16_t* out,
    uint seq_len,
    uint hidden_size,
    uint vocab_size
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint l = gid.y;
    if (d >= hidden_size || l >= seq_len) return;
    const uint tok = token_ids[l];
    const bf16_t val = (tok < vocab_size)
        ? table[static_cast<ulong>(tok) * static_cast<ulong>(hidden_size) + static_cast<ulong>(d)]
        : 0u;
    out[static_cast<ulong>(l) * static_cast<ulong>(hidden_size) + static_cast<ulong>(d)] = val;
}

// Qwen3.5 zero-centered RMSNorm ((1.0 + weight) * x / sqrt(mean(x^2) + eps)), FP32 reduction.
// Grid: (num_rows, 1, 1) blocks, Block: (256, 1, 1).
TENSA_KERNEL rmsnorm_offset_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* y,
    uint num_rows,
    uint dim,
    float eps
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;
    if (tgid >= num_rows) return;
    __shared__ float shared_sum[8];

    const ulong base = static_cast<ulong>(tgid) * static_cast<ulong>(dim);
    float partial = 0.0f;
    for (uint d = tid; d < dim; d += tg_size) {
        float v = bf16_to_f32(x[base + d]);
        partial = fmaf(v, v, partial);
    }
    const float sg = simd_sum(partial);
    const uint simd_id = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = shared_sum[0];
    for (uint d = tid; d < dim; d += tg_size) {
        float xv = bf16_to_f32(x[base + d]);
        float wv = 1.0f + bf16_to_f32(weight[d]);
        y[base + d] = f32_to_bf16(xv * inv_rms * wv);
    }
}

// GDN gated output RMSNorm (plain weight, NO +1, multiplied by FP32 SiLU(z)).
// Grid: (num_rows, 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL rmsnorm_gated_bf16(
    TENSA_GRID_PARAM,
    const float* x_f32,
    const bf16_t* z_bf16,
    const bf16_t* weight,
    bf16_t* y,
    uint num_rows,
    uint head_dim,
    float eps
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;
    if (tgid >= num_rows) return;
    __shared__ float shared_sum[4];

    const ulong base = static_cast<ulong>(tgid) * static_cast<ulong>(head_dim);
    float partial = 0.0f;
    for (uint d = tid; d < head_dim; d += tg_size) {
        float v = x_f32[base + d];
        partial = fmaf(v, v, partial);
    }
    const float sg = simd_sum(partial);
    const uint simd_id = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = shared_sum[0];
    for (uint d = tid; d < head_dim; d += tg_size) {
        float xv = x_f32[base + d];
        float zv = bf16_to_f32(z_bf16[base + d]);
        float silu_z = ace_dense_detail::safe_silu(zv);
        float normed = xv * inv_rms * bf16_to_f32(weight[d]);
        y[base + d] = f32_to_bf16(normed * silu_z);
    }
}

// Elementwise BF16 residual add: out[i] = a[i] + b[i] (safe in-place).
// Grid: (count, 1, 1).
TENSA_KERNEL add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = f32_to_bf16(bf16_to_f32(a[gid]) + bf16_to_f32(b[gid]));
}

// Per-column FP32 scaling of BF16 rows: out[r, d] = bfloat(float(x[r, d]) * scale[d]).
// Grid: (dim, num_rows, 1).
TENSA_KERNEL scale_rows_bf16_by_f32(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* scale,
    bf16_t* out,
    uint num_rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    out[idx] = f32_to_bf16(bf16_to_f32(x[idx]) * scale[d]);
}

// Looped Qwen3.5 boundary orthogonal injection.
// Grid: (M, 1, 1) blocks, Block: (256, 1, 1).
TENSA_KERNEL loop_ortho_inject_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* state,
    const bf16_t* write_buf,
    const float* decay,
    bf16_t* out,
    uint num_rows,
    uint dim,
    float ortho_eps,
    uint use_ortho
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;
    if (tgid >= num_rows) return;
    __shared__ float sh_rw[8];
    __shared__ float sh_ww[8];

    const ulong base = static_cast<ulong>(tgid) * static_cast<ulong>(dim);
    float alpha = 0.0f;

    if (use_ortho != 0u) {
        float partial_rw = 0.0f;
        float partial_ww = 0.0f;
        for (uint d = tid; d < dim; d += tg_size) {
            float r = bf16_to_f32(state[base + d]) * decay[d];
            float w = bf16_to_f32(write_buf[base + d]);
            partial_rw = fmaf(r, w, partial_rw);
            partial_ww = fmaf(w, w, partial_ww);
        }
        const float sg_rw = simd_sum(partial_rw);
        const float sg_ww = simd_sum(partial_ww);
        const uint simd_id = tid >> 5;
        const uint lane = tid & 31u;
        if (lane == 0u) {
            sh_rw[simd_id] = sg_rw;
            sh_ww[simd_id] = sg_ww;
        }
        __syncthreads();

        const uint num_sg = (tg_size + 31u) >> 5;
        if (simd_id == 0u) {
            float v_rw = (lane < num_sg) ? sh_rw[lane] : 0.0f;
            float v_ww = (lane < num_sg) ? sh_ww[lane] : 0.0f;
            float tot_rw = simd_sum(v_rw);
            float tot_ww = simd_sum(v_ww);
            if (lane == 0u) {
                sh_rw[0] = tot_rw / (tot_ww + ortho_eps);
            }
        }
        __syncthreads();
        alpha = sh_rw[0];
    }

    for (uint d = tid; d < dim; d += tg_size) {
        float r = bf16_to_f32(state[base + d]) * decay[d];
        float w = bf16_to_f32(write_buf[base + d]);
        float res = (use_ortho != 0u) ? (r - alpha * w) : r;
        out[base + d] = f32_to_bf16(res + w);
    }
}
