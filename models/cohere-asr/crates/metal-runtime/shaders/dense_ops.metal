#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Dense BF16 GEMV / GEMM (with Metal 4 NAX fast path) + Q8/Q4 Quantization
// ============================================================================

/// BF16 matrix-vector multiply: y[n] = dot(x[0..K], W[n, 0..K]) + bias[n] (optional).
/// Grid: (ceil(N / 4), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups = 4 rows/tg).
kernel void bf16_gemv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const bfloat* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;

    uint k4 = k_dim / 4;
    for (uint i = tiisg; i < k4; i += 32) {
        uint base = i * 4;
        float4 xv = float4(float(x[base]), float(x[base + 1]), float(x[base + 2]), float(x[base + 3]));
        float4 wv = float4(float(w_row[base]), float(w_row[base + 1]), float(w_row[base + 2]), float(w_row[base + 3]));
        acc += dot(xv, wv);
    }
    uint rem = k4 * 4 + tiisg;
    if (rem < k_dim) {
        acc += float(x[rem]) * float(w_row[rem]);
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        if (has_bias != 0) acc += float(bias[row]);
        y[row] = bfloat(acc);
    }
}

/// Batched BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (optional).
/// Uses Metal 4 NAX tensor_ops::matmul2d on M5+ with portable tiled fallback.
kernel void bf16_gemm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= m_dim || col >= n_dim) return;

    device const bfloat* x_row = x + (ulong)row * (ulong)k_dim;
    device const bfloat* w_row = w + (ulong)col * (ulong)k_dim;
    float acc = 0.0f;
    uint k4 = k_dim / 4;
    for (uint i = 0; i < k4; ++i) {
        uint b = i * 4;
        float4 xv = float4(float(x_row[b]), float(x_row[b + 1]), float(x_row[b + 2]), float(x_row[b + 3]));
        float4 wv = float4(float(w_row[b]), float(w_row[b + 1]), float(w_row[b + 2]), float(w_row[b + 3]));
        acc += dot(xv, wv);
    }
    for (uint i = k4 * 4; i < k_dim; ++i) {
        acc += float(x_row[i]) * float(w_row[i]);
    }
    if (has_bias != 0) acc += float(bias[col]);
    y[(ulong)row * (ulong)n_dim + (ulong)col] = bfloat(acc);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Tiled Metal 4 NAX GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`) using
/// `mpp::tensor_ops::matmul2d` for interior 32x32 tiles and boundary-safe FP32
/// accumulation for partial edge tiles.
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
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    if (row0 + BM <= m_dim && col0 + BN <= n_dim && (k_dim % BK) == 0) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                    *reinterpret_cast<device const bfloat4*>(x + ulong(row0 + r) * ulong(k_dim) + ulong(k0 + c));
                *reinterpret_cast<threadgroup bfloat4*>(sB + idx) =
                    *reinterpret_cast<device const bfloat4*>(w + ulong(col0 + r) * ulong(k_dim) + ulong(k0 + c));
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
            if (has_bias != 0) {
                v += float(bias[col0 + c]);
            }
            y[ulong(row0 + r) * ulong(n_dim) + ulong(col0 + c)] = bfloat(v);
        }
        return;
    }

    // Boundary-safe fallback for trailing partial M/N tiles (4 simdgroups x 8 rows x 32 cols).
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
            uint gc = col0 + r;
            sB[idx] = (gc < n_dim && gk < k_dim) ? w[ulong(gc) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col0 + c < n_dim) {
            for (uint k = 0; k < BK; ++k) {
                float bv = float(sB[c * BK + k]);
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; ++r) {
                    acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col0 + c < n_dim) {
        float bval = (has_bias != 0) ? float(bias[col0 + c]) : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < m_dim) {
                y[ulong(gr) * ulong(n_dim) + ulong(col0 + c)] = bfloat(acc[r] + bval);
            }
        }
    }
}
#endif

/// Adds bias[N] to every row of Y[M, N] in-place.
kernel void add_bias_rows_bf16(
    device bfloat* y [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    constant uint& m_dim [[buffer(2)]],
    constant uint& n_dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= n_dim || gid.y >= m_dim) return;
    ulong idx = (ulong)gid.y * (ulong)n_dim + (ulong)gid.x;
    y[idx] = bfloat(float(y[idx]) + float(bias[gid.x]));
}

// ============================================================================
// Load-time GPU Online Affine Quantization (Group size = 64)
// ============================================================================

kernel void requantize_bf16_q8(
    device const bfloat* src [[buffer(0)]],
    device uchar* q_out [[buffer(1)]],
    device bfloat* scales [[buffer(2)]],
    device bfloat* zeros [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint g = gid.x;
    uint row = gid.y;
    uint num_groups = (k_dim + 63) / 64;
    if (row >= n_rows || g >= num_groups) return;

    uint k0 = g * 64;
    uint k1 = min(k0 + 64, k_dim);
    device const bfloat* rptr = src + (ulong)row * (ulong)k_dim;
    float mn = 1e30f;
    float mx = -1e30f;
    for (uint k = k0; k < k1; ++k) {
        float v = float(rptr[k]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    float scale = (mx - mn) / 255.0f;
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    ulong gidx = (ulong)row * (ulong)num_groups + (ulong)g;
    scales[gidx] = bfloat(scale);
    zeros[gidx] = bfloat(mn);

    device uchar* dst = q_out + (ulong)row * (ulong)k_dim;
    for (uint k = k0; k < k1; ++k) {
        float q = clamp(rint((float(rptr[k]) - mn) * inv_scale), 0.0f, 255.0f);
        dst[k] = uchar(q);
    }
}

kernel void requantize_bf16_q4(
    device const bfloat* src [[buffer(0)]],
    device uchar* q_out [[buffer(1)]],
    device bfloat* scales [[buffer(2)]],
    device bfloat* zeros [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint g = gid.x;
    uint row = gid.y;
    uint num_groups = (k_dim + 63) / 64;
    if (row >= n_rows || g >= num_groups) return;

    uint k0 = g * 64;
    uint k1 = min(k0 + 64, k_dim);
    device const bfloat* rptr = src + (ulong)row * (ulong)k_dim;
    float mn = 1e30f;
    float mx = -1e30f;
    for (uint k = k0; k < k1; ++k) {
        float v = float(rptr[k]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    float scale = (mx - mn) / 15.0f;
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    ulong gidx = (ulong)row * (ulong)num_groups + (ulong)g;
    scales[gidx] = bfloat(scale);
    zeros[gidx] = bfloat(mn);

    uint packed_cols = (k_dim + 1) / 2;
    device uchar* dst = q_out + (ulong)row * (ulong)packed_cols;
    for (uint k = k0; k < k1; k += 2) {
        float q0 = clamp(rint((float(rptr[k]) - mn) * inv_scale), 0.0f, 15.0f);
        float q1 = (k + 1 < k1) ? clamp(rint((float(rptr[k + 1]) - mn) * inv_scale), 0.0f, 15.0f) : 0.0f;
        dst[k / 2] = uchar(uint(q0) | (uint(q1) << 4));
    }
}

kernel void qmv_affine_8b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    uint num_groups = (k_dim + 63) / 64;
    device const uchar* w_row = wq + (ulong)row * (ulong)k_dim;
    device const bfloat* s_row = scales + (ulong)row * (ulong)num_groups;
    device const bfloat* z_row = zeros + (ulong)row * (ulong)num_groups;

    float acc = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
        float sc = float(s_row[g]);
        float zr = float(z_row[g]);
        uint k0 = g * 64;
        uint idx0 = k0 + tiisg * 2;
        if (idx0 < k_dim) {
            float w0 = float(w_row[idx0]) * sc + zr;
            acc += float(x[idx0]) * w0;
        }
        if (idx0 + 1 < k_dim) {
            float w1 = float(w_row[idx0 + 1]) * sc + zr;
            acc += float(x[idx0 + 1]) * w1;
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        if (has_bias != 0) acc += float(bias[row]);
        y[row] = bfloat(acc);
    }
}

kernel void qmv_affine_4b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    uint num_groups = (k_dim + 63) / 64;
    uint packed_cols = (k_dim + 1) / 2;
    device const uchar* w_row = wq + (ulong)row * (ulong)packed_cols;
    device const bfloat* s_row = scales + (ulong)row * (ulong)num_groups;
    device const bfloat* z_row = zeros + (ulong)row * (ulong)num_groups;

    float acc = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
        float sc = float(s_row[g]);
        float zr = float(z_row[g]);
        uint p_idx = g * 32 + tiisg;
        uint k_idx = p_idx * 2;
        if (k_idx < k_dim) {
            uchar byte_v = w_row[p_idx];
            float w0 = float(byte_v & 0xFu) * sc + zr;
            acc += float(x[k_idx]) * w0;
            if (k_idx + 1 < k_dim) {
                float w1 = float(byte_v >> 4) * sc + zr;
                acc += float(x[k_idx + 1]) * w1;
            }
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        if (has_bias != 0) acc += float(bias[row]);
        y[row] = bfloat(acc);
    }
}

kernel void qmm_affine_8b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= m_dim || col >= n_dim) return;

    uint num_groups = (k_dim + 63) / 64;
    device const bfloat* x_row = x + (ulong)row * (ulong)k_dim;
    device const uchar* w_row = wq + (ulong)col * (ulong)k_dim;
    device const bfloat* s_row = scales + (ulong)col * (ulong)num_groups;
    device const bfloat* z_row = zeros + (ulong)col * (ulong)num_groups;

    float acc = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
        float sc = float(s_row[g]);
        float zr = float(z_row[g]);
        uint k0 = g * 64;
        uint k1 = min(k0 + 64, k_dim);
        for (uint k = k0; k < k1; ++k) {
            acc += float(x_row[k]) * (float(w_row[k]) * sc + zr);
        }
    }
    if (has_bias != 0) acc += float(bias[col]);
    y[(ulong)row * (ulong)n_dim + (ulong)col] = bfloat(acc);
}

kernel void qmm_affine_4b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= m_dim || col >= n_dim) return;

    uint num_groups = (k_dim + 63) / 64;
    uint packed_cols = (k_dim + 1) / 2;
    device const bfloat* x_row = x + (ulong)row * (ulong)k_dim;
    device const uchar* w_row = wq + (ulong)col * (ulong)packed_cols;
    device const bfloat* s_row = scales + (ulong)col * (ulong)num_groups;
    device const bfloat* z_row = zeros + (ulong)col * (ulong)num_groups;

    float acc = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
        float sc = float(s_row[g]);
        float zr = float(z_row[g]);
        uint k0 = g * 64;
        uint k1 = min(k0 + 64, k_dim);
        for (uint k = k0; k < k1; k += 2) {
            uchar bv = w_row[k / 2];
            acc += float(x_row[k]) * (float(bv & 0xFu) * sc + zr);
            if (k + 1 < k1) {
                acc += float(x_row[k + 1]) * (float(bv >> 4) * sc + zr);
            }
        }
    }
    if (has_bias != 0) acc += float(bias[col]);
    y[(ulong)row * (ulong)n_dim + (ulong)col] = bfloat(acc);
}

// ============================================================================
// Elementwise Ops: RMSNorm, SwiGLU, Scaled Residual Add, Casts
// ============================================================================

/// Per-row RMSNorm: y = weight * (x * rsqrt(mean(x^2) + eps)).
/// Grid: (M, 1, 1), Threadgroup: (min(256, next_pow2), 1, 1) (uses 256 threads).
kernel void rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& d_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float partial[8];
    uint sg = tid / 32;
    uint lane = tid % 32;

    device const bfloat* xr = x + (ulong)row * (ulong)d_dim;
    device bfloat* yr = y + (ulong)row * (ulong)d_dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = float(xr[i]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) partial[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31) / 32;
    float total = 0.0f;
    if (tid == 0) {
        for (uint s = 0; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrt(total / float(d_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];

    for (uint i = tid; i < d_dim; i += tg_size) {
        bfloat normed = bfloat(float(xr[i]) * inv_rms);
        yr[i] = bfloat(float(weight[i]) * float(normed));
    }
}

/// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i].
kernel void swiglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = float(gate[gid]);
    float s = g / (1.0f + exp(-g));
    out[gid] = bfloat(s * float(up[gid]));
}

/// Scaled residual add: dst[i] = a[i] + scale * b[i].
kernel void add_scaled_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bfloat(float(a[gid]) + scale * float(b[gid]));
}

kernel void f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bfloat(src[gid]);
}
