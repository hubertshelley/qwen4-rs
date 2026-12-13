#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Dense BF16 & Group-32 Quantized Linear Projections, Norms, Activations,
// and Looped-Transformer Orthogonal Boundary Injection (`clade:DES-438`).
// ============================================================================

inline float safe_silu(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + exp(-x)));
}

/// Portable Metal 3 tiled BF16 GEMM (`y[M, N] = x[M, K] @ w[N, K]^T + bias`, FP32 accumulate).
/// Grid: `(ceil(N / 16), ceil(M / 16), 1)` threadgroups, Threadgroup: `(16, 16, 1)`.
kernel void bf16_gemm_m3(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 16u;
    threadgroup float sm_a[TILE][TILE];
    threadgroup float sm_b[TILE][TILE];

    uint row = tgid.y * TILE + tid.y;
    uint col = tgid.x * TILE + tid.x;
    float acc = 0.0f;

    for (uint k0 = 0u; k0 < k_dim; k0 += TILE) {
        uint ka = k0 + tid.x;
        uint kb = k0 + tid.y;
        sm_a[tid.y][tid.x] = (row < m_dim && ka < k_dim)
            ? float(x[(ulong)row * (ulong)k_dim + (ulong)ka])
            : 0.0f;
        sm_b[tid.y][tid.x] = (col < n_dim && kb < k_dim)
            ? float(w[(ulong)col * (ulong)k_dim + (ulong)kb])
            : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < TILE; ++kk) {
            acc = fma(sm_a[tid.y][kk], sm_b[kk][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < m_dim && col < n_dim) {
        if (has_bias != 0u) {
            acc += float(bias[col]);
        }
        y[(ulong)row * (ulong)n_dim + (ulong)col] = bfloat(acc);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX BF16 GEMM (32x32 tile, dynamic K, FP32 accumulate).
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void bf16_gemm_nax_32(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(k_dim, m_dim));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(k_dim, n_dim));
    auto sA = tA.slice(0, int(row0));
    auto sB = tB.slice(0, int(col0));
    auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    mm.run(sA, sB, cT);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gc = col0 + uint(coord[0]);
            uint gr = row0 + uint(coord[1]);
            if (gr < m_dim && gc < n_dim) {
                float val = cT[i];
                if (has_bias != 0u) val += float(bias[gc]);
                y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
            }
        }
    }
}

/// Metal 4 NAX BF16 GEMM (64x64 tile, dynamic K, FP32 accumulate).
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void bf16_gemm_nax_64(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(k_dim, m_dim));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(k_dim, n_dim));
    auto sA = tA.slice(0, int(row0));
    auto sB = tB.slice(0, int(col0));
    auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    mm.run(sA, sB, cT);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gc = col0 + uint(coord[0]);
            uint gr = row0 + uint(coord[1]);
            if (gr < m_dim && gc < n_dim) {
                float val = cT[i];
                if (has_bias != 0u) val += float(bias[gc]);
                y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
            }
        }
    }
}
#endif

/// Group-32 symmetric INT8 GEMV / multi-row GEMM (`w[N, K]: int8_t`, `scales[N, K/32]: bfloat`).
/// `K` must be a multiple of 32.
/// Grid: `(ceil(N / 4), M, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int8_g32_bf16(
    device const bfloat* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    uint m = tgid.y;
    if (row >= n_dim || m >= m_dim) return;

    uint num_groups = k_dim >> 5;
    device const bfloat* x_row = x + (ulong)m * (ulong)k_dim;
    device const int8_t* w_row = w + (ulong)row * (ulong)k_dim;
    device const bfloat* s_row = scales + (ulong)row * (ulong)num_groups;

    float acc = 0.0f;
    for (uint g = 0u; g < num_groups; ++g) {
        uint k = (g << 5) + lane;
        float sc = float(s_row[g]);
        float wv = float(w_row[k]) * sc;
        acc = fma(float(x_row[k]), wv, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += float(bias[row]);
        y[(ulong)m * (ulong)n_dim + (ulong)row] = bfloat(acc);
    }
}

/// Group-32 affine INT4 GEMV / multi-row GEMM:
/// `packed[N, K/8]: uint32_t` (8 unsigned 4-bit nibbles LSB-first),
/// `scales[N, K/32]: bfloat`, `biases[N, K/32]: bfloat`.
/// Dequantizes as `w = float(q) * scale + bias`. `K` must be a multiple of 32.
/// Grid: `(ceil(N / 4), M, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void qmm_int4_g32_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* q_biases [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    uint m = tgid.y;
    if (row >= n_dim || m >= m_dim) return;

    uint num_groups = k_dim >> 5;
    uint packed_stride = k_dim >> 3;
    device const bfloat* x_row = x + (ulong)m * (ulong)k_dim;
    device const uint32_t* p_row = packed + (ulong)row * (ulong)packed_stride;
    device const bfloat* s_row = scales + (ulong)row * (ulong)num_groups;
    device const bfloat* b_row = q_biases + (ulong)row * (ulong)num_groups;

    float acc = 0.0f;
    // 32 lanes process 1 group of 32 weights per iteration: 4 uint32 words, 8 lanes per word?
    // Even simpler: each lane handles 1 element k = g*32 + lane.
    for (uint g = 0u; g < num_groups; ++g) {
        uint word_idx = (g << 2) + (lane >> 3);
        uint shift = (lane & 7u) << 2;
        uint q = (p_row[word_idx] >> shift) & 0xFu;
        float sc = float(s_row[g]);
        float qb = float(b_row[g]);
        float wv = fma(float(q), sc, qb);
        acc = fma(float(x_row[(g << 5) + lane]), wv, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += float(bias[row]);
        y[(ulong)m * (ulong)n_dim + (ulong)row] = bfloat(acc);
    }
}

/// BF16 embedding table lookup: `out[l, d] = table[token_ids[l], d]`.
/// Grid: `(D, L, 1)`.
kernel void embed_lookup_bf16(
    device const bfloat* table [[buffer(0)]],
    device const uint32_t* token_ids [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint l = gid.y;
    if (d >= hidden_size || l >= seq_len) return;
    uint tok = token_ids[l];
    bfloat val = (tok < vocab_size) ? table[(ulong)tok * (ulong)hidden_size + (ulong)d] : bfloat(0.0f);
    out[(ulong)l * (ulong)hidden_size + (ulong)d] = val;
}

/// Qwen3.5 zero-centered RMSNorm (`(1.0 + weight) * x / sqrt(mean(x^2) + eps)`), FP32 reduction.
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_offset_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float shared_sum[8];

    ulong base = (ulong)tgid * (ulong)dim;
    float partial = 0.0f;
    for (uint d = tid; d < dim; d += tg_size) {
        float v = float(x[base + d]);
        partial = fma(v, v, partial);
    }
    float sg = simd_sum(partial);
    uint simd_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sum[0];
    for (uint d = tid; d < dim; d += tg_size) {
        float xv = float(x[base + d]);
        float wv = 1.0f + float(weight[d]);
        y[base + d] = bfloat(xv * inv_rms * wv);
    }
}

/// GDN gated output RMSNorm (`Qwen35RMSNormGated`, `clade:RES-186`):
/// Uses PLAIN `weight` (NO `+1`), multiplies by FP32 `SiLU(z)`.
/// `x` and `z` have shape `[num_rows, head_dim]` (where `num_rows = seq_len * num_v_heads`).
/// Grid: `(num_rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void rmsnorm_gated_bf16(
    device const float* x_f32 [[buffer(0)]],
    device const bfloat* z_bf16 [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float shared_sum[4];

    ulong base = (ulong)tgid * (ulong)head_dim;
    float partial = 0.0f;
    for (uint d = tid; d < head_dim; d += tg_size) {
        float v = x_f32[base + d];
        partial = fma(v, v, partial);
    }
    float sg = simd_sum(partial);
    uint simd_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) shared_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) >> 5;
    if (simd_id == 0u) {
        float v = (lane < num_sg) ? shared_sum[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) shared_sum[0] = 1.0f / sqrt(total / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sum[0];
    for (uint d = tid; d < head_dim; d += tg_size) {
        float xv = x_f32[base + d];
        float zv = float(z_bf16[base + d]);
        float silu_z = safe_silu(zv);
        float normed = xv * inv_rms * float(weight[d]);
        y[base + d] = bfloat(normed * silu_z);
    }
}

/// Elementwise BF16 residual add: `out[i] = a[i] + b[i]` (FP32 accumulate, safe in-place).
/// Grid: `(count, 1, 1)`.
kernel void add_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = bfloat(float(a[gid]) + float(b[gid]));
}

/// Per-column FP32 scaling of BF16 rows: `out[r, d] = bfloat(float(x[r, d]) * scale[d])`.
/// Safe in-place (`x == out`).
/// Grid: `(dim, num_rows, 1)`.
kernel void scale_rows_bf16_by_f32(
    device const bfloat* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    ulong idx = (ulong)r * (ulong)dim + (ulong)d;
    out[idx] = bfloat(float(x[idx]) * scale[d]);
}

/// Looped Qwen3.5 boundary orthogonal injection (`clade:RES-186`):
/// Given `state[M, D]` (BF16), `write[M, D]` (BF16), and precomputed `decay[D]` (FP32):
///   `r = state * decay` (FP32)
///   if `use_ortho != 0`:
///     `alpha = dot(r, write) / (dot(write, write) + ortho_eps)`
///     `r = r - alpha * write`
///   `out = bfloat(r + write)`
/// Grid: `(M, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void loop_ortho_inject_bf16(
    device const bfloat* state [[buffer(0)]],
    device const bfloat* write_buf [[buffer(1)]],
    device const float* decay [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& ortho_eps [[buffer(6)]],
    constant uint& use_ortho [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (tgid >= num_rows) return;
    threadgroup float sh_rw[8];
    threadgroup float sh_ww[8];

    ulong base = (ulong)tgid * (ulong)dim;
    float alpha = 0.0f;

    if (use_ortho != 0u) {
        float partial_rw = 0.0f;
        float partial_ww = 0.0f;
        for (uint d = tid; d < dim; d += tg_size) {
            float r = float(state[base + d]) * decay[d];
            float w = float(write_buf[base + d]);
            partial_rw = fma(r, w, partial_rw);
            partial_ww = fma(w, w, partial_ww);
        }
        float sg_rw = simd_sum(partial_rw);
        float sg_ww = simd_sum(partial_ww);
        uint simd_id = tid >> 5;
        uint lane = tid & 31u;
        if (lane == 0u) {
            sh_rw[simd_id] = sg_rw;
            sh_ww[simd_id] = sg_ww;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint num_sg = (tg_size + 31u) >> 5;
        if (simd_id == 0u) {
            float v_rw = (lane < num_sg) ? sh_rw[lane] : 0.0f;
            float v_ww = (lane < num_sg) ? sh_ww[lane] : 0.0f;
            float tot_rw = simd_sum(v_rw);
            float tot_ww = simd_sum(v_ww);
            if (lane == 0u) {
                sh_rw[0] = tot_rw / (tot_ww + ortho_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        alpha = sh_rw[0];
    }

    for (uint d = tid; d < dim; d += tg_size) {
        float r = float(state[base + d]) * decay[d];
        float w = float(write_buf[base + d]);
        float res = (use_ortho != 0u) ? (r - alpha * w) : r;
        out[base + d] = bfloat(res + w);
    }
}
