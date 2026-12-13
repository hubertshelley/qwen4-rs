#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// LTX-2.5 Split-RoPE & Tiled FlashAttention (Self / Cross / GQA / Causal)
// Layout: Q[L_q, H_q, D], K[L_k, H_kv, D], V[L_k, H_kv, D], Out[L_q, H_q, D]
// ============================================================================

/// Applies LTX-2.5 Split-RoPE in-place to `x[L, H, D]` (BF16).
/// `cos_table` / `sin_table` have shape `[L, H * (D / 2)]` in FP32 (matching per-head split freqs).
/// For each head `h` and `k in [0..D/2)`:
///   `out[k]        = x[k] * cos - x[k + half] * sin`
///   `out[k + half] = x[k + half] * cos + x[k] * sin`
/// Grid: `(D/2, H, L)`.
kernel void apply_split_rope_bf16(
    device bfloat* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint k = gid.x;
    uint h = gid.y;
    uint l = gid.z;
    if (k >= half_d || h >= num_heads || l >= seq_len) return;

    ulong x_base = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    ulong f_idx = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)half_d + (ulong)k;

    float x0 = float(x[x_base + k]);
    float x1 = float(x[x_base + k + half_d]);
    float c = cos_table[f_idx];
    float s = sin_table[f_idx];

    x[x_base + k]          = bfloat(fma(x0, c, -x1 * s));
    x[x_base + k + half_d] = bfloat(fma(x1, c,  x0 * s));
}

/// Applies broadcast-across-heads Split-RoPE (Gemma 4 default & proportional RoPE) in-place
/// to `x[L, H, D]` (BF16). `cos_table` / `sin_table` have shape `[L, D/2]` (FP32).
/// Grid: `(D/2, H, L)`.
kernel void apply_shared_rope_bf16(
    device bfloat* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint k = gid.x;
    uint h = gid.y;
    uint l = gid.z;
    if (k >= half_d || h >= num_heads || l >= seq_len) return;

    ulong x_base = ((ulong)l * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    ulong f_idx = (ulong)l * (ulong)half_d + (ulong)k;

    float x0 = float(x[x_base + k]);
    float x1 = float(x[x_base + k + half_d]);
    float c = cos_table[f_idx];
    float s = sin_table[f_idx];

    x[x_base + k]          = bfloat(fma(x0, c, -x1 * s));
    x[x_base + k + half_d] = bfloat(fma(x1, c,  x0 * s));
}

/// Portable Metal 3 Online-Softmax FlashAttention (`L_q != L_k`, GQA/MHA, optional causal mask
/// and optional sliding window). Supports `head_dim <= 512` (covers Gemma 4 `global_head_dim=512`
/// and `head_dim=256` as well as LTX-2.5 `128`/`64`).
/// Grid: `(H_q, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void flash_sdpa_bf16_m3(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& l_k [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& is_causal [[buffer(10)]],
    constant uint& sliding_window [[buffer(11)]],
    constant uint& first_valid_k [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    if (head >= num_heads || q_pos >= l_q) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint k_limit = (is_causal != 0) ? min(l_k, q_pos + 1) : l_k;
    uint k_start = (is_causal != 0 && sliding_window > 0 && q_pos + 1 > sliding_window)
        ? (q_pos + 1 - sliding_window)
        : 0u;
    if (first_valid_k > k_start) {
        k_start = first_valid_k;
    }
    uint q_stride = num_heads * head_dim;
    uint kv_stride = num_kv_heads * head_dim;

    device const bfloat* q_ptr = q + (ulong)q_pos * (ulong)q_stride + (ulong)head * (ulong)head_dim;

    float q_reg[16];
    float acc[16];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    if (k_start < k_limit) {
        for (uint k_pos = k_start; k_pos < k_limit; ++k_pos) {
            ulong kv_off = (ulong)k_pos * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim;
            device const bfloat* k_ptr = k + kv_off;
            float dot_val = 0.0f;
            for (uint j = 0; j < n_iters; ++j) {
                uint d = j * 32 + lane;
                if (d < head_dim) {
                    dot_val = fma(q_reg[j], float(k_ptr[d]), dot_val);
                }
            }
            float score = simd_sum(dot_val) * scale;
            float new_max = max(running_max, score);
            float alpha = (k_pos == k_start) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_sum = fma(running_sum, alpha, w);
            running_max = new_max;

            device const bfloat* v_ptr = v + kv_off;
            for (uint j = 0; j < n_iters; ++j) {
                uint d = j * 32 + lane;
                if (d < head_dim) {
                    acc[j] = fma(acc[j], alpha, w * float(v_ptr[d]));
                }
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device bfloat* out_ptr = out + (ulong)q_pos * (ulong)q_stride + (ulong)head * (ulong)head_dim;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = bfloat(acc[j] * inv_sum);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX Tiled FlashAttention-2 v2 (`BQ=32, BK=32`, specialized for `head_dim == 64` or `128`):
/// - Doubles query tile size (`BQ=32` vs `16`) for 2x higher arithmetic intensity on K/V loads.
/// - Keeps output accumulators `oT[4]` permanently resident in NAX `cooperative_tensor` registers
///   across the entire K-loop, rescaling in-register via `get_multidimensional_index` — eliminating
///   the 8 KB `sO` SRAM array and 8 threadgroup barriers per K-tile!
/// - Total threadgroup SRAM <= 20 KB (enabling higher GPU core occupancy on Apple M5 Pro).
/// Grid: `(H_q, ceil(L_q / 32), 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 simdgroups).
kernel void flash_sdpa_bf16_nax(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& l_k [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant uint& is_causal [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32;
    constexpr uint BK = 32;
    constexpr uint BD = 32;

    uint head = tgid.x;
    uint q_start = tgid.y * BQ;
    if (head >= num_heads || q_start >= l_q) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_stride = num_heads * head_dim;
    uint kv_stride = num_kv_heads * head_dim;
    uint tid = sgitg * 32 + lane;
    uint num_d_chunks = head_dim / BD; // 2 for D=64, 4 for D=128

    // Total SRAM <= 20.5 KB (sQ 8 KB + sKV 8 KB + sS 4 KB + sP 2 KB + stats 0.4 KB)!
    // No sO array needed: O lives in cooperative_tensor registers across the K-loop!
    threadgroup bfloat sQ[BQ * 128];
    threadgroup bfloat sKV[BK * 128];
    threadgroup float  sS[BQ * BK];
    threadgroup bfloat sP[BQ * BK];
    threadgroup float  sMax[BQ];
    threadgroup float  sSum[BQ];
    threadgroup float  sAlpha[BQ];

    // Load Q tile in [d_chunk][BQ][BD] layout once.
    for (uint idx = tid; idx < BQ * head_dim; idx += 128) {
        uint chunk = idx / (BQ * BD);
        uint rem = idx % (BQ * BD);
        uint r = rem / BD;
        uint d = chunk * BD + (rem % BD);
        uint gq = q_start + r;
        sQ[idx] = (gq < l_q)
            ? q[(ulong)gq * (ulong)q_stride + (ulong)head * (ulong)head_dim + (ulong)d]
            : bfloat(0.0f);
    }
    if (tid < BQ) {
        sMax[tid] = -INFINITY;
        sSum[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        int(BQ), int(BK), int(BD),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<qk_desc, execution_simdgroups<4>> mm_qk;

    constexpr auto pv_desc = matmul2d_descriptor(
        int(BQ), int(BD), int(BK),
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<pv_desc, execution_simdgroups<4>> mm_pv;

    auto tP = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sP, dextents<int, 2>(BK, BQ));
    auto tV0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sKV, dextents<int, 2>(BD, BK));

    // Persistent register-resident output accumulators across all K blocks!
    auto oT0 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto oT1 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto oT2 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto oT3 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT0.get_capacity(); ++i) {
        if (oT0.is_valid_element(i)) {
            oT0[i] = 0.0f;
            oT1[i] = 0.0f;
            oT2[i] = 0.0f;
            oT3[i] = 0.0f;
        }
    }

    uint k_end = (is_causal != 0) ? min(l_k, q_start + BQ) : l_k;

    for (uint k_start = 0; k_start < k_end; k_start += BK) {
        // 1. Load K tile in [d_chunk][BK][BD] layout into sKV
        for (uint idx = tid; idx < BK * head_dim; idx += 128) {
            uint chunk = idx / (BK * BD);
            uint rem = idx % (BK * BD);
            uint r = rem / BD;
            uint d = chunk * BD + (rem % BD);
            uint gk = k_start + r;
            sKV[idx] = (gk < l_k)
                ? k[(ulong)gk * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim + (ulong)d]
                : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[BQ, BK] = Q[BQ, D] @ K[BK, D]^T via NAX
        auto sT = mm_qk.get_destination_cooperative_tensor<
            tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>,
            tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>,
            float
        >();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) sT[i] = 0.0f;
        }
        for (uint chunk = 0; chunk < num_d_chunks; ++chunk) {
            auto tQ = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
                sQ + chunk * (BQ * BD), dextents<int, 2>(BD, BQ)
            );
            auto tK = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
                sKV + chunk * (BK * BD), dextents<int, 2>(BD, BK)
            );
            mm_qk.run(tQ, tK, sT);
        }
        auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sS, dextents<int, 2>(BK, BQ));
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online Softmax per row (4 simdgroups × 8 rows = 32 rows; lane 0..31 == BK=32!)
        for (uint r = sgitg; r < BQ; r += 4) {
            uint gq = q_start + r;
            uint gk = k_start + lane;
            bool valid = (gq < l_q) && (gk < l_k) && ((is_causal == 0) || (gk <= gq));
            float score = valid ? (sS[r * BK + lane] * scale) : -INFINITY;

            float row_max = simd_max(score);
            float prev_max = sMax[r];
            float new_max = max(prev_max, row_max);
            float alpha = (prev_max == -INFINITY) ? 0.0f : exp(prev_max - new_max);
            float p = valid ? exp(score - new_max) : 0.0f;
            float row_sum = simd_sum(p);

            sP[r * BK + lane] = bfloat(p);
            if (lane == 0) {
                sMax[r] = new_max;
                sSum[r] = fma(sSum[r], alpha, row_sum);
                sAlpha[r] = alpha;
            }
        }
        // Load V tile right away into sKV (reusing the same barrier before mm_pv!)
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BK * head_dim; idx += 128) {
            uint chunk = idx / (BK * BD);
            uint rem = idx % (BK * BD);
            uint r = rem / BD;
            uint d = chunk * BD + (rem % BD);
            uint gk = k_start + r;
            sKV[idx] = (gk < l_k)
                ? v[(ulong)gk * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim + (ulong)d]
                : bfloat(0.0f);
        }

        // 4. Rescale persistent O accumulators directly in registers (ZERO SRAM traffic!)
        if (k_start > 0) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < oT0.get_capacity(); ++i) {
                if (oT0.is_valid_element(i)) {
                    auto coord = oT0.get_multidimensional_index(i);
                    float a = sAlpha[coord[1]];
                    oT0[i] *= a;
                    oT1[i] *= a;
                    if (num_d_chunks > 2) {
                        oT2[i] *= a;
                        oT3[i] *= a;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Accumulate O_chunk += P[BQ, BK] @ V_chunk[BK, BD] directly in registers!
        auto tV_0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sKV + 0 * (BK * BD), dextents<int, 2>(BD, BK));
        auto tV_1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sKV + 1 * (BK * BD), dextents<int, 2>(BD, BK));
        mm_pv.run(tP, tV_0, oT0);
        mm_pv.run(tP, tV_1, oT1);
        if (num_d_chunks > 2) {
            auto tV_2 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sKV + 2 * (BK * BD), dextents<int, 2>(BD, BK));
            auto tV_3 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sKV + 3 * (BK * BD), dextents<int, 2>(BD, BK));
            mm_pv.run(tP, tV_2, oT2);
            mm_pv.run(tP, tV_3, oT3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalization and write-out using sS (BQ x BD = 32 x 32 floats) as staging per chunk!
    auto tOtmp = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sS, dextents<int, 2>(BD, BQ));
    for (uint chunk = 0; chunk < num_d_chunks; ++chunk) {
        if (chunk == 0) oT0.store(tOtmp);
        else if (chunk == 1) oT1.store(tOtmp);
        else if (chunk == 2) oT2.store(tOtmp);
        else oT3.store(tOtmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d0 = chunk * BD;
        for (uint idx = tid; idx < BQ * BD; idx += 128) {
            uint r = idx / BD;
            uint dd = idx % BD;
            uint gq = q_start + r;
            if (gq < l_q) {
                float inv_sum = (sSum[r] > 0.0f) ? (1.0f / sSum[r]) : 0.0f;
                out[(ulong)gq * (ulong)q_stride + (ulong)head * (ulong)head_dim + (ulong)(d0 + dd)] =
                    bfloat(sS[idx] * inv_sum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif
