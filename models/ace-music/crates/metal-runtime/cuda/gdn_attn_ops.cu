#include "common.cuh"

// ============================================================================
// ACE-Music Gated Delta Net (GDN), Causal Depthwise Conv1d + SiLU,
// Partial NeoX RoPE, KV Cache Write, and GQA Online-Softmax FlashAttention
// (mirrors shaders/gdn_attn_ops.metal)
// ============================================================================

namespace ace_gdn_detail {

__device__ __forceinline__ float safe_silu_gdn(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + expf(-x)));
}

__device__ __forceinline__ float safe_sigmoid_gdn(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

__device__ __forceinline__ uint min_u32(uint a, uint b) {
    return (a < b) ? a : b;
}

}  // namespace ace_gdn_detail

// Causal depthwise Conv1d (kernel_size <= 8) + SiLU activation on x[T, C] (BF16).
// Grid: (C, 1, 1).
TENSA_KERNEL causal_depthwise_conv1d_silu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* conv_state,
    bf16_t* out,
    uint seq_len,
    uint channels,
    uint kernel_size,
    uint has_state,
    uint update_state,
    uint reverse
) {
    const uint c = thread_position_in_grid().x;
    if (c >= channels) return;
    const uint state_len = kernel_size - 1u;

    float w[8];
    for (uint k = 0u; k < kernel_size; ++k) {
        w[k] = bf16_to_f32(weight[static_cast<ulong>(c) * static_cast<ulong>(kernel_size) + static_cast<ulong>(k)]);
    }

    float hist[8];
    for (uint i = 0u; i < state_len; ++i) {
        hist[i] = (has_state != 0u && reverse == 0u)
            ? bf16_to_f32(conv_state[static_cast<ulong>(i) * static_cast<ulong>(channels) + static_cast<ulong>(c)])
            : 0.0f;
    }

    for (uint t = 0u; t < seq_len; ++t) {
        const uint src_t = (reverse != 0u) ? (seq_len - 1u - t) : t;
        const float cur = bf16_to_f32(x[static_cast<ulong>(src_t) * static_cast<ulong>(channels) + static_cast<ulong>(c)]);

        float acc = 0.0f;
        for (uint k = 0u; k < state_len; ++k) {
            acc = fmaf(hist[k], w[k], acc);
        }
        acc = fmaf(cur, w[state_len], acc);

        out[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] =
            f32_to_bf16(ace_gdn_detail::safe_silu_gdn(acc));

        for (uint k = 0u; k + 1u < state_len; ++k) {
            hist[k] = hist[k + 1u];
        }
        if (state_len > 0u) {
            hist[state_len - 1u] = cur;
        }
    }

    if (update_state != 0u && reverse == 0u) {
        for (uint i = 0u; i < state_len; ++i) {
            conv_state[static_cast<ulong>(i) * static_cast<ulong>(channels) + static_cast<ulong>(c)] =
                f32_to_bf16(hist[i]);
        }
    }
}

// Gated Delta Net (GDN) recurrent scan in strict FP32.
// Grid: (ceil(D_v / 32), H_v, 1) blocks, Block: (32, 1, 1).
TENSA_KERNEL gdn_recurrent_scan_f32(
    TENSA_GRID_PARAM,
    const bf16_t* mixed,
    const bf16_t* b_raw,
    const bf16_t* a_raw,
    const float* a_log,
    const float* dt_bias,
    float* state,
    float* out_f32,
    uint seq_len,
    uint commit_len,
    uint num_k_heads,
    uint num_v_heads,
    uint head_k_dim,
    uint head_v_dim
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint v_tile = tgid.x;
    const uint hv = tgid.y;
    if (hv >= num_v_heads) return;

    const uint dv = v_tile * 32u + lane;
    const bool valid_dv = (dv < head_v_dim);

    const uint hk = hv / (num_v_heads / num_k_heads);
    const uint q_total = num_k_heads * head_k_dim;
    const uint conv_dim = q_total * 2u + num_v_heads * head_v_dim;

    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const float q_scale = 1.0f / sqrtf(static_cast<float>(head_k_dim));

    float* s_head = state + static_cast<ulong>(hv) * static_cast<ulong>(head_k_dim) * static_cast<ulong>(head_v_dim);
    __shared__ float q_hat[128];
    __shared__ float k_hat[128];

    float s_col[128];
    if (valid_dv) {
        for (uint dk = 0u; dk < head_k_dim; ++dk) {
            s_col[dk] = s_head[static_cast<ulong>(dk) * static_cast<ulong>(head_v_dim) + static_cast<ulong>(dv)];
        }
    }

    for (uint t = 0u; t < seq_len; ++t) {
        const ulong row_base = static_cast<ulong>(t) * static_cast<ulong>(conv_dim);
        const bf16_t* q_ptr = mixed + row_base + static_cast<ulong>(hk) * static_cast<ulong>(head_k_dim);
        const bf16_t* k_ptr = mixed + row_base + static_cast<ulong>(q_total) + static_cast<ulong>(hk) * static_cast<ulong>(head_k_dim);
        const bf16_t* v_ptr = mixed + row_base + static_cast<ulong>(q_total * 2u) + static_cast<ulong>(hv) * static_cast<ulong>(head_v_dim);

        // All 32 lanes stay active for warp reductions and __syncwarp().
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint dk = lane; dk < head_k_dim; dk += 32u) {
            float qv = bf16_to_f32(q_ptr[dk]);
            float kv = bf16_to_f32(k_ptr[dk]);
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
        const float inv_q = (1.0f / sqrtf(simd_sum(q_sq) + 1e-6f)) * q_scale;
        const float inv_k = 1.0f / sqrtf(simd_sum(k_sq) + 1e-6f);

        for (uint dk = lane; dk < head_k_dim; dk += 32u) {
            q_hat[dk] = bf16_to_f32(q_ptr[dk]) * inv_q;
            k_hat[dk] = bf16_to_f32(k_ptr[dk]) * inv_k;
        }
        __syncwarp();

        if (valid_dv) {
            const float b_val = bf16_to_f32(b_raw[static_cast<ulong>(t) * static_cast<ulong>(num_v_heads) + static_cast<ulong>(hv)]);
            const float a_val = bf16_to_f32(a_raw[static_cast<ulong>(t) * static_cast<ulong>(num_v_heads) + static_cast<ulong>(hv)]);
            const float beta = ace_gdn_detail::safe_sigmoid_gdn(b_val);
            const float sp_in = a_val + dt_b;
            const float softplus_val = (sp_in > 20.0f) ? sp_in : ((sp_in < -80.0f) ? 0.0f : logf(1.0f + expf(sp_in)));
            const float gamma = expf(neg_exp_a * softplus_val);
            const float v_val = bf16_to_f32(v_ptr[dv]);

            float kv_dot = 0.0f;
            for (uint dk = 0u; dk < head_k_dim; ++dk) {
                kv_dot = fmaf(s_col[dk], k_hat[dk], kv_dot);
            }
            const float delta = beta * (v_val - gamma * kv_dot);

            float y_val = 0.0f;
            for (uint dk = 0u; dk < head_k_dim; ++dk) {
                float s_new = fmaf(k_hat[dk], delta, gamma * s_col[dk]);
                s_col[dk] = s_new;
                y_val = fmaf(s_new, q_hat[dk], y_val);
            }

            out_f32[(static_cast<ulong>(t) * static_cast<ulong>(num_v_heads) + static_cast<ulong>(hv))
                * static_cast<ulong>(head_v_dim) + static_cast<ulong>(dv)] = y_val;

            if (t + 1u == commit_len) {
                for (uint dk = 0u; dk < head_k_dim; ++dk) {
                    s_head[static_cast<ulong>(dk) * static_cast<ulong>(head_v_dim) + static_cast<ulong>(dv)] = s_col[dk];
                }
            }
        }
        __syncwarp();
    }
}

// Partial NeoX (half-split) RoPE in-place on x[seq_len, num_heads, head_dim] (BF16).
// Grid: (rotary_dim / 2, num_heads, seq_len).
TENSA_KERNEL partial_rope_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint rotary_dim,
    uint pos_offset,
    float rope_theta
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_r = rotary_dim >> 1;
    const uint k = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (k >= half_r || h >= num_heads || t >= seq_len) return;

    const float exp_arg = -static_cast<float>(2u * k) / static_cast<float>(rotary_dim);
    const float inv_freq = powf(rope_theta, exp_arg);
    const float angle = static_cast<float>(pos_offset + t) * inv_freq;
    const float c = cosf(angle);
    const float s = sinf(angle);

    const ulong base = (static_cast<ulong>(t) * static_cast<ulong>(num_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    const float x0 = bf16_to_f32(x[base + k]);
    const float x1 = bf16_to_f32(x[base + k + half_r]);
    x[base + k]          = f32_to_bf16(fmaf(x0, c, -x1 * s));
    x[base + k + half_r] = f32_to_bf16(fmaf(x1, c,  x0 * s));
}

// Copies src[seq_len, num_kv_heads, head_dim] into preallocated KV cache at pos_offset.
// Grid: (num_kv_heads * head_dim, seq_len, 1).
TENSA_KERNEL kv_cache_write_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* cache,
    uint seq_len,
    uint row_elems,
    uint pos_offset,
    uint max_seq
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= row_elems || t >= seq_len) return;
    const uint dst_pos = pos_offset + t;
    if (dst_pos >= max_seq) return;
    cache[static_cast<ulong>(dst_pos) * static_cast<ulong>(row_elems) + static_cast<ulong>(d)] =
        src[static_cast<ulong>(t) * static_cast<ulong>(row_elems) + static_cast<ulong>(d)];
}

// Online-softmax GQA FlashAttention (FP32 accumulation, head_dim <= 256) with optional sigmoid gate.
// Grid: (num_q_heads, l_q, 1) blocks, Block: (32, 1, 1).
TENSA_KERNEL sdpa_gqa_gated_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* gate,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint is_causal,
    uint q_offset,
    uint has_gate
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_idx = tgid.y;
    if (head >= num_q_heads || q_idx >= l_q) return;

    const uint kv_head = head / (num_q_heads / num_kv_heads);
    const uint k_limit = (is_causal != 0u)
        ? ace_gdn_detail::min_u32(l_k, q_offset + q_idx + 1u)
        : l_k;
    const uint q_stride = num_q_heads * head_dim;
    const uint kv_stride = num_kv_heads * head_dim;

    const bf16_t* q_ptr = q + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) >> 5;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint kp = 0u; kp < k_limit; ++kp) {
        const ulong kv_base = static_cast<ulong>(kp) * static_cast<ulong>(kv_stride)
            + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const bf16_t* k_ptr = k + kv_base;
        const bf16_t* v_ptr = v + kv_base;

        float dot = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            if (d < head_dim) {
                dot = fmaf(q_reg[j], bf16_to_f32(k_ptr[d]), dot);
            }
        }
        const float score = simd_sum(dot) * scale;

        const float new_max = fmaxf(max_score, score);
        const float alpha = (max_score == -INFINITY) ? 0.0f : expf(max_score - new_max);
        const float p = expf(score - new_max);
        sum_exp = sum_exp * alpha + p;
        max_score = new_max;

        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            float vv = (d < head_dim) ? bf16_to_f32(v_ptr[d]) : 0.0f;
            acc[j] = fmaf(p, vv, acc[j] * alpha);
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    bf16_t* out_ptr = out + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    const bf16_t* gate_ptr = gate + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        if (d < head_dim) {
            float val = acc[j] * inv_sum;
            if (has_gate != 0u) {
                float gv = bf16_to_f32(gate_ptr[d]);
                val *= ace_gdn_detail::safe_sigmoid_gdn(gv);
            }
            out_ptr[d] = f32_to_bf16(val);
        }
    }
}

// Splits interleaved [seq_len, num_q_heads, 2 * head_dim] into q_out and gate_out.
// Grid: (head_dim, num_q_heads, seq_len).
TENSA_KERNEL split_q_gate_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q_gate,
    bf16_t* q_out,
    bf16_t* gate_out,
    uint seq_len,
    uint num_q_heads,
    uint head_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (d >= head_dim || h >= num_q_heads || t >= seq_len) return;

    const ulong src_base = (static_cast<ulong>(t) * static_cast<ulong>(num_q_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(2u * head_dim);
    const ulong dst_base = (static_cast<ulong>(t) * static_cast<ulong>(num_q_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    q_out[dst_base + d] = q_gate[src_base + d];
    gate_out[dst_base + d] = q_gate[src_base + head_dim + d];
}
