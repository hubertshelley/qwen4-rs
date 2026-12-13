#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Gated Delta Net (GDN), Causal Depthwise Conv1d + SiLU, Partial NeoX RoPE,
// KV Cache Write, and GQA Online-Softmax FlashAttention (`clade:DES-438`).
// ============================================================================

inline float safe_silu_gdn(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + exp(-x)));
}

inline float safe_sigmoid_gdn(float x) {
    if (x >= 0.0f) {
        float z = exp(-x);
        return 1.0f / (1.0f + z);
    }
    float z = exp(x);
    return z / (1.0f + z);
}

/// Causal depthwise Conv1d (`kernel_size <= 8`, typically 4) + SiLU activation on `x[T, C]` (BF16).
/// - `conv_state[K-1, C]` holds the prior `K-1` pre-conv rows (used when `has_state != 0`).
/// - When `update_state != 0`, updates `conv_state` with the final `K-1` pre-conv rows.
/// - When `reverse != 0` (DiT odd-indexed GDN layers), scans `x` in reverse time order (`T-1..0`)
///   and writes output in reversed order (zero-padded at the start of the reversed sequence).
/// Grid: `(C, 1, 1)`.
kernel void causal_depthwise_conv1d_silu_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* conv_state [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& has_state [[buffer(7)]],
    constant uint& update_state [[buffer(8)]],
    constant uint& reverse [[buffer(9)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= channels) return;
    uint state_len = kernel_size - 1u;

    // Load weights for this channel into registers (K <= 8).
    float w[8];
    for (uint k = 0u; k < kernel_size; ++k) {
        w[k] = float(weight[(ulong)c * (ulong)kernel_size + (ulong)k]);
    }

    // Ring window of the previous (K-1) pre-conv inputs.
    float hist[8];
    for (uint i = 0u; i < state_len; ++i) {
        hist[i] = (has_state != 0u && reverse == 0u)
            ? float(conv_state[(ulong)i * (ulong)channels + (ulong)c])
            : 0.0f;
    }

    for (uint t = 0u; t < seq_len; ++t) {
        uint src_t = (reverse != 0u) ? (seq_len - 1u - t) : t;
        float cur = float(x[(ulong)src_t * (ulong)channels + (ulong)c]);

        float acc = 0.0f;
        for (uint k = 0u; k < state_len; ++k) {
            acc = fma(hist[k], w[k], acc);
        }
        acc = fma(cur, w[state_len], acc);

        // SiLU in FP32 with overflow guard
        out[(ulong)t * (ulong)channels + (ulong)c] = bfloat(safe_silu_gdn(acc));

        // Shift history window
        for (uint k = 0u; k + 1u < state_len; ++k) {
            hist[k] = hist[k + 1u];
        }
        if (state_len > 0u) {
            hist[state_len - 1u] = cur;
        }
    }

    if (update_state != 0u && reverse == 0u) {
        for (uint i = 0u; i < state_len; ++i) {
            conv_state[(ulong)i * (ulong)channels + (ulong)c] = bfloat(hist[i]);
        }
    }
}

/// Gated Delta Net (GDN) recurrent scan in strict FP32 (`clade:RES-186`).
/// - `mixed[T, conv_dim]` (BF16): post-conv1d+SiLU `[q (H_k*D_k) | k (H_k*D_k) | v (H_v*D_v)]`.
/// - `b_raw[T, H_v]`, `a_raw[T, H_v]` (BF16): raw gate projections (already in scan order if reversed).
/// - `a_log[H_v]`, `dt_bias[H_v]` (FP32): per-head decay parameters.
/// - `state[H_v, D_k, D_v]` (FP32): recurrent state updated for the first `commit_len` steps.
///   (Set `commit_len == seq_len` for normal decode/prefill; set `commit_len == 0` for
///   non-destructive speculative verify!)
/// - `out_f32[T, H_v, D_v]` (FP32): output in scan order (feeds `rmsnorm_gated_bf16`).
/// Supports `D_k <= 128`, `D_v` multiple of 32, `H_v` multiple of `H_k`.
/// Grid: `(D_v / 32, H_v, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void gdn_recurrent_scan_f32(
    device const bfloat* mixed [[buffer(0)]],
    device const bfloat* b_raw [[buffer(1)]],
    device const bfloat* a_raw [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* state [[buffer(5)]],
    device float* out_f32 [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& commit_len [[buffer(8)]],
    constant uint& num_k_heads [[buffer(9)]],
    constant uint& num_v_heads [[buffer(10)]],
    constant uint& head_k_dim [[buffer(11)]],
    constant uint& head_v_dim [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint v_tile = tgid.x;
    uint hv = tgid.y;
    if (hv >= num_v_heads) return;

    uint dv = v_tile * 32u + lane;
    if (dv >= head_v_dim) return;

    uint hk = hv / (num_v_heads / num_k_heads);
    uint q_total = num_k_heads * head_k_dim;
    uint conv_dim = q_total * 2u + num_v_heads * head_v_dim;

    float neg_exp_a = -exp(a_log[hv]);
    float dt_b = dt_bias[hv];
    float q_scale = 1.0f / sqrt(float(head_k_dim));

    device float* s_head = state + (ulong)hv * (ulong)head_k_dim * (ulong)head_v_dim;
    threadgroup float q_hat[128];
    threadgroup float k_hat[128];

    // Local shadow column in registers when `commit_len < seq_len` so non-destructive verify
    // still computes exact outputs without mutating `state` past `commit_len`.
    float s_col[128];
    for (uint dk = 0u; dk < head_k_dim; ++dk) {
        s_col[dk] = s_head[(ulong)dk * (ulong)head_v_dim + (ulong)dv];
    }

    for (uint t = 0u; t < seq_len; ++t) {
        ulong row_base = (ulong)t * (ulong)conv_dim;
        device const bfloat* q_ptr = mixed + row_base + (ulong)hk * (ulong)head_k_dim;
        device const bfloat* k_ptr = mixed + row_base + (ulong)q_total + (ulong)hk * (ulong)head_k_dim;
        device const bfloat* v_ptr = mixed + row_base + (ulong)(q_total * 2u) + (ulong)hv * (ulong)head_v_dim;

        // IEEE float32 L2 normalization of q and k (exact 1/sqrt(sum + 1e-6), no approximate rsqrt).
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint dk = lane; dk < head_k_dim; dk += 32u) {
            float qv = float(q_ptr[dk]);
            float kv = float(k_ptr[dk]);
            q_sq = fma(qv, qv, q_sq);
            k_sq = fma(kv, kv, k_sq);
        }
        float inv_q = (1.0f / sqrt(simd_sum(q_sq) + 1e-6f)) * q_scale;
        float inv_k = 1.0f / sqrt(simd_sum(k_sq) + 1e-6f);

        for (uint dk = lane; dk < head_k_dim; dk += 32u) {
            q_hat[dk] = float(q_ptr[dk]) * inv_q;
            k_hat[dk] = float(k_ptr[dk]) * inv_k;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float b_val = float(b_raw[(ulong)t * (ulong)num_v_heads + (ulong)hv]);
        float a_val = float(a_raw[(ulong)t * (ulong)num_v_heads + (ulong)hv]);
        float beta = safe_sigmoid_gdn(b_val);
        float sp_in = a_val + dt_b;
        float softplus_val = (sp_in > 20.0f) ? sp_in : ((sp_in < -80.0f) ? 0.0f : log(1.0f + exp(sp_in)));
        float gamma = exp(neg_exp_a * softplus_val);
        float v_val = float(v_ptr[dv]);

        float kv_dot = 0.0f;
        for (uint dk = 0u; dk < head_k_dim; ++dk) {
            kv_dot = fma(s_col[dk], k_hat[dk], kv_dot);
        }
        float delta = beta * (v_val - gamma * kv_dot);

        float y_val = 0.0f;
        for (uint dk = 0u; dk < head_k_dim; ++dk) {
            float s_new = fma(k_hat[dk], delta, gamma * s_col[dk]);
            s_col[dk] = s_new;
            y_val = fma(s_new, q_hat[dk], y_val);
        }

        out_f32[((ulong)t * (ulong)num_v_heads + (ulong)hv) * (ulong)head_v_dim + (ulong)dv] = y_val;

        if (t + 1u == commit_len) {
            for (uint dk = 0u; dk < head_k_dim; ++dk) {
                s_head[(ulong)dk * (ulong)head_v_dim + (ulong)dv] = s_col[dk];
            }
        }
    }
}

/// Partial NeoX (half-split) RoPE in-place on `x[seq_len, num_heads, head_dim]` (BF16).
/// Rotates leading `rotary_dim` dimensions (`64` for Qwen3.5, `256` for DSpark), leaves the rest
/// unchanged. Computes frequencies in FP32 (`theta = 1e7`).
/// Grid: `(rotary_dim / 2, num_heads, seq_len)`.
kernel void partial_rope_bf16(
    device bfloat* x [[buffer(0)]],
    constant uint& seq_len [[buffer(1)]],
    constant uint& num_heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& rotary_dim [[buffer(4)]],
    constant uint& pos_offset [[buffer(5)]],
    constant float& rope_theta [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_r = rotary_dim >> 1;
    uint k = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (k >= half_r || h >= num_heads || t >= seq_len) return;

    float exp_arg = -float(2u * k) / float(rotary_dim);
    float inv_freq = pow(rope_theta, exp_arg);
    float angle = float(pos_offset + t) * inv_freq;
    float c = cos(angle);
    float s = sin(angle);

    ulong base = ((ulong)t * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    float x0 = float(x[base + k]);
    float x1 = float(x[base + k + half_r]);
    x[base + k] = bfloat(fma(x0, c, -x1 * s));
    x[base + k + half_r] = bfloat(fma(x1, c, x0 * s));
}

/// Copies `src[seq_len, num_kv_heads, head_dim]` into preallocated KV cache
/// `cache[max_seq, num_kv_heads, head_dim]` starting at `pos_offset`.
/// Grid: `(num_kv_heads * head_dim, seq_len, 1)`.
kernel void kv_cache_write_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* cache [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& row_elems [[buffer(3)]],
    constant uint& pos_offset [[buffer(4)]],
    constant uint& max_seq [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= row_elems || t >= seq_len) return;
    uint dst_pos = pos_offset + t;
    if (dst_pos >= max_seq) return;
    cache[(ulong)dst_pos * (ulong)row_elems + (ulong)d] = src[(ulong)t * (ulong)row_elems + (ulong)d];
}

/// Online-softmax GQA FlashAttention (FP32 accumulation, `head_dim <= 256`) with optional
/// Qwen3.5 sigmoid output gate (`out = sdpa(q, k, v) * sigmoid(gate)`).
/// Supports causal LM decode/prefill (`is_causal = 1`, `q_offset = pos_offset`) and bidirectional
/// DiT / Refiner attention (`is_causal = 0`).
/// Grid: `(num_q_heads, l_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void sdpa_gqa_gated_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& l_q [[buffer(5)]],
    constant uint& l_k [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& is_causal [[buffer(11)]],
    constant uint& q_offset [[buffer(12)]],
    constant uint& has_gate [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_idx = tgid.y;
    if (head >= num_q_heads || q_idx >= l_q) return;

    uint kv_head = head / (num_q_heads / num_kv_heads);
    uint k_limit = (is_causal != 0u) ? min(l_k, q_offset + q_idx + 1u) : l_k;
    uint q_stride = num_q_heads * head_dim;
    uint kv_stride = num_kv_heads * head_dim;

    device const bfloat* q_ptr = q + (ulong)q_idx * (ulong)q_stride + (ulong)head * (ulong)head_dim;

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31u) >> 5;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint kp = 0u; kp < k_limit; ++kp) {
        ulong kv_base = (ulong)kp * (ulong)kv_stride + (ulong)kv_head * (ulong)head_dim;
        device const bfloat* k_ptr = k + kv_base;
        device const bfloat* v_ptr = v + kv_base;

        float dot = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            if (d < head_dim) {
                dot = fma(q_reg[j], float(k_ptr[d]), dot);
            }
        }
        float score = simd_sum(dot) * scale;

        float new_max = max(max_score, score);
        float alpha = (max_score == -INFINITY) ? 0.0f : exp(max_score - new_max);
        float p = exp(score - new_max);
        sum_exp = sum_exp * alpha + p;
        max_score = new_max;

        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            float vv = (d < head_dim) ? float(v_ptr[d]) : 0.0f;
            acc[j] = fma(p, vv, acc[j] * alpha);
        }
    }

    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    device bfloat* out_ptr = out + (ulong)q_idx * (ulong)q_stride + (ulong)head * (ulong)head_dim;
    device const bfloat* gate_ptr = gate + (ulong)q_idx * (ulong)q_stride + (ulong)head * (ulong)head_dim;

    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        if (d < head_dim) {
            float val = acc[j] * inv_sum;
            if (has_gate != 0u) {
                float gv = float(gate_ptr[d]);
                val *= safe_sigmoid_gdn(gv);
            }
            out_ptr[d] = bfloat(val);
        }
    }
}

/// Splits interleaved `[seq_len, num_q_heads, 2 * head_dim]` (output of Qwen3.5 `q_proj`)
/// into contiguous `q_out[seq_len, num_q_heads, head_dim]` and `gate_out[seq_len, num_q_heads, head_dim]`.
/// Grid: `(head_dim, num_q_heads, seq_len)`.
kernel void split_q_gate_bf16(
    device const bfloat* q_gate [[buffer(0)]],
    device bfloat* q_out [[buffer(1)]],
    device bfloat* gate_out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_q_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= head_dim || h >= num_q_heads || t >= seq_len) return;

    ulong src_base = ((ulong)t * (ulong)num_q_heads + (ulong)h) * (ulong)(2u * head_dim);
    ulong dst_base = ((ulong)t * (ulong)num_q_heads + (ulong)h) * (ulong)head_dim;
    q_out[dst_base + d] = q_gate[src_base + d];
    gate_out[dst_base + d] = q_gate[src_base + head_dim + d];
}
