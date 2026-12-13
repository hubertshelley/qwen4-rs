#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Transformer Decoder Ops: Embedding, QK-Norm, GQA Self-Attn, Cross-Attn, Argmax
// ============================================================================

/// Token embedding lookup: out[t, d] = table[ids[t], d].
kernel void embed_lookup_bf16(
    device const uint* ids [[buffer(0)]],
    device const bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= hidden_size || t >= seq_len) return;
    uint id = ids[t];
    out[(ulong)t * (ulong)hidden_size + (ulong)d] = table[(ulong)id * (ulong)hidden_size + (ulong)d];
}

/// Per-head RMSNorm (NO RoPE) in-place on [T, H, D] — used for Cross-Attention Q and K.
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1).
kernel void qk_norm_only_bf16(
    device bfloat* buf [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    constant uint& num_heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    device bfloat* ptr = buf + ((ulong)t * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32) {
        float v = float(ptr[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);
    for (uint d = lane; d < head_dim; d += 32) {
        bfloat normed = bfloat(float(ptr[d]) * inv_rms);
        ptr[d] = bfloat(float(normed) * float(norm_w[d]));
    }
}

/// Copies K and V from [T, H_kv, D] into KV cache at positions [pos_offset .. pos_offset + T).
kernel void kv_cache_write_bf16(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],
    device bfloat* v_cache [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& kv_dim [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= kv_dim || t >= seq_len) return;
    ulong src = (ulong)t * (ulong)kv_dim + (ulong)d;
    ulong dst = (ulong)(pos_offset + t) * (ulong)kv_dim + (ulong)d;
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}

/// Causal GQA Attention over self-KV cache:
/// Q: [T_q, H_q, D], K/V cache: [max_len, H_kv, D], O: [T_q, H_q, D].
/// Query at index tq attends to keys [0 .. pos_offset + tq].
/// Grid: (H_q, T_q, 1), Threadgroup: (32, 1, 1).
kernel void decoder_causal_gqa_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    constant uint& pos_offset [[buffer(5)]],
    constant uint& num_q_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint hq = tgid.x;
    uint tq = tgid.y;
    if (hq >= num_q_heads || tq >= t_q) return;

    uint group_size = num_q_heads / num_kv_heads;
    uint hkv = hq / group_size;

    device const bfloat* q_ptr = q + ((ulong)tq * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)tq * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;

    float scale = rsqrt(float(head_dim));
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_el = (head_dim + 31) / 32;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    uint kv_len = pos_offset + tq + 1;

    for (uint tk = 0; tk < kv_len; ++tk) {
        device const bfloat* k_ptr = k_cache + ((ulong)tk * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;
        device const bfloat* v_ptr = v_cache + ((ulong)tk * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) dot_qk += q_reg[j] * float(k_ptr[d]);
        }
        dot_qk = simd_sum(dot_qk) * scale;

        float m_new = max(m_max, dot_qk);
        float alpha = exp(m_max - m_new);
        float beta = exp(dot_qk - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) acc[j] = acc[j] * alpha + beta * float(v_ptr[d]);
        }
    }

    float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        if (d < head_dim) o_ptr[d] = bfloat(acc[j] * inv_l);
    }
}

/// Cross-Attention over static Encoder K/V cache:
/// Q: [T_q, H, D], K_enc / V_enc: [T_enc, H, D], O: [T_q, H, D]. Valid keys: [0 .. valid_enc).
/// Grid: (H, T_q, 1), Threadgroup: (32, 1, 1).
kernel void decoder_cross_attn_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_enc [[buffer(1)]],
    device const bfloat* v_enc [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    constant uint& valid_enc [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint tq = tgid.y;
    if (h >= num_heads || tq >= t_q) return;

    device const bfloat* q_ptr = q + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    float scale = rsqrt(float(head_dim));
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_el = (head_dim + 31) / 32;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint tk = 0; tk < valid_enc; ++tk) {
        device const bfloat* k_ptr = k_enc + ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
        device const bfloat* v_ptr = v_enc + ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) dot_qk += q_reg[j] * float(k_ptr[d]);
        }
        dot_qk = simd_sum(dot_qk) * scale;

        float m_new = max(m_max, dot_qk);
        float alpha = exp(m_max - m_new);
        float beta = exp(dot_qk - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) acc[j] = acc[j] * alpha + beta * float(v_ptr[d]);
        }
    }

    float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        if (d < head_dim) o_ptr[d] = bfloat(acc[j] * inv_l);
    }
}

// ============================================================================
// Two-Pass GPU Argmax (returns only 4 bytes!) + BF16 -> F32 logits conversion
// ============================================================================

kernel void argmax_pass1_bf16(
    device const bfloat* logits [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_idxs [[buffer(2)]],
    constant uint& vocab_size [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];

    uint chunk = (vocab_size + 63) / 64;
    uint start = tgid * chunk;
    uint end = min(start + chunk, vocab_size);

    float best_v = -1e30f;
    uint best_i = 0;
    for (uint i = start + tid; i < end; i += tg_size) {
        float v = float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        block_vals[tgid] = s_val[0];
        block_idxs[tgid] = s_idx[0];
    }
}

kernel void argmax_pass2(
    device const float* block_vals [[buffer(0)]],
    device const uint* block_idxs [[buffer(1)]],
    device uint* out_id [[buffer(2)]],
    constant uint& num_blocks [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0) return;
    float best_v = -1e30f;
    uint best_i = 0;
    for (uint i = 0; i < num_blocks; ++i) {
        if (block_vals[i] > best_v) {
            best_v = block_vals[i];
            best_i = block_idxs[i];
        }
    }
    out_id[0] = best_i;
}

kernel void logits_bf16_to_f32(
    device const bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = float(src[gid]);
}
