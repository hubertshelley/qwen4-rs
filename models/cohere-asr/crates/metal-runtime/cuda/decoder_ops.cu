#include "common.cuh"

// ============================================================================
// Transformer Decoder Ops: Embedding, QK-Norm, GQA Self-Attn, Cross-Attn, Argmax
// ============================================================================

/// Token embedding lookup: out[t, d] = table[ids[t], d].
TENSA_KERNEL embed_lookup_bf16(
    TENSA_GRID_PARAM,
    const uint* ids,
    const bfloat* table,
    bfloat* out,
    uint seq_len,
    uint hidden_size
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= hidden_size || t >= seq_len) return;
    const uint id = ids[t];
    out[static_cast<ulong>(t) * static_cast<ulong>(hidden_size) + static_cast<ulong>(d)] =
        table[static_cast<ulong>(id) * static_cast<ulong>(hidden_size) + static_cast<ulong>(d)];
}

/// Per-head RMSNorm (NO RoPE) in-place on [T, H, D] — used for Cross-Attention Q and K.
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1).
TENSA_KERNEL qk_norm_only_bf16(
    TENSA_GRID_PARAM,
    bfloat* buf,
    const bfloat* norm_w,
    uint num_heads,
    uint head_dim,
    float eps
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= num_heads) return;

    bfloat* ptr = buf + (static_cast<ulong>(t) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        const float v = static_cast<float>(ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
    for (uint d = lane; d < head_dim; d += 32u) {
        const bfloat normed = bfloat(static_cast<float>(ptr[d]) * inv_rms);
        ptr[d] = bfloat(static_cast<float>(normed) * static_cast<float>(norm_w[d]));
    }
}

/// Copies K and V from [T, H_kv, D] into KV cache at positions [pos_offset .. pos_offset + T).
TENSA_KERNEL kv_cache_write_bf16(
    TENSA_GRID_PARAM,
    const bfloat* k_in,
    const bfloat* v_in,
    bfloat* k_cache,
    bfloat* v_cache,
    uint seq_len,
    uint kv_dim,
    uint pos_offset
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= kv_dim || t >= seq_len) return;
    const ulong src = static_cast<ulong>(t) * static_cast<ulong>(kv_dim) + static_cast<ulong>(d);
    const ulong dst = static_cast<ulong>(pos_offset + t) * static_cast<ulong>(kv_dim) + static_cast<ulong>(d);
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}

/// Causal GQA Attention over self-KV cache:
/// Q: [T_q, H_q, D], K/V cache: [max_len, H_kv, D], O: [T_q, H_q, D].
/// Query at index tq attends to keys [0 .. pos_offset + tq].
/// Grid: (H_q, T_q, 1), Threadgroup: (32, 1, 1).
TENSA_KERNEL decoder_causal_gqa_bf16(
    TENSA_GRID_PARAM,
    const bfloat* q,
    const bfloat* k_cache,
    const bfloat* v_cache,
    bfloat* out,
    uint t_q,
    uint pos_offset,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint hq = tgid.x;
    const uint tq = tgid.y;
    if (hq >= num_q_heads || tq >= t_q) return;

    const uint group_size = num_q_heads / num_kv_heads;
    const uint hkv = hq / group_size;

    const bfloat* q_ptr = q + (static_cast<ulong>(tq) * static_cast<ulong>(num_q_heads) + static_cast<ulong>(hq)) * static_cast<ulong>(head_dim);
    bfloat* o_ptr = out + (static_cast<ulong>(tq) * static_cast<ulong>(num_q_heads) + static_cast<ulong>(hq)) * static_cast<ulong>(head_dim);

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_el = (head_dim + 31u) / 32u;
    for (uint j = 0; j < n_el; ++j) {
        const uint d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? static_cast<float>(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const uint kv_len = pos_offset + tq + 1u;

    for (uint tk = 0; tk < kv_len; ++tk) {
        const bfloat* k_ptr = k_cache + (static_cast<ulong>(tk) * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(hkv)) * static_cast<ulong>(head_dim);
        const bfloat* v_ptr = v_cache + (static_cast<ulong>(tk) * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(hkv)) * static_cast<ulong>(head_dim);

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                dot_qk = fmaf(q_reg[j], static_cast<float>(k_ptr[d]), dot_qk);
            }
        }
        dot_qk = simd_sum(dot_qk) * scale;

        const float m_new = fmaxf(m_max, dot_qk);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot_qk - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, beta * static_cast<float>(v_ptr[d]));
            }
        }
    }

    const float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        const uint d = lane + j * 32u;
        if (d < head_dim) {
            o_ptr[d] = bfloat(acc[j] * inv_l);
        }
    }
}

/// Cross-Attention over static Encoder K/V cache:
/// Q: [T_q, H, D], K_enc / V_enc: [T_enc, H, D], O: [T_q, H, D]. Valid keys: [0 .. valid_enc).
/// Grid: (H, T_q, 1), Threadgroup: (32, 1, 1).
TENSA_KERNEL decoder_cross_attn_bf16(
    TENSA_GRID_PARAM,
    const bfloat* q,
    const bfloat* k_enc,
    const bfloat* v_enc,
    bfloat* out,
    uint t_q,
    uint valid_enc,
    uint num_heads,
    uint head_dim
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tgid.x;
    const uint tq = tgid.y;
    if (h >= num_heads || tq >= t_q) return;

    const bfloat* q_ptr = q + (static_cast<ulong>(tq) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    bfloat* o_ptr = out + (static_cast<ulong>(tq) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n_el = (head_dim + 31u) / 32u;
    for (uint j = 0; j < n_el; ++j) {
        const uint d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? static_cast<float>(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint tk = 0; tk < valid_enc; ++tk) {
        const bfloat* k_ptr = k_enc + (static_cast<ulong>(tk) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
        const bfloat* v_ptr = v_enc + (static_cast<ulong>(tk) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                dot_qk = fmaf(q_reg[j], static_cast<float>(k_ptr[d]), dot_qk);
            }
        }
        dot_qk = simd_sum(dot_qk) * scale;

        const float m_new = fmaxf(m_max, dot_qk);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot_qk - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, beta * static_cast<float>(v_ptr[d]));
            }
        }
    }

    const float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        const uint d = lane + j * 32u;
        if (d < head_dim) {
            o_ptr[d] = bfloat(acc[j] * inv_l);
        }
    }
}

// ============================================================================
// Two-Pass GPU Argmax (returns only 4 bytes!) + BF16 -> F32 logits conversion
// ============================================================================

TENSA_KERNEL argmax_pass1_bf16(
    TENSA_GRID_PARAM,
    const bfloat* logits,
    float* block_vals,
    uint* block_idxs,
    uint vocab_size
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;

    __shared__ float s_val[256];
    __shared__ uint s_idx[256];

    const uint chunk = (vocab_size + 63u) / 64u;
    const uint start = tgid * chunk;
    const uint end = (start + chunk < vocab_size) ? (start + chunk) : vocab_size;

    float best_v = -1e30f;
    uint best_i = 0u;
    for (uint i = start + tid; i < end; i += tg_size) {
        const float v = static_cast<float>(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        block_vals[tgid] = s_val[0];
        block_idxs[tgid] = s_idx[0];
    }
}

TENSA_KERNEL argmax_pass2(
    TENSA_GRID_PARAM,
    const float* block_vals,
    const uint* block_idxs,
    uint* out_id,
    uint num_blocks
) {
    if (thread_index_in_threadgroup() != 0u) return;
    float best_v = -1e30f;
    uint best_i = 0u;
    for (uint i = 0; i < num_blocks; ++i) {
        if (block_vals[i] > best_v) {
            best_v = block_vals[i];
            best_i = block_idxs[i];
        }
    }
    out_id[0] = best_i;
}

TENSA_KERNEL logits_bf16_to_f32(
    TENSA_GRID_PARAM,
    const bfloat* src,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = static_cast<float>(src[gid]);
}
