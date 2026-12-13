#include <metal_stdlib>
using namespace metal;

// ============================================================================
// RoPE (traditional interleaved pairs), KV-Cache, Causal/Full SDPA,
// Fused Relative-Key Attention (w2v-bert-2.0) & Transformer-XL Attention (EmoVec)
// All tensors in row-major `[B, L, H, D]` layout (zero transposes required).
// ============================================================================

/// Applies traditional interleaved-pair RoPE (`traditional=true`, pairs `(2i, 2i+1)`) in-place
/// to `x[B, L, H, D]` in FP32 using precomputed `cos_table[max_len, D/2]` & `sin_table[max_len, D/2]`.
/// Grid: `(D/2, H, B * L)`.
kernel void rope_traditional_f32(
    device float* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint pair = gid.x;
    uint h = gid.y;
    uint bl = gid.z;
    if (pair >= half_d || h >= num_heads) return;

    uint l = bl % seq_len;
    uint pos = pos_offset + l;

    ulong base = (ulong(bl) * ulong(num_heads) + ulong(h)) * ulong(head_dim) + ulong(pair * 2);
    ulong t_idx = ulong(pos) * ulong(half_d) + ulong(pair);

    float x0 = x[base];
    float x1 = x[base + 1];
    float c = cos_table[t_idx];
    float s = sin_table[t_idx];

    x[base]     = fma(x0, c, -x1 * s);
    x[base + 1] = fma(x0, s,  x1 * c);
}

/// Copies `L` new K/V steps `[L, kv_stride]` into pre-allocated FP32 KV cache
/// `[max_seq, kv_stride]` starting at `pos_offset`.
kernel void kv_cache_write_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& kv_stride [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint l = gid.y;
    if (c >= kv_stride || l >= seq_len) return;
    ulong src_idx = ulong(l) * ulong(kv_stride) + ulong(c);
    ulong dst_idx = ulong(pos_offset + l) * ulong(kv_stride) + ulong(c);
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

/// Causal MHA/GQA Scaled Dot-Product Attention in native FP32 (`B == 1`):
/// - `q`: `[L_q, H_q, D]`
/// - `k_cache`, `v_cache`: `[>= total_kv_len, H_kv, D]`
/// - `out`: `[L_q, H_q, D]`
/// Grid: `(H_q, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)` (1 simdgroup per (head, q_pos)).
kernel void sdpa_causal_kv_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& total_kv_len [[buffer(5)]],
    constant uint& q_offset [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    if (head >= num_heads || q_pos >= l_q) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint max_k = min(total_kv_len, q_offset + q_pos + 1);
    uint kv_row_stride = num_kv_heads * head_dim;

    device const float* q_ptr = q + (ulong(q_pos) * ulong(num_heads) + ulong(head)) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        ulong kv_base = ulong(k_pos) * ulong(kv_row_stride) + ulong(kv_head) * ulong(head_dim);
        device const float* k_ptr = k_cache + kv_base;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_val = fma(q_reg[j], k_ptr[d], dot_val);
            }
        }
        float score = simd_sum(dot_val) * scale;
        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v_cache + kv_base;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + (ulong(q_pos) * ulong(num_heads) + ulong(head)) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = acc[j] * inv_sum;
        }
    }
}

/// Extracts exact causal softmax attention weights `[L_q, total_kv_len]` for a single head
/// (`target_head`) from `q[L_q, H, D]` and `k_cache[total_kv_len, H, D]` (used by `itts align`
/// for GPT alignment heads `L4H10` and `L5H10`).
/// Grid: `(1, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void gpt_head_attn_weights_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device float* attn_out [[buffer(2)]],
    constant uint& l_q [[buffer(3)]],
    constant uint& total_kv_len [[buffer(4)]],
    constant uint& q_offset [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& target_head [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_pos = tgid.y;
    if (q_pos >= l_q) return;

    uint max_k = min(total_kv_len, q_offset + q_pos + 1);
    uint row_stride = num_heads * head_dim;
    device const float* q_ptr = q + ulong(q_pos) * ulong(row_stride) + ulong(target_head) * ulong(head_dim);
    device float* out_row = attn_out + ulong(q_pos) * ulong(total_kv_len);

    float q_reg[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
    }

    // Pass 1: scores & max
    float max_score = -INFINITY;
    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        device const float* k_ptr = k_cache + ulong(k_pos) * ulong(row_stride) + ulong(target_head) * ulong(head_dim);
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) dot_val = fma(q_reg[j], k_ptr[d], dot_val);
        }
        float score = simd_sum(dot_val) * scale;
        if (lane == 0) {
            out_row[k_pos] = score;
            if (score > max_score) max_score = score;
        }
    }
    max_score = simd_broadcast_first(max_score);

    // Pass 2: exp & sum
    float sum_exp = 0.0f;
    for (uint k_pos = lane; k_pos < total_kv_len; k_pos += 32) {
        if (k_pos < max_k) {
            float e = exp(out_row[k_pos] - max_score);
            out_row[k_pos] = e;
            sum_exp += e;
        } else {
            out_row[k_pos] = 0.0f;
        }
    }
    sum_exp = simd_sum(sum_exp);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    // Pass 3: normalize
    for (uint k_pos = lane; k_pos < max_k; k_pos += 32) {
        out_row[k_pos] *= inv_sum;
    }
}

/// Non-causal bidirectional or cross MHA/GQA Scaled Dot-Product Attention in FP32:
/// - `q`: `[B, L_q, H_q, D]`
/// - `k`, `v`: `[B, L_k, H_kv, D]`
/// - `key_bias`: optional `[B, L_k]` additive mask (0.0 valid, -1e9 masked) when `has_bias != 0`
/// - `out`: `[B, L_q, H_q, D]`
/// Grid: `(H_q, L_q, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void sdpa_full_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* key_bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_row_stride = num_heads * head_dim;
    uint kv_row_stride = num_kv_heads * head_dim;
    ulong b_q_base = ulong(b) * ulong(l_q) * ulong(q_row_stride);
    ulong b_kv_base = ulong(b) * ulong(l_k) * ulong(kv_row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(l_k);

    device const float* q_ptr = q + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < l_k; ++k_pos) {
        ulong kv_off = b_kv_base + ulong(k_pos) * ulong(kv_row_stride) + ulong(kv_head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_val = fma(q_reg[j], k_ptr[d], dot_val);
            }
        }
        float score = simd_sum(dot_val) * scale;
        if (has_bias != 0) score += bias_row[k_pos];

        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = acc[j] * inv_sum;
        }
    }
}

/// Shared-memory tiled bidirectional / cross MHA/GQA SDPA in FP32 for `head_dim == 64`.
/// Cooperatively loads `BK=16` keys and values into threadgroup memory and reuses them across
/// `BQ=8` queries simultaneously (`8x` DRAM bandwidth reduction vs `sdpa_full_f32`).
/// Grid: `(H_q, ceil(L_q / 8), B)` threadgroups, Threadgroup: `(32, 8, 1)`.
kernel void sdpa_full_d64_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* key_bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    constexpr uint BQ = 8;
    constexpr uint BK = 16;
    constexpr uint D = 64;

    uint head = tgid.x;
    uint q_base = tgid.y * BQ;
    uint b = tgid.z;
    if (head >= num_heads || b >= batch) return;

    uint lane = tid.x;
    uint sg = tid.y;
    uint tid_flat = sg * 32u + lane;
    uint q_pos = q_base + sg;
    bool valid_q = (q_pos < l_q);

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_row_stride = num_heads * D;
    uint kv_row_stride = num_kv_heads * D;
    ulong b_q_base = ulong(b) * ulong(l_q) * ulong(q_row_stride);
    ulong b_kv_base = ulong(b) * ulong(l_k) * ulong(kv_row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(l_k);

    float q0 = 0.0f;
    float q1 = 0.0f;
    if (valid_q) {
        device const float* q_ptr = q + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(D);
        q0 = q_ptr[lane];
        q1 = q_ptr[lane + 32u];
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float running_max = 0.0f;
    float running_sum = 0.0f;

    threadgroup float k_tile[BK * D];
    threadgroup float v_tile[BK * D];
    threadgroup float bias_tile[BK];

    for (uint k_base = 0; k_base < l_k; k_base += BK) {
        uint k_lim = min(BK, l_k - k_base);
        for (uint idx = tid_flat; idx < BK * D; idx += 256u) {
            uint kk = idx >> 6;
            uint dd = idx & 63u;
            if (kk < k_lim) {
                ulong kv_off = b_kv_base + ulong(k_base + kk) * ulong(kv_row_stride) + ulong(kv_head) * ulong(D) + ulong(dd);
                k_tile[idx] = k[kv_off];
                v_tile[idx] = v[kv_off];
            }
        }
        if (tid_flat < BK) {
            bias_tile[tid_flat] = (has_bias != 0 && tid_flat < k_lim) ? bias_row[k_base + tid_flat] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            for (uint kk = 0; kk < k_lim; ++kk) {
                uint base = kk * D;
                float dot_val = fma(q0, k_tile[base + lane], q1 * k_tile[base + lane + 32u]);
                float score = simd_sum(dot_val) * scale + bias_tile[kk];

                bool is_first = (k_base == 0 && kk == 0);
                float new_max = is_first ? score : max(running_max, score);
                float alpha = is_first ? 0.0f : exp(running_max - new_max);
                float w = exp(score - new_max);
                running_sum = fma(running_sum, alpha, w);
                running_max = new_max;

                acc0 = fma(acc0, alpha, w * v_tile[base + lane]);
                acc1 = fma(acc1, alpha, w * v_tile[base + lane + 32u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        device float* out_ptr = out + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(D);
        out_ptr[lane] = acc0 * inv_sum;
        out_ptr[lane + 32u] = acc1 * inv_sum;
    }
}

/// Fused online-softmax Relative-Key Self-Attention for `SemanticModel` (`w2v-bert-2.0`):
/// Eliminates the huge `[T, T, 64]` and `[B, 16, T, T]` intermediate tensors!
/// - `q`, `k`, `v`: `[B, T, H, D]` (row-major FP32, `H=16, D=64`)
/// - `dist_emb`: `[dist_table_size, D]` (`left_max + right_max + 1 = 73`)
/// - `key_bias`: optional `[B, T]` additive attention bias when `has_bias != 0`
/// - `out`: `[B, T, H, D]`
/// Grid: `(H, T, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void rel_key_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* dist_emb [[buffer(3)]],
    device const float* key_bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant int& left_max [[buffer(10)]],
    constant int& right_max [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    uint row_stride = num_heads * head_dim;
    ulong b_base = ulong(b) * ulong(seq_len) * ulong(row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(seq_len);
    device const float* q_ptr = q + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    // Precompute `q . dist_emb[idx]` for all 73 distance slots once in threadgroup memory!
    // This reduces relative-key dot products from O(T) to O(73) per query position.
    uint table_size = uint(left_max + right_max + 1);
    threadgroup float rel_lut[96];
    for (uint idx = 0; idx < table_size; ++idx) {
        device const float* r_ptr = dist_emb + ulong(idx) * ulong(head_dim);
        float rd = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) rd = fma(q_reg[j], r_ptr[d], rd);
        }
        float rsum = simd_sum(rd);
        if (lane == 0) rel_lut[idx] = rsum;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < seq_len; ++k_pos) {
        ulong kv_off = b_base + ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        float dot_qk = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) dot_qk = fma(q_reg[j], k_ptr[d], dot_qk);
        }
        int dist = clamp(int(k_pos) - int(q_pos), -left_max, right_max) + left_max;
        float score = (simd_sum(dot_qk) + rel_lut[dist]) * scale;
        if (has_bias != 0) score += bias_row[k_pos];

        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

/// Fused online-softmax Transformer-XL Relative-Position Attention for `EmoVec` Conformer:
/// - `q`, `k`, `v`: `[B, T, H, D]` (`H=4, D=128`)
/// - `p`: `[T, H, D]` (projected `pos_emb @ linear_pos^T`)
/// - `pos_bias_u`, `pos_bias_v`: `[H, D]`
/// - `key_bias`: optional `[B, T]` additive mask when `has_bias != 0`
/// - `out`: `[B, T, H, D]`
/// Grid: `(H, T, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void rel_pos_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* p [[buffer(3)]],
    device const float* pos_bias_u [[buffer(4)]],
    device const float* pos_bias_v [[buffer(5)]],
    device const float* key_bias [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint& batch [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    constant uint& num_heads [[buffer(10)]],
    constant uint& head_dim [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    uint row_stride = num_heads * head_dim;
    ulong b_base = ulong(b) * ulong(seq_len) * ulong(row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(seq_len);
    device const float* q_ptr = q + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    device const float* u_ptr = pos_bias_u + ulong(head) * ulong(head_dim);
    device const float* v_bias_ptr = pos_bias_v + ulong(head) * ulong(head_dim);

    float qu_reg[8];
    float qv_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        float qval = (d < head_dim) ? q_ptr[d] : 0.0f;
        qu_reg[j] = (d < head_dim) ? (qval + u_ptr[d]) : 0.0f;
        qv_reg[j] = (d < head_dim) ? (qval + v_bias_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < seq_len; ++k_pos) {
        ulong kv_off = b_base + ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        ulong p_off = ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        device const float* p_ptr = p + p_off;
        float dot_ac = 0.0f;
        float dot_bd = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_ac = fma(qu_reg[j], k_ptr[d], dot_ac);
                dot_bd = fma(qv_reg[j], p_ptr[d], dot_bd);
            }
        }
        float score = (simd_sum(dot_ac) + simd_sum(dot_bd)) * scale;
        if (has_bias != 0) score += bias_row[k_pos];

        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}
