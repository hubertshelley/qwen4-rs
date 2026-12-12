// CUDA port of crates/metal-runtime/shaders/ple_and_sample.metal.
//   1. ple_ngram_hash_lookup_native: exact 64-bit n-gram hashes for every PLE head + affine
//      dequantized (3/4/8-bit) embedding lookup into emb_out[S, num_heads * head_dim], plus the
//      rolling token-tail update.
//   2. ple_gate_norm_native: key/query RMSNorm + signed-sqrt sigmoid gate + norm-conv input.
//   3. ple_short_conv_add_native: dilated causal conv1d + SiLU + residual add into hidden, plus
//      the conv state update.
//   4. gpu_argmax_bf16_native: per-row argmax over bf16 logits (lowest index wins ties).
#include "common.cuh"

namespace ple_and_sample_detail {

typedef unsigned long long usize;

// Byte-identical to the Rust #[repr(C)] PleHashParams (MSL long == 64-bit, 8-byte aligned).
struct PleHashParams {
    uint S;
    uint ngram_size;
    uint heads_per_ngram;
    uint num_heads;
    uint head_dim;
    uint bits;
    uint group_size;
    uint _pad0;
    long long eos_token_id;
    float weight_scale;
    uint _pad1;
};

// Byte-identical to the Rust #[repr(C)] PleGateParams.
struct PleGateParams {
    uint S;
    uint HC;
    uint D;
    uint conv_k;
    uint dilation;
    float eps;
};

// Matches the launcher-local #[repr(C)] ArgmaxParams.
struct ArgmaxParams {
    uint S;
    uint V;
    uint use_vocab_map;
};

constexpr uint ARGMAX_THREADS = 256;

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }

__device__ __forceinline__ void ngram_hash_lookup(
    const int* __restrict__ prev_tail, const int* __restrict__ token_ids,
    const long long* __restrict__ mults, const long long* __restrict__ head_sizes,
    const long long* __restrict__ head_row_offs, const uchar* __restrict__ table_w,
    const bfloat* __restrict__ table_s, const bfloat* __restrict__ table_b,
    bfloat* __restrict__ emb_out, int* __restrict__ new_tail, const PleHashParams& p, uint d,
    uint h, uint s) {
    const uint prev_len = p.ngram_size - 1;
    // Rolling tail update on the last sequence position (head 0, first prev_len threads).
    if (s == p.S - 1 && h == 0 && d < prev_len) {
        const int src_idx = int(p.S) - int(prev_len) + int(d);
        new_tail[d] = (src_idx < 0) ? prev_tail[src_idx + int(prev_len)] : token_ids[src_idx];
    }

    // Exact n-gram hash for head h (target order 1..ngram_size-1).
    const uint target_order = 1 + (h / p.heads_per_ngram);
    const long long t0 = static_cast<long long>(token_ids[s]);
    long long mixed = t0 * mults[0];
    long long prev_tok = t0;
    for (uint order = 1; order <= target_order; ++order) {
        const int src_idx = int(s) - int(order);
        const long long raw_older = (src_idx < 0)
            ? static_cast<long long>(prev_tail[src_idx + int(prev_len)])
            : static_cast<long long>(token_ids[src_idx]);
        const long long tok =
            (order >= 2 && prev_tok == p.eos_token_id) ? p.eos_token_id : raw_older;
        prev_tok = tok;
        mixed = mixed ^ (tok * mults[order]);
    }
    const long long sz = head_sizes[h];
    long long r = mixed % sz;
    if (r < 0) {
        r += sz;
    }

    const usize global_row = static_cast<usize>(head_row_offs[h] + r);
    const usize row_bytes = (usize(p.head_dim) * usize(p.bits)) >> 3;
    const uint n_groups = p.head_dim / p.group_size;
    const uint g_idx = d / p.group_size;

    const uchar* wp = table_w + global_row * row_bytes;
    uint q = 0;
    if (p.bits == 4) {
        const uint bv = wp[d >> 1];
        q = (d & 1) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
    } else if (p.bits == 3) {
        const uint grp = d >> 3;
        const uint rem = d & 7u;
        const uchar* ptr = wp + grp * 3u;
        const uint bits24 = uint(ptr[0]) | (uint(ptr[1]) << 8) | (uint(ptr[2]) << 16);
        q = (bits24 >> (rem * 3u)) & 0x7u;
    } else if (p.bits == 8) {
        q = uint(wp[d]);
    }
    const float sc = table_s[global_row * usize(n_groups) + g_idx];
    const float bi = table_b[global_row * usize(n_groups) + g_idx];
    const float val = fmaf(float(q), sc, bi) * p.weight_scale;

    emb_out[usize(s) * usize(p.num_heads * p.head_dim) + usize(h) * usize(p.head_dim) + d] =
        bfloat(val);
}

// One warp per (stream c, token s).
__device__ __forceinline__ void gate_norm(const bfloat* __restrict__ key_raw,
                                          const bfloat* __restrict__ val_raw,
                                          const bfloat* __restrict__ hidden,
                                          const bfloat* __restrict__ w_key,
                                          const bfloat* __restrict__ w_query,
                                          const bfloat* __restrict__ w_conv,
                                          bfloat* __restrict__ gated_out,
                                          bfloat* __restrict__ conv_in_out,
                                          const PleGateParams& p, uint lane, uint c, uint s) {
    const usize base = (usize(s) * usize(p.HC) + usize(c)) * usize(p.D);
    const usize v_base = usize(s) * usize(p.D);
    const usize w_base = usize(c) * usize(p.D);

    float k_sq = 0.0f;
    float q_sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        const float kv = key_raw[base + d];
        const float qv = hidden[base + d];
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
    }
    const float inv_k = rsqrtf(simd_sum(k_sq) / float(p.D) + p.eps);
    const float inv_q = rsqrtf(simd_sum(q_sq) / float(p.D) + p.eps);

    float dot = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        const float kn = float(key_raw[base + d]) * inv_k * float(w_key[w_base + d]);
        const float qn = float(hidden[base + d]) * inv_q * float(w_query[w_base + d]);
        dot = fmaf(kn, qn, dot);
    }
    const float g_raw = simd_sum(dot) * rsqrtf(float(p.D));
    const float g_sign = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    const float g_signed = sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * g_sign;
    const float g_sig = 1.0f / (1.0f + expf(-g_signed));

    float g_sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        const bfloat gv = bfloat(g_sig * float(val_raw[v_base + d]));
        gated_out[base + d] = gv;
        const float gvf = gv;
        g_sq = fmaf(gvf, gvf, g_sq);
    }
    const float inv_g = rsqrtf(simd_sum(g_sq) / float(p.D) + p.eps);
    for (uint d = lane; d < p.D; d += 32) {
        const float cv = float(gated_out[base + d]) * inv_g * float(w_conv[w_base + d]);
        conv_in_out[base + d] = bfloat(cv);
    }
}

__device__ __forceinline__ void short_conv_add(const bfloat* __restrict__ conv_in,
                                               const bfloat* __restrict__ gated,
                                               const bfloat* __restrict__ prev_conv_state,
                                               const bfloat* __restrict__ conv_w,
                                               bfloat* __restrict__ new_conv_state,
                                               bfloat* __restrict__ hidden_inout,
                                               const PleGateParams& p, uint ch, uint s) {
    const uint dim = p.HC * p.D;
    const uint keep = (p.conv_k - 1) * p.dilation;
    const bfloat* cw = conv_w + usize(ch) * usize(p.conv_k);

    float acc = 0.0f;
    for (uint k = 0; k < p.conv_k; ++k) {
        const int t_in = int(s) - int((p.conv_k - 1 - k) * p.dilation);
        const float tap = (t_in < 0)
            ? float(prev_conv_state[usize(t_in + int(keep)) * usize(dim) + ch])
            : float(conv_in[usize(t_in) * usize(dim) + ch]);
        acc = fmaf(tap, float(cw[k]), acc);
    }
    const float sc_v = acc / (1.0f + expf(-acc));
    const usize idx = usize(s) * usize(dim) + ch;
    hidden_inout[idx] = bfloat(float(hidden_inout[idx]) + float(gated[idx]) + sc_v);

    if (s == p.S - 1) {
        for (uint j = 0; j < keep; ++j) {
            const int t_src = int(p.S) - int(keep) + int(j);
            new_conv_state[usize(j) * usize(dim) + ch] =
                (t_src < 0) ? prev_conv_state[usize(t_src + int(keep)) * usize(dim) + ch]
                            : conv_in[usize(t_src) * usize(dim) + ch];
        }
    }
}

// Four consecutive bf16 logits; a vector load when the address allows it (Metal's bfloat4 load),
// four scalar loads otherwise (buffer views may carry an offset). Same values either way.
__device__ __forceinline__ void load4(const bfloat* ptr, float* f) {
    if ((reinterpret_cast<usize>(ptr) & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(ptr);
        f[0] = __uint_as_float(u.x << 16);
        f[1] = __uint_as_float(u.x & 0xffff0000u);
        f[2] = __uint_as_float(u.y << 16);
        f[3] = __uint_as_float(u.y & 0xffff0000u);
    } else {
        f[0] = ptr[0];
        f[1] = ptr[1];
        f[2] = ptr[2];
        f[3] = ptr[3];
    }
}

__device__ __forceinline__ void argmax_bf16(const bfloat* __restrict__ logits,
                                            uint* __restrict__ out_ids,
                                            const uint* __restrict__ vocab_map,
                                            const ArgmaxParams& p, uint s) {
    __shared__ float tg_vals[ARGMAX_THREADS / 32];
    __shared__ uint tg_idxs[ARGMAX_THREADS / 32];

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();
    if (s >= p.S) {
        return;  // uniform across the block
    }

    const bfloat* row = logits + usize(s) * usize(p.V);
    float best_v = neg_inf();
    uint best_i = 0;

    const uint v4 = p.V & ~3u;
    for (uint i = tid * 4; i < v4; i += ARGMAX_THREADS * 4) {
        float f[4];
        load4(row + i, f);
        if (f[0] > best_v) { best_v = f[0]; best_i = i; }
        if (f[1] > best_v) { best_v = f[1]; best_i = i + 1; }
        if (f[2] > best_v) { best_v = f[2]; best_i = i + 2; }
        if (f[3] > best_v) { best_v = f[3]; best_i = i + 3; }
    }
    for (uint i = v4 + tid; i < p.V; i += ARGMAX_THREADS) {
        const float f = row[i];
        if (f > best_v) { best_v = f; best_i = i; }
    }

    const float sg_max = simd_max(best_v);
    const uint cand = (best_v == sg_max) ? best_i : p.V;
    const uint sg_win = simd_min(cand);
    if (lane == 0) {
        tg_vals[sg_idx] = sg_max;
        tg_idxs[sg_idx] = sg_win;
    }
    threadgroup_barrier_all();

    if (sg_idx == 0) {
        const float v = (lane < 8) ? tg_vals[lane] : neg_inf();
        const uint id = (lane < 8) ? tg_idxs[lane] : p.V;
        const float g_max = simd_max(v);
        const uint c2 = (v == g_max) ? id : p.V;
        const uint winner = simd_min(c2);
        if (lane == 0) {
            out_ids[s] = (p.use_vocab_map != 0u && winner < p.V) ? vocab_map[winner] : winner;
        }
    }
}

}  // namespace ple_and_sample_detail

// Grid: (head_dim, num_heads, S) threads, block (min(head_dim, 128), 1, 1).
Q4_KERNEL ple_ngram_hash_lookup_native(Q4_GRID_PARAM, const int* __restrict__ prev_tail,
                                       const int* __restrict__ token_ids,
                                       const long long* __restrict__ mults,
                                       const long long* __restrict__ head_sizes,
                                       const long long* __restrict__ head_row_offs,
                                       const uchar* __restrict__ table_w,
                                       const bfloat* __restrict__ table_s,
                                       const bfloat* __restrict__ table_b,
                                       bfloat* __restrict__ emb_out, int* __restrict__ new_tail,
                                       const ple_and_sample_detail::PleHashParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.head_dim || gid.y >= p.num_heads || gid.z >= p.S) {
        return;
    }
    ple_and_sample_detail::ngram_hash_lookup(prev_tail, token_ids, mults, head_sizes,
                                             head_row_offs, table_w, table_s, table_b, emb_out,
                                             new_tail, p, gid.x, gid.y, gid.z);
}

// Grid: (32, HC, S) threads, block (32, HC, 1): one warp per (stream, token).
Q4_KERNEL ple_gate_norm_native(Q4_GRID_PARAM, const bfloat* __restrict__ key_raw,
                               const bfloat* __restrict__ val_raw,
                               const bfloat* __restrict__ hidden,
                               const bfloat* __restrict__ w_key,
                               const bfloat* __restrict__ w_query,
                               const bfloat* __restrict__ w_conv, bfloat* __restrict__ gated_out,
                               bfloat* __restrict__ conv_in_out,
                               const ple_and_sample_detail::PleGateParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;  // warp-uniform: blockDim.x == 32
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.y >= p.HC || gid.z >= p.S) {
        return;
    }
    ple_and_sample_detail::gate_norm(key_raw, val_raw, hidden, w_key, w_query, w_conv, gated_out,
                                     conv_in_out, p, thread_index_in_simdgroup(), gid.y, gid.z);
}

// Grid: (HC * D, S, 1) threads, block (min(HC * D, 256), 1, 1).
Q4_KERNEL ple_short_conv_add_native(Q4_GRID_PARAM, const bfloat* __restrict__ conv_in,
                                    const bfloat* __restrict__ gated,
                                    const bfloat* __restrict__ prev_conv_state,
                                    const bfloat* __restrict__ conv_w,
                                    bfloat* __restrict__ new_conv_state,
                                    bfloat* __restrict__ hidden_inout,
                                    const ple_and_sample_detail::PleGateParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.HC * p.D || gid.y >= p.S) {
        return;
    }
    ple_and_sample_detail::short_conv_add(conv_in, gated, prev_conv_state, conv_w, new_conv_state,
                                          hidden_inout, p, gid.x, gid.y);
}

// Grid (threadgroups): (S, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_argmax_bf16_native(Q4_GRID_PARAM, const bfloat* __restrict__ logits,
                                 uint* __restrict__ out_ids, const uint* __restrict__ vocab_map,
                                 const ple_and_sample_detail::ArgmaxParams p) {
    (void)q4_threads_per_grid;
    ple_and_sample_detail::argmax_bf16(logits, out_ids, vocab_map, p,
                                       threadgroup_position_in_grid().x);
}
