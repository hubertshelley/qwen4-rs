// Native Metal 4 Long-Context QSA Sparse Indexer kernels (`clade:DES-398` Phase M3).
// Keeps O(1) attention complexity for 8K / 32K / 128K contexts (`kv_len > 2048`):
//   1. `qsa_indexer_update_blocks_native`: mean-pools every `r=4` raw indexer keys ->
//      `k_layernorm` + `r`-scaled NeoX RoPE -> appends into compact `block_keys[max_blocks, 128]`.
//   2. `qsa_indexer_score_blocks_native`: normalizes + RoPEs `q_idx[S, 4, 128]` * `1/sqrt(128)`,
//      scores every visible block `score[s, b] = sum_{h=0..3} relu(dot(q[s,h], block_keys[b]))`.
//   3. `qsa_indexer_select_topk_native`: 256-bin histogram Top-512 block selection + expansion to
//      `tok_indices[S, (512 + 1) * 4]` (`-1` masked past causal position) feeding
//      `qsa_indexed_sdpa_gated_native`.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct IndexerParams {
    uint S;
    uint in_stride;      // QSA fused in_proj stride (10880)
    uint idx_off;        // offset of index_qk inside proj_all (9216)
    uint n_heads;        // 4
    uint head_dim;       // 128
    uint rotary_dim;     // 64
    uint r;              // compress_ratio = 4
    uint prev_offset;    // kv offset BEFORE this step
    uint n_blocks;       // total completed blocks AFTER this step
    uint block_topk;     // 512
    float eps;           // 1e-6
    float log_theta_inv; // -2.0 * log2(rope_theta) / rotary_dim
    float scale;         // 1.0 / sqrt(128)
};

// ---------------------------------------------------------------------------
// 1. Update Pending Keys + Emit Newly Completed `r=4` Mean-Pooled Block Keys
//    Grid: (32, max(num_new_blocks, 1), 1), Threadgroup: (32, 1, 1).
//    Also updates `pending_k[r, head_dim]` on threadgroup 0 for the trailing partial block!
// ---------------------------------------------------------------------------

kernel void qsa_indexer_update_blocks_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* k_norm_w [[buffer(1)]],
    device bfloat* pending_k [[buffer(2)]],     // [r, head_dim]
    device bfloat* block_keys [[buffer(3)]],    // [max_blocks, head_dim]
    constant IndexerParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint prev_blocks = p.prev_offset / p.r;
    uint new_blocks = p.n_blocks - prev_blocks;
    uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    uint elems = p.head_dim >> 5; // 4 for head_dim=128

    // Step A: Emit each newly completed block `b = prev_blocks + gid.y`.
    uint b_rel = gid.y;
    if (b_rel < new_blocks) {
        uint block_idx = prev_blocks + b_rel;
        uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float inv_r = 1.0f / float(p.r);

        for (uint j = 0; j < p.r; ++j) {
            uint global_t = first_tok + j;
            const device bfloat* src_ptr;
            if (global_t < p.prev_offset) {
                uint pend_slot = global_t - prev_blocks * p.r;
                src_ptr = pending_k + size_t(pend_slot) * size_t(p.head_dim);
            } else {
                uint local_s = global_t - p.prev_offset;
                src_ptr = proj_all + size_t(local_s) * size_t(p.in_stride) + k_col_off;
            }
            for (uint i = 0; i < elems; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32]) * inv_r;
            }
        }

        // RMSNorm + r-scaled NeoX RoPE
        float sq = 0.0f;
        for (uint i = 0; i < elems; ++i) {
            sq = fma(pooled[i], pooled[i], sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);

        device bfloat* dst = block_keys + size_t(block_idx) * size_t(p.head_dim);
        // Write normalized values first to registers, then apply partial RoPE (`rotary_dim = 64`).
        // With `head_dim = 128`, `half_rot = 32` -> `lane` directly holds pair `(lane, lane + 32)`!
        float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32]);
        float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64]);
        float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96]);

        float pos = float(block_idx) * float(p.r);
        float angle = pos * exp2(float(lane) * p.log_theta_inv);
        float cv;
        float sv = sincos(angle, cv);
        dst[lane]      = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32] = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64] = bfloat(n2);
        dst[lane + 96] = bfloat(n3);
    }

    // Step B: Update `pending_k` with the trailing `(new_offset % r)` tokens on gid.y == 0.
    // Note: safe because any token read from `pending_k` above was for `block_idx < p.n_blocks`,
    // whereas Step B writes only new partial tokens when `new_blocks == 0` OR overwrites after
    // single-TG completion; for `new_blocks > 1` we run a second tiny pass if needed, or simpler:
    // only overwrite `pending_k` in a dedicated 1-TG pass? Wait: for `S == 1` (decode),
    // `new_blocks` is ALWAYS 0 or 1, so `gid.y == 0` is the ONLY TG and runs sequentially!
    if (b_rel == 0) {
        uint new_offset = p.prev_offset + p.S;
        uint tail_start = p.n_blocks * p.r;
        uint tail_len = new_offset - tail_start;
        for (uint j = 0; j < tail_len; ++j) {
            uint global_t = tail_start + j;
            if (global_t >= p.prev_offset) {
                uint local_s = global_t - p.prev_offset;
                const device bfloat* src_ptr =
                    proj_all + size_t(local_s) * size_t(p.in_stride) + k_col_off;
                device bfloat* dst_p = pending_k + size_t(j) * size_t(p.head_dim);
                for (uint i = 0; i < elems; ++i) {
                    dst_p[lane + i * 32] = src_ptr[lane + i * 32];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2a. Precompute Normalized + NeoX-RoPE'd + Scaled Indexer Queries `q_idx[S, n_heads, head_dim]`
//     Runs ONCE per token-head (`S * 4` simdgroups total -> ~10 us even for `S = 256`!),
//     eliminating redundant RMSNorm + `sincos` inside `score_blocks` (5x faster long prefill!).
//     Grid: (32, n_heads, S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_prep_q_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_norm_w [[buffer(1)]],
    device bfloat* q_idx_out [[buffer(2)]], // [S, n_heads, head_dim]
    constant IndexerParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.y;
    uint s = gid.z;
    if (h >= p.n_heads || s >= p.S) {
        return;
    }

    const device bfloat* qh =
        proj_all + size_t(s) * size_t(p.in_stride) + p.idx_off + size_t(h) * size_t(p.head_dim);
    float x0 = float(qh[lane]);
    float x1 = float(qh[lane + 32]);
    float x2 = float(qh[lane + 64]);
    float x3 = float(qh[lane + 96]);
    float sq = fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3)));
    float inv_rms = rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);

    float n0 = x0 * inv_rms * float(q_norm_w[lane]) * p.scale;
    float n1 = x1 * inv_rms * float(q_norm_w[lane + 32]) * p.scale;
    float n2 = x2 * inv_rms * float(q_norm_w[lane + 64]) * p.scale;
    float n3 = x3 * inv_rms * float(q_norm_w[lane + 96]) * p.scale;

    uint q_pos = p.prev_offset + s;
    float angle = float(q_pos) * exp2(float(lane) * p.log_theta_inv);
    float cv;
    float sv = sincos(angle, cv);

    device bfloat* dst =
        q_idx_out + (size_t(s) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim);
    dst[lane]      = bfloat(n0 * cv - n1 * sv);
    dst[lane + 32] = bfloat(n0 * sv + n1 * cv);
    dst[lane + 64] = bfloat(n2);
    dst[lane + 96] = bfloat(n3);
}

// ---------------------------------------------------------------------------
// 2b. Score All Visible Blocks (`score[s, b] = sum_{h=0..3} relu(dot(q_idx[s,h], block_keys[b]))`)
//     Register-resident `q_idx`: each simdgroup loads `q_idx[s, 0..4, lane*4..lane*4+4]` ONCE
//     into 16 FP32 registers and sweeps `BLOCKS_PER_SG = 16` consecutive `block_keys`, cutting
//     `q_idx` DRAM traffic and threadgroup launches by 16x at 64K-128K contexts!
//     Grid: (32, ceil(n_blocks / 16), S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_score_blocks_native(
    const device bfloat* q_idx [[buffer(0)]],      // [S, n_heads, head_dim]
    const device bfloat* block_keys [[buffer(1)]], // [max_blocks, head_dim]
    device float* block_scores [[buffer(2)]],      // [S, n_blocks]
    constant IndexerParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint BLOCKS_PER_SG = 16;
    uint b_start = gid.y * BLOCKS_PER_SG;
    uint s = gid.z;
    if (b_start >= p.n_blocks || s >= p.S) {
        return;
    }
    uint b_end = min(b_start + BLOCKS_PER_SG, p.n_blocks);

    uint q_pos = p.prev_offset + s;
    uint n_complete = (q_pos + 1) / p.r;
    device float* score_row = block_scores + size_t(s) * size_t(p.n_blocks);

    if (b_start >= n_complete) {
        if (lane == 0) {
            for (uint b = b_start; b < b_end; ++b) {
                score_row[b] = -INFINITY;
            }
        }
        return;
    }

    // Load all 4 indexer query heads for `(s, lane)` ONCE into registers (16 FP32 regs!).
    const device bfloat* q_base =
        q_idx + size_t(s) * size_t(p.n_heads) * size_t(p.head_dim);
    float4 q0 = float4(reinterpret_cast<const device bfloat4*>(q_base)[lane]);
    float4 q1 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(p.head_dim))[lane]);
    float4 q2 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(2 * p.head_dim))[lane]);
    float4 q3 = float4(reinterpret_cast<const device bfloat4*>(q_base + size_t(3 * p.head_dim))[lane]);

    uint valid_end = min(b_end, n_complete);
    for (uint b = b_start; b < valid_end; ++b) {
        const device bfloat4* kb4 =
            reinterpret_cast<const device bfloat4*>(block_keys + size_t(b) * size_t(p.head_dim));
        float4 kv = float4(kb4[lane]);
        float d0 = simd_sum(fma(q0.x, kv.x, fma(q0.y, kv.y, fma(q0.z, kv.z, q0.w * kv.w))));
        float d1 = simd_sum(fma(q1.x, kv.x, fma(q1.y, kv.y, fma(q1.z, kv.z, q1.w * kv.w))));
        float d2 = simd_sum(fma(q2.x, kv.x, fma(q2.y, kv.y, fma(q2.z, kv.z, q2.w * kv.w))));
        float d3 = simd_sum(fma(q3.x, kv.x, fma(q3.y, kv.y, fma(q3.z, kv.z, q3.w * kv.w))));
        if (lane == 0) {
            score_row[b] = max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
        }
    }
    if (lane == 0) {
        for (uint b = valid_end; b < b_end; ++b) {
            score_row[b] = -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Top-K (K = 512) Block Selection via 256-Bin Histogram + Expansion to Token Indices
//    Writes `tok_indices[S, (block_topk + 1) * r]` (`-1` for invalid/future tokens).
//    Grid (threadgroups): (S, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_indexer_select_topk_native(
    const device float* block_scores [[buffer(0)]], // [S, n_blocks]
    device int* tok_indices [[buffer(1)]],          // [S, (block_topk + 1) * r]
    constant IndexerParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) {
        return;
    }

    uint q_pos = p.prev_offset + s;
    uint n_complete = (q_pos + 1) / p.r;
    uint sel_blocks = min(p.block_topk, n_complete);
    uint out_stride = (p.block_topk + 1) * p.r;
    device int* out_row = tok_indices + size_t(s) * size_t(out_stride);
    const device float* sc_row = block_scores + size_t(s) * size_t(p.n_blocks);

    // Initialize tail block `[n_complete * r .. (n_complete + 1) * r]` (masked past `q_pos`).
    if (tid < p.r) {
        uint tok = n_complete * p.r + tid;
        out_row[p.block_topk * p.r + tid] = (tok <= q_pos) ? int(tok) : -1;
    }

    if (n_complete <= p.block_topk) {
        for (uint b = tid; b < p.block_topk; b += 256) {
            for (uint j = 0; j < p.r; ++j) {
                out_row[b * p.r + j] = (b < n_complete) ? int(b * p.r + j) : -1;
            }
        }
        return;
    }

    // Find min & max finite score over `0..n_complete`.
    float lmin = INFINITY;
    float lmax = -INFINITY;
    for (uint b = tid; b < n_complete; b += 256) {
        float v = sc_row[b];
        if (isfinite(v)) {
            lmin = min(lmin, v);
            lmax = max(lmax, v);
        }
    }
    threadgroup float sg_min[8];
    threadgroup float sg_max[8];
    float smin = simd_min(lmin);
    float smax = simd_max(lmax);
    if (lane == 0) {
        sg_min[sg_id] = smin;
        sg_max[sg_id] = smax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float gmin = simd_min((lane < 8) ? sg_min[lane] : INFINITY);
        float gmax = simd_max((lane < 8) ? sg_max[lane] : -INFINITY);
        if (lane == 0) {
            sg_min[0] = gmin;
            sg_max[0] = gmax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mn = sg_min[0];
    float mx = sg_max[0];
    float span = max(mx - mn, 1e-6f);
    float inv_span = 255.0f / span;

    threadgroup atomic_uint hist[256];
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < n_complete; b += 256) {
        float v = sc_row[b];
        if (isfinite(v)) {
            uint bin = min(uint((mx - v) * inv_span), 255u);
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint cut_bin[1];
    threadgroup atomic_uint write_pos;
    if (tid == 0) {
        uint cum = 0u;
        uint cb = 255u;
        for (uint bin = 0; bin < 256; ++bin) {
            cum += atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (cum >= sel_blocks) {
                cb = bin;
                break;
            }
        }
        cut_bin[0] = cb;
        atomic_store_explicit(&write_pos, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cb = cut_bin[0];

    // Pass A: emit strictly-above-threshold blocks (`bin < cb`).
    for (uint b = tid; b < n_complete; b += 256) {
        float v = sc_row[b];
        if (isfinite(v)) {
            uint bin = min(uint((mx - v) * inv_span), 255u);
            if (bin < cb) {
                uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
                if (slot < p.block_topk) {
                    for (uint j = 0; j < p.r; ++j) {
                        out_row[slot * p.r + j] = int(b * p.r + j);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass B: fill remaining slots up to `p.block_topk` from boundary bin `bin == cb`.
    for (uint b = tid; b < n_complete; b += 256) {
        float v = sc_row[b];
        if (isfinite(v)) {
            uint bin = min(uint((mx - v) * inv_span), 255u);
            if (bin == cb) {
                uint slot = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
                if (slot < p.block_topk) {
                    for (uint j = 0; j < p.r; ++j) {
                        out_row[slot * p.r + j] = int(b * p.r + j);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Batched Pointer-Table Indexer Block-Key Update across B slots in ONE launch.
//    Grid: (32, B, 1), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

struct QsaIndexerSlotDesc {
    device bfloat* k_cache;
    device bfloat* v_cache;
    device bfloat* pending_k;
    device bfloat* block_keys;
    uint offset;
    uint max_ctx;
    uint n_blocks;
    uint _pad;
};

kernel void qsa_indexer_update_blocks_batched_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* k_norm_w [[buffer(1)]],
    const device QsaIndexerSlotDesc* slots [[buffer(2)]],
    constant IndexerParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint b = gid.y;
    if (b >= p.S) {
        return;
    }

    QsaIndexerSlotDesc desc = slots[b];
    uint prev_offset = desc.offset;
    uint n_blocks = desc.n_blocks;
    uint prev_blocks = prev_offset / p.r;
    uint new_blocks = n_blocks - prev_blocks;
    uint k_col_off = p.idx_off + p.n_heads * p.head_dim;
    uint elems = p.head_dim >> 5;
    const device bfloat* src_row = proj_all + size_t(b) * size_t(p.in_stride) + k_col_off;

    if (new_blocks > 0u) {
        uint block_idx = prev_blocks;
        uint first_tok = block_idx * p.r;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float inv_r = 1.0f / float(p.r);
        for (uint j = 0u; j < p.r; ++j) {
            uint global_t = first_tok + j;
            const device bfloat* src_ptr = (global_t < prev_offset)
                ? (desc.pending_k + size_t(global_t - prev_blocks * p.r) * size_t(p.head_dim))
                : src_row;
            for (uint i = 0u; i < elems; ++i) {
                pooled[i] += float(src_ptr[lane + i * 32u]) * inv_r;
            }
        }
        float sq = 0.0f;
        for (uint i = 0u; i < elems; ++i) {
            sq = fma(pooled[i], pooled[i], sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);
        device bfloat* dst = desc.block_keys + size_t(block_idx) * size_t(p.head_dim);
        float n0 = pooled[0] * inv_rms * float(k_norm_w[lane]);
        float n1 = pooled[1] * inv_rms * float(k_norm_w[lane + 32u]);
        float n2 = pooled[2] * inv_rms * float(k_norm_w[lane + 64u]);
        float n3 = pooled[3] * inv_rms * float(k_norm_w[lane + 96u]);
        float pos = float(block_idx) * float(p.r);
        float angle = pos * exp2(float(lane) * p.log_theta_inv);
        float cv;
        float sv = sincos(angle, cv);
        dst[lane]        = bfloat(n0 * cv - n1 * sv);
        dst[lane + 32u]  = bfloat(n0 * sv + n1 * cv);
        dst[lane + 64u]  = bfloat(n2);
        dst[lane + 96u]  = bfloat(n3);
    }

    uint new_offset = prev_offset + 1u;
    uint tail_start = n_blocks * p.r;
    if (new_offset > tail_start) {
        uint j = prev_offset - tail_start;
        device bfloat* dst_p = desc.pending_k + size_t(j) * size_t(p.head_dim);
        for (uint i = 0u; i < elems; ++i) {
            dst_p[lane + i * 32u] = src_row[lane + i * 32u];
        }
    }
}
