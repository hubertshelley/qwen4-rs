// Native Metal 4 QSA (Qwen Sparse Attention) kernels (`clade:DES-398` Phase M1).
//   1. `qsa_qk_norm_rope_kv_write_native`: zero-copy reads fused `in_proj[S, stride]`, applies
//      Q/K RMSNorm + partial NeoX RoPE, writes `q_out[S, HQ, D]`, AND writes `k, v` DIRECTLY into
//      pre-allocated `kv_cache[HK, max_ctx, D]` at `pos = offset + s` (zero KV copy!).
//   2. `qsa_dense_sdpa_gated_native`: online-softmax GQA causal attention (`HQ=16, HK=2, D=256`)
//      directly reading `kv_cache` + FUSED `out * sigmoid(gate)` reading interleaved `gate` from
//      `proj_all` (eliminates separate `mul_sigmoid` dispatch!).
//   3. `qsa_indexer_block_pool_rope_native`: updates `IndexerCache` block keys (`r=4` mean pool
//      + RMSNorm + RoPE) for newly completed blocks.
//   4. `qsa_indexed_sdpa_gated_native`: zero-copy sparse indexed attention (`ctx > 2048`) directly
//      reading selected `kv_cache` rows + fused `mul_sigmoid` gate!

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct QsaParams {
    uint S;
    uint HQ;         // 16
    uint HK;         // 2
    uint D;          // 256
    uint in_stride;  // 10880
    uint k_off;      // 8192
    uint v_off;      // 8704
    uint rotary_dim; // 64
    uint offset;     // current KV cache offset before this step
    uint max_ctx;    // KV cache capacity (stride along time axis)
    float eps;       // 1e-6
    float log_theta_inv; // -2.0 * log2(rope_theta) / rotary_dim
    float scale;     // 1.0 / sqrt(D)
};

// ---------------------------------------------------------------------------
// 1. Zero-copy Q/K RMSNorm + partial NeoX RoPE + Direct KV-Cache Write
//    Grid: (32, HQ + 2 * HK, S), Threadgroup: (32, 1, 1).
//      y in [0, HQ)            -> Q head `h = y`: RMSNorm + RoPE -> q_out[s, h, :]
//      y in [HQ, HQ + HK)      -> K head `h = y - HQ`: RMSNorm + RoPE -> k_cache[h, offset+s, :]
//      y in [HQ + HK, HQ+2*HK) -> V head `h = y - HQ - HK`: direct copy -> v_cache[h, offset+s, :]
// ---------------------------------------------------------------------------

kernel void qsa_qk_norm_rope_kv_write_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    constant QsaParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head_slot = gid.y;
    uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2 * p.HK) {
        return;
    }

    size_t tok_base = size_t(s) * size_t(p.in_stride);
    uint kv_pos = p.offset + s;

    if (head_slot >= p.HQ + p.HK) {
        // V head: direct vectorized `bfloat4` copy into v_cache[vh, offset + s, 0..D].
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat* v_in = proj_all + tok_base + p.v_off + size_t(vh) * size_t(p.D);
        device bfloat* v_dst =
            v_cache + (size_t(vh) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D);
        uint d4 = p.D >> 2;
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(v_in);
        device bfloat4* vd4 = reinterpret_cast<device bfloat4*>(v_dst);
        for (uint i = lane; i < d4; i += 32) {
            vd4[i] = vs4[i];
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * size_t(2 * p.D))
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * size_t(p.D));
    const device bfloat* w_ptr = is_q ? q_w : k_w;
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(s) * size_t(p.HQ) + size_t(h_idx)) * size_t(p.D))
        : (k_cache + (size_t(h_idx) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D));

    // Cache `in_ptr` ONCE in registers (eliminating redundant DRAM read for D == 256!).
    if (p.D == 256 && p.rotary_dim == 64) {
        float xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            float v = float(in_ptr[lane + i * 32]);
            xv[i] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32]);
        float angle = float(kv_pos) * exp2(float(lane) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32] = bfloat(x0 * s_val + x1 * c_val);
        #pragma clang loop unroll(full)
        for (uint i = 2; i < 8; ++i) {
            uint d = lane + i * 32;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        float v = float(in_ptr[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    float pos = float(kv_pos);
    uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32) {
        float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        float angle = pos * exp2(float(j) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// ---------------------------------------------------------------------------
// 2. Single-Pass Zero-Scratch Flash-Decoding Causal GQA Dense Attention + FUSED `mul_sigmoid`!
//    Grid (threadgroups): (1, HQ, S), Threadgroup: (256, 1, 1) (8 simdgroups per query head!).
//    - 8 simdgroups cooperatively split KV time `t = sg_id; t < kv_len; t += 8` (8x parallelism!)
//    - Contiguous `bfloat4` vectorized K/V loads (`lane * 8` for D=256 -> 2 loads instead of 8!)
//    - On-chip 8 KiB threadgroup SRAM online-softmax merge across the 8 splits (zero 2nd dispatch!)
//    - Fused `out * sigmoid(gate)` reading interleaved gate directly from `proj_all`.
// ---------------------------------------------------------------------------

kernel void qsa_dense_sdpa_gated_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QsaParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S) {
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint kv_len = p.offset + s + 1;
    uint elems = p.D >> 5; // 8 for D=256, 4 for D=128
    uint d_off = lane * elems;

    const device bfloat* q_ptr = q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256) {
        const device bfloat4* qp = reinterpret_cast<const device bfloat4*>(q_ptr + d_off);
        bfloat4 q0 = qp[0]; bfloat4 q1 = qp[1];
        qv[0] = float(q0.x) * p.scale; qv[1] = float(q0.y) * p.scale;
        qv[2] = float(q0.z) * p.scale; qv[3] = float(q0.w) * p.scale;
        qv[4] = float(q1.x) * p.scale; qv[5] = float(q1.y) * p.scale;
        qv[6] = float(q1.z) * p.scale; qv[7] = float(q1.w) * p.scale;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * p.scale;
            o_acc[i] = 0.0f;
        }
    }

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * size_t(p.D);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = sg_id; t < kv_len; t += NSG) {
        const device bfloat* kp = k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);

        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const device bfloat* gate_ptr =
            proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * size_t(2 * p.D) + p.D;
        device bfloat* out_ptr = out + size_t(s) * size_t(p.HQ * p.D) + size_t(hq) * size_t(p.D);

        for (uint i = 0; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            float gv = float(gate_ptr[d]);
            float sig = 1.0f / (1.0f + exp(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-Pass Flash-Decoding Sparse Indexed GQA Attention + FUSED `mul_sigmoid` Gate
//    Used when `kv_len > sparse_threshold` (2048): attends only over `sel_k` selected
//    KV positions in `tok_indices[S, sel_k]` (`-1` marks masked/padding slots).
//    Grid (threadgroups): (1, HQ, S), Threadgroup: (256, 1, 1) (8 simdgroups/head!).
// ---------------------------------------------------------------------------

struct QsaSparseParams {
    QsaParams base;
    uint sel_k;
};

kernel void qsa_indexed_sdpa_gated_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    const device int* tok_indices [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QsaSparseParams& sp [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8;
    constant QsaParams& p = sp.base;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S) {
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint elems = p.D >> 5;
    uint d_off = lane * elems;

    const device bfloat* q_ptr = q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    for (uint i = 0; i < elems; ++i) {
        qv[i] = float(q_ptr[d_off + i]) * p.scale;
        o_acc[i] = 0.0f;
    }

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * size_t(p.D);
    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint j = sg_id; j < sp.sel_k; j += NSG) {
        int t = idx_row[j];
        if (t < 0) {
            continue;
        }
        const device bfloat* kp = k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);

        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const device bfloat* gate_ptr =
            proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * size_t(2 * p.D) + p.D;
        device bfloat* out_ptr = out + size_t(s) * size_t(p.HQ * p.D) + size_t(hq) * size_t(p.D);

        for (uint i = 0; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            float gv = float(gate_ptr[d]);
            float sig = 1.0f / (1.0f + exp(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}


// ---------------------------------------------------------------------------
// 4. Prefill GQA-8 Shared-KV Dense & Sparse SDPA + FUSED `mul_sigmoid` Gate (`S >= 8`)
//    In Qwen4 QSA (`HQ = 16, HK = 2, group = 8, D = 256`), all 8 query heads in a GQA group
//    attend to the EXACT same K/V vectors (and exact same `tok_indices[s, :]`).
//    1 threadgroup = 1 KV head `hk` x 1 query token `s`, with 8 simdgroups (`sg_id = 0..7`),
//    where simdgroup `sg_id` owns query head `hq = hk * 8 + sg_id`.
//    All 8 simdgroups cooperatively load 8 K+V vectors into `8 KiB` threadgroup SRAM ONCE
//    and reuse them across all 8 query heads -> 8x DRAM bandwidth reduction on `k_cache`/`v_cache`
//    and zero cross-simdgroup output reduction!
//    Grid (threadgroups): (1, HK, S), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_dense_sdpa_prefill_gqa8_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QsaParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint hk = tgid.y;
    uint s = tgid.z;
    if (hk >= p.HK || s >= p.S) {
        return;
    }

    uint hq = hk * 8u + sg_id;
    uint d_off = lane * 8u; // D == 256

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale2 = p.scale * LOG2E;
    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
        q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
    );
    bfloat4 qa = q4[0];
    bfloat4 qb = q4[1];
    float qv0 = float(qa.x) * q_scale2, qv1 = float(qa.y) * q_scale2;
    float qv2 = float(qa.z) * q_scale2, qv3 = float(qa.w) * q_scale2;
    float qv4 = float(qb.x) * q_scale2, qv5 = float(qb.y) * q_scale2;
    float qv6 = float(qb.z) * q_scale2, qv7 = float(qb.w) * q_scale2;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    uint kv_len = p.offset + s + 1u;
    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * 256u;

    threadgroup bfloat K_tile[8 * 256];
    threadgroup bfloat V_tile[8 * 256];

    for (uint t0 = 0u; t0 < kv_len; t0 += 8u) {
        uint t_load = t0 + sg_id;
        threadgroup bfloat4* kd4 =
            reinterpret_cast<threadgroup bfloat4*>(K_tile + sg_id * 256u + d_off);
        threadgroup bfloat4* vd4 =
            reinterpret_cast<threadgroup bfloat4*>(V_tile + sg_id * 256u + d_off);
        if (t_load < kv_len) {
            const device bfloat4* ks4 = reinterpret_cast<const device bfloat4*>(
                k_cache + kv_head_base + size_t(t_load) * 256u + d_off
            );
            const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(
                v_cache + kv_head_base + size_t(t_load) * 256u + d_off
            );
            kd4[0] = ks4[0]; kd4[1] = ks4[1];
            vd4[0] = vs4[0]; vd4[1] = vs4[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tile-level base-2 softmax: compute all 8 scores, rescale `o0..o7` ONCE per 8 tokens!
        uint tile_cnt = min(8u, kv_len - t0);
        float scores[8];
        float tile_max = -INFINITY;
        for (uint j = 0u; j < tile_cnt; ++j) {
            const threadgroup bfloat4* k4 =
                reinterpret_cast<const threadgroup bfloat4*>(K_tile + j * 256u + d_off);
            bfloat4 ka = k4[0];
            bfloat4 kb = k4[1];
            float d0 = fma(qv0, float(ka.x), fma(qv2, float(ka.z), fma(qv4, float(kb.x), qv6 * float(kb.z))));
            float d1 = fma(qv1, float(ka.y), fma(qv3, float(ka.w), fma(qv5, float(kb.y), qv7 * float(kb.w))));
            float sc = simd_sum(d0 + d1);
            scores[j] = sc;
            tile_max = max(tile_max, sc);
        }

        float new_m = max(m_max, tile_max);
        float alpha = (l_sum > 0.0f) ? exp2(m_max - new_m) : 0.0f;
        l_sum *= alpha;
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
        m_max = new_m;

        for (uint j = 0u; j < tile_cnt; ++j) {
            float w = exp2(scores[j] - new_m);
            l_sum += w;
            const threadgroup bfloat4* v4 =
                reinterpret_cast<const threadgroup bfloat4*>(V_tile + j * 256u + d_off);
            bfloat4 va = v4[0];
            bfloat4 vb = v4[1];
            o0 = fma(w, float(va.x), o0);
            o1 = fma(w, float(va.y), o1);
            o2 = fma(w, float(va.z), o2);
            o3 = fma(w, float(va.w), o3);
            o4 = fma(w, float(vb.x), o4);
            o5 = fma(w, float(vb.y), o5);
            o6 = fma(w, float(vb.z), o6);
            o7 = fma(w, float(vb.w), o7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(
        proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * 512u + 256u + d_off
    );
    bfloat4 ga = g4[0];
    bfloat4 gb = g4[1];
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(
        out + size_t(s) * size_t(p.HQ) * 256u + size_t(hq) * 256u + d_off
    );
    out4[0] = bfloat4(
        bfloat((o0 * inv_l) / (1.0f + exp(-float(ga.x)))),
        bfloat((o1 * inv_l) / (1.0f + exp(-float(ga.y)))),
        bfloat((o2 * inv_l) / (1.0f + exp(-float(ga.z)))),
        bfloat((o3 * inv_l) / (1.0f + exp(-float(ga.w))))
    );
    out4[1] = bfloat4(
        bfloat((o4 * inv_l) / (1.0f + exp(-float(gb.x)))),
        bfloat((o5 * inv_l) / (1.0f + exp(-float(gb.y)))),
        bfloat((o6 * inv_l) / (1.0f + exp(-float(gb.z)))),
        bfloat((o7 * inv_l) / (1.0f + exp(-float(gb.w))))
    );
}

kernel void qsa_indexed_sdpa_prefill_gqa8_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    const device int* tok_indices [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QsaSparseParams& sp [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constant QsaParams& p = sp.base;
    uint hk = tgid.y;
    uint s = tgid.z;
    if (hk >= p.HK || s >= p.S) {
        return;
    }

    uint hq = hk * 8u + sg_id;
    uint d_off = lane * 8u; // D == 256

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale2 = p.scale * LOG2E;
    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
        q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
    );
    bfloat4 qa = q4[0];
    bfloat4 qb = q4[1];
    float qv0 = float(qa.x) * q_scale2, qv1 = float(qa.y) * q_scale2;
    float qv2 = float(qa.z) * q_scale2, qv3 = float(qa.w) * q_scale2;
    float qv4 = float(qb.x) * q_scale2, qv5 = float(qb.y) * q_scale2;
    float qv6 = float(qb.z) * q_scale2, qv7 = float(qb.w) * q_scale2;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * 256u;
    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);

    threadgroup bfloat K_tile[8 * 256];
    threadgroup bfloat V_tile[8 * 256];
    threadgroup int T_tile[8];

    for (uint j0 = 0u; j0 < sp.sel_k; j0 += 8u) {
        int t = ((j0 + sg_id) < sp.sel_k) ? idx_row[j0 + sg_id] : -1;
        if (lane == 0) {
            T_tile[sg_id] = t;
        }
        if (t >= 0) {
            threadgroup bfloat4* kd4 =
                reinterpret_cast<threadgroup bfloat4*>(K_tile + sg_id * 256u + d_off);
            threadgroup bfloat4* vd4 =
                reinterpret_cast<threadgroup bfloat4*>(V_tile + sg_id * 256u + d_off);
            const device bfloat4* ks4 = reinterpret_cast<const device bfloat4*>(
                k_cache + kv_head_base + size_t(t) * 256u + d_off
            );
            const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(
                v_cache + kv_head_base + size_t(t) * 256u + d_off
            );
            kd4[0] = ks4[0]; kd4[1] = ks4[1];
            vd4[0] = vs4[0]; vd4[1] = vs4[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores[8];
        float tile_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if (T_tile[j] < 0) {
                scores[j] = -INFINITY;
                continue;
            }
            const threadgroup bfloat4* k4 =
                reinterpret_cast<const threadgroup bfloat4*>(K_tile + j * 256u + d_off);
            bfloat4 ka = k4[0];
            bfloat4 kb = k4[1];
            float d0 = fma(qv0, float(ka.x), fma(qv2, float(ka.z), fma(qv4, float(kb.x), qv6 * float(kb.z))));
            float d1 = fma(qv1, float(ka.y), fma(qv3, float(ka.w), fma(qv5, float(kb.y), qv7 * float(kb.w))));
            float sc = simd_sum(d0 + d1);
            scores[j] = sc;
            tile_max = max(tile_max, sc);
        }

        if (tile_max > -INFINITY) {
            float new_m = max(m_max, tile_max);
            float alpha = (l_sum > 0.0f) ? exp2(m_max - new_m) : 0.0f;
            l_sum *= alpha;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
            m_max = new_m;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                if (T_tile[j] < 0) {
                    continue;
                }
                float w = exp2(scores[j] - new_m);
                l_sum += w;
                const threadgroup bfloat4* v4 =
                    reinterpret_cast<const threadgroup bfloat4*>(V_tile + j * 256u + d_off);
                bfloat4 va = v4[0];
                bfloat4 vb = v4[1];
                o0 = fma(w, float(va.x), o0);
                o1 = fma(w, float(va.y), o1);
                o2 = fma(w, float(va.z), o2);
                o3 = fma(w, float(va.w), o3);
                o4 = fma(w, float(vb.x), o4);
                o5 = fma(w, float(vb.y), o5);
                o6 = fma(w, float(vb.z), o6);
                o7 = fma(w, float(vb.w), o7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(
        proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * 512u + 256u + d_off
    );
    bfloat4 ga = g4[0];
    bfloat4 gb = g4[1];
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(
        out + size_t(s) * size_t(p.HQ) * 256u + size_t(hq) * 256u + d_off
    );
    out4[0] = bfloat4(
        bfloat((o0 * inv_l) / (1.0f + exp(-float(ga.x)))),
        bfloat((o1 * inv_l) / (1.0f + exp(-float(ga.y)))),
        bfloat((o2 * inv_l) / (1.0f + exp(-float(ga.z)))),
        bfloat((o3 * inv_l) / (1.0f + exp(-float(ga.w))))
    );
    out4[1] = bfloat4(
        bfloat((o4 * inv_l) / (1.0f + exp(-float(gb.x)))),
        bfloat((o5 * inv_l) / (1.0f + exp(-float(gb.y)))),
        bfloat((o6 * inv_l) / (1.0f + exp(-float(gb.z)))),
        bfloat((o7 * inv_l) / (1.0f + exp(-float(gb.w))))
    );
}

// ---------------------------------------------------------------------------
// 5–6. Batched Pointer-Table QSA Kernels (Metal 3/4 `MTLBuffer.gpuAddress`)
//      Matches Rust `#[repr(C)] QsaSlotDesc` (48 bytes, 8-byte aligned).
// ---------------------------------------------------------------------------

struct QsaSlotDesc {
    device bfloat* k_cache;
    device bfloat* v_cache;
    device bfloat* pending_k;
    device bfloat* block_keys;
    uint offset;
    uint max_ctx;
    uint n_blocks;
    uint _pad;
};

// 5. Batched Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append across B slots.
//    Grid: (32, ceil((HQ + 2*HK)/4)*4, B), Threadgroup: (32, 4, 1).
kernel void qsa_qk_norm_rope_kv_write_batched_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    const device QsaSlotDesc* slots [[buffer(4)]],
    constant QsaParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head_slot = gid.y;
    uint b = gid.z;
    if (b >= p.S || head_slot >= p.HQ + 2u * p.HK) {
        return;
    }

    QsaSlotDesc desc = slots[b];
    size_t tok_base = size_t(b) * size_t(p.in_stride);
    uint kv_pos = desc.offset;
    uint max_ctx = desc.max_ctx;

    if (head_slot >= p.HQ + p.HK) {
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat* v_in = proj_all + tok_base + p.v_off + size_t(vh) * size_t(p.D);
        device bfloat* v_dst =
            desc.v_cache + (size_t(vh) * size_t(max_ctx) + size_t(kv_pos)) * size_t(p.D);
        uint d4 = p.D >> 2;
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(v_in);
        device bfloat4* vd4 = reinterpret_cast<device bfloat4*>(v_dst);
        for (uint i = lane; i < d4; i += 32u) {
            vd4[i] = vs4[i];
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * size_t(2u * p.D))
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * size_t(p.D));
    const device bfloat* w_ptr = is_q ? q_w : k_w;
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(b) * size_t(p.HQ) + size_t(h_idx)) * size_t(p.D))
        : (desc.k_cache + (size_t(h_idx) * size_t(max_ctx) + size_t(kv_pos)) * size_t(p.D));

    if (p.D == 256u && p.rotary_dim == 64u) {
        float xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float v = float(in_ptr[lane + i * 32u]);
            xv[i] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32u]);
        float angle = float(kv_pos) * exp2(float(lane) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32u] = bfloat(x0 * s_val + x1 * c_val);
        #pragma clang loop unroll(full)
        for (uint i = 2u; i < 8u; ++i) {
            uint d = lane + i * 32u;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        float v = float(in_ptr[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
    float pos = float(kv_pos);
    uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32u) {
        float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        float angle = pos * exp2(float(j) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32u) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// 6. Batched flash-decoding dense GQA SDPA + fused output sigmoid gate across B slots.
//    Grid (threadgroups): (1, HQ, B), Threadgroup: (32, 8, 1).
kernel void qsa_dense_sdpa_gated_batched_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* proj_all [[buffer(1)]],
    const device QsaSlotDesc* slots [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QsaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u;
    uint hq = tgid.y;
    uint b = tgid.z;
    if (hq >= p.HQ || b >= p.S) {
        return;
    }

    QsaSlotDesc desc = slots[b];
    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint kv_len = desc.offset + 1u;
    uint elems = p.D >> 5;
    uint d_off = lane * elems;

    const device bfloat* q_ptr = q_in + (size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256u) {
        const device bfloat4* qp = reinterpret_cast<const device bfloat4*>(q_ptr + d_off);
        bfloat4 q0 = qp[0]; bfloat4 q1 = qp[1];
        qv[0] = float(q0.x) * p.scale; qv[1] = float(q0.y) * p.scale;
        qv[2] = float(q0.z) * p.scale; qv[3] = float(q0.w) * p.scale;
        qv[4] = float(q1.x) * p.scale; qv[5] = float(q1.y) * p.scale;
        qv[6] = float(q1.z) * p.scale; qv[7] = float(q1.w) * p.scale;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0u; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * p.scale;
            o_acc[i] = 0.0f;
        }
    }

    size_t kv_head_base = size_t(hk) * size_t(desc.max_ctx) * size_t(p.D);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = sg_id; t < kv_len; t += NSG) {
        const device bfloat* kp = desc.k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = desc.v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256u) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);
        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256u) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0u; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const device bfloat* gate_ptr =
            proj_all + size_t(b) * size_t(p.in_stride) + size_t(hq) * size_t(2u * p.D) + p.D;
        device bfloat* out_ptr = out + size_t(b) * size_t(p.HQ * p.D) + size_t(hq) * size_t(p.D);

        for (uint i = 0u; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            float gv = float(gate_ptr[d]);
            float sig = 1.0f / (1.0f + exp(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}
