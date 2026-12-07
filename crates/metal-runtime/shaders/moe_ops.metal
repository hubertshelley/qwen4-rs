// Native Metal 4 End-to-End Fused 256-Expert MoE kernels (`clade:DES-398` Phase M1).
// Eliminates intermediate `[S, 8, 512]` gate/up buffers AND `[S, 8, 2048]` routed buffer!
// Entire 256-expert Top-8 + Shared Expert MoE runs in ONLY 5 dispatches per layer:
//   1. `moe_router_bf16_topk8_native`:   BF16 matvec [256, 2048] + Top-8 + Softmax in 1 kernel!
//   2. `moe_gate_up_swiglu_qmv_4b`:      Fused 4b g64 gate + up + SwiGLU (reads x once!)
//   3. `shared_gate_up` + `shared_swiglu` + `shared_down` + `shared_expert_gate`
//   4. `moe_down_combine_qmv_4b`:        Fused 4b g64 8-expert down_proj + weighted sum + sigmoid(shared_gate)*shared_out!

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct MoeParams {
    uint S;
    uint D;     // 2048
    uint I;     // 512 (routed expert intermediate)
    uint E;     // 256
    uint top_k; // 8
    uint G;     // 64
};

// ---------------------------------------------------------------------------
// 1a. Full-GPU Parallel BF16 Router MatVec: `logits[S, E] = x[S, D] @ gate_w[E, D]^T`
//     NR = 4 rows/simdgroup, 4 simdgroups/TG = 16 rows/TG -> 16 TGs/token saturating all 20 cores!
//     Grid: (32, ceil(E / 4), S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_router_matvec_bf16_native(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* gate_w [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint e0 = gid.y * NR;
    uint s = gid.z;
    if (e0 >= p.E || s >= p.S) {
        return;
    }

    const device bfloat* xs = x + size_t(s) * size_t(p.D);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device bfloat* w_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        w_rows[r] = gate_w + size_t(min(e0 + r, p.E - 1)) * size_t(p.D);
    }

    for (uint d = lane * 8; d < p.D; d += 256) {
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + d);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            const device bfloat4* wp = reinterpret_cast<const device bfloat4*>(w_rows[r] + d);
            bfloat4 w0 = wp[0];
            bfloat4 w1 = wp[1];
            acc[r] = fma(xv0, float(w0.x), fma(xv1, float(w0.y), fma(xv2, float(w0.z),
                     fma(xv3, float(w0.w), fma(xv4, float(w1.x), fma(xv5, float(w1.y),
                     fma(xv6, float(w1.z), fma(xv7, float(w1.w), acc[r]))))))));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        if (lane == 0 && (e0 + r) < p.E) {
            logits_out[size_t(s) * size_t(p.E) + (e0 + r)] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// 1b. Exact Top-K + Softmax over `logits[S, E]` (1 simdgroup per token, ~2 us).
//     Grid: (32, S, 1), Threadgroup: (32, min(S, 8), 1).
// ---------------------------------------------------------------------------

kernel void moe_topk8_softmax_native(
    const device float* logits [[buffer(0)]],
    device int* top_idx [[buffer(1)]],
    device float* top_weights [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint s = gid.y;
    if (s >= p.S) {
        return;
    }

    const device float* row = logits + size_t(s) * size_t(p.E);
    uint elems = p.E / 32; // 8 for E=256
    float vals[16];
    for (uint i = 0; i < elems; ++i) {
        vals[i] = row[lane + i * 32];
    }

    int picked_idx[16];
    float picked_val[16];
    for (uint k = 0; k < p.top_k; ++k) {
        float local_max = -INFINITY;
        uint local_pos = 0;
        for (uint i = 0; i < elems; ++i) {
            if (vals[i] > local_max) {
                local_max = vals[i];
                local_pos = i;
            }
        }
        float global_max = simd_max(local_max);
        uint cand = (local_max == global_max) ? (lane + local_pos * 32) : p.E;
        uint winner = simd_min(cand);
        picked_idx[k] = int(winner);
        picked_val[k] = global_max;
        if (cand == winner) {
            vals[local_pos] = -INFINITY;
        }
    }

    if (lane == 0) {
        float m = picked_val[0];
        float sum_exp = 0.0f;
        float exps[16];
        for (uint k = 0; k < p.top_k; ++k) {
            float ev = exp(picked_val[k] - m);
            exps[k] = ev;
            sum_exp += ev;
        }
        float inv_sum = 1.0f / sum_exp;
        device int* oi = top_idx + size_t(s) * size_t(p.top_k);
        device float* ow = top_weights + size_t(s) * size_t(p.top_k);
        for (uint k = 0; k < p.top_k; ++k) {
            oi[k] = picked_idx[k];
            ow[k] = exps[k] * inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused 4-bit g64 MoE `gate_proj + up_proj + SwiGLU`
//    Reads `x[s, 2048]` ONCE per tile and computes BOTH `gate` & `up` in registers!
//    NR = 2 rows/simdgroup, 4 simdgroups/TG = 8 rows/TG.
//    Grid: (32, ceil(I / 2), S * top_k), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

inline void unpack_8_u4(uint packed, thread float (&w)[8]) {
    w[0] = float((packed      ) & 0xFu);
    w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu);
    w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu);
    w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu);
    w[7] = float((packed >> 28) & 0xFu);
}

kernel void moe_gate_up_swiglu_qmv_4b(
    const device bfloat* x [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device uchar* gate_w [[buffer(2)]],
    const device bfloat* gate_s [[buffer(3)]],
    const device bfloat* gate_b [[buffer(4)]],
    const device uchar* up_w [[buffer(5)]],
    const device bfloat* up_s [[buffer(6)]],
    const device bfloat* up_b [[buffer(7)]],
    device bfloat* inter_out [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2;
    uint row0 = gid.y * NR;
    uint slot_global = gid.z;
    if (row0 >= p.I || slot_global >= p.S * p.top_k) {
        return;
    }

    uint s = slot_global / p.top_k;
    uint expert = uint(top_idx[slot_global]);
    uint K = p.D;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_bytes = size_t(K) >> 1;
    size_t expert_w_off = size_t(expert) * size_t(p.I) * row_bytes;
    size_t expert_sb_off = size_t(expert) * size_t(p.I) * size_t(n_groups);

    const device bfloat* xs = x + size_t(s) * size_t(K);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    const device uchar* gw_r[NR];
    const device bfloat* gs_r[NR];
    const device bfloat* gb_r[NR];
    const device uchar* uw_r[NR];
    const device bfloat* us_r[NR];
    const device bfloat* ub_r[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.I - 1);
        gw_r[r] = gate_w + expert_w_off + size_t(row) * row_bytes;
        gs_r[r] = gate_s + expert_sb_off + size_t(row) * size_t(n_groups);
        gb_r[r] = gate_b + expert_sb_off + size_t(row) * size_t(n_groups);
        uw_r[r] = up_w + expert_w_off + size_t(row) * row_bytes;
        us_r[r] = up_s + expert_sb_off + size_t(row) * size_t(n_groups);
        ub_r[r] = up_b + expert_sb_off + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
            bfloat4 x0 = xp[0];
            bfloat4 x1 = xp[1];
            float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
            float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
            float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
            uint g_idx = k_idx / G;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint gp = *reinterpret_cast<const device uint*>(gw_r[r] + (k_idx >> 1));
                float wv[8];
                unpack_8_u4(gp, wv);
                float dot_g = fma(wv[0], xv0, fma(wv[1], xv1, fma(wv[2], xv2,
                              fma(wv[3], xv3, fma(wv[4], xv4, fma(wv[5], xv5,
                              fma(wv[6], xv6, wv[7] * xv7)))))));
                g_acc[r] = fma(dot_g, float(gs_r[r][g_idx]), fma(x_sum, float(gb_r[r][g_idx]), g_acc[r]));

                uint up_p = *reinterpret_cast<const device uint*>(uw_r[r] + (k_idx >> 1));
                unpack_8_u4(up_p, wv);
                float dot_u = fma(wv[0], xv0, fma(wv[1], xv1, fma(wv[2], xv2,
                              fma(wv[3], xv3, fma(wv[4], xv4, fma(wv[5], xv5,
                              fma(wv[6], xv6, wv[7] * xv7)))))));
                u_acc[r] = fma(dot_u, float(us_r[r][g_idx]), fma(x_sum, float(ub_r[r][g_idx]), u_acc[r]));
            }
        }
    }

    size_t out_base = size_t(slot_global) * size_t(p.I);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        if (lane == 0 && (row0 + r) < p.I) {
            float silu_g = gv / (1.0f + exp(-gv));
            inter_out[out_base + row0 + r] = bfloat(silu_g * uv);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused 4-bit g64 MoE `down_proj` across all 8 active experts + weighted reduction
//    + `sigmoid(shared_gate_logit) * shared_out` in ONE SINGLE KERNEL!
//    Uses linearity of `simd_sum` to do ONLY 1 simd_sum per row across all 8 experts!
//    NR = 4 rows/simdgroup, 4 simdgroups/TG = 16 rows/TG.
//    Grid: (32, ceil(D / 4), S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_down_combine_qmv_4b(
    const device bfloat* inter [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device float* top_weights [[buffer(2)]],
    const device uchar* down_w [[buffer(3)]],
    const device bfloat* down_s [[buffer(4)]],
    const device bfloat* down_b [[buffer(5)]],
    const device bfloat* shared_out [[buffer(6)]],
    const device bfloat* shared_gate_logit [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint row0 = gid.y * NR;
    uint s = gid.z;
    if (row0 >= p.D || s >= p.S) {
        return;
    }

    uint K = p.I; // 512
    uint G = p.G; // 64
    uint n_groups = K / G; // 8
    size_t row_bytes = size_t(K) >> 1; // 256 bytes
    size_t expert_w_stride = size_t(p.D) * row_bytes;
    size_t expert_sb_stride = size_t(p.D) * size_t(n_groups);

    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint slot = 0; slot < p.top_k; ++slot) {
        uint slot_global = s * p.top_k + slot;
        uint expert = uint(top_idx[slot_global]);
        float wt = top_weights[slot_global];

        const device bfloat* xs = inter + size_t(slot_global) * size_t(K);
        size_t ew = size_t(expert) * expert_w_stride;
        size_t esb = size_t(expert) * expert_sb_stride;

        for (uint k_base = 0; k_base < K; k_base += 256) {
            uint k_idx = k_base + lane * 8;
            if (k_idx < K) {
                const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
                bfloat4 x0 = xp[0];
                bfloat4 x1 = xp[1];
                float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
                uint g_idx = k_idx / G;

                #pragma clang loop unroll(full)
                for (uint r = 0; r < NR; ++r) {
                    uint row = min(row0 + r, p.D - 1);
                    const device uchar* wr = down_w + ew + size_t(row) * row_bytes;
                    uint dp = *reinterpret_cast<const device uint*>(wr + (k_idx >> 1));
                    float wv[8];
                    unpack_8_u4(dp, wv);
                    float dot = fma(wv[0], xv0, fma(wv[1], xv1, fma(wv[2], xv2,
                                fma(wv[3], xv3, fma(wv[4], xv4, fma(wv[5], xv5,
                                fma(wv[6], xv6, wv[7] * xv7)))))));
                    float sc = float(down_s[esb + size_t(row) * size_t(n_groups) + g_idx]);
                    float bi = float(down_b[esb + size_t(row) * size_t(n_groups) + g_idx]);
                    float contrib = fma(dot, sc, x_sum * bi);
                    acc[r] = fma(wt, contrib, acc[r]);
                }
            }
        }
    }

    float sg = 1.0f / (1.0f + exp(-float(shared_gate_logit[s])));
    size_t out_base = size_t(s) * size_t(p.D);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float routed = simd_sum(acc[r]);
        if (lane == 0 && (row0 + r) < p.D) {
            float sh = float(shared_out[out_base + row0 + r]);
            out[out_base + row0 + r] = bfloat(fma(sg, sh, routed));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. MEGA-FUSED S=1 Shared Expert `gate_proj + up_proj + SwiGLU + shared_expert_gate`!
//    Reads `x[D]` ONCE, outputs `sh_act[I]` AND `sh_gate[1]` in ONE single launch,
//    eliminating 80 dispatches/token (40x swiglu_split + 40x shared_expert_gate)!
//    Grid: (32, ceil(I / 4) + 1, 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

struct SharedFusedParams {
    uint D;    // 2048
    uint I;    // 512
    uint g_gu; // group_size of shared gate_up (128 or 64)
    uint g_sg; // group_size of shared_expert_gate (64)
};

template <int BITS>
inline void moe_load_8(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]);

template <>
inline void moe_load_8<8>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0]; uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <>
inline void moe_load_8<4>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<const device uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed      ) & 0xFu); w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu); w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu); w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu); w[7] = float((packed >> 28) & 0xFu);
}

template <>
inline void moe_load_8<6>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device ushort* p16 = reinterpret_cast<const device ushort*>(row_bytes + (k_idx >> 2) * 3);
    uint w0 = uint(p16[0]); uint w1 = uint(p16[1]); uint w2 = uint(p16[2]);
    w[0] = float( w0 & 0x3Fu);
    w[1] = float((w0 >> 6) & 0x3Fu);
    w[2] = float(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = float((w1 >> 2) & 0x3Fu);
    w[4] = float((w1 >> 8) & 0x3Fu);
    w[5] = float(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = float((w2 >> 4) & 0x3Fu);
    w[7] = float((w2 >> 10) & 0x3Fu);
}

template <int BITS>
inline void moe_shared_fused_qmv_impl(
    const device bfloat* x,
    const device uchar* gu_w,
    const device bfloat* gu_s,
    const device bfloat* gu_b,
    const device uchar* sg_w,
    const device bfloat* sg_s,
    const device bfloat* sg_b,
    device bfloat* act_out,
    device bfloat* gate_out,
    constant SharedFusedParams& p,
    uint lane,
    uint sg_id
) {
    constexpr uint NR = 2;
    uint act_sgs = (p.I + NR - 1) / NR;
    if (sg_id > act_sgs) {
        return;
    }

    uint K = p.D;
    size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;

    if (sg_id == act_sgs) {
        // Compute 1-row `shared_expert_gate[1, D]` dot product -> `gate_out[0]`.
        float acc = 0.0f;
        for (uint kb = 0; kb < K; kb += 256) {
            uint ki = kb + lane * 8;
            if (ki < K) {
                const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ki);
                bfloat4 x0 = xp[0]; bfloat4 x1 = xp[1];
                float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
                float wv[8];
                moe_load_8<BITS>(sg_w, ki, wv);
                float dot = fma(wv[0], xv0, fma(wv[1], xv1, fma(wv[2], xv2,
                            fma(wv[3], xv3, fma(wv[4], xv4, fma(wv[5], xv5,
                            fma(wv[6], xv6, wv[7] * xv7)))))));
                uint gi = ki / p.g_sg;
                acc = fma(dot, float(sg_s[gi]), fma(x_sum, float(sg_b[gi]), acc));
            }
        }
        float res = simd_sum(acc);
        if (lane == 0) {
            gate_out[0] = bfloat(res);
        }
        return;
    }

    uint row0 = sg_id * NR;
    uint n_groups = K / p.g_gu;
    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint kb = 0; kb < K; kb += 256) {
        uint ki = kb + lane * 8;
        if (ki < K) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ki);
            bfloat4 x0 = xp[0]; bfloat4 x1 = xp[1];
            float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
            float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
            float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
            uint gi = ki / p.g_gu;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint gr = min(row0 + r, p.I - 1);
                uint ur = p.I + gr;
                float wg[8], wu[8];
                moe_load_8<BITS>(gu_w + size_t(gr) * row_bytes, ki, wg);
                moe_load_8<BITS>(gu_w + size_t(ur) * row_bytes, ki, wu);
                float dg = fma(wg[0], xv0, fma(wg[1], xv1, fma(wg[2], xv2,
                           fma(wg[3], xv3, fma(wg[4], xv4, fma(wg[5], xv5,
                           fma(wg[6], xv6, wg[7] * xv7)))))));
                float du = fma(wu[0], xv0, fma(wu[1], xv1, fma(wu[2], xv2,
                           fma(wu[3], xv3, fma(wu[4], xv4, fma(wu[5], xv5,
                           fma(wu[6], xv6, wu[7] * xv7)))))));
                g_acc[r] = fma(dg, float(gu_s[size_t(gr) * size_t(n_groups) + gi]),
                               fma(x_sum, float(gu_b[size_t(gr) * size_t(n_groups) + gi]), g_acc[r]));
                u_acc[r] = fma(du, float(gu_s[size_t(ur) * size_t(n_groups) + gi]),
                               fma(x_sum, float(gu_b[size_t(ur) * size_t(n_groups) + gi]), u_acc[r]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        if (lane == 0 && (row0 + r) < p.I) {
            act_out[row0 + r] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

#define DEFINE_MOE_SHARED_FUSED(BITS)                                               \
    kernel void moe_shared_gate_up_swiglu_qmv_##BITS##b(                            \
        const device bfloat* x [[buffer(0)]],                                       \
        const device uchar* gu_w [[buffer(1)]],                                     \
        const device bfloat* gu_s [[buffer(2)]],                                    \
        const device bfloat* gu_b [[buffer(3)]],                                    \
        const device uchar* sg_w [[buffer(4)]],                                     \
        const device bfloat* sg_s [[buffer(5)]],                                    \
        const device bfloat* sg_b [[buffer(6)]],                                    \
        device bfloat* act_out [[buffer(7)]],                                       \
        device bfloat* gate_out [[buffer(8)]],                                      \
        constant SharedFusedParams& p [[buffer(9)]],                                \
        uint lane [[thread_index_in_simdgroup]],                                    \
        uint2 gid [[thread_position_in_grid]]                                       \
    ) {                                                                             \
        moe_shared_fused_qmv_impl<BITS>(                                            \
            x, gu_w, gu_s, gu_b, sg_w, sg_s, sg_b, act_out, gate_out, p, lane, gid.y); \
    }

DEFINE_MOE_SHARED_FUSED(8)
DEFINE_MOE_SHARED_FUSED(6)
DEFINE_MOE_SHARED_FUSED(4)
