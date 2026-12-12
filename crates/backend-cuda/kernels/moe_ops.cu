#include "common.cuh"

// CUDA port of crates/metal-runtime/shaders/moe_ops.metal: fused 256-expert top-8 MoE kernels
// (router, top-k softmax, routed gate/up/SwiGLU and down/combine, shared expert, and the
// expert-grouped prefill path). Launch geometry is identical to crates/metal-runtime/src/ops.rs.
//
// Mapping notes:
// - Grid positions come from the common.cuh macros inside each Q4_KERNEL body (they honour the
//   launcher's q4_block_offset grid splitting) and are passed to the helpers as arguments.
// - Every Metal SIMD group is a 32-wide warp along threadIdx.x (all launches use a 32-wide x
//   dimension), so per-simdgroup early returns stay warp-uniform and never strand a shuffle.
// - bfloat4 / uint2 / uint4 vector loads keep the 8 / 8 / 16-byte alignment Metal relies on.
// - The grouped prefill kernels port the portable (non-NAX) Metal path; the Apple NAX router GEMM
//   is replaced by moe_router_gemm_bf16_tiled, a SIMT shared-memory tiled GEMM.

namespace moe_detail {

// Byte-identical to crates/backend/src/params.rs MoeParams.
struct MoeParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint G;
};

// Byte-identical to the #[repr(C)] SharedFusedParams in the moe_shared_fused_m launcher.
struct SharedFusedParams {
    uint D;
    uint I;
    uint g_gu;
    uint g_sg;
};

// Grouped prefill tile: TM tokens x BN output rows, BK = one 64-weight quantization group.
constexpr uint GROUPED_TM = 32;
constexpr uint GROUPED_BN = 64;
constexpr uint GROUPED_BK = 64;
constexpr uint GROUPED_STRIDE = GROUPED_BK + 8;  // 72 bf16 per shared row (as in Metal)

// Bucket-sort capacity. Metal sizes its threadgroup counters for 256 experts; 512 matches the
// router launcher's E <= 512 limit and is identical for E <= 256.
constexpr uint BUCKET_CAPACITY = 512;
constexpr uint BUCKET_THREADS = 256;

// Router GEMM tile: 64x64 logits per 128-thread block, K staged through shared memory.
constexpr uint GEMM_TILE = 64;
constexpr uint GEMM_BK = 32;
constexpr uint GEMM_SMEM_STRIDE = GEMM_TILE + 1;  // f32 [k][m|n] rows, padded against conflicts

// Metal ctz(): count of trailing zeros, 32 for zero.
__device__ __forceinline__ uint ctz(uint v) { return static_cast<uint>(__clz(__brev(v))); }

__device__ __forceinline__ float bf16_lo(uint w) { return q4_bf16_to_f32(static_cast<ushort>(w & 0xffffu)); }
__device__ __forceinline__ float bf16_hi(uint w) { return q4_bf16_to_f32(static_cast<ushort>(w >> 16)); }

// One Metal bfloat4 load (8-byte aligned) -> 4 floats.
__device__ __forceinline__ void load_bf16x4(const bfloat* p, float* v) {
    const uint2 w = *reinterpret_cast<const uint2*>(p);
    v[0] = bf16_lo(w.x);
    v[1] = bf16_hi(w.x);
    v[2] = bf16_lo(w.y);
    v[3] = bf16_hi(w.y);
}

// Two consecutive Metal bfloat4 loads -> 8 floats.
__device__ __forceinline__ void load_bf16x8(const bfloat* p, float (&v)[8]) {
    load_bf16x4(p, v);
    load_bf16x4(p + 4, v + 4);
}

__device__ __forceinline__ uint pack_bf16x2(float a, float b) {
    return static_cast<uint>(q4_f32_to_bf16(a)) | (static_cast<uint>(q4_f32_to_bf16(b)) << 16);
}

__device__ __forceinline__ void unpack_8_u4(uint packed, float (&w)[8]) {
    w[0] = static_cast<float>((packed) & 0xFu);
    w[1] = static_cast<float>((packed >> 4) & 0xFu);
    w[2] = static_cast<float>((packed >> 8) & 0xFu);
    w[3] = static_cast<float>((packed >> 12) & 0xFu);
    w[4] = static_cast<float>((packed >> 16) & 0xFu);
    w[5] = static_cast<float>((packed >> 20) & 0xFu);
    w[6] = static_cast<float>((packed >> 24) & 0xFu);
    w[7] = static_cast<float>((packed >> 28) & 0xFu);
}

// Dot of 8 dequant codes with 8 activations, split even/odd exactly like the Metal kernels.
__device__ __forceinline__ float dot8_split(const float (&w)[8], const float (&x)[8]) {
    const float d0 = fmaf(w[0], x[0], fmaf(w[2], x[2], fmaf(w[4], x[4], w[6] * x[6])));
    const float d1 = fmaf(w[1], x[1], fmaf(w[3], x[3], fmaf(w[5], x[5], w[7] * x[7])));
    return d0 + d1;
}

// Sequential fma chain dot used by the S=1 shared-expert kernel.
__device__ __forceinline__ float dot8_chain(const float (&w)[8], const float (&x)[8]) {
    return fmaf(w[0], x[0], fmaf(w[1], x[1], fmaf(w[2], x[2], fmaf(w[3], x[3],
           fmaf(w[4], x[4], fmaf(w[5], x[5], fmaf(w[6], x[6], w[7] * x[7])))))));
}

__device__ __forceinline__ float sum8_tree(const float (&x)[8]) {
    return ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
}

// Left-associative pair sum, as written in the S=1 shared-expert Metal kernel.
__device__ __forceinline__ float sum8_pairs(const float (&x)[8]) {
    return (x[0] + x[1]) + (x[2] + x[3]) + (x[4] + x[5]) + (x[6] + x[7]);
}

// 8 consecutive quantized codes starting at element k_idx (a multiple of 8) of a packed row.
template <int BITS> __device__ __forceinline__ void load_8(const uchar* row, uint k_idx, float (&w)[8]);

template <> __device__ __forceinline__ void load_8<8>(const uchar* row, uint k_idx, float (&w)[8]) {
    const uchar4* p = reinterpret_cast<const uchar4*>(row + k_idx);
    const uchar4 a = p[0];
    const uchar4 b = p[1];
    w[0] = static_cast<float>(a.x);
    w[1] = static_cast<float>(a.y);
    w[2] = static_cast<float>(a.z);
    w[3] = static_cast<float>(a.w);
    w[4] = static_cast<float>(b.x);
    w[5] = static_cast<float>(b.y);
    w[6] = static_cast<float>(b.z);
    w[7] = static_cast<float>(b.w);
}

template <> __device__ __forceinline__ void load_8<4>(const uchar* row, uint k_idx, float (&w)[8]) {
    unpack_8_u4(*reinterpret_cast<const uint*>(row + (k_idx >> 1)), w);
}

template <> __device__ __forceinline__ void load_8<6>(const uchar* row, uint k_idx, float (&w)[8]) {
    const ushort* p16 = reinterpret_cast<const ushort*>(row + (k_idx >> 2) * 3);
    const uint w0 = static_cast<uint>(p16[0]);
    const uint w1 = static_cast<uint>(p16[1]);
    const uint w2 = static_cast<uint>(p16[2]);
    w[0] = static_cast<float>(w0 & 0x3Fu);
    w[1] = static_cast<float>((w0 >> 6) & 0x3Fu);
    w[2] = static_cast<float>(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = static_cast<float>((w1 >> 2) & 0x3Fu);
    w[4] = static_cast<float>((w1 >> 8) & 0x3Fu);
    w[5] = static_cast<float>(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = static_cast<float>((w2 >> 4) & 0x3Fu);
    w[7] = static_cast<float>((w2 >> 10) & 0x3Fu);
}

// 1a. Router matvec: 4 expert rows per warp. Grid (32, ceil(E/4) rounded to 4, S), TG (32, 4, 1).
__device__ __forceinline__ void router_matvec(const bfloat* __restrict__ x, const bfloat* __restrict__ gate_w,
                                              float* __restrict__ logits_out, const MoeParams& p,
                                              const uint3 gid) {
    constexpr uint NR = 4;
    const uint lane = thread_index_in_simdgroup();
    const uint e0 = gid.y * NR;
    const uint s = gid.z;
    if (e0 >= p.E || s >= p.S) {
        return;  // warp-uniform: gid.y and gid.z are shared by the whole warp
    }

    const bfloat* xs = x + static_cast<size_t>(s) * p.D;
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bfloat* w_rows[NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        w_rows[r] = gate_w + static_cast<size_t>(min(e0 + r, p.E - 1)) * p.D;
    }

    for (uint d = lane * 8; d < p.D; d += 256) {
        float xv[8];
        load_bf16x8(xs + d, xv);
#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            float wv[8];
            load_bf16x8(w_rows[r] + d, wv);
            acc[r] = fmaf(xv[0], wv[0], fmaf(xv[1], wv[1], fmaf(xv[2], wv[2],
                     fmaf(xv[3], wv[3], fmaf(xv[4], wv[4], fmaf(xv[5], wv[5],
                     fmaf(xv[6], wv[6], fmaf(xv[7], wv[7], acc[r]))))))));
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const float val = simd_sum(acc[r]);
        if (lane == 0 && (e0 + r) < p.E) {
            logits_out[static_cast<size_t>(s) * p.E + (e0 + r)] = val;
        }
    }
}

// 1b. Exact top-k + softmax, one warp per token. Grid (32, S, 1), TG (32, min(S, 8), 1).
// Requires E % 32 == 0, E <= 512 and top_k <= 16 (validated by the launcher).
__device__ __forceinline__ void topk_softmax(const float* __restrict__ logits, int* __restrict__ top_idx,
                                             float* __restrict__ top_weights, const MoeParams& p,
                                             const uint3 gid) {
    const uint lane = thread_index_in_simdgroup();
    const uint s = gid.y;
    if (s >= p.S) {
        return;  // warp-uniform; also covers the partial last block when S % 8 != 0
    }

    const float* row = logits + static_cast<size_t>(s) * p.E;
    const uint elems = p.E / 32;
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
        const float global_max = simd_max(local_max);
        const uint cand = (local_max == global_max) ? (lane + local_pos * 32) : p.E;
        const uint winner = simd_min(cand);
        picked_idx[k] = static_cast<int>(winner);
        picked_val[k] = global_max;
        if (cand == winner) {
            vals[local_pos] = -INFINITY;
        }
    }

    if (lane == 0) {
        const float m = picked_val[0];
        float sum_exp = 0.0f;
        float exps[16];
        for (uint k = 0; k < p.top_k; ++k) {
            const float ev = expf(picked_val[k] - m);
            exps[k] = ev;
            sum_exp += ev;
        }
        const float inv_sum = 1.0f / sum_exp;
        int* oi = top_idx + static_cast<size_t>(s) * p.top_k;
        float* ow = top_weights + static_cast<size_t>(s) * p.top_k;
        for (uint k = 0; k < p.top_k; ++k) {
            oi[k] = picked_idx[k];
            ow[k] = exps[k] * inv_sum;
        }
    }
}

// 2. Routed 4-bit gate + up + SwiGLU, 2 rows per warp.
// Grid (32, ceil(I/2) rounded to 4, S * top_k), TG (32, 4, 1).
__device__ __forceinline__ void gate_up_swiglu_qmv_4b(
    const bfloat* __restrict__ x, const int* __restrict__ top_idx, const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s, const bfloat* __restrict__ gate_b, const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b, bfloat* __restrict__ inter_out,
    const MoeParams& p, const uint3 gid) {
    constexpr uint NR = 2;
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = gid.y * NR;
    const uint slot_global = gid.z;
    if (row0 >= p.I || slot_global >= p.S * p.top_k) {
        return;  // warp-uniform
    }

    const uint s = slot_global / p.top_k;
    const uint expert = static_cast<uint>(top_idx[slot_global]);
    const uint K = p.D;
    const uint g_shift = ctz(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = static_cast<size_t>(K) >> 1;
    const size_t expert_w_off = static_cast<size_t>(expert) * p.I * row_bytes;
    const size_t expert_sb_off = static_cast<size_t>(expert) * p.I * n_groups;

    const bfloat* xs = x + static_cast<size_t>(s) * K;

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    const uchar* gw_r[NR];
    const bfloat* gs_r[NR];
    const bfloat* gb_r[NR];
    const uchar* uw_r[NR];
    const bfloat* us_r[NR];
    const bfloat* ub_r[NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const uint row = min(row0 + r, p.I - 1);
        gw_r[r] = gate_w + expert_w_off + static_cast<size_t>(row) * row_bytes;
        gs_r[r] = gate_s + expert_sb_off + static_cast<size_t>(row) * n_groups;
        gb_r[r] = gate_b + expert_sb_off + static_cast<size_t>(row) * n_groups;
        uw_r[r] = up_w + expert_w_off + static_cast<size_t>(row) * row_bytes;
        us_r[r] = up_s + expert_sb_off + static_cast<size_t>(row) * n_groups;
        ub_r[r] = up_b + expert_sb_off + static_cast<size_t>(row) * n_groups;
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        const uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            float xv[8];
            load_bf16x8(xs + k_idx, xv);
            const float x_sum = sum8_tree(xv);
            const uint g_idx = k_idx >> g_shift;

#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                float wv[8];
                unpack_8_u4(*reinterpret_cast<const uint*>(gw_r[r] + (k_idx >> 1)), wv);
                g_acc[r] = fmaf(dot8_split(wv, xv), static_cast<float>(gs_r[r][g_idx]),
                                fmaf(x_sum, static_cast<float>(gb_r[r][g_idx]), g_acc[r]));

                unpack_8_u4(*reinterpret_cast<const uint*>(uw_r[r] + (k_idx >> 1)), wv);
                u_acc[r] = fmaf(dot8_split(wv, xv), static_cast<float>(us_r[r][g_idx]),
                                fmaf(x_sum, static_cast<float>(ub_r[r][g_idx]), u_acc[r]));
            }
        }
    }

    const size_t out_base = static_cast<size_t>(slot_global) * p.I;
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        if (lane == 0 && (row0 + r) < p.I) {
            inter_out[out_base + row0 + r] = bfloat(q4_silu(gv) * uv);
        }
    }
}

// 3. Routed 4-bit down_proj over all top_k experts + weighted sum + sigmoid(shared gate) * shared.
// 4 rows per warp. Grid (32, ceil(D/4) rounded to 4, S), TG (32, 4, 1).
__device__ __forceinline__ void down_combine_qmv_4b(
    const bfloat* __restrict__ inter, const int* __restrict__ top_idx, const float* __restrict__ top_weights,
    const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s, const bfloat* __restrict__ down_b,
    const bfloat* __restrict__ shared_out, const bfloat* __restrict__ shared_gate_logit, bfloat* __restrict__ out,
    const MoeParams& p, const uint3 gid) {
    constexpr uint NR = 4;
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = gid.y * NR;
    const uint s = gid.z;
    if (row0 >= p.D || s >= p.S) {
        return;  // warp-uniform
    }

    const uint K = p.I;
    const uint g_shift = ctz(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = static_cast<size_t>(K) >> 1;
    const size_t expert_w_stride = static_cast<size_t>(p.D) * row_bytes;
    const size_t expert_sb_stride = static_cast<size_t>(p.D) * n_groups;

    size_t row_w_offs[NR];
    size_t row_sb_offs[NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const uint row = min(row0 + r, p.D - 1);
        row_w_offs[r] = static_cast<size_t>(row) * row_bytes;
        row_sb_offs[r] = static_cast<size_t>(row) * n_groups;
    }

    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (K == 512) {
        // Single pass: 16 weights per lane (one 8-byte load) cover all 512 inputs.
        const uint k_idx = lane * 16;
        const uint g_idx = k_idx >> g_shift;
        const uint k_byte = k_idx >> 1;
        for (uint slot = 0; slot < p.top_k; ++slot) {
            const uint slot_global = s * p.top_k + slot;
            const uint expert = static_cast<uint>(top_idx[slot_global]);
            const float wt = top_weights[slot_global];

            const bfloat* xp = inter + static_cast<size_t>(slot_global) * 512u + k_idx;
            float xa[8];
            float xb[8];
            load_bf16x8(xp, xa);
            load_bf16x8(xp + 8, xb);
            const float x_sum = sum8_tree(xa) + sum8_tree(xb);

            const uchar* ew_base = down_w + static_cast<size_t>(expert) * expert_w_stride + k_byte;
            const bfloat* es_base = down_s + static_cast<size_t>(expert) * expert_sb_stride + g_idx;
            const bfloat* eb_base = down_b + static_cast<size_t>(expert) * expert_sb_stride + g_idx;

#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                const uint2 dp = *reinterpret_cast<const uint2*>(ew_base + row_w_offs[r]);
                float wa[8];
                float wb[8];
                unpack_8_u4(dp.x, wa);
                unpack_8_u4(dp.y, wb);
                const float dot = dot8_split(wa, xa) + dot8_split(wb, xb);
                const float sc = static_cast<float>(es_base[row_sb_offs[r]]);
                const float bi = static_cast<float>(eb_base[row_sb_offs[r]]);
                acc[r] = fmaf(wt, fmaf(dot, sc, x_sum * bi), acc[r]);
            }
        }
    } else {
        for (uint slot = 0; slot < p.top_k; ++slot) {
            const uint slot_global = s * p.top_k + slot;
            const uint expert = static_cast<uint>(top_idx[slot_global]);
            const float wt = top_weights[slot_global];

            const bfloat* xs = inter + static_cast<size_t>(slot_global) * K;
            const size_t ew = static_cast<size_t>(expert) * expert_w_stride;
            const size_t esb = static_cast<size_t>(expert) * expert_sb_stride;

            for (uint k_base = 0; k_base < K; k_base += 256) {
                const uint k_idx = k_base + lane * 8;
                if (k_idx < K) {
                    float xv[8];
                    load_bf16x8(xs + k_idx, xv);
                    const float x_sum = sum8_tree(xv);
                    const uint g_idx = k_idx >> g_shift;

#pragma unroll
                    for (uint r = 0; r < NR; ++r) {
                        float wv[8];
                        unpack_8_u4(*reinterpret_cast<const uint*>(down_w + ew + row_w_offs[r] + (k_idx >> 1)), wv);
                        const float sc = static_cast<float>(down_s[esb + row_sb_offs[r] + g_idx]);
                        const float bi = static_cast<float>(down_b[esb + row_sb_offs[r] + g_idx]);
                        acc[r] = fmaf(wt, fmaf(dot8_split(wv, xv), sc, x_sum * bi), acc[r]);
                    }
                }
            }
        }
    }

    const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
    const size_t out_base = static_cast<size_t>(s) * p.D;
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const float routed = simd_sum(acc[r]);
        if (lane == 0 && (row0 + r) < p.D) {
            const float sh = static_cast<float>(shared_out[out_base + row0 + r]);
            out[out_base + row0 + r] = bfloat(fmaf(sg, sh, routed));
        }
    }
}

// 4. S=1 shared expert gate + up + SwiGLU (2 rows per warp) plus the shared_expert_gate dot
// (the extra warp sg_id == ceil(I/2)). Grid (32, ceil((ceil(I/2) + 1) / 4) * 4, 1), TG (32, 4, 1).
template <int BITS>
__device__ __forceinline__ void shared_fused_qmv(
    const bfloat* __restrict__ x, const uchar* __restrict__ gu_w, const bfloat* __restrict__ gu_s,
    const bfloat* __restrict__ gu_b, const uchar* __restrict__ sg_w, const bfloat* __restrict__ sg_s,
    const bfloat* __restrict__ sg_b, bfloat* __restrict__ act_out, bfloat* __restrict__ gate_out,
    const SharedFusedParams& p, const uint sg_id) {
    constexpr uint NR = 2;
    const uint lane = thread_index_in_simdgroup();
    const uint act_sgs = (p.I + NR - 1) / NR;
    if (sg_id > act_sgs) {
        return;  // warp-uniform
    }

    const uint K = p.D;
    const size_t row_bytes = (static_cast<size_t>(K) * BITS) >> 3;

    if (sg_id == act_sgs) {
        float acc = 0.0f;
        for (uint kb = 0; kb < K; kb += 256) {
            const uint ki = kb + lane * 8;
            if (ki < K) {
                float xv[8];
                load_bf16x8(x + ki, xv);
                const float x_sum = sum8_pairs(xv);
                float wv[8];
                load_8<BITS>(sg_w, ki, wv);
                const uint gi = ki / p.g_sg;
                acc = fmaf(dot8_chain(wv, xv), static_cast<float>(sg_s[gi]),
                           fmaf(x_sum, static_cast<float>(sg_b[gi]), acc));
            }
        }
        const float res = simd_sum(acc);
        if (lane == 0) {
            gate_out[0] = bfloat(res);
        }
        return;
    }

    const uint row0 = sg_id * NR;
    const uint n_groups = K / p.g_gu;
    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint kb = 0; kb < K; kb += 256) {
        const uint ki = kb + lane * 8;
        if (ki < K) {
            float xv[8];
            load_bf16x8(x + ki, xv);
            const float x_sum = sum8_pairs(xv);
            const uint gi = ki / p.g_gu;

#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                const uint gr = min(row0 + r, p.I - 1);
                const uint ur = p.I + gr;
                float wg[8];
                float wu[8];
                load_8<BITS>(gu_w + static_cast<size_t>(gr) * row_bytes, ki, wg);
                load_8<BITS>(gu_w + static_cast<size_t>(ur) * row_bytes, ki, wu);
                g_acc[r] = fmaf(dot8_chain(wg, xv), static_cast<float>(gu_s[static_cast<size_t>(gr) * n_groups + gi]),
                                fmaf(x_sum, static_cast<float>(gu_b[static_cast<size_t>(gr) * n_groups + gi]), g_acc[r]));
                u_acc[r] = fmaf(dot8_chain(wu, xv), static_cast<float>(gu_s[static_cast<size_t>(ur) * n_groups + gi]),
                                fmaf(x_sum, static_cast<float>(gu_b[static_cast<size_t>(ur) * n_groups + gi]), u_acc[r]));
            }
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        if (lane == 0 && (row0 + r) < p.I) {
            act_out[row0 + r] = bfloat(q4_silu(gv) * uv);
        }
    }
}

// 7. Small-M (M = 2..4, MTP verify) shared expert gate + up + SwiGLU + shared_expert_gate.
// Same geometry as the S=1 kernel.
template <int BITS, uint M_FIXED>
__device__ __forceinline__ void shared_fused_qmm(
    const bfloat* __restrict__ x, const uchar* __restrict__ gu_w, const bfloat* __restrict__ gu_s,
    const bfloat* __restrict__ gu_b, const uchar* __restrict__ sg_w, const bfloat* __restrict__ sg_s,
    const bfloat* __restrict__ sg_b, bfloat* __restrict__ act_out, bfloat* __restrict__ gate_out,
    const SharedFusedParams& p, const uint sg_id) {
    constexpr uint NR = 2;
    const uint lane = thread_index_in_simdgroup();
    const uint act_sgs = (p.I + NR - 1) / NR;
    if (sg_id > act_sgs) {
        return;  // warp-uniform
    }

    const uint K = p.D;
    const size_t row_bytes = (static_cast<size_t>(K) * BITS) >> 3;

    if (sg_id == act_sgs) {
        const uint g_shift_sg = ctz(p.g_sg);
        float acc[M_FIXED];
#pragma unroll
        for (uint m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

        for (uint kb = 0; kb < K; kb += 256) {
            const uint ki = kb + lane * 8;
            if (ki < K) {
                float wv[8];
                load_8<BITS>(sg_w, ki, wv);
                const uint gi = ki >> g_shift_sg;
                const float sc = static_cast<float>(sg_s[gi]);
                const float bi = static_cast<float>(sg_b[gi]);
#pragma unroll
                for (uint m = 0; m < M_FIXED; ++m) {
                    float xv[8];
                    load_bf16x8(x + static_cast<size_t>(m) * K + ki, xv);
                    acc[m] = fmaf(dot8_split(wv, xv), sc, fmaf(sum8_tree(xv), bi, acc[m]));
                }
            }
        }
#pragma unroll
        for (uint m = 0; m < M_FIXED; ++m) {
            const float res = simd_sum(acc[m]);
            if (lane == 0) {
                gate_out[m] = bfloat(res);
            }
        }
        return;
    }

    const uint row0 = sg_id * NR;
    const uint g_shift_gu = ctz(p.g_gu);
    const uint n_groups = K >> g_shift_gu;
    float g_acc[NR][M_FIXED];
    float u_acc[NR][M_FIXED];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M_FIXED; ++m) {
            g_acc[r][m] = 0.0f;
            u_acc[r][m] = 0.0f;
        }
    }

    for (uint kb = 0; kb < K; kb += 256) {
        const uint ki = kb + lane * 8;
        if (ki < K) {
            float xv[M_FIXED][8];
            float xs[M_FIXED];
#pragma unroll
            for (uint m = 0; m < M_FIXED; ++m) {
                load_bf16x8(x + static_cast<size_t>(m) * K + ki, xv[m]);
                xs[m] = sum8_tree(xv[m]);
            }
            const uint gi = ki >> g_shift_gu;

#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                const uint gr = min(row0 + r, p.I - 1);
                const uint ur = p.I + gr;
                float wg[8];
                float wu[8];
                load_8<BITS>(gu_w + static_cast<size_t>(gr) * row_bytes, ki, wg);
                load_8<BITS>(gu_w + static_cast<size_t>(ur) * row_bytes, ki, wu);
                const float gsc = static_cast<float>(gu_s[static_cast<size_t>(gr) * n_groups + gi]);
                const float gbi = static_cast<float>(gu_b[static_cast<size_t>(gr) * n_groups + gi]);
                const float usc = static_cast<float>(gu_s[static_cast<size_t>(ur) * n_groups + gi]);
                const float ubi = static_cast<float>(gu_b[static_cast<size_t>(ur) * n_groups + gi]);

#pragma unroll
                for (uint m = 0; m < M_FIXED; ++m) {
                    g_acc[r][m] = fmaf(dot8_split(wg, xv[m]), gsc, fmaf(xs[m], gbi, g_acc[r][m]));
                    u_acc[r][m] = fmaf(dot8_split(wu, xv[m]), usc, fmaf(xs[m], ubi, u_acc[r][m]));
                }
            }
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M_FIXED; ++m) {
            const float gv = simd_sum(g_acc[r][m]);
            const float uv = simd_sum(u_acc[r][m]);
            if (lane == 0 && (row0 + r) < p.I) {
                act_out[static_cast<size_t>(m) * p.I + row0 + r] = bfloat(q4_silu(gv) * uv);
            }
        }
    }
}

// 5a. Counting sort of the S * top_k slots into expert buckets. One block of 256 threads.
__device__ __forceinline__ void bucket_sort(const int* __restrict__ top_idx, uint* __restrict__ expert_offsets,
                                            uint* __restrict__ sorted_slots, const MoeParams& p) {
    __shared__ uint counts[BUCKET_CAPACITY];
    __shared__ uint cursors[BUCKET_CAPACITY];

    const uint tid = thread_index_in_threadgroup();
    const uint buckets = min(p.E, BUCKET_CAPACITY);
    for (uint e = tid; e < BUCKET_CAPACITY; e += BUCKET_THREADS) {
        counts[e] = 0u;
    }
    threadgroup_barrier_all();

    const uint total = p.S * p.top_k;
    for (uint i = tid; i < total; i += BUCKET_THREADS) {
        const uint e = static_cast<uint>(top_idx[i]);
        if (e < buckets) {
            atomicAdd(&counts[e], 1u);
        }
    }
    threadgroup_barrier_all();

    if (tid == 0) {
        uint acc = 0u;
        for (uint e = 0; e < p.E; ++e) {
            expert_offsets[e] = acc;
            if (e < buckets) {
                cursors[e] = acc;
                acc += counts[e];
            }
        }
        expert_offsets[p.E] = acc;
    }
    threadgroup_barrier_all();

    for (uint i = tid; i < total; i += BUCKET_THREADS) {
        const uint e = static_cast<uint>(top_idx[i]);
        if (e < buckets) {
            const uint pos = atomicAdd(&cursors[e], 1u);
            sorted_slots[pos] = i;
        }
    }
}

// Cooperatively dequantize a 4-bit B[64 rows, 64 k] tile into bf16 shared memory (128 threads,
// 2 per row, each reading 16 contiguous bytes = 32 weights of one quantization group).
__device__ __forceinline__ void load_b_tile_64x64_4b(const uchar* w_base, const bfloat* s_base,
                                                     const bfloat* b_base, uint n_block, uint n_limit,
                                                     uint k_base, uint k_limit, uint n_groups, uint g_size,
                                                     size_t row_bytes, uint tid, ushort* bs) {
    const uint b_row = tid >> 1;
    const uint b_col0 = (tid & 1) * 32;
    const uint gn = n_block + b_row;
    uint2* dst = reinterpret_cast<uint2*>(bs + b_row * GROUPED_STRIDE + b_col0);
    if (gn < n_limit && (k_base + b_col0) < k_limit) {
        const uchar* wr = w_base + static_cast<size_t>(gn) * row_bytes + ((k_base + b_col0) >> 1);
        const uint g_idx = (k_base + b_col0) / g_size;
        const float sc = static_cast<float>(s_base[static_cast<size_t>(gn) * n_groups + g_idx]);
        const float bi = static_cast<float>(b_base[static_cast<size_t>(gn) * n_groups + g_idx]);
        const uint4 packed4 = *reinterpret_cast<const uint4*>(wr);
        const uint words[4] = {packed4.x, packed4.y, packed4.z, packed4.w};
#pragma unroll
        for (uint ch = 0; ch < 4; ++ch) {
            float q[8];
            unpack_8_u4(words[ch], q);
            dst[ch * 2] = make_uint2(pack_bf16x2(fmaf(q[0], sc, bi), fmaf(q[1], sc, bi)),
                                     pack_bf16x2(fmaf(q[2], sc, bi), fmaf(q[3], sc, bi)));
            dst[ch * 2 + 1] = make_uint2(pack_bf16x2(fmaf(q[4], sc, bi), fmaf(q[5], sc, bi)),
                                         pack_bf16x2(fmaf(q[6], sc, bi), fmaf(q[7], sc, bi)));
        }
    } else {
#pragma unroll
        for (uint ch = 0; ch < 8; ++ch) {
            dst[ch] = make_uint2(0u, 0u);
        }
    }
}

// Load A[32 tokens, 64 k] (bf16) into shared memory: 4 threads per row, 16 bf16 each.
// Rows are gathered through row_ids; rows >= cnt are zero-filled.
__device__ __forceinline__ void load_a_tile_32x64(const bfloat* src, const uint* row_ids, uint cnt, uint K,
                                                  uint k_base, uint tid, ushort* as) {
    const uint a_row = tid >> 2;
    const uint a_col4 = (tid & 3) * 4;
    uint2* dst = reinterpret_cast<uint2*>(as + a_row * GROUPED_STRIDE);
    if (a_row < cnt) {
        const uint2* src2 = reinterpret_cast<const uint2*>(src + static_cast<size_t>(row_ids[a_row]) * K + k_base);
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
            dst[a_col4 + c] = src2[a_col4 + c];
        }
    } else {
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
            dst[a_col4 + c] = make_uint2(0u, 0u);
        }
    }
}

// acc[t] += dot(As[sg_m + t, 0..64), Bs[bn, 0..64)) for t < m_cnt (portable Metal fallback path).
// The k loop is outermost so each Bs element is read once; every acc[t] still accumulates in
// ascending k order, so the result is bit-identical to the Metal t-outer loop.
__device__ __forceinline__ void tile_dot_16(const ushort* as, const ushort* bs, uint sg_m, uint bn, uint m_cnt,
                                            float (&acc)[16]) {
    const ushort* br = bs + bn * GROUPED_STRIDE;
    for (uint kk = 0; kk < GROUPED_BK; ++kk) {
        const float b = q4_bf16_to_f32(br[kk]);
#pragma unroll
        for (uint t = 0; t < 16; ++t) {
            if (t < m_cnt) {
                acc[t] = fmaf(q4_bf16_to_f32(as[(sg_m + t) * GROUPED_STRIDE + kk]), b, acc[t]);
            }
        }
    }
}

// 5b. Expert-grouped gate + up + SwiGLU for prefill. Blocks (ceil(I/64), 1, E), TG (32, 4, 1).
// Each warp owns a 16-token x 32-row quadrant of the 32 x 64 tile; one output row per lane.
__device__ __forceinline__ void grouped_gate_up_swiglu_4b(
    const bfloat* __restrict__ x, const uint* __restrict__ expert_offsets, const uint* __restrict__ sorted_slots,
    const uchar* __restrict__ gate_w, const bfloat* __restrict__ gate_s, const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w, const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b,
    bfloat* __restrict__ inter_out, const MoeParams& p, const uint3 tgid) {
    __shared__ __align__(16) ushort as[GROUPED_TM * GROUPED_STRIDE];
    __shared__ __align__(16) ushort bs[GROUPED_BN * GROUPED_STRIDE];
    __shared__ uint tok_ids[GROUPED_TM];
    __shared__ uint slot_ids[GROUPED_TM];

    const uint expert = tgid.z;
    if (expert >= p.E) {
        return;  // block-uniform
    }
    const uint start = expert_offsets[expert];
    const uint end = expert_offsets[expert + 1];
    if (start >= end) {
        return;  // block-uniform
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();
    const uint n_block = tgid.x * GROUPED_BN;
    const uint tid = sg_idx * 32 + lane;
    const uint sg_m = (sg_idx >> 1) * 16;
    const uint sg_n = (sg_idx & 1) * 32;
    const uint K = p.D;
    const uint G = p.G;
    const uint n_groups = K / G;
    const size_t row_bytes = static_cast<size_t>(K) >> 1;
    const size_t expert_w_off = static_cast<size_t>(expert) * p.I * row_bytes;
    const size_t expert_sb_off = static_cast<size_t>(expert) * p.I * n_groups;

    const uchar* gw_base = gate_w + expert_w_off;
    const bfloat* gs_base = gate_s + expert_sb_off;
    const bfloat* gb_base = gate_b + expert_sb_off;
    const uchar* uw_base = up_w + expert_w_off;
    const bfloat* us_base = up_s + expert_sb_off;
    const bfloat* ub_base = up_b + expert_sb_off;

    for (uint m0 = start; m0 < end; m0 += GROUPED_TM) {
        const uint cnt = min(GROUPED_TM, end - m0);
        if (tid < cnt) {
            const uint slot = sorted_slots[m0 + tid];
            slot_ids[tid] = slot;
            tok_ids[tid] = slot / p.top_k;
        }
        threadgroup_barrier_all();
        const bool sg_active = sg_m < cnt;
        const uint m_cnt = sg_active ? min(16u, cnt - sg_m) : 0u;
        const uint bn_local = sg_n + lane;

        float g_fb[16];
        float u_fb[16];
#pragma unroll
        for (uint t = 0; t < 16; ++t) {
            g_fb[t] = 0.0f;
            u_fb[t] = 0.0f;
        }

        for (uint k_base = 0; k_base < K; k_base += GROUPED_BK) {
            load_a_tile_32x64(x, tok_ids, cnt, K, k_base, tid, as);
            load_b_tile_64x64_4b(gw_base, gs_base, gb_base, n_block, p.I, k_base, K, n_groups, G, row_bytes, tid, bs);
            threadgroup_barrier_all();
            if (sg_active) {
                tile_dot_16(as, bs, sg_m, bn_local, m_cnt, g_fb);
            }
            threadgroup_barrier_all();

            load_b_tile_64x64_4b(uw_base, us_base, ub_base, n_block, p.I, k_base, K, n_groups, G, row_bytes, tid, bs);
            threadgroup_barrier_all();
            if (sg_active) {
                tile_dot_16(as, bs, sg_m, bn_local, m_cnt, u_fb);
            }
            threadgroup_barrier_all();
        }

        const uint col = n_block + bn_local;
        if (sg_active && col < p.I) {
#pragma unroll
            for (uint t = 0; t < 16; ++t) {
                if (t < m_cnt) {
                    inter_out[static_cast<size_t>(slot_ids[sg_m + t]) * p.I + col] = bfloat(q4_silu(g_fb[t]) * u_fb[t]);
                }
            }
        }
        // slot_ids / tok_ids are rewritten by the next token tile.
        threadgroup_barrier_all();
    }
}

// 5c. Expert-grouped down_proj for prefill, scaled by the routing weight.
// Blocks (ceil(D/64), 1, E), TG (32, 4, 1).
__device__ __forceinline__ void grouped_down_4b(
    const bfloat* __restrict__ inter, const uint* __restrict__ expert_offsets, const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights, const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s,
    const bfloat* __restrict__ down_b, bfloat* __restrict__ expert_out, const MoeParams& p, const uint3 tgid) {
    __shared__ __align__(16) ushort as[GROUPED_TM * GROUPED_STRIDE];
    __shared__ __align__(16) ushort bs[GROUPED_BN * GROUPED_STRIDE];
    __shared__ uint slot_ids[GROUPED_TM];
    __shared__ float slot_w[GROUPED_TM];

    const uint expert = tgid.z;
    if (expert >= p.E) {
        return;  // block-uniform
    }
    const uint start = expert_offsets[expert];
    const uint end = expert_offsets[expert + 1];
    if (start >= end) {
        return;  // block-uniform
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();
    const uint n_block = tgid.x * GROUPED_BN;
    const uint tid = sg_idx * 32 + lane;
    const uint sg_m = (sg_idx >> 1) * 16;
    const uint sg_n = (sg_idx & 1) * 32;
    const uint K = p.I;
    const uint G = p.G;
    const uint n_groups = K / G;
    const size_t row_bytes = static_cast<size_t>(K) >> 1;
    const size_t expert_w_off = static_cast<size_t>(expert) * p.D * row_bytes;
    const size_t expert_sb_off = static_cast<size_t>(expert) * p.D * n_groups;

    const uchar* dw_base = down_w + expert_w_off;
    const bfloat* ds_base = down_s + expert_sb_off;
    const bfloat* db_base = down_b + expert_sb_off;

    for (uint m0 = start; m0 < end; m0 += GROUPED_TM) {
        const uint cnt = min(GROUPED_TM, end - m0);
        if (tid < cnt) {
            const uint slot = sorted_slots[m0 + tid];
            slot_ids[tid] = slot;
            slot_w[tid] = top_weights[slot];
        }
        threadgroup_barrier_all();
        const bool sg_active = sg_m < cnt;
        const uint m_cnt = sg_active ? min(16u, cnt - sg_m) : 0u;
        const uint bn_local = sg_n + lane;

        float d_fb[16];
#pragma unroll
        for (uint t = 0; t < 16; ++t) {
            d_fb[t] = 0.0f;
        }

        for (uint k_base = 0; k_base < K; k_base += GROUPED_BK) {
            load_a_tile_32x64(inter, slot_ids, cnt, K, k_base, tid, as);
            load_b_tile_64x64_4b(dw_base, ds_base, db_base, n_block, p.D, k_base, K, n_groups, G, row_bytes, tid, bs);
            threadgroup_barrier_all();
            if (sg_active) {
                tile_dot_16(as, bs, sg_m, bn_local, m_cnt, d_fb);
            }
            threadgroup_barrier_all();
        }

        const uint col = n_block + bn_local;
        if (sg_active && col < p.D) {
#pragma unroll
            for (uint t = 0; t < 16; ++t) {
                if (t < m_cnt) {
                    expert_out[static_cast<size_t>(slot_ids[sg_m + t]) * p.D + col] = bfloat(d_fb[t] * slot_w[sg_m + t]);
                }
            }
        }
        // slot_ids / slot_w are rewritten by the next token tile.
        threadgroup_barrier_all();
    }
}

// 5d. Sum of the top_k expert outputs + sigmoid(shared gate) * shared_out, 4 columns per thread.
// Grid (D/4, S, 1), TG (min(D/4, 256), 1, 1).
__device__ __forceinline__ void combine_shared(const bfloat* __restrict__ expert_out,
                                               const bfloat* __restrict__ shared_out,
                                               const bfloat* __restrict__ shared_gate_logit, bfloat* __restrict__ out,
                                               const MoeParams& p, const uint3 gid) {
    const uint d4 = p.D >> 2;
    const uint i = gid.x;
    const uint s = gid.y;
    if (i >= d4 || s >= p.S) {
        return;
    }

    const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
    float acc[4];
    load_bf16x4(shared_out + static_cast<size_t>(s) * p.D + static_cast<size_t>(i) * 4, acc);
#pragma unroll
    for (uint c = 0; c < 4; ++c) {
        acc[c] *= sg;
    }

    const size_t base_slot = static_cast<size_t>(s) * p.top_k;
    for (uint k = 0; k < p.top_k; ++k) {
        float eo[4];
        load_bf16x4(expert_out + (base_slot + k) * p.D + static_cast<size_t>(i) * 4, eo);
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
            acc[c] += eo[c];
        }
    }

    *reinterpret_cast<uint2*>(out + static_cast<size_t>(s) * p.D + static_cast<size_t>(i) * 4) =
        make_uint2(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]));
}

// 6. Router GEMM for prefill (replaces the Apple NAX kernel): logits[S, E] (f32, row-major)
// = x[S, D] @ gate_w[E, D]^T. Blocks (ceil(E/64), ceil(S/64), 1), TG (32, 4, 1).
// Each of the 128 threads owns an 8 (tokens) x 4 (experts) micro-tile: tokens tm + 8 * i and
// experts tn + 16 * j. K is staged in 32-wide f32 slices stored transposed ([k][row]) so the
// global loads coalesce along k and the inner-loop shared reads are conflict-free.
__device__ __forceinline__ void router_gemm_tiled(const bfloat* __restrict__ x, const bfloat* __restrict__ gate_w,
                                                  float* __restrict__ logits_out, const MoeParams& p,
                                                  const uint3 tgid) {
    constexpr uint THREADS = 128;
    constexpr uint MI = 8;  // token rows per thread
    constexpr uint NJ = 4;  // expert columns per thread
    __shared__ float as[GEMM_BK * GEMM_SMEM_STRIDE];
    __shared__ float bs[GEMM_BK * GEMM_SMEM_STRIDE];

    const uint m_block = tgid.y * GEMM_TILE;
    const uint n_block = tgid.x * GEMM_TILE;
    const uint tid = thread_index_in_threadgroup();
    const uint tm = tid / 16;  // 0..7
    const uint tn = tid % 16;  // 0..15

    float acc[MI][NJ];
#pragma unroll
    for (uint i = 0; i < MI; ++i) {
#pragma unroll
        for (uint j = 0; j < NJ; ++j) acc[i][j] = 0.0f;
    }

    for (uint k_base = 0; k_base < p.D; k_base += GEMM_BK) {
        // 64 rows x 32 k per operand = 16 elements per thread; one warp covers one row slice.
#pragma unroll
        for (uint it = 0; it < (GEMM_TILE * GEMM_BK) / THREADS; ++it) {
            const uint idx = tid + it * THREADS;
            const uint row = idx / GEMM_BK;
            const uint kk = idx % GEMM_BK;
            const uint gk = k_base + kk;
            const uint gm = m_block + row;
            const uint gn = n_block + row;
            as[kk * GEMM_SMEM_STRIDE + row] =
                (gm < p.S && gk < p.D) ? static_cast<float>(x[static_cast<size_t>(gm) * p.D + gk]) : 0.0f;
            bs[kk * GEMM_SMEM_STRIDE + row] =
                (gn < p.E && gk < p.D) ? static_cast<float>(gate_w[static_cast<size_t>(gn) * p.D + gk]) : 0.0f;
        }
        threadgroup_barrier_all();

#pragma unroll 8
        for (uint kk = 0; kk < GEMM_BK; ++kk) {
            float a[MI];
            float b[NJ];
#pragma unroll
            for (uint i = 0; i < MI; ++i) a[i] = as[kk * GEMM_SMEM_STRIDE + tm + 8 * i];
#pragma unroll
            for (uint j = 0; j < NJ; ++j) b[j] = bs[kk * GEMM_SMEM_STRIDE + tn + 16 * j];
#pragma unroll
            for (uint i = 0; i < MI; ++i) {
#pragma unroll
                for (uint j = 0; j < NJ; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
            }
        }
        threadgroup_barrier_all();
    }

#pragma unroll
    for (uint i = 0; i < MI; ++i) {
        const uint gm = m_block + tm + 8 * i;
#pragma unroll
        for (uint j = 0; j < NJ; ++j) {
            const uint gn = n_block + tn + 16 * j;
            if (gm < p.S && gn < p.E) {
                logits_out[static_cast<size_t>(gm) * p.E + gn] = acc[i][j];
            }
        }
    }
}

}  // namespace moe_detail

// Entry points ---------------------------------------------------------------------------------

Q4_KERNEL moe_router_matvec_bf16_native(Q4_GRID_PARAM, const bfloat* __restrict__ x,
                                        const bfloat* __restrict__ gate_w, float* __restrict__ logits_out,
                                        const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // warp-uniform (32-wide x)
    moe_detail::router_matvec(x, gate_w, logits_out, p, thread_position_in_grid());
}

Q4_KERNEL moe_router_gemm_bf16_tiled(Q4_GRID_PARAM, const bfloat* __restrict__ x,
                                     const bfloat* __restrict__ gate_w, float* __restrict__ logits_out,
                                     const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups: every thread is inside the grid
    moe_detail::router_gemm_tiled(x, gate_w, logits_out, p, threadgroup_position_in_grid());
}

Q4_KERNEL moe_topk8_softmax_native(Q4_GRID_PARAM, const float* __restrict__ logits, int* __restrict__ top_idx,
                                   float* __restrict__ top_weights, const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // warp-uniform (32-wide x)
    moe_detail::topk_softmax(logits, top_idx, top_weights, p, thread_position_in_grid());
}

Q4_KERNEL moe_gate_up_swiglu_qmv_4b(Q4_GRID_PARAM, const bfloat* __restrict__ x, const int* __restrict__ top_idx,
                                    const uchar* __restrict__ gate_w, const bfloat* __restrict__ gate_s,
                                    const bfloat* __restrict__ gate_b, const uchar* __restrict__ up_w,
                                    const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b,
                                    bfloat* __restrict__ inter_out, const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // warp-uniform (32-wide x)
    moe_detail::gate_up_swiglu_qmv_4b(x, top_idx, gate_w, gate_s, gate_b, up_w, up_s, up_b, inter_out, p, thread_position_in_grid());
}

Q4_KERNEL moe_down_combine_qmv_4b(Q4_GRID_PARAM, const bfloat* __restrict__ inter, const int* __restrict__ top_idx,
                                  const float* __restrict__ top_weights, const uchar* __restrict__ down_w,
                                  const bfloat* __restrict__ down_s, const bfloat* __restrict__ down_b,
                                  const bfloat* __restrict__ shared_out, const bfloat* __restrict__ shared_gate_logit,
                                  bfloat* __restrict__ out, const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // warp-uniform (32-wide x)
    moe_detail::down_combine_qmv_4b(inter, top_idx, top_weights, down_w, down_s, down_b, shared_out,
                                    shared_gate_logit, out, p, thread_position_in_grid());
}

#define MOE_OPS_SHARED_PARAMS                                                                          \
    Q4_GRID_PARAM, const bfloat *__restrict__ x, const uchar *__restrict__ gu_w,                       \
        const bfloat *__restrict__ gu_s, const bfloat *__restrict__ gu_b, const uchar *__restrict__ sg_w, \
        const bfloat *__restrict__ sg_s, const bfloat *__restrict__ sg_b, bfloat *__restrict__ act_out, \
        bfloat *__restrict__ gate_out, const moe_detail::SharedFusedParams p
#define MOE_OPS_SHARED_ARGS x, gu_w, gu_s, gu_b, sg_w, sg_s, sg_b, act_out, gate_out, p, thread_position_in_grid().y

#define MOE_OPS_DEFINE_SHARED_FUSED(BITS)                                                    \
    Q4_KERNEL moe_shared_gate_up_swiglu_qmv_##BITS##b(MOE_OPS_SHARED_PARAMS) {               \
        if (!q4_in_grid(q4_threads_per_grid)) return; /* warp-uniform (32-wide x) */          \
        moe_detail::shared_fused_qmv<BITS>(MOE_OPS_SHARED_ARGS);                              \
    }                                                                                        \
    Q4_KERNEL moe_shared_gate_up_swiglu_m2_##BITS##b(MOE_OPS_SHARED_PARAMS) {                \
        if (!q4_in_grid(q4_threads_per_grid)) return;                                        \
        moe_detail::shared_fused_qmm<BITS, 2>(MOE_OPS_SHARED_ARGS);                           \
    }                                                                                        \
    Q4_KERNEL moe_shared_gate_up_swiglu_m3_##BITS##b(MOE_OPS_SHARED_PARAMS) {                \
        if (!q4_in_grid(q4_threads_per_grid)) return;                                        \
        moe_detail::shared_fused_qmm<BITS, 3>(MOE_OPS_SHARED_ARGS);                           \
    }                                                                                        \
    Q4_KERNEL moe_shared_gate_up_swiglu_m4_##BITS##b(MOE_OPS_SHARED_PARAMS) {                \
        if (!q4_in_grid(q4_threads_per_grid)) return;                                        \
        moe_detail::shared_fused_qmm<BITS, 4>(MOE_OPS_SHARED_ARGS);                           \
    }

MOE_OPS_DEFINE_SHARED_FUSED(8)
MOE_OPS_DEFINE_SHARED_FUSED(6)
MOE_OPS_DEFINE_SHARED_FUSED(4)

Q4_KERNEL moe_bucket_sort_native(Q4_GRID_PARAM, const int* __restrict__ top_idx, uint* __restrict__ expert_offsets,
                                 uint* __restrict__ sorted_slots, const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    (void)q4_block_offset;
    moe_detail::bucket_sort(top_idx, expert_offsets, sorted_slots, p);
}

Q4_KERNEL moe_grouped_gate_up_swiglu_4b(Q4_GRID_PARAM, const bfloat* __restrict__ x,
                                        const uint* __restrict__ expert_offsets, const uint* __restrict__ sorted_slots,
                                        const uchar* __restrict__ gate_w, const bfloat* __restrict__ gate_s,
                                        const bfloat* __restrict__ gate_b, const uchar* __restrict__ up_w,
                                        const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b,
                                        bfloat* __restrict__ inter_out, const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups: every thread is inside the grid
    moe_detail::grouped_gate_up_swiglu_4b(x, expert_offsets, sorted_slots, gate_w, gate_s, gate_b, up_w, up_s, up_b,
                                          inter_out, p, threadgroup_position_in_grid());
}

Q4_KERNEL moe_grouped_down_4b(Q4_GRID_PARAM, const bfloat* __restrict__ inter, const uint* __restrict__ expert_offsets,
                              const uint* __restrict__ sorted_slots, const float* __restrict__ top_weights,
                              const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s,
                              const bfloat* __restrict__ down_b, bfloat* __restrict__ expert_out,
                              const moe_detail::MoeParams p) {
    (void)q4_threads_per_grid;  // dispatch_threadgroups: every thread is inside the grid
    moe_detail::grouped_down_4b(inter, expert_offsets, sorted_slots, top_weights, down_w, down_s, down_b, expert_out, p,
                                threadgroup_position_in_grid());
}

Q4_KERNEL moe_combine_shared_native(Q4_GRID_PARAM, const bfloat* __restrict__ expert_out,
                                    const bfloat* __restrict__ shared_out,
                                    const bfloat* __restrict__ shared_gate_logit, bfloat* __restrict__ out,
                                    const moe_detail::MoeParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;  // last block may extend past D/4
    moe_detail::combine_shared(expert_out, shared_out, shared_gate_logit, out, p, thread_position_in_grid());
}

#undef MOE_OPS_DEFINE_SHARED_FUSED
#undef MOE_OPS_SHARED_ARGS
#undef MOE_OPS_SHARED_PARAMS
