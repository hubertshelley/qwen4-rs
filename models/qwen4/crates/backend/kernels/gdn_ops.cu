// CUDA port of crates/metal-runtime/shaders/gdn_ops.metal: Gated DeltaNet fused conv + SiLU +
// Q/K L2-norm + (g, beta), the packed recurrent delta step and the gated RMSNorm. Algorithms, work
// decomposition and reduction order mirror the Metal kernels; launch geometry is identical (see
// crates/metal-runtime/src/ops.rs).
//
// prev_conv_state / new_conv_state are not __restrict__: callers may alias them (Metal comment on
// MTP verify snapshots).
//
// Every kernel here runs one warp per grid row with threadgroup (32, 4, 1): x spans exactly one
// warp, so every grid-bounds exit below is warp-uniform and the simd_sum collectives stay
// convergent.
#include "common.cuh"

namespace gdn_detail {

struct GdnParams {
    uint S;
    uint HK;
    uint HV;
    uint D;
    uint conv_k;
    uint in_stride;
    uint z_off;
    uint b_off;
    uint a_off;
    uint use_sigmoid;  // 0 = SiLU, 1 = sigmoid
    float eps;
};

struct F4 {
    float x, y, z, w;
};

// Metal bfloat4 load/store: one 8-byte access, same alignment Metal relies on.
__device__ __forceinline__ F4 load_bf4(const bfloat* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return F4{q4_bf16_to_f32(static_cast<ushort>(u.x & 0xffffu)), q4_bf16_to_f32(static_cast<ushort>(u.x >> 16)),
              q4_bf16_to_f32(static_cast<ushort>(u.y & 0xffffu)), q4_bf16_to_f32(static_cast<ushort>(u.y >> 16))};
}

__device__ __forceinline__ void store_bf4(bfloat* p, float a, float b, float c, float d) {
    uint2 u;
    u.x = static_cast<uint>(q4_f32_to_bf16(a)) | (static_cast<uint>(q4_f32_to_bf16(b)) << 16);
    u.y = static_cast<uint>(q4_f32_to_bf16(c)) | (static_cast<uint>(q4_f32_to_bf16(d)) << 16);
    *reinterpret_cast<uint2*>(p) = u;
}

// g = exp(-exp(a_log) * softplus(a + dt_bias)), beta = sigmoid(b) for value head h of token s.
__device__ __forceinline__ void compute_g_beta(const bfloat* __restrict__ proj_all, const float* __restrict__ a_log,
                                               const bfloat* __restrict__ dt_bias, float* __restrict__ g_out,
                                               float* __restrict__ beta_out, const GdnParams& p, uint s, uint h) {
    const size_t row = size_t(s) * size_t(p.in_stride);
    const size_t out_idx = size_t(s) * size_t(p.HV) + h;
    const float av = float(proj_all[row + p.a_off + h]) + float(dt_bias[h]);
    const float sp = (av > 20.0f) ? av : logf(1.0f + expf(av));
    const float a_exp = expf(a_log[h]);
    g_out[out_idx] = expf(-a_exp * sp);
    const float bv = float(proj_all[row + p.b_off + h]);
    beta_out[out_idx] = 1.0f / (1.0f + expf(-bv));
}

// Causal Conv1d(conv_k) + SiLU for channel ch of token s; also writes the trailing conv_state rows
// on the last token. Returns the SiLU output.
__device__ __forceinline__ float conv_silu_channel(const bfloat* __restrict__ proj_all,
                                                   const bfloat* prev_conv_state,
                                                   const bfloat* __restrict__ conv_w,
                                                   bfloat* new_conv_state, const GdnParams& p,
                                                   uint conv_dim, uint keep, uint s, uint ch) {
    const bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);
    float acc = 0.0f;
    for (uint k = 0; k < p.conv_k; ++k) {
        const int t_in = int(s) + int(k) - int(keep);
        float x_tap;
        if (t_in < 0) {
            x_tap = float(prev_conv_state[size_t(t_in + int(keep)) * size_t(conv_dim) + ch]);
        } else {
            x_tap = float(proj_all[size_t(t_in) * size_t(p.in_stride) + ch]);
        }
        acc = fmaf(x_tap, float(cw[k]), acc);
    }
    if (s == p.S - 1) {
        for (uint k = 0; k < keep; ++k) {
            const int t_src = int(p.S) - int(keep) + int(k);
            const bfloat v_st = (t_src < 0) ? prev_conv_state[size_t(t_src + int(keep)) * size_t(conv_dim) + ch]
                                            : proj_all[size_t(t_src) * size_t(p.in_stride) + ch];
            new_conv_state[size_t(k) * size_t(conv_dim) + ch] = v_st;
        }
    }
    return acc / (1.0f + expf(-acc));
}

}  // namespace gdn_detail

// 1. Fused Conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta), lane-contiguous channels.
//     Row head == 2*HK + HV computes (g, beta) for hv = lane < HV.
//     dispatch_threads grid (32, ceil((2*HK + HV + 1) / 4) * 4, S), threadgroup (32, 4, 1).
Q4_KERNEL gdn_conv_silu_qknorm_gbeta_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                            const bfloat* prev_conv_state,
                                            const bfloat* __restrict__ conv_w, const float* __restrict__ a_log,
                                            const bfloat* __restrict__ dt_bias, bfloat* __restrict__ q_out,
                                            bfloat* __restrict__ k_out, bfloat* __restrict__ v_out,
                                            bfloat* new_conv_state, float* __restrict__ g_out,
                                            float* __restrict__ beta_out, const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint head = gid.y;
    const uint s = gid.z;
    const uint total_heads = 2 * p.HK + p.HV;
    // Warp-uniform exit.
    if (!q4_in_grid(q4_threads_per_grid) || head > total_heads || s >= p.S) return;

    if (head == total_heads) {
        if (lane < p.HV) compute_g_beta(proj_all, a_log, dt_bias, g_out, beta_out, p, s, lane);
        return;
    }

    const uint conv_dim = total_heads * p.D;
    const uint keep = p.conv_k - 1;
    const uint elems = p.D >> 5;
    const uint d_base = lane * elems;  // contiguous elements per lane

    float vals[8];
    float sum_sq = 0.0f;
    if (elems == 4 && p.conv_k == 4) {
        // Fast vectorized path: 4 contiguous channels loaded via 8-byte uint2 accesses (4x fewer
        // transactions than per-channel scalar loads).
        const uint ch0 = head * p.D + d_base;
        const F4 w0 = load_bf4(conv_w + size_t(ch0 + 0) * 4u);
        const F4 w1 = load_bf4(conv_w + size_t(ch0 + 1) * 4u);
        const F4 w2 = load_bf4(conv_w + size_t(ch0 + 2) * 4u);
        const F4 w3 = load_bf4(conv_w + size_t(ch0 + 3) * 4u);
        const float cw[4][4] = {
            {w0.x, w1.x, w2.x, w3.x},
            {w0.y, w1.y, w2.y, w3.y},
            {w0.z, w1.z, w2.z, w3.z},
            {w0.w, w1.w, w2.w, w3.w},
        };
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            const int t_in = int(s) + int(k) - 3;
            const bfloat* src = (t_in < 0)
                                    ? (prev_conv_state + size_t(t_in + 3) * size_t(conv_dim) + ch0)
                                    : (proj_all + size_t(t_in) * size_t(p.in_stride) + ch0);
            const F4 tap = load_bf4(src);
            acc[0] = fmaf(tap.x, cw[k][0], acc[0]);
            acc[1] = fmaf(tap.y, cw[k][1], acc[1]);
            acc[2] = fmaf(tap.z, cw[k][2], acc[2]);
            acc[3] = fmaf(tap.w, cw[k][3], acc[3]);
        }
        if (s == p.S - 1) {
#pragma unroll
            for (uint k = 0; k < 3u; ++k) {
                const int t_src = int(p.S) - 3 + int(k);
                const bfloat* src = (t_src < 0)
                                        ? (prev_conv_state + size_t(t_src + 3) * size_t(conv_dim) + ch0)
                                        : (proj_all + size_t(t_src) * size_t(p.in_stride) + ch0);
                *reinterpret_cast<uint2*>(new_conv_state + size_t(k) * size_t(conv_dim) + ch0) =
                    *reinterpret_cast<const uint2*>(src);
            }
        }
#pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const float silu_v = acc[i] / (1.0f + expf(-acc[i]));
            vals[i] = silu_v;
            if (head < 2 * p.HK) sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    } else {
        for (uint i = 0; i < elems; ++i) {
            const uint ch = head * p.D + d_base + i;
            const float silu_v =
                conv_silu_channel(proj_all, prev_conv_state, conv_w, new_conv_state, p, conv_dim, keep, s, ch);
            vals[i] = silu_v;
            if (head < 2 * p.HK) sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    }

    bfloat* dst;
    float scale = 1.0f;
    if (head < p.HK) {
        const float total_sq = simd_sum(sum_sq);
        scale = rsqrtf(total_sq + 1e-6f) * rsqrtf(float(p.D));
        dst = q_out + (size_t(s) * size_t(p.HK) + size_t(head)) * size_t(p.D) + d_base;
    } else if (head < 2 * p.HK) {
        const float total_sq = simd_sum(sum_sq);
        scale = rsqrtf(total_sq + 1e-6f);
        dst = k_out + (size_t(s) * size_t(p.HK) + size_t(head - p.HK)) * size_t(p.D) + d_base;
    } else {
        dst = v_out + (size_t(s) * size_t(p.HV) + size_t(head - 2 * p.HK)) * size_t(p.D) + d_base;
    }
    const bool is_v = head >= 2 * p.HK;
    if (elems == 4) {
        // Q/K rows are scaled by their L2-norm factor; V rows are stored unscaled, as in Metal.
        store_bf4(dst, is_v ? vals[0] : vals[0] * scale, is_v ? vals[1] : vals[1] * scale,
                  is_v ? vals[2] : vals[2] * scale, is_v ? vals[3] : vals[3] * scale);
    } else {
        for (uint i = 0; i < elems; ++i) dst[i] = bfloat(is_v ? vals[i] : vals[i] * scale);
    }
}

// 2. Packed gated DeltaNet recurrence; each warp owns NR = 4 consecutive Dv rows of one value
//    head, 4 state columns per lane. state_in and state_out may alias (in-place update).
//    dispatch_threads grid (32, ceil(D / 4), HV), threadgroup (32, 4, 1).
Q4_KERNEL gdn_gated_delta_step_native(Q4_GRID_PARAM, const bfloat* __restrict__ q, const bfloat* __restrict__ k,
                                      const bfloat* __restrict__ v, const float* __restrict__ g,
                                      const float* __restrict__ beta, const float* state_in,
                                      bfloat* __restrict__ y_out, float* state_out, const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    constexpr uint NR = 4;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv0 = gid.y * NR;
    const uint hv = gid.z;
    // Warp-uniform exit.
    if (!q4_in_grid(q4_threads_per_grid) || dv0 >= p.D || hv >= p.HV) return;

    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;
    const uint k_stride = p.HK * dk;
    const uint v_stride = p.HV * dk;

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float st[NR][4];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        const float4 sv = *reinterpret_cast<const float4*>(state_in + row_off);
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    for (uint t = 0; t < p.S; ++t) {
        const float gt = g[size_t(t) * size_t(p.HV) + hv];
        const float bt = beta[size_t(t) * size_t(p.HV) + hv];

        const size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4;
        const F4 q4 = load_bf4(q + qk_off);
        const F4 k4 = load_bf4(k + qk_off);
        const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w};

        const size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            // Decay + read projection kv_mem = dot(state_row, k).
            st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
            const float kv_part = fmaf(st[r][0], kv[0], fmaf(st[r][1], kv[1], fmaf(st[r][2], kv[2], st[r][3] * kv[3])));
            const float kv_mem = simd_sum(kv_part);
            const float delta = (float(v[v_base + r]) - kv_mem) * bt;

            // Rank-1 state update + output readout y = dot(state_row, q).
            st[r][0] = fmaf(kv[0], delta, st[r][0]);
            st[r][1] = fmaf(kv[1], delta, st[r][1]);
            st[r][2] = fmaf(kv[2], delta, st[r][2]);
            st[r][3] = fmaf(kv[3], delta, st[r][3]);

            const float y_part = fmaf(st[r][0], qv[0], fmaf(st[r][1], qv[1], fmaf(st[r][2], qv[2], st[r][3] * qv[3])));
            const float y_val = simd_sum(y_part);
            if (lane == 0) y_out[v_base + r] = bfloat(y_val);
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        *reinterpret_cast<float4*>(state_out + row_off) = make_float4(st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}

// 3. Gated RMSNorm reading the gate z directly from the fused in_proj.
//    dispatch_threads grid (32, HV, S), threadgroup (32, 4, 1).
Q4_KERNEL gdn_rms_norm_gated_native(Q4_GRID_PARAM, const bfloat* __restrict__ y_in, const bfloat* __restrict__ proj_all,
                                    const bfloat* __restrict__ norm_w, bfloat* __restrict__ out,
                                    const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint hv = gid.y;
    const uint s = gid.z;
    // Warp-uniform exit.
    if (!q4_in_grid(q4_threads_per_grid) || hv >= p.HV || s >= p.S) return;
    const uint elems = p.D >> 5;
    const size_t y_base = (size_t(s) * size_t(p.HV) + size_t(hv)) * size_t(p.D);
    const size_t z_base = size_t(s) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(p.D);

    if (elems == 4) {
        const uint d_off = lane * 4;
        const F4 xv = load_bf4(y_in + y_base + d_off);
        const float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        const float inv_rms = rsqrtf(simd_sum(sq) / float(p.D) + p.eps);

        const F4 gv = load_bf4(proj_all + z_base + d_off);
        const F4 nw = load_bf4(norm_w + d_off);
        const float x4[4] = {xv.x, xv.y, xv.z, xv.w};
        const float g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float n4[4] = {nw.x, nw.y, nw.z, nw.w};
        float res[4];
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g4[i]));
            const float act = (p.use_sigmoid != 0) ? sig : (g4[i] * sig);
            res[i] = (x4[i] * inv_rms * n4[i]) * act;
        }
        store_bf4(out + y_base + d_off, res[0], res[1], res[2], res[3]);
        return;
    }

    float xs[8];
    float sq = 0.0f;
    for (uint i = 0; i < elems; ++i) {
        const float v = float(y_in[y_base + lane + i * 32]);
        xs[i] = v;
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < elems; ++i) {
        const uint d = lane + i * 32;
        const float gv = float(proj_all[z_base + d]);
        const float sig = 1.0f / (1.0f + expf(-gv));
        const float act = (p.use_sigmoid != 0) ? sig : (gv * sig);
        const float normed = xs[i] * inv_rms * float(norm_w[d]);
        out[y_base + d] = bfloat(normed * act);
    }
}

namespace gdn_detail {

// Byte-identical to Rust `#[repr(C)] GdnSlotDesc` (24 bytes, 8-byte aligned).
struct GdnSlotDesc {
    unsigned long long prev_conv;
    unsigned long long new_conv;
    unsigned long long rec_state;
};

}  // namespace gdn_detail

// 4. Batched pointer-table Stage 1 (`gdn_pre_gbeta_batched_native`): runs B independent single-token
//    slots in ONE launch reading per-slot `conv_state` pointers from `slots[b]`. Eliminates B-way
//    graph node duplication and per-step `conv_active` ping-pong node mutations.
//    dispatch_threads grid (32, ceil((2*HK + HV + 1) / 4) * 4, B), threadgroup (32, 4, 1).
Q4_KERNEL gdn_pre_gbeta_batched_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                       const gdn_detail::GdnSlotDesc* __restrict__ slots,
                                       const bfloat* __restrict__ conv_w, const float* __restrict__ a_log,
                                       const bfloat* __restrict__ dt_bias, bfloat* __restrict__ q_out,
                                       bfloat* __restrict__ k_out, bfloat* __restrict__ v_out,
                                       float* __restrict__ g_out, float* __restrict__ beta_out,
                                       const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint head = gid.y;
    const uint b = gid.z;
    const uint total_heads = 2 * p.HK + p.HV;
    if (!q4_in_grid(q4_threads_per_grid) || head > total_heads || b >= p.S) return;

    const GdnSlotDesc desc = slots[b];
    const bfloat* proj_b = proj_all + size_t(b) * size_t(p.in_stride);
    const bfloat* prev_conv_state = reinterpret_cast<const bfloat*>(desc.prev_conv);
    bfloat* new_conv_state = reinterpret_cast<bfloat*>(desc.new_conv);
    bfloat* q_b = q_out + size_t(b) * size_t(p.HK) * size_t(p.D);
    bfloat* k_b = k_out + size_t(b) * size_t(p.HK) * size_t(p.D);
    bfloat* v_b = v_out + size_t(b) * size_t(p.HV) * size_t(p.D);
    float* g_b = g_out + size_t(b) * size_t(p.HV);
    float* beta_b = beta_out + size_t(b) * size_t(p.HV);

    GdnParams lp = p;
    lp.S = 1u;

    if (head == total_heads) {
        if (lane < lp.HV) compute_g_beta(proj_b, a_log, dt_bias, g_b, beta_b, lp, 0u, lane);
        return;
    }

    const uint conv_dim = total_heads * lp.D;
    const uint keep = lp.conv_k - 1u;
    const uint elems = lp.D >> 5;
    const uint d_base = lane * elems;

    float vals[8];
    float sum_sq = 0.0f;
    if (elems == 4u && lp.conv_k == 4u) {
        const uint ch0 = head * lp.D + d_base;
        const F4 w0 = load_bf4(conv_w + size_t(ch0 + 0u) * 4u);
        const F4 w1 = load_bf4(conv_w + size_t(ch0 + 1u) * 4u);
        const F4 w2 = load_bf4(conv_w + size_t(ch0 + 2u) * 4u);
        const F4 w3 = load_bf4(conv_w + size_t(ch0 + 3u) * 4u);
        const float cw[4][4] = {
            {w0.x, w1.x, w2.x, w3.x},
            {w0.y, w1.y, w2.y, w3.y},
            {w0.z, w1.z, w2.z, w3.z},
            {w0.w, w1.w, w2.w, w3.w},
        };
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const bfloat* src = (k < 3u) ? (prev_conv_state + size_t(k) * size_t(conv_dim) + ch0) : (proj_b + ch0);
            const F4 tap = load_bf4(src);
            acc[0] = fmaf(tap.x, cw[k][0], acc[0]);
            acc[1] = fmaf(tap.y, cw[k][1], acc[1]);
            acc[2] = fmaf(tap.z, cw[k][2], acc[2]);
            acc[3] = fmaf(tap.w, cw[k][3], acc[3]);
        }
#pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            const bfloat* src = (k < 2u) ? (prev_conv_state + size_t(k + 1u) * size_t(conv_dim) + ch0) : (proj_b + ch0);
            *reinterpret_cast<uint2*>(new_conv_state + size_t(k) * size_t(conv_dim) + ch0) =
                *reinterpret_cast<const uint2*>(src);
        }
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float silu_v = acc[i] / (1.0f + expf(-acc[i]));
            vals[i] = silu_v;
            if (head < 2u * lp.HK) sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    } else {
        for (uint i = 0u; i < elems; ++i) {
            const uint ch = head * lp.D + d_base + i;
            const float silu_v = conv_silu_channel(proj_b, prev_conv_state, conv_w, new_conv_state, lp, conv_dim, keep, 0u, ch);
            vals[i] = silu_v;
            if (head < 2u * lp.HK) sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    }

    bfloat* dst;
    float scale = 1.0f;
    if (head < lp.HK) {
        const float total_sq = simd_sum(sum_sq);
        scale = rsqrtf(total_sq + 1e-6f) * rsqrtf(float(lp.D));
        dst = q_b + size_t(head) * size_t(lp.D) + d_base;
    } else if (head < 2u * lp.HK) {
        const float total_sq = simd_sum(sum_sq);
        scale = rsqrtf(total_sq + 1e-6f);
        dst = k_b + size_t(head - lp.HK) * size_t(lp.D) + d_base;
    } else {
        dst = v_b + size_t(head - 2u * lp.HK) * size_t(lp.D) + d_base;
    }
    const bool is_v = head >= 2u * lp.HK;
    if (elems == 4u) {
        store_bf4(dst, is_v ? vals[0] : vals[0] * scale, is_v ? vals[1] : vals[1] * scale,
                  is_v ? vals[2] : vals[2] * scale, is_v ? vals[3] : vals[3] * scale);
    } else {
        for (uint i = 0u; i < elems; ++i) dst[i] = bfloat(is_v ? vals[i] : vals[i] * scale);
    }
}

// 5. Batched pointer-table Stage 2 (`gdn_step_batched_native`): runs B independent single-token
//    DeltaNet in-place state updates in ONE launch reading `rec_state` pointers from `slots[b]`.
//    dispatch_threads grid (32, ceil(D / 4), B * HV), threadgroup (32, 4, 1).
Q4_KERNEL gdn_step_batched_native(Q4_GRID_PARAM, const bfloat* __restrict__ q, const bfloat* __restrict__ k,
                                  const bfloat* __restrict__ v, const float* __restrict__ g,
                                  const float* __restrict__ beta, const gdn_detail::GdnSlotDesc* __restrict__ slots,
                                  bfloat* __restrict__ y_out, const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv0 = gid.y * NR;
    const uint z = gid.z;
    const uint total_z = p.S * p.HV;
    if (!q4_in_grid(q4_threads_per_grid) || dv0 >= p.D || z >= total_z) return;

    const uint b = z / p.HV;
    const uint hv = z - b * p.HV;
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;
    float* state = reinterpret_cast<float*>(slots[b].rec_state);

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float st[NR][4];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        const float4 sv = *reinterpret_cast<const float4*>(state + row_off);
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    const float gt = g[size_t(b) * size_t(p.HV) + hv];
    const float bt = beta[size_t(b) * size_t(p.HV) + hv];
    const size_t qk_off = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    const F4 q4 = load_bf4(q + qk_off);
    const F4 k4 = load_bf4(k + qk_off);
    const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
    const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
    const size_t v_base = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk) + dv0;

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
        const float kv_part = fmaf(st[r][0], kv[0], fmaf(st[r][1], kv[1], fmaf(st[r][2], kv[2], st[r][3] * kv[3])));
        const float kv_mem = simd_sum(kv_part);
        const float delta = (float(v[v_base + r]) - kv_mem) * bt;
        st[r][0] = fmaf(kv[0], delta, st[r][0]);
        st[r][1] = fmaf(kv[1], delta, st[r][1]);
        st[r][2] = fmaf(kv[2], delta, st[r][2]);
        st[r][3] = fmaf(kv[3], delta, st[r][3]);
        const float y_part = fmaf(st[r][0], qv[0], fmaf(st[r][1], qv[1], fmaf(st[r][2], qv[2], st[r][3] * qv[3])));
        const float y_val = simd_sum(y_part);
        if (lane == 0u) y_out[v_base + r] = bfloat(y_val);
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        *reinterpret_cast<float4*>(state + row_off) = make_float4(st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}
