#include "common.cuh"

// ============================================================================
// Unlimited-SVG Fused 64-Expert Top-6 Softmax MoE + SwiGLU Kernels (BF16/Q8/Q4)
// ============================================================================

struct MoeParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint G;
};

TENSA_KERNEL swiglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    const float g = bf16_to_f32(gate[gid]);
    const float silu = g / (1.0f + expf(-g));
    out[gid] = f32_to_bf16(silu * bf16_to_f32(up[gid]));
}

TENSA_KERNEL moe_router_topk6_softmax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* gate_w,
    uint* topk_idx,
    float* topk_w,
    MoeParams p
) {
    const uint s = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (s >= p.S) return;

    __shared__ float s_logits[256];

    if (tid < p.E) {
        const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
        const bf16_t* ws = gate_w + static_cast<ulong>(tid) * static_cast<ulong>(p.D);
        const uint d4 = p.D >> 2;
        float acc = 0.0f;
        for (uint i = 0u; i < d4; ++i) {
            const float4 xv = bf16x4_to_f32x4(xs + (i << 2));
            const float4 wv = bf16x4_to_f32x4(ws + (i << 2));
            acc += tensa_dot4(xv, wv);
        }
        s_logits[tid] = acc;
    }
    __syncthreads();

    if (tid == 0u) {
        float mx = s_logits[0];
        for (uint e = 1u; e < p.E; ++e) {
            mx = fmaxf(mx, s_logits[e]);
        }
        float denom = 0.0f;
        for (uint e = 0u; e < p.E; ++e) {
            const float v = expf(s_logits[e] - mx);
            s_logits[e] = v;
            denom += v;
        }
        const float inv_d = 1.0f / denom;
        for (uint e = 0u; e < p.E; ++e) {
            s_logits[e] *= inv_d;
        }

        for (uint k = 0u; k < p.top_k; ++k) {
            uint best_e = 0u;
            float best_v = -1.0f;
            for (uint e = 0u; e < p.E; ++e) {
                const float v = s_logits[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            topk_idx[static_cast<ulong>(s) * static_cast<ulong>(p.top_k) + static_cast<ulong>(k)] = best_e;
            topk_w[static_cast<ulong>(s) * static_cast<ulong>(p.top_k) + static_cast<ulong>(k)] = best_v;
            s_logits[best_e] = -2.0f;
        }
    }
}

TENSA_KERNEL moe_gate_up_swiglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* gate_w,
    const bf16_t* up_w,
    const uint* topk_idx,
    bf16_t* inter,
    MoeParams p
) {
    constexpr uint NR = 2u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint i0 = gid.y * NR;
    const uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) return;

    const uint s = sk / p.top_k;
    const uint e = topk_idx[sk];

    const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
    const ulong e_stride = static_cast<ulong>(p.I) * static_cast<ulong>(p.D);
    const bf16_t* gw_base = gate_w + static_cast<ulong>(e) * e_stride;
    const bf16_t* uw_base = up_w + static_cast<ulong>(e) * e_stride;

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint d = lane * 8u; d < p.D; d += 256u) {
        const float4 x0 = bf16x4_to_f32x4(xs + d);
        const float4 x1 = bf16x4_to_f32x4(xs + d + 4u);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint row = min(i0 + r, p.I - 1u);
            const ulong row_off = static_cast<ulong>(row) * static_cast<ulong>(p.D) + static_cast<ulong>(d);
            const float4 g0 = bf16x4_to_f32x4(gw_base + row_off);
            const float4 g1 = bf16x4_to_f32x4(gw_base + row_off + 4u);
            const float4 u0 = bf16x4_to_f32x4(uw_base + row_off);
            const float4 u1 = bf16x4_to_f32x4(uw_base + row_off + 4u);
            g_acc[r] += tensa_dot4(x0, g0) + tensa_dot4(x1, g1);
            u_acc[r] += tensa_dot4(x0, u0) + tensa_dot4(x1, u1);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        const uint row = i0 + r;
        if (lane == 0u && row < p.I) {
            const float silu = gv / (1.0f + expf(-gv));
            inter[static_cast<ulong>(sk) * static_cast<ulong>(p.I) + static_cast<ulong>(row)] =
                f32_to_bf16(silu * uv);
        }
    }
}

TENSA_KERNEL moe_gate_up_swiglu_q8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* gate_q,
    const bf16_t* gate_s,
    const bf16_t* gate_b,
    const uchar* up_q,
    const bf16_t* up_s,
    const bf16_t* up_b,
    const uint* topk_idx,
    bf16_t* inter,
    MoeParams p
) {
    constexpr uint NR = 2u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint i0 = gid.y * NR;
    const uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) return;

    const uint s = sk / p.top_k;
    const uint e = topk_idx[sk];
    const uint n_groups = p.D / 64u;

    const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.I);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint d = g * 64u + (lane & 7u) * 8u;
        const float4 x0 = bf16x4_to_f32x4(xs + d);
        const float4 x1 = bf16x4_to_f32x4(xs + d + 4u);
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const ulong row = e_row_base + static_cast<ulong>(min(i0 + r, p.I - 1u));
            const ulong q_off = row * static_cast<ulong>(p.D) + static_cast<ulong>(d);
            const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);

            const uint2 gp = __ldg(reinterpret_cast<const uint2*>(gate_q + q_off));
            const float gdot = fmaf(x0.x, float(gp.x & 0xffu),
                               fmaf(x0.y, float((gp.x >> 8) & 0xffu),
                               fmaf(x0.z, float((gp.x >> 16) & 0xffu),
                               fmaf(x0.w, float(gp.x >> 24),
                               fmaf(x1.x, float(gp.y & 0xffu),
                               fmaf(x1.y, float((gp.y >> 8) & 0xffu),
                               fmaf(x1.z, float((gp.y >> 16) & 0xffu),
                                    x1.w * float(gp.y >> 24))))))));
            g_acc[r] = fmaf(bf16_to_f32(__ldg(gate_s + g_off)), gdot,
                            fmaf(bf16_to_f32(__ldg(gate_b + g_off)), xsum, g_acc[r]));

            const uint2 up = __ldg(reinterpret_cast<const uint2*>(up_q + q_off));
            const float udot = fmaf(x0.x, float(up.x & 0xffu),
                               fmaf(x0.y, float((up.x >> 8) & 0xffu),
                               fmaf(x0.z, float((up.x >> 16) & 0xffu),
                               fmaf(x0.w, float(up.x >> 24),
                               fmaf(x1.x, float(up.y & 0xffu),
                               fmaf(x1.y, float((up.y >> 8) & 0xffu),
                               fmaf(x1.z, float((up.y >> 16) & 0xffu),
                                    x1.w * float(up.y >> 24))))))));
            u_acc[r] = fmaf(bf16_to_f32(__ldg(up_s + g_off)), udot,
                            fmaf(bf16_to_f32(__ldg(up_b + g_off)), xsum, u_acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        const uint row = i0 + r;
        if (lane == 0u && row < p.I) {
            const float silu = gv / (1.0f + expf(-gv));
            inter[static_cast<ulong>(sk) * static_cast<ulong>(p.I) + static_cast<ulong>(row)] =
                f32_to_bf16(silu * uv);
        }
    }
}

TENSA_KERNEL moe_gate_up_swiglu_q4(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* gate_q,
    const bf16_t* gate_s,
    const bf16_t* gate_b,
    const uchar* up_q,
    const bf16_t* up_s,
    const bf16_t* up_b,
    const uint* topk_idx,
    bf16_t* inter,
    MoeParams p
) {
    constexpr uint NR = 2u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint i0 = gid.y * NR;
    const uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) return;

    const uint s = sk / p.top_k;
    const uint e = topk_idx[sk];
    const uint n_groups = p.D / 64u;
    const uint d_bytes = p.D / 2u;

    const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.I);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint d = g * 64u + (lane & 7u) * 8u;
        const float4 x0 = bf16x4_to_f32x4(xs + d);
        const float4 x1 = bf16x4_to_f32x4(xs + d + 4u);
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const ulong row = e_row_base + static_cast<ulong>(min(i0 + r, p.I - 1u));
            const ulong q_off = row * static_cast<ulong>(d_bytes) + static_cast<ulong>(d >> 1);
            const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);

            const uint gp = __ldg(reinterpret_cast<const uint*>(gate_q + q_off));
            const float gdot = fmaf(x0.x, float( gp        & 0xFu),
                               fmaf(x0.y, float((gp >>  4) & 0xFu),
                               fmaf(x0.z, float((gp >>  8) & 0xFu),
                               fmaf(x0.w, float((gp >> 12) & 0xFu),
                               fmaf(x1.x, float((gp >> 16) & 0xFu),
                               fmaf(x1.y, float((gp >> 20) & 0xFu),
                               fmaf(x1.z, float((gp >> 24) & 0xFu),
                                    x1.w * float((gp >> 28) & 0xFu))))))));
            g_acc[r] = fmaf(bf16_to_f32(__ldg(gate_s + g_off)), gdot,
                            fmaf(bf16_to_f32(__ldg(gate_b + g_off)), xsum, g_acc[r]));

            const uint up = __ldg(reinterpret_cast<const uint*>(up_q + q_off));
            const float udot = fmaf(x0.x, float( up        & 0xFu),
                               fmaf(x0.y, float((up >>  4) & 0xFu),
                               fmaf(x0.z, float((up >>  8) & 0xFu),
                               fmaf(x0.w, float((up >> 12) & 0xFu),
                               fmaf(x1.x, float((up >> 16) & 0xFu),
                               fmaf(x1.y, float((up >> 20) & 0xFu),
                               fmaf(x1.z, float((up >> 24) & 0xFu),
                                    x1.w * float((up >> 28) & 0xFu))))))));
            u_acc[r] = fmaf(bf16_to_f32(__ldg(up_s + g_off)), udot,
                            fmaf(bf16_to_f32(__ldg(up_b + g_off)), xsum, u_acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        const uint row = i0 + r;
        if (lane == 0u && row < p.I) {
            const float silu = gv / (1.0f + expf(-gv));
            inter[static_cast<ulong>(sk) * static_cast<ulong>(p.I) + static_cast<ulong>(row)] =
                f32_to_bf16(silu * uv);
        }
    }
}

TENSA_KERNEL moe_down_combine_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* inter,
    const bf16_t* down_w,
    const uint* topk_idx,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint d0 = gid.y * NR;
    const uint s = gid.z;
    if (d0 >= p.D || s >= p.S) return;

    const ulong e_stride = static_cast<ulong>(p.D) * static_cast<ulong>(p.I);
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint e = topk_idx[sk];
        const float wk = topk_w[sk];
        const bf16_t* inp = inter + static_cast<ulong>(sk) * static_cast<ulong>(p.I);
        const bf16_t* dw = down_w + static_cast<ulong>(e) * e_stride;

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = lane * 8u; i < p.I; i += 256u) {
            const float4 v0 = bf16x4_to_f32x4(inp + i);
            const float4 v1 = bf16x4_to_f32x4(inp + i + 4u);

#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const uint row = min(d0 + r, p.D - 1u);
                const ulong woff = static_cast<ulong>(row) * static_cast<ulong>(p.I) + static_cast<ulong>(i);
                const float4 w0 = bf16x4_to_f32x4(dw + woff);
                const float4 w1 = bf16x4_to_f32x4(dw + woff + 4u);
                acc[r] += tensa_dot4(v0, w0) + tensa_dot4(v1, w1);
            }
        }
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            tot[r] = fmaf(wk, acc[r], tot[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(tot[r]);
        const uint col = d0 + r;
        if (lane == 0u && col < p.D) {
            const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(col);
            hidden[idx] = f32_to_bf16(bf16_to_f32(hidden[idx]) + bf16_to_f32(shared_out[idx]) + val);
        }
    }
}

TENSA_KERNEL moe_down_combine_q8(
    TENSA_GRID_PARAM,
    const bf16_t* inter,
    const uchar* down_q,
    const bf16_t* down_s,
    const bf16_t* down_b,
    const uint* topk_idx,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint d0 = gid.y * NR;
    const uint s = gid.z;
    if (d0 >= p.D || s >= p.S) return;

    const uint n_groups = p.I / 64u;
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint e = topk_idx[sk];
        const float wk = topk_w[sk];
        const bf16_t* inp = inter + static_cast<ulong>(sk) * static_cast<ulong>(p.I);
        const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.D);

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane >> 3; g < n_groups; g += 4u) {
            const uint i = g * 64u + (lane & 7u) * 8u;
            const float4 v0 = bf16x4_to_f32x4(inp + i);
            const float4 v1 = bf16x4_to_f32x4(inp + i + 4u);
            const float isum = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);

#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const ulong row = e_row_base + static_cast<ulong>(min(d0 + r, p.D - 1u));
                const uint2 wp = __ldg(reinterpret_cast<const uint2*>(
                    down_q + row * static_cast<ulong>(p.I) + static_cast<ulong>(i)
                ));
                const float dot = fmaf(v0.x, float(wp.x & 0xffu),
                                  fmaf(v0.y, float((wp.x >> 8) & 0xffu),
                                  fmaf(v0.z, float((wp.x >> 16) & 0xffu),
                                  fmaf(v0.w, float(wp.x >> 24),
                                  fmaf(v1.x, float(wp.y & 0xffu),
                                  fmaf(v1.y, float((wp.y >> 8) & 0xffu),
                                  fmaf(v1.z, float((wp.y >> 16) & 0xffu),
                                       v1.w * float(wp.y >> 24))))))));
                const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
                acc[r] = fmaf(bf16_to_f32(__ldg(down_s + g_off)), dot,
                              fmaf(bf16_to_f32(__ldg(down_b + g_off)), isum, acc[r]));
            }
        }
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            tot[r] = fmaf(wk, acc[r], tot[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(tot[r]);
        const uint col = d0 + r;
        if (lane == 0u && col < p.D) {
            const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(col);
            hidden[idx] = f32_to_bf16(bf16_to_f32(hidden[idx]) + bf16_to_f32(shared_out[idx]) + val);
        }
    }
}

TENSA_KERNEL moe_down_combine_q4(
    TENSA_GRID_PARAM,
    const bf16_t* inter,
    const uchar* down_q,
    const bf16_t* down_s,
    const bf16_t* down_b,
    const uint* topk_idx,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint d0 = gid.y * NR;
    const uint s = gid.z;
    if (d0 >= p.D || s >= p.S) return;

    const uint n_groups = p.I / 64u;
    const uint i_bytes = p.I / 2u;
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint e = topk_idx[sk];
        const float wk = topk_w[sk];
        const bf16_t* inp = inter + static_cast<ulong>(sk) * static_cast<ulong>(p.I);
        const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.D);

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane >> 3; g < n_groups; g += 4u) {
            const uint i = g * 64u + (lane & 7u) * 8u;
            const float4 v0 = bf16x4_to_f32x4(inp + i);
            const float4 v1 = bf16x4_to_f32x4(inp + i + 4u);
            const float isum = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);

#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const ulong row = e_row_base + static_cast<ulong>(min(d0 + r, p.D - 1u));
                const uint pk = __ldg(reinterpret_cast<const uint*>(
                    down_q + row * static_cast<ulong>(i_bytes) + static_cast<ulong>(i >> 1)
                ));
                const float dot = fmaf(v0.x, float( pk        & 0xFu),
                                  fmaf(v0.y, float((pk >>  4) & 0xFu),
                                  fmaf(v0.z, float((pk >>  8) & 0xFu),
                                  fmaf(v0.w, float((pk >> 12) & 0xFu),
                                  fmaf(v1.x, float((pk >> 16) & 0xFu),
                                  fmaf(v1.y, float((pk >> 20) & 0xFu),
                                  fmaf(v1.z, float((pk >> 24) & 0xFu),
                                       v1.w * float((pk >> 28) & 0xFu))))))));
                const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
                acc[r] = fmaf(bf16_to_f32(__ldg(down_s + g_off)), dot,
                              fmaf(bf16_to_f32(__ldg(down_b + g_off)), isum, acc[r]));
            }
        }
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            tot[r] = fmaf(wk, acc[r], tot[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(tot[r]);
        const uint col = d0 + r;
        if (lane == 0u && col < p.D) {
            const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(col);
            hidden[idx] = f32_to_bf16(bf16_to_f32(hidden[idx]) + bf16_to_f32(shared_out[idx]) + val);
        }
    }
}
