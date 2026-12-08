// Native Metal 4 Gated DeltaNet kernels (`clade:DES-398` Phase M1).
// Complete 30-layer DeltaNet forward in 4 native dispatches (zero intermediate copies!):
//   1. `gdn_conv_silu_qknorm_native` (reads directly from fused `in_proj[S, stride]`, updates conv_state)
//   2. `gdn_compute_g_beta_native`   (reads directly from fused `in_proj[S, stride]`)
//   3. `gdn_gated_delta_step_native` (in-place FP32 recurrent state update, zero 2MB/layer copy!)
//   4. `gdn_rms_norm_gated_native`   (reads gate `z` directly from fused `in_proj[S, stride]`)

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct GdnParams {
    uint S;
    uint HK;        // 16
    uint HV;        // 32
    uint D;         // 128
    uint conv_k;    // 4
    uint in_stride; // 12352
    uint z_off;     // 8192
    uint b_off;     // 12288
    uint a_off;     // 12320
    uint use_sigmoid; // 0 = SiLU (Qwen4 default), 1 = sigmoid
    float eps;      // 1e-6
};

// ---------------------------------------------------------------------------
// 1. Mega-fused Conv1d(K=4) + SiLU + Q/K L2-norm + conv_state update
//    Note: reads `prev_conv_state[keep, conv_dim]` and writes `new_conv_state[keep, conv_dim]`
//    (caller ping-pongs or aliases separate snapshot buffer during MTP verify).
//    Grid: (32, 2*HK + HV, S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void gdn_conv_silu_qknorm_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* prev_conv_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_out [[buffer(4)]],
    device bfloat* v_out [[buffer(5)]],
    device bfloat* new_conv_state [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head = gid.y;
    uint s = gid.z;
    uint total_heads = 2 * p.HK + p.HV;
    if (head >= total_heads || s >= p.S) {
        return;
    }

    uint conv_dim = total_heads * p.D;
    uint keep = p.conv_k - 1;
    uint elems = p.D / 32; // 4 for D=128

    float vals[8];
    float sum_sq = 0.0f;

    for (uint i = 0; i < elems; ++i) {
        uint d_idx = lane + i * 32;
        uint ch = head * p.D + d_idx;
        const device bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);

        float acc = 0.0f;
        for (uint k = 0; k < p.conv_k; ++k) {
            int t_in = int(s) + int(k) - int(keep);
            float x_tap;
            if (t_in < 0) {
                x_tap = float(prev_conv_state[size_t(t_in + int(keep)) * size_t(conv_dim) + ch]);
            } else {
                x_tap = float(proj_all[size_t(t_in) * size_t(p.in_stride) + ch]);
            }
            acc = fma(x_tap, float(cw[k]), acc);
        }
        float silu_v = acc / (1.0f + exp(-acc));
        vals[i] = silu_v;
        if (head < 2 * p.HK) {
            sum_sq = fma(silu_v, silu_v, sum_sq);
        }

        if (s == p.S - 1) {
            for (uint k = 0; k < keep; ++k) {
                int t_src = int(p.S) - int(keep) + int(k);
                bfloat v_st;
                if (t_src < 0) {
                    v_st = prev_conv_state[size_t(t_src + int(keep)) * size_t(conv_dim) + ch];
                } else {
                    v_st = proj_all[size_t(t_src) * size_t(p.in_stride) + ch];
                }
                new_conv_state[size_t(k) * size_t(conv_dim) + ch] = v_st;
            }
        }
    }

    if (head < p.HK) {
        float total_sq = simd_sum(sum_sq);
        float scale = rsqrt(total_sq + 1e-6f) * rsqrt(float(p.D));
        size_t out_base = (size_t(s) * size_t(p.HK) + size_t(head)) * size_t(p.D);
        for (uint i = 0; i < elems; ++i) {
            q_out[out_base + lane + i * 32] = bfloat(vals[i] * scale);
        }
    } else if (head < 2 * p.HK) {
        uint kh = head - p.HK;
        float total_sq = simd_sum(sum_sq);
        float scale = rsqrt(total_sq + 1e-6f);
        size_t out_base = (size_t(s) * size_t(p.HK) + size_t(kh)) * size_t(p.D);
        for (uint i = 0; i < elems; ++i) {
            k_out[out_base + lane + i * 32] = bfloat(vals[i] * scale);
        }
    } else {
        uint vh = head - 2 * p.HK;
        size_t out_base = (size_t(s) * size_t(p.HV) + size_t(vh)) * size_t(p.D);
        for (uint i = 0; i < elems; ++i) {
            v_out[out_base + lane + i * 32] = bfloat(vals[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 1b. MEGA-FUSED Conv1d(K=4) + SiLU + Q/K L2-norm + conv_state + (g, beta) (`clade:RFC-69`)
//     Eliminates 30 tiny 1-simdgroup `gdn_compute_g_beta_native` dispatches per token!
//     Grid: (32, ceil((2*HK + HV + 1) / 4) * 4, S), Threadgroup: (32, 4, 1).
//       - `head < 2*HK + HV`: exact Conv1d + SiLU + Q/K L2-norm + conv_state update
//       - `head == 2*HK + HV`: computes `(g_out, beta_out)` for `hv = lane < p.HV`!
// ---------------------------------------------------------------------------

kernel void gdn_conv_silu_qknorm_gbeta_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* prev_conv_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]],
    const device float* a_log [[buffer(3)]],
    const device bfloat* dt_bias [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]],
    device bfloat* v_out [[buffer(7)]],
    device bfloat* new_conv_state [[buffer(8)]],
    device float* g_out [[buffer(9)]],
    device float* beta_out [[buffer(10)]],
    constant GdnParams& p [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head = gid.y;
    uint s = gid.z;
    uint total_heads = 2 * p.HK + p.HV;
    if (head > total_heads || s >= p.S) {
        return;
    }

    if (head == total_heads) {
        if (lane < p.HV) {
            size_t row = size_t(s) * size_t(p.in_stride);
            size_t out_idx = size_t(s) * size_t(p.HV) + lane;
            float av = float(proj_all[row + p.a_off + lane]) + float(dt_bias[lane]);
            float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
            float a_exp = exp(float(a_log[lane]));
            g_out[out_idx] = exp(-a_exp * sp);
            float bv = float(proj_all[row + p.b_off + lane]);
            beta_out[out_idx] = 1.0f / (1.0f + exp(-bv));
        }
        return;
    }

    uint conv_dim = total_heads * p.D;
    uint keep = p.conv_k - 1;
    uint elems = p.D >> 5; // 4 for D=128
    uint d_base = lane * elems; // contiguous bfloat4 per lane!

    float vals[8];
    float sum_sq = 0.0f;

    for (uint i = 0; i < elems; ++i) {
        uint d_idx = d_base + i;
        uint ch = head * p.D + d_idx;
        const device bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);

        float acc = 0.0f;
        for (uint k = 0; k < p.conv_k; ++k) {
            int t_in = int(s) + int(k) - int(keep);
            float x_tap;
            if (t_in < 0) {
                x_tap = float(prev_conv_state[size_t(t_in + int(keep)) * size_t(conv_dim) + ch]);
            } else {
                x_tap = float(proj_all[size_t(t_in) * size_t(p.in_stride) + ch]);
            }
            acc = fma(x_tap, float(cw[k]), acc);
        }
        float silu_v = acc / (1.0f + exp(-acc));
        vals[i] = silu_v;
        if (head < 2 * p.HK) {
            sum_sq = fma(silu_v, silu_v, sum_sq);
        }

        if (s == p.S - 1) {
            for (uint k = 0; k < keep; ++k) {
                int t_src = int(p.S) - int(keep) + int(k);
                bfloat v_st;
                if (t_src < 0) {
                    v_st = prev_conv_state[size_t(t_src + int(keep)) * size_t(conv_dim) + ch];
                } else {
                    v_st = proj_all[size_t(t_src) * size_t(p.in_stride) + ch];
                }
                new_conv_state[size_t(k) * size_t(conv_dim) + ch] = v_st;
            }
        }
    }

    if (head < p.HK) {
        float total_sq = simd_sum(sum_sq);
        float scale = rsqrt(total_sq + 1e-6f) * rsqrt(float(p.D));
        size_t out_base = (size_t(s) * size_t(p.HK) + size_t(head)) * size_t(p.D);
        if (elems == 4) {
            *reinterpret_cast<device bfloat4*>(q_out + out_base + d_base) = bfloat4(
                bfloat(vals[0] * scale), bfloat(vals[1] * scale),
                bfloat(vals[2] * scale), bfloat(vals[3] * scale)
            );
        } else {
            for (uint i = 0; i < elems; ++i) {
                q_out[out_base + d_base + i] = bfloat(vals[i] * scale);
            }
        }
    } else if (head < 2 * p.HK) {
        uint kh = head - p.HK;
        float total_sq = simd_sum(sum_sq);
        float scale = rsqrt(total_sq + 1e-6f);
        size_t out_base = (size_t(s) * size_t(p.HK) + size_t(kh)) * size_t(p.D);
        if (elems == 4) {
            *reinterpret_cast<device bfloat4*>(k_out + out_base + d_base) = bfloat4(
                bfloat(vals[0] * scale), bfloat(vals[1] * scale),
                bfloat(vals[2] * scale), bfloat(vals[3] * scale)
            );
        } else {
            for (uint i = 0; i < elems; ++i) {
                k_out[out_base + d_base + i] = bfloat(vals[i] * scale);
            }
        }
    } else {
        uint vh = head - 2 * p.HK;
        size_t out_base = (size_t(s) * size_t(p.HV) + size_t(vh)) * size_t(p.D);
        if (elems == 4) {
            *reinterpret_cast<device bfloat4*>(v_out + out_base + d_base) = bfloat4(
                bfloat(vals[0]), bfloat(vals[1]), bfloat(vals[2]), bfloat(vals[3])
            );
        } else {
            for (uint i = 0; i < elems; ++i) {
                v_out[out_base + d_base + i] = bfloat(vals[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Strided Compute (g, beta) directly from fused `in_proj`
//    Grid: (HV, S, 1), Threadgroup: (min(HV, 32), 1, 1).
// ---------------------------------------------------------------------------

kernel void gdn_compute_g_beta_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device float* a_log [[buffer(1)]],
    const device bfloat* dt_bias [[buffer(2)]],
    device float* g_out [[buffer(3)]],
    device float* beta_out [[buffer(4)]],
    constant GdnParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint s = gid.y;
    if (h >= p.HV || s >= p.S) {
        return;
    }
    size_t row = size_t(s) * size_t(p.in_stride);
    size_t out_idx = size_t(s) * size_t(p.HV) + h;

    float av = float(proj_all[row + p.a_off + h]) + float(dt_bias[h]);
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float a_exp = exp(float(a_log[h]));
    g_out[out_idx] = exp(-a_exp * sp);

    float bv = float(proj_all[row + p.b_off + h]);
    beta_out[out_idx] = 1.0f / (1.0f + exp(-bv));
}

// ---------------------------------------------------------------------------
// 3. Packed Gated DeltaNet Recurrence (`Hv=32, Hk=16, D=128`)
//    Reads `state_in` and writes `state_out` (can alias the exact same buffer for
//    zero-copy in-place update during S=1 decode and prefill!).
//    Grid: (32, D / 4, HV) -> Threadgroup: (32, 4, 1) (4 simdgroups each own 4 Dv rows = 16 rows/TG).
// ---------------------------------------------------------------------------

kernel void gdn_gated_delta_step_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat* y_out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant GdnParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    // Each simdgroup handles 4 consecutive Dv rows (`dv0..dv0+3`) of one value head `hv`.
    constexpr uint NR = 4;
    uint dv0 = gid.y * NR;
    uint hv = gid.z;
    if (dv0 >= p.D || hv >= p.HV) {
        return;
    }

    uint ratio = p.HV / p.HK;
    uint hk = hv / ratio;
    uint dk = p.D; // 128
    uint k_stride = p.HK * dk;
    uint v_stride = p.HV * dk;

    // Load 4 rows of recurrent state `[NR][4]` (128 cols across 32 lanes = 4 cols/lane).
    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float st[NR][4];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        const device float4* sp = reinterpret_cast<const device float4*>(state_in + row_off);
        float4 sv = sp[0];
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    for (uint t = 0; t < p.S; ++t) {
        float gt = g[size_t(t) * size_t(p.HV) + hv];
        float bt = beta[size_t(t) * size_t(p.HV) + hv];

        size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4;
        bfloat4 q4 = *reinterpret_cast<const device bfloat4*>(q + qk_off);
        bfloat4 k4 = *reinterpret_cast<const device bfloat4*>(k + qk_off);
        float qv[4] = {float(q4.x), float(q4.y), float(q4.z), float(q4.w)};
        float kv[4] = {float(k4.x), float(k4.y), float(k4.z), float(k4.w)};

        size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            // Decay + read projection `kv_mem = dot(state_row, k)`
            st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
            float kv_part = fma(st[r][0], kv[0],
                            fma(st[r][1], kv[1],
                            fma(st[r][2], kv[2], st[r][3] * kv[3])));
            float kv_mem = simd_sum(kv_part);
            float delta = (float(v[v_base + r]) - kv_mem) * bt;

            // Rank-1 state update + output readout `y = dot(state_row, q)`
            st[r][0] = fma(kv[0], delta, st[r][0]);
            st[r][1] = fma(kv[1], delta, st[r][1]);
            st[r][2] = fma(kv[2], delta, st[r][2]);
            st[r][3] = fma(kv[3], delta, st[r][3]);

            float y_part = fma(st[r][0], qv[0],
                           fma(st[r][1], qv[1],
                           fma(st[r][2], qv[2], st[r][3] * qv[3])));
            float y_val = simd_sum(y_part);
            if (lane == 0) {
                y_out[v_base + r] = bfloat(y_val);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        device float4* dp = reinterpret_cast<device float4*>(state_out + row_off);
        dp[0] = float4(st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}

// ---------------------------------------------------------------------------
// 4. Strided Gated RMSNorm reading gate `z` directly from fused `in_proj`
//    Grid: (32, HV, S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void gdn_rms_norm_gated_native(
    const device bfloat* y_in [[buffer(0)]],
    const device bfloat* proj_all [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant GdnParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint hv = gid.y;
    uint s = gid.z;
    if (hv >= p.HV || s >= p.S) {
        return;
    }
    uint elems = p.D >> 5; // 4
    size_t y_base = (size_t(s) * size_t(p.HV) + size_t(hv)) * size_t(p.D);
    size_t z_base = size_t(s) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(p.D);

    if (elems == 4) {
        uint d_off = lane * 4;
        float4 xv = float4(*reinterpret_cast<const device bfloat4*>(y_in + y_base + d_off));
        float sq = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, xv.w * xv.w)));
        float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

        float4 gv = float4(*reinterpret_cast<const device bfloat4*>(proj_all + z_base + d_off));
        float4 nw = float4(*reinterpret_cast<const device bfloat4*>(norm_w + d_off));
        float4 sig = 1.0f / (1.0f + exp(-gv));
        float4 act = (p.use_sigmoid != 0) ? sig : (gv * sig);
        float4 res = (xv * inv_rms * nw) * act;
        *reinterpret_cast<device bfloat4*>(out + y_base + d_off) =
            bfloat4(bfloat(res.x), bfloat(res.y), bfloat(res.z), bfloat(res.w));
        return;
    }

    float xv[8];
    float sq = 0.0f;
    for (uint i = 0; i < elems; ++i) {
        uint d = lane + i * 32;
        float v = float(y_in[y_base + d]);
        xv[i] = v;
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < elems; ++i) {
        uint d = lane + i * 32;
        float gv = float(proj_all[z_base + d]);
        float sig = 1.0f / (1.0f + exp(-gv));
        float act = (p.use_sigmoid != 0) ? sig : (gv * sig);
        float normed = xv[i] * inv_rms * float(norm_w[d]);
        out[y_base + d] = bfloat(normed * act);
    }
}
