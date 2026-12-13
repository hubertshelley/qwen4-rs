#include "common.cuh"

// ============================================================================
// ACE-Music EAR-VAE2 SpecDecoder CUDA Kernels (mirrors shaders/decoder_ops.metal)
// ============================================================================

namespace ace_decoder_detail {

__device__ __forceinline__ float4 f16x4_to_f32x4(const ushort* p) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(
        f16_to_f32(static_cast<ushort>(raw.x & 0xffffu)),
        f16_to_f32(static_cast<ushort>(raw.x >> 16)),
        f16_to_f32(static_cast<ushort>(raw.y & 0xffffu)),
        f16_to_f32(static_cast<ushort>(raw.y >> 16))
    );
}

}  // namespace ace_decoder_detail

// 1D SnakeBeta activation in FP32: out[t, c] = x + inv_beta[c] * sin(x * alpha[c])^2.
// Grid: (channels, seq_len, 1).
TENSA_KERNEL snake_beta_1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* alpha,
    const float* inv_beta,
    float* out,
    uint seq_len,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= seq_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const float xv = x[idx];
    const float s = sinf(xv * alpha[c]);
    out[idx] = fmaf(inv_beta[c], s * s, xv);
}

// 1D pointwise Conv1d (k = 1, FP32): out[t, c_out] = dot(x[t, :], w[c_out, :]) + bias[c_out].
// Grid: (c_out, seq_len, 1).
TENSA_KERNEL conv1d_k1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint seq_len,
    uint c_in,
    uint c_out,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint t = gid.y;
    if (co >= c_out || t >= seq_len) return;

    const float* x_row = x + static_cast<ulong>(t) * static_cast<ulong>(c_in);
    const float* w_row = weight + static_cast<ulong>(co) * static_cast<ulong>(c_in);
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;

    const bool vec4_ok = ((c_in & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec4_ok) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const uint vec_n = c_in >> 2u;
        for (uint v = 0u; v < vec_n; ++v) {
            acc += tensa_dot4(__ldg(x4 + v), __ldg(w4 + v));
        }
    } else {
        for (uint ci = 0u; ci < c_in; ++ci) {
            acc = fmaf(x_row[ci], w_row[ci], acc);
        }
    }
    out[static_cast<ulong>(t) * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
}

// Elementwise FP32 residual add: out[i] = a[i] + b[i] (safe in-place).
// Grid: (count, 1, 1).
TENSA_KERNEL add_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = a[gid] + b[gid];
}

// Converts FP32 buffer to FP16.
// Grid: (count, 1, 1).
TENSA_KERNEL f32_to_f16(
    TENSA_GRID_PARAM,
    const float* src,
    ushort* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_f16(src[gid]);
}

// Converts FP16 buffer to FP32.
// Grid: (count, 1, 1).
TENSA_KERNEL f16_to_f32(
    TENSA_GRID_PARAM,
    const ushort* src,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f16_to_f32(src[gid]);
}

// Transposes EAR-VAE2 1D bottleneck FP32 [T, C, F] into 2D NHWC FP16 [T, F, C].
// Grid: (channels, freq_bins, time_len).
TENSA_KERNEL bottleneck_to_nhwc_f16(
    TENSA_GRID_PARAM,
    const float* src,
    ushort* dst,
    uint time_len,
    uint channels,
    uint freq_bins
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint f = gid.y;
    const uint t = gid.z;
    if (c >= channels || f >= freq_bins || t >= time_len) return;

    const ulong src_idx = (static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c))
        * static_cast<ulong>(freq_bins) + static_cast<ulong>(f);
    const ulong dst_idx = (static_cast<ulong>(t) * static_cast<ulong>(freq_bins) + static_cast<ulong>(f))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    dst[dst_idx] = f32_to_f16(src[src_idx]);
}

// 2D SnakeBeta activation in NHWC [T, F, C] (FP16 I/O, FP32 math, per-frequency alpha/inv_beta).
// Grid: (channels, freq_bins, time_len).
TENSA_KERNEL snake_beta_2d_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const float* alpha,
    const float* inv_beta,
    ushort* out,
    uint time_len,
    uint freq_bins,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint f = gid.y;
    const uint t = gid.z;
    if (c >= channels || f >= freq_bins || t >= time_len) return;

    const ulong idx = (static_cast<ulong>(t) * static_cast<ulong>(freq_bins) + static_cast<ulong>(f))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const float xv = f16_to_f32(x[idx]);
    const float s = sinf(xv * alpha[f]);
    out[idx] = f32_to_f16(fmaf(inv_beta[f], s * s, xv));
}

// Direct 2D convolution (stride=(1,1), NHWC [T, F, C_in] -> [T, F, C_out], FP16 I/O, FP32 acc).
// Grid: (c_out, freq_bins, time_len).
TENSA_KERNEL conv2d_direct_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* weight,
    const float* bias,
    ushort* out,
    uint time_len,
    uint freq_bins,
    uint c_in,
    uint c_out,
    uint k_t,
    uint k_f,
    uint pad_t,
    uint pad_f,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint of = gid.y;
    const uint ot = gid.z;
    if (co >= c_out || of >= freq_bins || ot >= time_len) return;

    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    const ulong w_co_base = static_cast<ulong>(co) * static_cast<ulong>(k_t)
        * static_cast<ulong>(k_f) * static_cast<ulong>(c_in);
    const bool vec4_ok = ((c_in & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 7u) == 0u);
    const uint vec_n = c_in >> 2u;

    for (uint kt = 0u; kt < k_t; ++kt) {
        int it = static_cast<int>(ot) + static_cast<int>(kt) - static_cast<int>(pad_t);
        if (it < 0 || static_cast<uint>(it) >= time_len) continue;
        for (uint kf = 0u; kf < k_f; ++kf) {
            int if_idx = static_cast<int>(of) + static_cast<int>(kf) - static_cast<int>(pad_f);
            if (if_idx < 0 || static_cast<uint>(if_idx) >= freq_bins) continue;

            const ulong x_base = (static_cast<ulong>(static_cast<uint>(it)) * static_cast<ulong>(freq_bins)
                + static_cast<ulong>(static_cast<uint>(if_idx))) * static_cast<ulong>(c_in);
            const ulong w_base = w_co_base + (static_cast<ulong>(kt) * static_cast<ulong>(k_f)
                + static_cast<ulong>(kf)) * static_cast<ulong>(c_in);
            if (vec4_ok) {
                const ushort* xp = x + x_base;
                const ushort* wp = weight + w_base;
                for (uint v = 0u; v < vec_n; ++v) {
                    acc += tensa_dot4(
                        ace_decoder_detail::f16x4_to_f32x4(xp + v * 4u),
                        ace_decoder_detail::f16x4_to_f32x4(wp + v * 4u)
                    );
                }
            } else {
                for (uint ci = 0u; ci < c_in; ++ci) {
                    acc = fmaf(f16_to_f32(x[x_base + ci]), f16_to_f32(weight[w_base + ci]), acc);
                }
            }
        }
    }

    const ulong o_idx = (static_cast<ulong>(ot) * static_cast<ulong>(freq_bins)
        + static_cast<ulong>(of)) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
    out[o_idx] = f32_to_f16(acc);
}

// Phase-grouped 2D transposed convolution (FP16 I/O, FP32 acc) with optional fused shortcut add.
// Grid: (c_out, out_f, out_t).
TENSA_KERNEL conv_transpose2d_phase_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* weight,
    const float* bias,
    const ushort* shortcut,
    ushort* out,
    uint in_t,
    uint in_f,
    uint c_in,
    uint c_out,
    uint k_t,
    uint k_f,
    uint stride_t,
    uint stride_f,
    uint pad_t,
    uint pad_f,
    uint has_bias,
    uint has_shortcut
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint of = gid.y;
    const uint ot = gid.z;
    const uint out_t = in_t * stride_t;
    const uint out_f = in_f * stride_f;
    if (co >= c_out || of >= out_f || ot >= out_t) return;

    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    const ulong w_co_base = static_cast<ulong>(co) * static_cast<ulong>(k_t)
        * static_cast<ulong>(k_f) * static_cast<ulong>(c_in);
    const bool vec4_ok = ((c_in & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 7u) == 0u);
    const uint vec_n = c_in >> 2u;

    const uint pt = (ot + pad_t) % stride_t;
    const uint pf = (of + pad_f) % stride_f;

    for (uint kt = pt; kt < k_t; kt += stride_t) {
        int num_t = static_cast<int>(ot) + static_cast<int>(pad_t) - static_cast<int>(kt);
        if (num_t < 0) continue;
        const uint it = static_cast<uint>(num_t) / stride_t;
        if (it >= in_t) continue;

        for (uint kf = pf; kf < k_f; kf += stride_f) {
            int num_f = static_cast<int>(of) + static_cast<int>(pad_f) - static_cast<int>(kf);
            if (num_f < 0) continue;
            const uint if_idx = static_cast<uint>(num_f) / stride_f;
            if (if_idx >= in_f) continue;

            const ulong x_base = (static_cast<ulong>(it) * static_cast<ulong>(in_f)
                + static_cast<ulong>(if_idx)) * static_cast<ulong>(c_in);
            const ulong w_base = w_co_base + (static_cast<ulong>(kt) * static_cast<ulong>(k_f)
                + static_cast<ulong>(kf)) * static_cast<ulong>(c_in);
            if (vec4_ok) {
                const ushort* xp = x + x_base;
                const ushort* wp = weight + w_base;
                for (uint v = 0u; v < vec_n; ++v) {
                    acc += tensa_dot4(
                        ace_decoder_detail::f16x4_to_f32x4(xp + v * 4u),
                        ace_decoder_detail::f16x4_to_f32x4(wp + v * 4u)
                    );
                }
            } else {
                for (uint ci = 0u; ci < c_in; ++ci) {
                    acc = fmaf(f16_to_f32(x[x_base + ci]), f16_to_f32(weight[w_base + ci]), acc);
                }
            }
        }
    }

    if (has_shortcut != 0u) {
        const uint st = ot / stride_t;
        const uint sf = of / stride_f;
        const ulong s_idx = (static_cast<ulong>(st) * static_cast<ulong>(in_f)
            + static_cast<ulong>(sf)) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
        acc += f16_to_f32(shortcut[s_idx]);
    }

    const ulong o_idx = (static_cast<ulong>(ot) * static_cast<ulong>(out_f)
        + static_cast<ulong>(of)) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
    out[o_idx] = f32_to_f16(acc);
}
