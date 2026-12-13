#include <metal_stdlib>
using namespace metal;

// ============================================================================
// EAR-VAE2 SpecDecoder Metal Kernels (`clade:DES-438`, `clade:RES-186` §5):
// - 1D Bottleneck (FP32): SnakeBeta1d + pointwise Conv1d
// - 2D Spectrogram Upsampler (FP16 weights/acts, FP32 accumulate, NHWC [T, F, C]):
//   per-frequency SnakeBeta2d, direct Conv2d (1x1/3x3/7x7), and phase-grouped
//   stride-1 ConvTranspose2d with fused nearest-upsample shortcut add.
// ============================================================================

/// 1D SnakeBeta activation in FP32: `out[t, c] = x + inv_beta[c] * sin(x * alpha[c])^2`.
/// Safe in-place (`x == out`).
/// Grid: `(channels, seq_len, 1)`.
kernel void snake_beta_1d_f32(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= seq_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    float xv = x[idx];
    float s = sin(xv * alpha[c]);
    out[idx] = fma(inv_beta[c], s * s, xv);
}

/// 1D pointwise Conv1d (`k = 1`, FP32): `out[t, c_out] = dot(x[t, :], w[c_out, :]) + bias[c_out]`.
/// Grid: `(c_out, seq_len, 1)`.
kernel void conv1d_k1_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint t = gid.y;
    if (co >= c_out || t >= seq_len) return;

    device const float* x_row = x + (ulong)t * (ulong)c_in;
    device const float* w_row = weight + (ulong)co * (ulong)c_in;
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    uint ci = 0u;
    if ((c_in & 3u) == 0u) {
        float4 acc4 = float4(0.0f);
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        device const float4* w4 = reinterpret_cast<device const float4*>(w_row);
        uint vec_n = c_in >> 2u;
        for (uint v = 0u; v < vec_n; ++v) {
            acc4 = fma(x4[v], w4[v], acc4);
        }
        acc += (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (; ci < c_in; ++ci) {
            acc = fma(x_row[ci], w_row[ci], acc);
        }
    }
    out[(ulong)t * (ulong)c_out + (ulong)co] = acc;
}

/// Elementwise FP32 residual add: `out[i] = a[i] + b[i]` (safe in-place).
/// Grid: `(count, 1, 1)`.
kernel void add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = a[gid] + b[gid];
}

/// Converts FP32 buffer to FP16 (`half`).
/// Grid: `(count, 1, 1)`.
kernel void f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = half(src[gid]);
}

/// Converts FP16 (`half`) buffer to FP32.
/// Grid: `(count, 1, 1)`.
kernel void f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = float(src[gid]);
}

/// Transposes EAR-VAE2 1D bottleneck FP32 output `[T, C * F]` (ordered `[T, C, F]`) into 2D NHWC
/// FP16 `[T, F, C]` (`clade:RES-186` §5.1, `audio_decoder_model.py:286`).
/// Grid: `(channels, freq_bins, time_len)`.
kernel void bottleneck_to_nhwc_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& time_len [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& freq_bins [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint f = gid.y;
    uint t = gid.z;
    if (c >= channels || f >= freq_bins || t >= time_len) return;

    ulong src_idx = ((ulong)t * (ulong)channels + (ulong)c) * (ulong)freq_bins + (ulong)f;
    ulong dst_idx = ((ulong)t * (ulong)freq_bins + (ulong)f) * (ulong)channels + (ulong)c;
    dst[dst_idx] = half(src[src_idx]);
}

/// 2D SnakeBeta activation in NHWC `[T, F, C]` (FP16 I/O, FP32 math).
/// Per `clade:RES-186` §5.1, `alpha[F]` and `inv_beta[F]` are per-frequency-bin (shared across `C`).
/// Safe in-place (`x == out`).
/// Grid: `(channels, freq_bins, time_len)`.
kernel void snake_beta_2d_f16(
    device const half* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& time_len [[buffer(4)]],
    constant uint& freq_bins [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint f = gid.y;
    uint t = gid.z;
    if (c >= channels || f >= freq_bins || t >= time_len) return;

    ulong idx = ((ulong)t * (ulong)freq_bins + (ulong)f) * (ulong)channels + (ulong)c;
    float xv = float(x[idx]);
    float s = sin(xv * alpha[f]);
    out[idx] = half(fma(inv_beta[f], s * s, xv));
}

/// Direct 2D convolution (`stride = (1, 1)`, NHWC `[T, F, C_in]` -> `[T, F, C_out]`, FP16 I/O,
/// FP32 accumulate). Weight layout matches native safetensors `[C_out, K_t, K_f, C_in]`.
/// Grid: `(c_out, freq_bins, time_len)`.
kernel void conv2d_direct_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& time_len [[buffer(4)]],
    constant uint& freq_bins [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& c_out [[buffer(7)]],
    constant uint& k_t [[buffer(8)]],
    constant uint& k_f [[buffer(9)]],
    constant uint& pad_t [[buffer(10)]],
    constant uint& pad_f [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint of = gid.y;
    uint ot = gid.z;
    if (co >= c_out || of >= freq_bins || ot >= time_len) return;

    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    ulong w_co_base = (ulong)co * (ulong)k_t * (ulong)k_f * (ulong)c_in;
    bool vec4_ok = ((c_in & 3u) == 0u);
    uint vec_n = c_in >> 2u;
    float4 acc4 = float4(0.0f);

    for (uint kt = 0u; kt < k_t; ++kt) {
        int it = int(ot) + int(kt) - int(pad_t);
        if (it < 0 || uint(it) >= time_len) continue;
        for (uint kf = 0u; kf < k_f; ++kf) {
            int if_idx = int(of) + int(kf) - int(pad_f);
            if (if_idx < 0 || uint(if_idx) >= freq_bins) continue;

            ulong x_base = ((ulong)uint(it) * (ulong)freq_bins + (ulong)uint(if_idx)) * (ulong)c_in;
            ulong w_base = w_co_base + ((ulong)kt * (ulong)k_f + (ulong)kf) * (ulong)c_in;
            if (vec4_ok) {
                device const half4* x4 = reinterpret_cast<device const half4*>(x + x_base);
                device const half4* w4 = reinterpret_cast<device const half4*>(weight + w_base);
                for (uint v = 0u; v < vec_n; ++v) {
                    acc4 = fma(float4(x4[v]), float4(w4[v]), acc4);
                }
            } else {
                for (uint ci = 0u; ci < c_in; ++ci) {
                    acc = fma(float(x[x_base + ci]), float(weight[w_base + ci]), acc);
                }
            }
        }
    }
    if (vec4_ok) {
        acc += (acc4.x + acc4.y) + (acc4.z + acc4.w);
    }

    ulong o_idx = ((ulong)ot * (ulong)freq_bins + (ulong)of) * (ulong)c_out + (ulong)co;
    out[o_idx] = half(acc);
}

/// Phase-grouped 2D transposed convolution (`ConvTranspose2d`, zero wasted zero-insertion
/// multiplies, FP16 I/O, FP32 accumulate) with optional fused nearest-neighbor shortcut add.
///
/// Input: `x[in_t, in_f, c_in]`, weight: `[c_out, k_t, k_f, c_in]` (native MLX/safetensors NHWC),
/// Output: `out[out_t, out_f, c_out]` where `out_t = in_t * stride_t`, `out_f = in_f * stride_f`.
/// For each `(ot, of)`, only kernel taps `(kt, kf)` matching phase `(ot + pad_t) % stride_t` and
/// `(of + pad_f) % stride_f` are visited (`kt += stride_t`, `kf += stride_f`).
/// Grid: `(c_out, out_f, out_t)`.
kernel void conv_transpose2d_phase_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* shortcut [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint& in_t [[buffer(5)]],
    constant uint& in_f [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& k_t [[buffer(9)]],
    constant uint& k_f [[buffer(10)]],
    constant uint& stride_t [[buffer(11)]],
    constant uint& stride_f [[buffer(12)]],
    constant uint& pad_t [[buffer(13)]],
    constant uint& pad_f [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    constant uint& has_shortcut [[buffer(16)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint of = gid.y;
    uint ot = gid.z;
    uint out_t = in_t * stride_t;
    uint out_f = in_f * stride_f;
    if (co >= c_out || of >= out_f || ot >= out_t) return;

    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    ulong w_co_base = (ulong)co * (ulong)k_t * (ulong)k_f * (ulong)c_in;
    bool vec4_ok = ((c_in & 3u) == 0u);
    uint vec_n = c_in >> 2u;
    float4 acc4 = float4(0.0f);

    // Exact phase taps: `ot + pad_t = it * stride_t + kt` => `kt ≡ (ot + pad_t) mod stride_t`.
    uint pt = (ot + pad_t) % stride_t;
    uint pf = (of + pad_f) % stride_f;

    for (uint kt = pt; kt < k_t; kt += stride_t) {
        int num_t = int(ot) + int(pad_t) - int(kt);
        if (num_t < 0) continue;
        uint it = uint(num_t) / stride_t;
        if (it >= in_t) continue;

        for (uint kf = pf; kf < k_f; kf += stride_f) {
            int num_f = int(of) + int(pad_f) - int(kf);
            if (num_f < 0) continue;
            uint if_idx = uint(num_f) / stride_f;
            if (if_idx >= in_f) continue;

            ulong x_base = ((ulong)it * (ulong)in_f + (ulong)if_idx) * (ulong)c_in;
            ulong w_base = w_co_base + ((ulong)kt * (ulong)k_f + (ulong)kf) * (ulong)c_in;
            if (vec4_ok) {
                device const half4* x4 = reinterpret_cast<device const half4*>(x + x_base);
                device const half4* w4 = reinterpret_cast<device const half4*>(weight + w_base);
                for (uint v = 0u; v < vec_n; ++v) {
                    acc4 = fma(float4(x4[v]), float4(w4[v]), acc4);
                }
            } else {
                for (uint ci = 0u; ci < c_in; ++ci) {
                    acc = fma(float(x[x_base + ci]), float(weight[w_base + ci]), acc);
                }
            }
        }
    }
    if (vec4_ok) {
        acc += (acc4.x + acc4.y) + (acc4.z + acc4.w);
    }

    if (has_shortcut != 0u) {
        uint st = ot / stride_t;
        uint sf = of / stride_f;
        ulong s_idx = ((ulong)st * (ulong)in_f + (ulong)sf) * (ulong)c_out + (ulong)co;
        acc += float(shortcut[s_idx]);
    }

    ulong o_idx = ((ulong)ot * (ulong)out_f + (ulong)of) * (ulong)c_out + (ulong)co;
    out[o_idx] = half(acc);
}
