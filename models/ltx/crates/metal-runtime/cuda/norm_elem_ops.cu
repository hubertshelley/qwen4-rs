#include "common.cuh"

// ============================================================================
// LTX-2.5 Normalization, Fused AdaLN, Residual Gating, Activations, and SDE
// ============================================================================

/// Row-wise RMSNorm: `y[r, d] = x[r, d] * rsqrt(mean(x^2) + eps) * (has_weight ? w[d] : 1)`.
/// Grid: `(num_rows, 1, 1)` blocks, Block: `(256, 1, 1)`.
TENSA_KERNEL rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* y,
    uint dim,
    float eps,
    uint has_weight
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bf16_t* x_row = x + static_cast<ulong>(row) * static_cast<ulong>(dim);
    bf16_t* y_row = y + static_cast<ulong>(row) * static_cast<ulong>(dim);

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + d));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    __shared__ float sg_sums[8];
    if (lane == 0u) sg_sums[sgitg] = sum_sq;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256u) {
        float v = bf16_to_f32(__ldg(x_row + d)) * inv_rms;
        if (has_weight != 0u) v *= bf16_to_f32(__ldg(weight + d));
        y_row[d] = f32_to_bf16(v);
    }
}

/// Fused RMSNorm + AdaLN modulation: `y[r, d] = rmsnorm(x[r, d]) * (1 + scale[d]) + shift[d]`.
/// Grid: `(num_rows, 1, 1)` blocks, Block: `(256, 1, 1)`.
TENSA_KERNEL rmsnorm_adaln_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* scale,
    const bf16_t* shift,
    bf16_t* y,
    uint dim,
    float eps,
    uint per_row_mod
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bf16_t* x_row = x + static_cast<ulong>(row) * static_cast<ulong>(dim);
    bf16_t* y_row = y + static_cast<ulong>(row) * static_cast<ulong>(dim);
    const ulong mod_base = (per_row_mod != 0u)
        ? static_cast<ulong>(row) * static_cast<ulong>(dim)
        : 0ull;
    const bf16_t* sc = scale + mod_base;
    const bf16_t* sh = shift + mod_base;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + d));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    __shared__ float sg_sums[8];
    if (lane == 0u) sg_sums[sgitg] = sum_sq;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256u) {
        const float norm_v = bf16_to_f32(__ldg(x_row + d)) * inv_rms;
        const float out_v = fmaf(norm_v, 1.0f + bf16_to_f32(__ldg(sc + d)), bf16_to_f32(__ldg(sh + d)));
        y_row[d] = f32_to_bf16(out_v);
    }
}

/// Fused LayerNorm (zero-mean, elementwise_affine=False) + AdaLN modulation.
/// Grid: `(num_rows, 1, 1)` blocks, Block: `(256, 1, 1)`.
TENSA_KERNEL layernorm_adaln_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* scale,
    const bf16_t* shift,
    bf16_t* y,
    uint dim,
    float eps
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bf16_t* x_row = x + static_cast<ulong>(row) * static_cast<ulong>(dim);
    bf16_t* y_row = y + static_cast<ulong>(row) * static_cast<ulong>(dim);

    float sum = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        sum += bf16_to_f32(__ldg(x_row + d));
    }
    sum = simd_sum(sum);

    __shared__ float sg_sums[8];
    if (lane == 0u) sg_sums[sgitg] = sum;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = total / float(dim);
    }
    __syncthreads();
    const float mean = sg_sums[0];

    float var_sum = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        const float diff = bf16_to_f32(__ldg(x_row + d)) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    var_sum = simd_sum(var_sum);
    if (lane == 0u) sg_sums[sgitg] = var_sum;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(dim) + eps);
    }
    __syncthreads();
    const float inv_std = sg_sums[0];

    for (uint d = tid; d < dim; d += 256u) {
        const float norm_v = (bf16_to_f32(__ldg(x_row + d)) - mean) * inv_std;
        const float out_v =
            fmaf(norm_v, 1.0f + bf16_to_f32(__ldg(scale + d)), bf16_to_f32(__ldg(shift + d)));
        y_row[d] = f32_to_bf16(out_v);
    }
}

/// Pure affine AdaLN modulation without normalization: `y[r, d] = x[r, d] * (1 + scale[d]) + shift[d]`.
/// Grid: `(dim, num_rows, 1)` threads.
TENSA_KERNEL affine_mod_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* scale,
    const bf16_t* shift,
    bf16_t* y,
    uint num_rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    y[idx] = f32_to_bf16(fmaf(
        bf16_to_f32(x[idx]),
        1.0f + bf16_to_f32(scale[d]),
        bf16_to_f32(shift[d])
    ));
}

/// Broadcast row add in-place: `x[r, d] += vec[d]`.
TENSA_KERNEL add_broadcast_row_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const bf16_t* vec,
    uint num_rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(vec[d]));
}

/// Fused gated residual connection: `out[r, d] = x[r, d] + gate * y[r, d]`.
TENSA_KERNEL residual_gate_add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* y,
    const bf16_t* gate,
    bf16_t* out,
    uint num_rows,
    uint dim,
    uint per_row_gate
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    const ulong g_idx = (per_row_gate != 0u) ? idx : static_cast<ulong>(d);
    out[idx] = f32_to_bf16(fmaf(bf16_to_f32(gate[g_idx]), bf16_to_f32(y[idx]), bf16_to_f32(x[idx])));
}

/// Approximate GELU (tanh approximation matching PyTorch `gelu-approximate`).
TENSA_KERNEL gelu_approx_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    const float v = bf16_to_f32(x[gid]);
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float inner = fminf(fmaxf(SQRT_2_OVER_PI * (v + 0.044715f * v * v * v), -15.0f), 15.0f);
    y[gid] = f32_to_bf16(0.5f * v * (1.0f + tanhf(inner)));
}

/// Fused GeGLU (`Gemma 4` MLP): `out[i] = gelu_approx(gate[i]) * up[i]`.
TENSA_KERNEL geglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    const float g = bf16_to_f32(gate[gid]);
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float inner = fminf(fmaxf(SQRT_2_OVER_PI * (g + 0.044715f * g * g * g), -15.0f), 15.0f);
    const float act = 0.5f * g * (1.0f + tanhf(inner));
    out[gid] = f32_to_bf16(act * bf16_to_f32(up[gid]));
}

/// Embedding table lookup with scaling (`out[t, d] = table[token_ids[t], d] * scale`).
TENSA_KERNEL embed_lookup_bf16(
    TENSA_GRID_PARAM,
    const uint* token_ids,
    const bf16_t* table,
    bf16_t* out,
    uint seq_len,
    uint dim,
    uint vocab_size,
    float scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= dim || t >= seq_len) return;
    const uint tok = token_ids[t];
    const float v = (tok < vocab_size)
        ? bf16_to_f32(table[static_cast<ulong>(tok) * static_cast<ulong>(dim) + static_cast<ulong>(d)]) * scale
        : 0.0f;
    out[static_cast<ulong>(t) * static_cast<ulong>(dim) + static_cast<ulong>(d)] = f32_to_bf16(v);
}

/// Scalar multiply: `out[i] = x[i] * scalar`.
TENSA_KERNEL scale_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* out,
    uint n,
    float scalar
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    out[gid] = f32_to_bf16(bf16_to_f32(x[gid]) * scalar);
}

/// LTX-2.5 Gated Attention modulation: `x[l, h, d] *= 2.0 * sigmoid(gate_logits[l, h])`.
TENSA_KERNEL apply_attn_gate_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const bf16_t* gate_logits,
    uint seq_len,
    uint num_heads,
    uint head_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint h = gid.y;
    const uint l = gid.z;
    if (d >= head_dim || h >= num_heads || l >= seq_len) return;
    const float g = bf16_to_f32(gate_logits[static_cast<ulong>(l) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)]);
    const float mult = 2.0f / (1.0f + expf(-g));
    const ulong idx = (static_cast<ulong>(l) * static_cast<ulong>(num_heads) + static_cast<ulong>(h))
        * static_cast<ulong>(head_dim) + static_cast<ulong>(d);
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) * mult);
}

/// FeatureExtractorV2 scatter: RMSNorms per token, zeros masked rows, scatters to `[seq_len, dim * num_layers]`.
/// Grid: `(seq_len, 1, 1)` blocks, Block: `(256, 1, 1)`.
TENSA_KERNEL scatter_layer_rms_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* mask,
    bf16_t* out,
    uint dim,
    uint num_layers,
    uint layer_idx,
    float eps
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint valid = mask[row];
    const bf16_t* x_row = x + static_cast<ulong>(row) * static_cast<ulong>(dim);
    const ulong out_row_base = static_cast<ulong>(row) * static_cast<ulong>(dim) * static_cast<ulong>(num_layers);

    if (valid == 0u) {
        for (uint d = tid; d < dim; d += 256u) {
            out[out_row_base + static_cast<ulong>(d) * static_cast<ulong>(num_layers) + static_cast<ulong>(layer_idx)] =
                f32_to_bf16(0.0f);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + d));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    __shared__ float sg_sums[8];
    if (lane == 0u) sg_sums[sgitg] = sum_sq;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + d)) * inv_rms;
        out[out_row_base + static_cast<ulong>(d) * static_cast<ulong>(num_layers) + static_cast<ulong>(layer_idx)] =
            f32_to_bf16(v);
    }
}

/// FP32 Flow-Matching / Ancestral Euler SDE latent step.
TENSA_KERNEL ancestral_euler_step_f32(
    TENSA_GRID_PARAM,
    const float* sample,
    const float* velocity,
    const float* noise,
    float* out,
    uint n,
    float dt,
    float noise_coeff
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    float val = fmaf(dt, velocity[gid], sample[gid]);
    if (noise_coeff != 0.0f) {
        val = fmaf(noise_coeff, noise[gid], val);
    }
    out[gid] = val;
}
