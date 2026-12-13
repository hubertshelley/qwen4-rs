//! Safe, bounds-validated FP32 dense, 8-bit affine quantized, normalization, activation,
//! elementwise, `RoPE`, and attention Metal compute dispatchers (`MetalOps`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    reason = "Metal shader `uint` dimensions and tensor axes"
)]

use tensa_ops::SharedF32Ops;

use crate::{
    MetalError,
    context::{BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext},
    loader::{AnyLinearF32, LinearWeightF32, QuantizedLinearF32},
};

/// Unary FP32 activation selector matching `unary_act_f32` in `dense_ops.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum UnaryAct {
    /// Exact error-function GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluExact = 0,
    /// GPT-2 tanh-approximate GELU.
    GeluApprox = 1,
    /// `SiLU` / Swish: `x * sigmoid(x)`.
    Silu = 2,
    /// Mish: `x * tanh(softplus(x))`.
    Mish = 3,
    /// `ReLU`: `max(x, 0)`.
    Relu = 4,
    /// Logistic sigmoid.
    Sigmoid = 5,
    /// Hyperbolic tangent.
    Tanh = 6,
    /// Vocos `safe_log`: `ln(max(x, 1e-5))`.
    SafeLog = 7,
}

/// Gated split activation selector matching `gated_split_f32` in `dense_ops.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GatedSplitMode {
    /// `a * sigmoid(b)`.
    GluSigmoid = 0,
    /// `a * gelu_exact(b)`.
    GeGlu = 1,
    /// `tanh(a) * sigmoid(b)`.
    WaveNet = 2,
    /// `silu(a) * b`.
    SwiGlu = 3,
}

/// Binary elementwise FP32 operation matching `binary_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BinaryOp {
    /// `a + b`.
    Add = 0,
    /// `a - b`.
    Sub = 1,
    /// `a * b`.
    Mul = 2,
    /// `a + alpha * b`.
    AddScaled = 3,
}

/// Precompiled FP32 compute pipelines for TTS and general Transformer workloads.
pub struct MetalOps {
    shared: SharedF32Ops,
    groupnorm1_f32: ComputePipeline,
    eval_batchnorm_f32: ComputePipeline,
    l2_norm_f32: ComputePipeline,
    unary_act_f32: ComputePipeline,
    gated_split_f32: ComputePipeline,
    clip_f32: ComputePipeline,
    binary_f32: ComputePipeline,
    affine_scalar_f32: ComputePipeline,
    broadcast_col_f32: ComputePipeline,
    broadcast_row_mul_f32: ComputePipeline,
    adaln_modulate_f32: ComputePipeline,
    gated_residual_f32: ComputePipeline,
    embedding_gather_f32: ComputePipeline,
    concat_last_dim_f32: ComputePipeline,
    slice_last_dim_f32: ComputePipeline,
    repeat_2x_f32: ComputePipeline,
    transpose_2d_f32: ComputePipeline,
    cfm_cfg_euler_step_f32: ComputePipeline,
    argmax_f32: ComputePipeline,
    copy_f32: ComputePipeline,
    rope_traditional_f32: ComputePipeline,
    kv_cache_write_f32: ComputePipeline,
    sdpa_causal_kv_f32: ComputePipeline,
    gpt_head_attn_weights_f32: ComputePipeline,
    sdpa_full_f32: ComputePipeline,
    sdpa_full_d64_f32: ComputePipeline,
    rel_key_attn_f32: ComputePipeline,
    rel_pos_attn_f32: ComputePipeline,
    dummy_buf: MetalBuffer,
}

impl std::fmt::Debug for MetalOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalOps")
            .field("nax_enabled", &self.shared.f32_gemm_nax().is_some())
            .finish_non_exhaustive()
    }
}

impl MetalOps {
    /// Compiles and caches all FP32 compute pipelines from `ctx` and shared [`SharedF32Ops`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if any kernel is missing or pipeline compilation fails.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let shared = SharedF32Ops::for_runtime(ctx)?;
        Ok(Self {
            shared,
            groupnorm1_f32: ctx.pipeline("groupnorm1_f32")?,
            eval_batchnorm_f32: ctx.pipeline("eval_batchnorm_f32")?,
            l2_norm_f32: ctx.pipeline("l2_norm_f32")?,
            unary_act_f32: ctx.pipeline("unary_act_f32")?,
            gated_split_f32: ctx.pipeline("gated_split_f32")?,
            clip_f32: ctx.pipeline("clip_f32")?,
            binary_f32: ctx.pipeline("binary_f32")?,
            affine_scalar_f32: ctx.pipeline("affine_scalar_f32")?,
            broadcast_col_f32: ctx.pipeline("broadcast_col_f32")?,
            broadcast_row_mul_f32: ctx.pipeline("broadcast_row_mul_f32")?,
            adaln_modulate_f32: ctx.pipeline("adaln_modulate_f32")?,
            gated_residual_f32: ctx.pipeline("gated_residual_f32")?,
            embedding_gather_f32: ctx.pipeline("embedding_gather_f32")?,
            concat_last_dim_f32: ctx.pipeline("concat_last_dim_f32")?,
            slice_last_dim_f32: ctx.pipeline("slice_last_dim_f32")?,
            repeat_2x_f32: ctx.pipeline("repeat_2x_f32")?,
            transpose_2d_f32: ctx.pipeline("transpose_2d_f32")?,
            cfm_cfg_euler_step_f32: ctx.pipeline("cfm_cfg_euler_step_f32")?,
            argmax_f32: ctx.pipeline("argmax_f32")?,
            copy_f32: ctx.pipeline("copy_f32")?,
            rope_traditional_f32: ctx.pipeline("rope_traditional_f32")?,
            kv_cache_write_f32: ctx.pipeline("kv_cache_write_f32")?,
            sdpa_causal_kv_f32: ctx.pipeline("sdpa_causal_kv_f32")?,
            gpt_head_attn_weights_f32: ctx.pipeline("gpt_head_attn_weights_f32")?,
            sdpa_full_f32: ctx.pipeline("sdpa_full_f32")?,
            sdpa_full_d64_f32: ctx.pipeline("sdpa_full_d64_f32")?,
            rel_key_attn_f32: ctx.pipeline("rel_key_attn_f32")?,
            rel_pos_attn_f32: ctx.pipeline("rel_pos_attn_f32")?,
            dummy_buf: ctx.alloc_buffer(64)?,
        })
    }

    /// Encodes a dense or 8-bit quantized linear projection `Y[m, N] = X[m, K] @ W^T + bias`.
    pub fn linear_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &AnyLinearF32,
        y: BufferSlice<'_>,
        m: usize,
    ) {
        match w {
            AnyLinearF32::Dense(dense) => self.dense_linear_f32(batch, x, dense, y, m),
            AnyLinearF32::Quantized(quant) => self.quantized_linear_f32(batch, x, quant, y, m),
        }
    }

    /// Encodes a dense FP32 linear projection `Y[m, N] = X[m, K] @ W[N, K]^T + bias`.
    pub fn dense_linear_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &LinearWeightF32,
        y: BufferSlice<'_>,
        m: usize,
    ) {
        self.matmul_f32(
            batch,
            x,
            w.weight.as_slice(),
            w.bias.as_ref().map(MetalBuffer::as_slice),
            y,
            m,
            w.in_features,
            w.out_features,
        );
    }

    /// Encodes raw FP32 `Y[m, n] = X[m, k] @ W[n, k]^T + optional bias[n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if m == 0 || k == 0 || n == 0 {
            return;
        }
        let bias_slice = bias.unwrap_or_else(|| self.dummy_buf.as_slice());
        let has_bias: u32 = u32::from(bias.is_some());

        if m == 1 {
            batch.set_pipeline(self.shared.f32_gemv());
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &(k as u32));
            batch.set_bytes(5, &(n as u32));
            batch.set_bytes(6, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        } else {
            #[cfg(feature = "cuda")]
            let (pso, tile) = if let Some(nax) = self.shared.f32_gemm_nax()
                && m >= 32
                && n >= 32
            {
                (nax, 64usize)
            } else {
                (self.shared.f32_gemm(), 32usize)
            };
            #[cfg(not(feature = "cuda"))]
            let (pso, tile) = if let Some(nax) = self.shared.f32_gemm_nax()
                && m >= 32
                && n >= 32
                && k.is_multiple_of(32)
            {
                (nax, 32usize)
            } else {
                (self.shared.f32_gemm(), 32usize)
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &(m as u32));
            batch.set_bytes(5, &(k as u32));
            batch.set_bytes(6, &(n as u32));
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(tile), m.div_ceil(tile), 1), (128, 1, 1));
        }
    }

    /// Encodes an 8-bit MLX affine quantized linear projection in FP32.
    pub fn quantized_linear_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &QuantizedLinearF32,
        y: BufferSlice<'_>,
        m: usize,
    ) {
        self.qmatmul_f32(
            batch,
            x,
            w.wq.as_slice(),
            w.scales.as_slice(),
            w.zeros.as_slice(),
            w.bias.as_ref().map(MetalBuffer::as_slice),
            y,
            m,
            w.in_features,
            w.out_features,
            w.group_size,
        );
    }

    /// Encodes an 8-bit MLX affine quantized matmul in FP32 directly from [`BufferSlice`] views.
    #[allow(clippy::too_many_arguments)]
    pub fn qmatmul_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        wq: BufferSlice<'_>,
        scales: BufferSlice<'_>,
        zeros: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
    ) {
        if m == 0 || k == 0 || n == 0 {
            return;
        }
        let bias_slice = bias.unwrap_or_else(|| self.dummy_buf.as_slice());
        let has_bias: u32 = u32::from(bias.is_some());

        if m == 1 {
            #[cfg(feature = "cuda")]
            let rows_per_tg = 8usize;
            #[cfg(not(feature = "cuda"))]
            let rows_per_tg = 16usize;
            batch.set_pipeline(self.shared.qmv_affine_8b_f32());
            batch.set_slice(0, x);
            batch.set_slice(1, wq);
            batch.set_slice(2, scales);
            batch.set_slice(3, zeros);
            batch.set_slice(4, bias_slice);
            batch.set_slice(5, y);
            batch.set_bytes(6, &(k as u32));
            batch.set_bytes(7, &(n as u32));
            batch.set_bytes(8, &(group_size as u32));
            batch.set_bytes(9, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(rows_per_tg), 1, 1), (128, 1, 1));
        } else {
            batch.set_pipeline(self.shared.qmm_affine_8b_f32());
            batch.set_slice(0, x);
            batch.set_slice(1, wq);
            batch.set_slice(2, scales);
            batch.set_slice(3, zeros);
            batch.set_slice(4, bias_slice);
            batch.set_slice(5, y);
            batch.set_bytes(6, &(m as u32));
            batch.set_bytes(7, &(k as u32));
            batch.set_bytes(8, &(n as u32));
            batch.set_bytes(9, &(group_size as u32));
            batch.set_bytes(10, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
        }
    }

    /// Row-wise FP32 `LayerNorm` over `[rows, cols]` with optional `(weight, bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: Option<BufferSlice<'_>>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let has_affine = u32::from(weight.is_some() && bias.is_some());
        batch.set_pipeline(self.shared.layernorm_f32());
        batch.set_slice(0, x);
        batch.set_slice(1, weight.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(2, bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(3, y);
        batch.set_bytes(4, &(rows as u32));
        batch.set_bytes(5, &(cols as u32));
        batch.set_bytes(6, &eps);
        batch.set_bytes(7, &has_affine);
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// Row-wise FP32 `RMSNorm` over `[rows, cols]` with optional `weight`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let has_weight = u32::from(weight.is_some());
        batch.set_pipeline(self.shared.rmsnorm_f32());
        batch.set_slice(0, x);
        batch.set_slice(1, weight.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(2, y);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(cols as u32));
        batch.set_bytes(5, &eps);
        batch.set_bytes(6, &has_weight);
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// `PyTorch` `GroupNorm(1, C, eps)` over `[batch, time, channels]` with optional fused Mish.
    #[allow(clippy::too_many_arguments)]
    pub fn groupnorm1_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        bias: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
        eps: f32,
        apply_mish: bool,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        let mish_flag = u32::from(apply_mish);
        batch.set_pipeline(&self.groupnorm1_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(time as u32));
        batch.set_bytes(6, &(channels as u32));
        batch.set_bytes(7, &eps);
        batch.set_bytes(8, &mish_flag);
        batch.dispatch_threadgroups((b, 1, 1), (256, 1, 1));
    }

    /// Pre-folded Eval `BatchNorm` over `[rows, channels]` with optional fused `ReLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batchnorm_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        channels: usize,
        apply_relu: bool,
    ) {
        if rows == 0 || channels == 0 {
            return;
        }
        let relu_flag = u32::from(apply_relu);
        batch.set_pipeline(&self.eval_batchnorm_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, scale);
        batch.set_slice(2, shift);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(rows as u32));
        batch.set_bytes(5, &(channels as u32));
        batch.set_bytes(6, &relu_flag);
        batch.dispatch_threads((channels, rows, 1), (channels.min(32), rows.min(8), 1));
    }

    /// Row-wise L2 normalization over `[rows, cols]`.
    pub fn l2_norm_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.l2_norm_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(cols as u32));
        batch.set_bytes(4, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// Applies an elementwise unary activation over `count` FP32 elements.
    pub fn unary_act_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        count: usize,
        act: UnaryAct,
    ) {
        if count == 0 {
            return;
        }
        let mode = act as u32;
        batch.set_pipeline(&self.unary_act_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &(count as u32));
        batch.set_bytes(3, &mode);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Applies gated split activation on `[rows, 2 * dim] -> [rows, dim]`.
    pub fn gated_split_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        mode: GatedSplitMode,
    ) {
        if rows == 0 || dim == 0 {
            return;
        }
        let m = mode as u32;
        batch.set_pipeline(&self.gated_split_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(dim as u32));
        batch.set_bytes(4, &m);
        batch.dispatch_threads((dim, rows, 1), (dim.min(32), rows.min(8), 1));
    }

    /// Split-buffer `SwiGLU`: `y[i] = silu(gate[i]) * up[i]`.
    pub fn swiglu_f32(
        &self,
        batch: &CommandBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        y: BufferSlice<'_>,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(self.shared.swiglu_f32());
        batch.set_slice(0, gate);
        batch.set_slice(1, up);
        batch.set_slice(2, y);
        batch.set_bytes(3, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Clips `count` FP32 elements to `[lo, hi]`.
    pub fn clip_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        count: usize,
        lo: f32,
        hi: f32,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.clip_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &(count as u32));
        batch.set_bytes(3, &lo);
        batch.set_bytes(4, &hi);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Elementwise binary FP32 op (`Add`, `Sub`, `Mul`, `AddScaled`).
    #[allow(clippy::too_many_arguments)]
    pub fn binary_f32(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
        op: BinaryOp,
        alpha: f32,
    ) {
        if count == 0 {
            return;
        }
        let mode = op as u32;
        batch.set_pipeline(&self.binary_f32);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(count as u32));
        batch.set_bytes(4, &mode);
        batch.set_bytes(5, &alpha);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Affine scalar transform `dst[i] = x[i] * scale + bias`.
    pub fn affine_scalar_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
        scale: f32,
        bias: f32,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.affine_scalar_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(count as u32));
        batch.set_bytes(3, &scale);
        batch.set_bytes(4, &bias);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Broadcasts `v[cols]` across every row of `x[rows, cols]` (`is_mul=false` adds, `true`
    /// multiplies).
    #[allow(clippy::too_many_arguments)]
    pub fn broadcast_col_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        v: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        is_mul: bool,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let mode = u32::from(is_mul);
        batch.set_pipeline(&self.broadcast_col_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, v);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(cols as u32));
        batch.set_bytes(5, &mode);
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// Multiplies each row `r` of `x[rows, cols]` by scalar `mask[r]`.
    pub fn broadcast_row_mul_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        mask: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.broadcast_row_mul_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, mask);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(cols as u32));
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// `AdaLN` modulation for `[batch, time, channels]`: `x * (1 + scale) + shift`.
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.adaln_modulate_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, scale);
        batch.set_slice(2, shift);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(time as u32));
        batch.set_bytes(6, &(channels as u32));
        batch.dispatch_threads((channels, time, b), (channels.min(32), time.min(8), 1));
    }

    /// Gated residual for `[batch, time, channels]`: `residual + gate * x`.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_residual_f32(
        &self,
        batch: &CommandBatch,
        residual: BufferSlice<'_>,
        x: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.gated_residual_f32);
        batch.set_slice(0, residual);
        batch.set_slice(1, x);
        batch.set_slice(2, gate);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(time as u32));
        batch.set_bytes(6, &(channels as u32));
        batch.dispatch_threads((channels, time, b), (channels.min(32), time.min(8), 1));
    }

    /// Gathers rows from `table[vocab_size, dim]` using `ids[count]` (`i32`).
    #[allow(clippy::too_many_arguments)]
    pub fn embedding_gather_f32(
        &self,
        batch: &CommandBatch,
        table: BufferSlice<'_>,
        ids: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
        dim: usize,
        vocab_size: usize,
    ) {
        if count == 0 || dim == 0 {
            return;
        }
        batch.set_pipeline(&self.embedding_gather_f32);
        batch.set_slice(0, table);
        batch.set_slice(1, ids);
        batch.set_slice(2, out);
        batch.set_bytes(3, &(count as u32));
        batch.set_bytes(4, &(dim as u32));
        batch.set_bytes(5, &(vocab_size as u32));
        batch.dispatch_threads((dim, count, 1), (dim.min(32), count.min(8), 1));
    }

    /// Concatenates `a[rows, ca]` and `b[rows, cb]` into `dst[rows, ca + cb]`.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_last_dim_f32(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        ca: usize,
        cb: usize,
    ) {
        let total = ca + cb;
        if rows == 0 || total == 0 {
            return;
        }
        batch.set_pipeline(&self.concat_last_dim_f32);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(ca as u32));
        batch.set_bytes(5, &(cb as u32));
        batch.dispatch_threads((total, rows, 1), (total.min(32), rows.min(8), 1));
    }

    /// Extracts `src[rows, c_in][:, col_start..col_start + c_out]` into `dst[rows, c_out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_last_dim_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        c_in: usize,
        col_start: usize,
        c_out: usize,
    ) {
        if rows == 0 || c_out == 0 {
            return;
        }
        batch.set_pipeline(&self.slice_last_dim_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(c_in as u32));
        batch.set_bytes(4, &(col_start as u32));
        batch.set_bytes(5, &(c_out as u32));
        batch.dispatch_threads((c_out, rows, 1), (c_out.min(32), rows.min(8), 1));
    }

    /// Repeats `[rows, cols]` 2x (interleaved per row if `interleave=true`, stacked if `false`).
    pub fn repeat_2x_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        interleave: bool,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let flag = u32::from(interleave);
        batch.set_pipeline(&self.repeat_2x_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(cols as u32));
        batch.set_bytes(4, &flag);
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// 2D transpose `[rows, cols] -> [cols, rows]`.
    pub fn transpose_2d_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.transpose_2d_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(cols as u32));
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// In-place CFM CFG Euler step: `x += dt * ((1 + cfg_rate) * v_cond - cfg_rate * v_uncond)`.
    #[allow(clippy::too_many_arguments)]
    pub fn cfm_cfg_euler_step_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        v_cond: BufferSlice<'_>,
        v_uncond: BufferSlice<'_>,
        count: usize,
        dt: f32,
        cfg_rate: f32,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.cfm_cfg_euler_step_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, v_cond);
        batch.set_slice(2, v_uncond);
        batch.set_bytes(3, &(count as u32));
        batch.set_bytes(4, &dt);
        batch.set_bytes(5, &cfg_rate);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Row-wise argmax over `[rows, cols]` writing `u32` indices into `out_idx[rows]`.
    pub fn argmax_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        out_idx: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.argmax_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, out_idx);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(cols as u32));
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// Copies `count` FP32 elements from `src` to `dst`.
    pub fn copy_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.copy_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Applies traditional interleaved-pair `RoPE` in-place to `x[b, seq_len, num_heads,
    /// head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_traditional_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        cos_table: BufferSlice<'_>,
        sin_table: BufferSlice<'_>,
        b: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
    ) {
        if b == 0 || seq_len == 0 || num_heads == 0 || head_dim < 2 {
            return;
        }
        let half_d = head_dim / 2;
        batch.set_pipeline(&self.rope_traditional_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, cos_table);
        batch.set_slice(2, sin_table);
        batch.set_bytes(3, &(seq_len as u32));
        batch.set_bytes(4, &(num_heads as u32));
        batch.set_bytes(5, &(head_dim as u32));
        batch.set_bytes(6, &(pos_offset as u32));
        batch.dispatch_threads(
            (half_d, num_heads, b * seq_len),
            (half_d.min(32), num_heads.min(8), 1),
        );
    }

    /// Writes `seq_len` steps of `K/V[seq_len, kv_stride]` into `k_cache/v_cache` at `pos_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write_f32(
        &self,
        batch: &CommandBatch,
        k_in: BufferSlice<'_>,
        v_in: BufferSlice<'_>,
        k_cache: BufferSlice<'_>,
        v_cache: BufferSlice<'_>,
        seq_len: usize,
        kv_stride: usize,
        pos_offset: usize,
    ) {
        if seq_len == 0 || kv_stride == 0 {
            return;
        }
        batch.set_pipeline(&self.kv_cache_write_f32);
        batch.set_slice(0, k_in);
        batch.set_slice(1, v_in);
        batch.set_slice(2, k_cache);
        batch.set_slice(3, v_cache);
        batch.set_bytes(4, &(seq_len as u32));
        batch.set_bytes(5, &(kv_stride as u32));
        batch.set_bytes(6, &(pos_offset as u32));
        batch.dispatch_threads(
            (kv_stride, seq_len, 1),
            (kv_stride.min(64), seq_len.min(4), 1),
        );
    }

    /// Causal MHA/GQA SDPA in FP32 (`B == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_causal_kv_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k_cache: BufferSlice<'_>,
        v_cache: BufferSlice<'_>,
        out: BufferSlice<'_>,
        l_q: usize,
        total_kv_len: usize,
        q_offset: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        if l_q == 0 || total_kv_len == 0 || num_heads == 0 {
            return;
        }
        batch.set_pipeline(&self.sdpa_causal_kv_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k_cache);
        batch.set_slice(2, v_cache);
        batch.set_slice(3, out);
        batch.set_bytes(4, &(l_q as u32));
        batch.set_bytes(5, &(total_kv_len as u32));
        batch.set_bytes(6, &(q_offset as u32));
        batch.set_bytes(7, &(num_heads as u32));
        batch.set_bytes(8, &(num_kv_heads as u32));
        batch.set_bytes(9, &(head_dim as u32));
        batch.set_bytes(10, &scale);
        batch.dispatch_threadgroups((num_heads, l_q, 1), (32, 1, 1));
    }

    /// Extracts causal softmax attention weights `[l_q, total_kv_len]` for `target_head`.
    #[allow(clippy::too_many_arguments)]
    pub fn gpt_head_attn_weights_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k_cache: BufferSlice<'_>,
        attn_out: BufferSlice<'_>,
        l_q: usize,
        total_kv_len: usize,
        q_offset: usize,
        num_heads: usize,
        head_dim: usize,
        target_head: usize,
        scale: f32,
    ) {
        if l_q == 0 || total_kv_len == 0 {
            return;
        }
        batch.set_pipeline(&self.gpt_head_attn_weights_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k_cache);
        batch.set_slice(2, attn_out);
        batch.set_bytes(3, &(l_q as u32));
        batch.set_bytes(4, &(total_kv_len as u32));
        batch.set_bytes(5, &(q_offset as u32));
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.set_bytes(8, &(target_head as u32));
        batch.set_bytes(9, &scale);
        batch.dispatch_threadgroups((1, l_q, 1), (32, 1, 1));
    }

    /// Bidirectional or cross MHA/GQA SDPA in FP32 with optional `[B, l_k]` additive key bias.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_full_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        key_bias: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        b: usize,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        if b == 0 || l_q == 0 || l_k == 0 || num_heads == 0 {
            return;
        }
        let has_bias = u32::from(key_bias.is_some());
        let use_tiled_d64 = head_dim == 64 && l_q >= 8;
        batch.set_pipeline(if use_tiled_d64 {
            &self.sdpa_full_d64_f32
        } else {
            &self.sdpa_full_f32
        });
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, key_bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(4, out);
        batch.set_bytes(5, &(b as u32));
        batch.set_bytes(6, &(l_q as u32));
        batch.set_bytes(7, &(l_k as u32));
        batch.set_bytes(8, &(num_heads as u32));
        batch.set_bytes(9, &(num_kv_heads as u32));
        batch.set_bytes(10, &(head_dim as u32));
        batch.set_bytes(11, &scale);
        batch.set_bytes(12, &has_bias);
        if use_tiled_d64 {
            batch.dispatch_threadgroups((num_heads, l_q.div_ceil(8), b), (32, 8, 1));
        } else {
            batch.dispatch_threadgroups((num_heads, l_q, b), (32, 1, 1));
        }
    }

    /// Fused online-softmax Relative-Key Self-Attention for `SemanticModel` (`w2v-bert-2.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn rel_key_attn_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        dist_emb: BufferSlice<'_>,
        key_bias: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        b: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        left_max: i32,
        right_max: i32,
        scale: f32,
    ) {
        if b == 0 || seq_len == 0 || num_heads == 0 {
            return;
        }
        let has_bias = u32::from(key_bias.is_some());
        batch.set_pipeline(&self.rel_key_attn_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, dist_emb);
        batch.set_slice(4, key_bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(5, out);
        batch.set_bytes(6, &(b as u32));
        batch.set_bytes(7, &(seq_len as u32));
        batch.set_bytes(8, &(num_heads as u32));
        batch.set_bytes(9, &(head_dim as u32));
        batch.set_bytes(10, &left_max);
        batch.set_bytes(11, &right_max);
        batch.set_bytes(12, &scale);
        batch.set_bytes(13, &has_bias);
        batch.dispatch_threadgroups((num_heads, seq_len, b), (32, 1, 1));
    }

    /// Fused online-softmax Transformer-XL Relative-Position Attention for `EmoVec`.
    #[allow(clippy::too_many_arguments)]
    pub fn rel_pos_attn_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        p: BufferSlice<'_>,
        pos_bias_u: BufferSlice<'_>,
        pos_bias_v: BufferSlice<'_>,
        key_bias: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        b: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        if b == 0 || seq_len == 0 || num_heads == 0 {
            return;
        }
        let has_bias = u32::from(key_bias.is_some());
        batch.set_pipeline(&self.rel_pos_attn_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, p);
        batch.set_slice(4, pos_bias_u);
        batch.set_slice(5, pos_bias_v);
        batch.set_slice(6, key_bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(7, out);
        batch.set_bytes(8, &(b as u32));
        batch.set_bytes(9, &(seq_len as u32));
        batch.set_bytes(10, &(num_heads as u32));
        batch.set_bytes(11, &(head_dim as u32));
        batch.set_bytes(12, &scale);
        batch.set_bytes(13, &has_bias);
        batch.dispatch_threadgroups((num_heads, seq_len, b), (32, 1, 1));
    }
}
