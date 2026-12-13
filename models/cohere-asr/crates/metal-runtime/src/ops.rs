//! High-level typed Metal 4 kernel dispatchers for Dense, FastConformer, Decoder, and Alignment
//! ops.

use std::sync::Arc;

use crate::{
    MetalError,
    context::{CommandBatch, MetalBuffer, MetalContext},
    loader::WeightMatrix,
};

/// Thin handle holding the shared [`MetalContext`] and dummy bias buffer for optional-bias ops.
#[derive(Debug, Clone)]
pub struct MetalOps {
    ctx: Arc<MetalContext>,
    dummy_buf: Arc<MetalBuffer>,
}

impl MetalOps {
    /// Creates [`MetalOps`] bound to `ctx`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if the tiny placeholder buffer cannot be allocated.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self, MetalError> {
        let dummy_buf = Arc::new(ctx.alloc_buffer(64)?);
        Ok(Self { ctx, dummy_buf })
    }

    /// Returns the underlying [`MetalContext`].
    #[must_use]
    pub fn ctx(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Online BF16 -> Q8 quantization on GPU.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the kernel cannot be resolved.
    #[allow(clippy::too_many_arguments)]
    pub fn requantize_q8(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        q_out: &MetalBuffer,
        scales: &MetalBuffer,
        zeros: &MetalBuffer,
        n_rows: usize,
        k_dim: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("requantize_bf16_q8")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, src, 0);
        batch.set_buffer(1, q_out, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_buffer(3, zeros, 0);
        batch.set_bytes(4, &(n_rows as u32));
        batch.set_bytes(5, &(k_dim as u32));
        let num_groups = k_dim.div_ceil(64);
        batch.dispatch_threads(
            (num_groups, n_rows, 1),
            (8.min(num_groups), 16.min(n_rows), 1),
        );
        Ok(())
    }

    /// Online BF16 -> Q4 quantization on GPU.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the kernel cannot be resolved.
    #[allow(clippy::too_many_arguments)]
    pub fn requantize_q4(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        q_out: &MetalBuffer,
        scales: &MetalBuffer,
        zeros: &MetalBuffer,
        n_rows: usize,
        k_dim: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("requantize_bf16_q4")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, src, 0);
        batch.set_buffer(1, q_out, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_buffer(3, zeros, 0);
        batch.set_bytes(4, &(n_rows as u32));
        batch.set_bytes(5, &(k_dim as u32));
        let num_groups = k_dim.div_ceil(64);
        batch.dispatch_threads(
            (num_groups, n_rows, 1),
            (8.min(num_groups), 16.min(n_rows), 1),
        );
        Ok(())
    }

    /// Dispatches `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]` (automatically picking GEMV for `M ==
    /// 1`, NAX `bf16_gemm_nax` for aligned BF16 matrices on M5+, and Q8/Q4 kernels for quantized
    /// weights).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &WeightMatrix,
        bias: Option<&MetalBuffer>,
        y_buf: &MetalBuffer,
        y_off: usize,
        m_dim: usize,
    ) -> Result<(), MetalError> {
        let n_dim = w.out_dim();
        let k_dim = w.in_dim();
        let (bias_buf, has_bias): (&MetalBuffer, u32) = match bias {
            Some(b) => (b, 1),
            None => (&self.dummy_buf, 0),
        };

        if m_dim == 1 {
            match w {
                WeightMatrix::Bf16 { weights, .. } => {
                    let pso = self.ctx.pipeline("bf16_gemv")?;
                    batch.set_pipeline(&pso);
                    batch.set_buffer(0, x_buf, x_off);
                    batch.set_buffer(1, weights, 0);
                    batch.set_buffer(2, bias_buf, 0);
                    batch.set_buffer(3, y_buf, y_off);
                    batch.set_bytes(4, &(k_dim as u32));
                    batch.set_bytes(5, &(n_dim as u32));
                    batch.set_bytes(6, &has_bias);
                    batch.dispatch_threadgroups((n_dim.div_ceil(4), 1, 1), (128, 1, 1));
                }
                WeightMatrix::Q8 {
                    weights,
                    scales,
                    zeros,
                    ..
                } => {
                    let pso = self.ctx.pipeline("qmv_affine_8b")?;
                    batch.set_pipeline(&pso);
                    batch.set_buffer(0, x_buf, x_off);
                    batch.set_buffer(1, weights, 0);
                    batch.set_buffer(2, scales, 0);
                    batch.set_buffer(3, zeros, 0);
                    batch.set_buffer(4, bias_buf, 0);
                    batch.set_buffer(5, y_buf, y_off);
                    batch.set_bytes(6, &(k_dim as u32));
                    batch.set_bytes(7, &(n_dim as u32));
                    batch.set_bytes(8, &has_bias);
                    batch.dispatch_threadgroups((n_dim.div_ceil(4), 1, 1), (128, 1, 1));
                }
                WeightMatrix::Q4 {
                    weights,
                    scales,
                    zeros,
                    ..
                } => {
                    let pso = self.ctx.pipeline("qmv_affine_4b")?;
                    batch.set_pipeline(&pso);
                    batch.set_buffer(0, x_buf, x_off);
                    batch.set_buffer(1, weights, 0);
                    batch.set_buffer(2, scales, 0);
                    batch.set_buffer(3, zeros, 0);
                    batch.set_buffer(4, bias_buf, 0);
                    batch.set_buffer(5, y_buf, y_off);
                    batch.set_bytes(6, &(k_dim as u32));
                    batch.set_bytes(7, &(n_dim as u32));
                    batch.set_bytes(8, &has_bias);
                    batch.dispatch_threadgroups((n_dim.div_ceil(4), 1, 1), (128, 1, 1));
                }
            }
            return Ok(());
        }

        match w {
            WeightMatrix::Bf16 { weights, .. } => {
                if self.ctx.supports_nax() && m_dim >= 16 && k_dim.is_multiple_of(32) {
                    let pso = self.ctx.pipeline("bf16_gemm_nax")?;
                    batch.set_pipeline(&pso);
                    batch.set_buffer(0, x_buf, x_off);
                    batch.set_buffer(1, weights, 0);
                    batch.set_buffer(2, bias_buf, 0);
                    batch.set_buffer(3, y_buf, y_off);
                    batch.set_bytes(4, &(m_dim as u32));
                    batch.set_bytes(5, &(k_dim as u32));
                    batch.set_bytes(6, &(n_dim as u32));
                    batch.set_bytes(7, &has_bias);
                    batch.dispatch_threadgroups(
                        (n_dim.div_ceil(32), m_dim.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                } else {
                    let pso = self.ctx.pipeline("bf16_gemm")?;
                    batch.set_pipeline(&pso);
                    batch.set_buffer(0, x_buf, x_off);
                    batch.set_buffer(1, weights, 0);
                    batch.set_buffer(2, bias_buf, 0);
                    batch.set_buffer(3, y_buf, y_off);
                    batch.set_bytes(4, &(m_dim as u32));
                    batch.set_bytes(5, &(k_dim as u32));
                    batch.set_bytes(6, &(n_dim as u32));
                    batch.set_bytes(7, &has_bias);
                    batch.dispatch_threads((n_dim, m_dim, 1), (16.min(n_dim), 16.min(m_dim), 1));
                }
            }
            WeightMatrix::Q8 {
                weights,
                scales,
                zeros,
                ..
            } => {
                let pso = self.ctx.pipeline("qmm_affine_8b")?;
                batch.set_pipeline(&pso);
                batch.set_buffer(0, x_buf, x_off);
                batch.set_buffer(1, weights, 0);
                batch.set_buffer(2, scales, 0);
                batch.set_buffer(3, zeros, 0);
                batch.set_buffer(4, bias_buf, 0);
                batch.set_buffer(5, y_buf, y_off);
                batch.set_bytes(6, &(m_dim as u32));
                batch.set_bytes(7, &(k_dim as u32));
                batch.set_bytes(8, &(n_dim as u32));
                batch.set_bytes(9, &has_bias);
                batch.dispatch_threads((n_dim, m_dim, 1), (16.min(n_dim), 16.min(m_dim), 1));
            }
            WeightMatrix::Q4 {
                weights,
                scales,
                zeros,
                ..
            } => {
                let pso = self.ctx.pipeline("qmm_affine_4b")?;
                batch.set_pipeline(&pso);
                batch.set_buffer(0, x_buf, x_off);
                batch.set_buffer(1, weights, 0);
                batch.set_buffer(2, scales, 0);
                batch.set_buffer(3, zeros, 0);
                batch.set_buffer(4, bias_buf, 0);
                batch.set_buffer(5, y_buf, y_off);
                batch.set_bytes(6, &(m_dim as u32));
                batch.set_bytes(7, &(k_dim as u32));
                batch.set_bytes(8, &(n_dim as u32));
                batch.set_bytes(9, &has_bias);
                batch.dispatch_threads((n_dim, m_dim, 1), (16.min(n_dim), 16.min(m_dim), 1));
            }
        }
        Ok(())
    }

    /// Adds `bias[n_dim]` to every row of `y[m_dim, n_dim]`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    pub fn add_bias_rows(
        &self,
        batch: &CommandBatch,
        y_buf: &MetalBuffer,
        y_off: usize,
        bias: &MetalBuffer,
        m_dim: usize,
        n_dim: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("add_bias_rows_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, y_buf, y_off);
        batch.set_buffer(1, bias, 0);
        batch.set_bytes(2, &(m_dim as u32));
        batch.set_bytes(3, &(n_dim as u32));
        batch.dispatch_threads((n_dim, m_dim, 1), (16.min(n_dim), 16.min(m_dim), 1));
        Ok(())
    }

    /// Per-row RMSNorm in BF16.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        weight: &MetalBuffer,
        y_buf: &MetalBuffer,
        y_off: usize,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("rmsnorm_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, weight, 0);
        batch.set_buffer(2, y_buf, y_off);
        batch.set_bytes(3, &(d_dim as u32));
        batch.set_bytes(4, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Elementwise SwiGLU (`silu(gate) * up`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(
        &self,
        batch: &CommandBatch,
        gate_buf: &MetalBuffer,
        gate_off: usize,
        up_buf: &MetalBuffer,
        up_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        count: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("swiglu_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, gate_buf, gate_off);
        batch.set_buffer(1, up_buf, up_off);
        batch.set_buffer(2, out_buf, out_off);
        batch.set_bytes(3, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Scaled residual add (`dst = a + scale * b`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn add_scaled(
        &self,
        batch: &CommandBatch,
        a_buf: &MetalBuffer,
        a_off: usize,
        b_buf: &MetalBuffer,
        b_off: usize,
        dst_buf: &MetalBuffer,
        dst_off: usize,
        scale: f32,
        count: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("add_scaled_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, a_buf, a_off);
        batch.set_buffer(1, b_buf, b_off);
        batch.set_buffer(2, dst_buf, dst_off);
        batch.set_bytes(3, &scale);
        batch.set_bytes(4, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Converts FP32 buffer to BF16.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    pub fn f32_to_bf16(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        dst_off: usize,
        count: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("f32_to_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, src, 0);
        batch.set_buffer(1, dst, dst_off);
        batch.set_bytes(2, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    // ---- Conformer Subsampler & Block Kernels ----

    /// Layer 0 of 8x subsampler (`Conv2d(1 -> C, k=3, s=2, p=1) + SiLU + mask`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn subsampler_conv0(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_in: usize,
        f_in: usize,
        c_out: usize,
        t_out: usize,
        f_out: usize,
        valid_t_out: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("subsampler_conv0_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_in as u32));
        batch.set_bytes(5, &(f_in as u32));
        batch.set_bytes(6, &(c_out as u32));
        batch.set_bytes(7, &(t_out as u32));
        batch.set_bytes(8, &(f_out as u32));
        batch.set_bytes(9, &(valid_t_out as u32));
        batch.dispatch_threads(
            (f_out, t_out, c_out),
            (8.min(f_out), 8.min(t_out), 4.min(c_out)),
        );
        Ok(())
    }

    /// Depthwise 2D Conv for subsampler layers 2 and 5 (`k=3, s=2, p=1` + mask).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn subsampler_dw_conv2d(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        channels: usize,
        t_in: usize,
        f_in: usize,
        t_out: usize,
        f_out: usize,
        valid_t_out: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("subsampler_dw_conv2d_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(channels as u32));
        batch.set_bytes(5, &(t_in as u32));
        batch.set_bytes(6, &(f_in as u32));
        batch.set_bytes(7, &(t_out as u32));
        batch.set_bytes(8, &(f_out as u32));
        batch.set_bytes(9, &(valid_t_out as u32));
        batch.dispatch_threads(
            (f_out, t_out, channels),
            (8.min(f_out), 8.min(t_out), 4.min(channels)),
        );
        Ok(())
    }

    /// Pointwise 1x1 2D Conv + SiLU + mask for subsampler layers 3 and 6.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn subsampler_pw_conv2d_silu(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        channels: usize,
        t_dim: usize,
        f_dim: usize,
        valid_t: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("subsampler_pw_conv2d_silu_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(channels as u32));
        batch.set_bytes(5, &(t_dim as u32));
        batch.set_bytes(6, &(f_dim as u32));
        batch.set_bytes(7, &(valid_t as u32));
        batch.dispatch_threads(
            (f_dim, t_dim, channels),
            (8.min(f_dim), 8.min(t_dim), 4.min(channels)),
        );
        Ok(())
    }

    /// Transposes `[C, T, F]` -> `[T, C * F]`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn subsampler_flatten(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        channels: usize,
        t_dim: usize,
        f_dim: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("subsampler_flatten_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, out_buf, out_off);
        batch.set_bytes(2, &(channels as u32));
        batch.set_bytes(3, &(t_dim as u32));
        batch.set_bytes(4, &(f_dim as u32));
        batch.dispatch_threads(
            (f_dim, channels, t_dim),
            (8.min(f_dim), 8.min(channels), 4.min(t_dim)),
        );
        Ok(())
    }

    /// Conformer GLU + frame padding mask (`[T, 2C]` -> `[T, C]`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn conformer_glu_mask(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_dim: usize,
        c_dim: usize,
        valid_t: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("conformer_glu_mask_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, out_buf, out_off);
        batch.set_bytes(2, &(t_dim as u32));
        batch.set_bytes(3, &(c_dim as u32));
        batch.set_bytes(4, &(valid_t as u32));
        batch.dispatch_threads((c_dim, t_dim, 1), (16.min(c_dim), 16.min(t_dim), 1));
        Ok(())
    }

    /// Conformer depthwise Conv1d (with pre-folded BatchNorm) + SiLU.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn conformer_dw_conv1d_silu(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_dim: usize,
        c_dim: usize,
        kernel_size: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("conformer_dw_conv1d_silu_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_dim as u32));
        batch.set_bytes(5, &(c_dim as u32));
        batch.set_bytes(6, &(kernel_size as u32));
        batch.dispatch_threads((c_dim, t_dim, 1), (16.min(c_dim), 16.min(t_dim), 1));
        Ok(())
    }

    /// In-place per-head QK RMSNorm + half-split RoPE on `[T, H, D]`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        batch: &CommandBatch,
        buf: &MetalBuffer,
        off: usize,
        norm_w: &MetalBuffer,
        t_dim: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("qk_norm_rope_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, buf, off);
        batch.set_buffer(1, norm_w, 0);
        batch.set_bytes(2, &(num_heads as u32));
        batch.set_bytes(3, &(head_dim as u32));
        batch.set_bytes(4, &(pos_offset as u32));
        batch.set_bytes(5, &rope_theta);
        batch.set_bytes(6, &eps);
        batch.dispatch_threadgroups((num_heads, t_dim, 1), (32, 1, 1));
        Ok(())
    }

    /// Bidirectional online-softmax FlashAttention for FastConformer Encoder.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_flash_attn(
        &self,
        batch: &CommandBatch,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_buf: &MetalBuffer,
        k_off: usize,
        v_buf: &MetalBuffer,
        v_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_dim: usize,
        valid_t: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("encoder_flash_attn_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, q_buf, q_off);
        batch.set_buffer(1, k_buf, k_off);
        batch.set_buffer(2, v_buf, v_off);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_dim as u32));
        batch.set_bytes(5, &(valid_t as u32));
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.dispatch_threadgroups((num_heads, t_dim, 1), (32, 1, 1));
        Ok(())
    }

    // ---- Decoder Kernels ----

    /// Token embedding lookup (`[T]` u32 -> `[T, D]` bf16).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup(
        &self,
        batch: &CommandBatch,
        ids: &MetalBuffer,
        table: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        seq_len: usize,
        hidden_size: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("embed_lookup_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, ids, 0);
        batch.set_buffer(1, table, 0);
        batch.set_buffer(2, out_buf, out_off);
        batch.set_bytes(3, &(seq_len as u32));
        batch.set_bytes(4, &(hidden_size as u32));
        batch.dispatch_threads(
            (hidden_size, seq_len, 1),
            (32.min(hidden_size), 8.min(seq_len), 1),
        );
        Ok(())
    }

    /// Per-head RMSNorm without RoPE (for Cross-Attention Q and K).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_only(
        &self,
        batch: &CommandBatch,
        buf: &MetalBuffer,
        off: usize,
        norm_w: &MetalBuffer,
        t_dim: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("qk_norm_only_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, buf, off);
        batch.set_buffer(1, norm_w, 0);
        batch.set_bytes(2, &(num_heads as u32));
        batch.set_bytes(3, &(head_dim as u32));
        batch.set_bytes(4, &eps);
        batch.dispatch_threadgroups((num_heads, t_dim, 1), (32, 1, 1));
        Ok(())
    }

    /// Writes `K, V` into static KV cache at `pos_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write(
        &self,
        batch: &CommandBatch,
        k_buf: &MetalBuffer,
        k_off: usize,
        v_buf: &MetalBuffer,
        v_off: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        seq_len: usize,
        kv_dim: usize,
        pos_offset: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("kv_cache_write_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, k_buf, k_off);
        batch.set_buffer(1, v_buf, v_off);
        batch.set_buffer(2, k_cache, 0);
        batch.set_buffer(3, v_cache, 0);
        batch.set_bytes(4, &(seq_len as u32));
        batch.set_bytes(5, &(kv_dim as u32));
        batch.set_bytes(6, &(pos_offset as u32));
        batch.dispatch_threads((kv_dim, seq_len, 1), (32.min(kv_dim), 8.min(seq_len), 1));
        Ok(())
    }

    /// Causal GQA Self-Attention over static self-KV cache.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn decoder_causal_gqa(
        &self,
        batch: &CommandBatch,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_q: usize,
        pos_offset: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("decoder_causal_gqa_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, q_buf, q_off);
        batch.set_buffer(1, k_cache, 0);
        batch.set_buffer(2, v_cache, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_q as u32));
        batch.set_bytes(5, &(pos_offset as u32));
        batch.set_bytes(6, &(num_q_heads as u32));
        batch.set_bytes(7, &(num_kv_heads as u32));
        batch.set_bytes(8, &(head_dim as u32));
        batch.dispatch_threadgroups((num_q_heads, t_q, 1), (32, 1, 1));
        Ok(())
    }

    /// Cross-Attention over static Encoder KV cache.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn decoder_cross_attn(
        &self,
        batch: &CommandBatch,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_enc: &MetalBuffer,
        v_enc: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_q: usize,
        valid_enc: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("decoder_cross_attn_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, q_buf, q_off);
        batch.set_buffer(1, k_enc, 0);
        batch.set_buffer(2, v_enc, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_q as u32));
        batch.set_bytes(5, &(valid_enc as u32));
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.dispatch_threadgroups((num_heads, t_q, 1), (32, 1, 1));
        Ok(())
    }

    /// Two-pass GPU argmax writing a single `u32` token ID into `out_id`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_bf16(
        &self,
        batch: &CommandBatch,
        logits: &MetalBuffer,
        logits_off: usize,
        block_vals: &MetalBuffer,
        block_idxs: &MetalBuffer,
        out_id: &MetalBuffer,
        vocab_size: usize,
    ) -> Result<(), MetalError> {
        let p1 = self.ctx.pipeline("argmax_pass1_bf16")?;
        batch.set_pipeline(&p1);
        batch.set_buffer(0, logits, logits_off);
        batch.set_buffer(1, block_vals, 0);
        batch.set_buffer(2, block_idxs, 0);
        batch.set_bytes(3, &(vocab_size as u32));
        batch.dispatch_threadgroups((64, 1, 1), (256, 1, 1));

        let p2 = self.ctx.pipeline("argmax_pass2")?;
        batch.set_pipeline(&p2);
        batch.set_buffer(0, block_vals, 0);
        batch.set_buffer(1, block_idxs, 0);
        batch.set_buffer(2, out_id, 0);
        batch.set_bytes(3, &64u32);
        batch.dispatch_threadgroups((1, 1, 1), (1, 1, 1));
        Ok(())
    }

    /// Converts BF16 logits slice to FP32 for stochastic sampling.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    pub fn logits_bf16_to_f32(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        src_off: usize,
        dst: &MetalBuffer,
        count: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("logits_bf16_to_f32")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, src, src_off);
        batch.set_buffer(1, dst, 0);
        batch.set_bytes(2, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    // ---- FP32 Alignment Head Kernels ----

    /// CTC word timestamp head (`[T_enc, D_enc]` bf16 -> `[T_enc, V_ctc]` f32).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn ctc_head(
        &self,
        batch: &CommandBatch,
        h_buf: &MetalBuffer,
        h_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_f32: &MetalBuffer,
        t_enc: usize,
        d_enc: usize,
        vocab: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("ctc_head_bf16_to_f32")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, h_buf, h_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_f32, 0);
        batch.set_bytes(4, &(t_enc as u32));
        batch.set_bytes(5, &(d_enc as u32));
        batch.set_bytes(6, &(vocab as u32));
        batch.dispatch_threads((vocab, t_enc, 1), (16.min(vocab), 16.min(t_enc), 1));
        Ok(())
    }

    /// Word boundary head projector (`h18 + sub + mel_proj -> [T_mel, C_align]` FP32).
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn boundary_projector(
        &self,
        batch: &CommandBatch,
        h18_buf: &MetalBuffer,
        h18_off: usize,
        enc_w: &MetalBuffer,
        enc_b: &MetalBuffer,
        sub: &MetalBuffer,
        mel_f32: &MetalBuffer,
        mel_w: &MetalBuffer,
        mel_b: &MetalBuffer,
        out_f32: &MetalBuffer,
        out_off: usize,
        t_mel: usize,
        t_enc: usize,
        d_enc: usize,
        num_mel: usize,
        c_align: usize,
        sub_factor: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("boundary_projector_f32")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, h18_buf, h18_off);
        batch.set_buffer(1, enc_w, 0);
        batch.set_buffer(2, enc_b, 0);
        batch.set_buffer(3, sub, 0);
        batch.set_buffer(4, mel_f32, 0);
        batch.set_buffer(5, mel_w, 0);
        batch.set_buffer(6, mel_b, 0);
        batch.set_buffer(7, out_f32, out_off);
        batch.set_bytes(8, &(t_mel as u32));
        batch.set_bytes(9, &(t_enc as u32));
        batch.set_bytes(10, &(d_enc as u32));
        batch.set_bytes(11, &(num_mel as u32));
        batch.set_bytes(12, &(c_align as u32));
        batch.set_bytes(13, &(sub_factor as u32));
        batch.dispatch_threads((c_align, t_mel, 1), (16.min(c_align), 16.min(t_mel), 1));
        Ok(())
    }

    /// Masked GroupNorm(1) over `[0..valid_t) x C` in FP32.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn masked_groupnorm1(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        b: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_mel: usize,
        valid_t: usize,
        c_dim: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("masked_groupnorm1_f32")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_mel as u32));
        batch.set_bytes(5, &(valid_t as u32));
        batch.set_bytes(6, &(c_dim as u32));
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Dilated Conv1d (`k=5`, `dilation=d`) + exact GELU in FP32.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn boundary_dilated_conv_gelu(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        b: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_mel: usize,
        c_dim: usize,
        dilation: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("boundary_dilated_conv_gelu_f32")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_mel as u32));
        batch.set_bytes(5, &(c_dim as u32));
        batch.set_bytes(6, &(dilation as u32));
        batch.dispatch_threads((c_dim, t_mel, 1), (16.min(c_dim), 16.min(t_mel), 1));
        Ok(())
    }

    /// Pointwise 1x1 Conv1d with optional residual add and optional `valid_t` masking in FP32.
    ///
    /// # Errors
    /// Returns [`MetalError`] on pipeline resolution error.
    #[allow(clippy::too_many_arguments)]
    pub fn boundary_pw_conv(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        b: &MetalBuffer,
        res_buf: &MetalBuffer,
        res_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_mel: usize,
        valid_t: usize,
        c_in: usize,
        c_out: usize,
        add_residual: bool,
        apply_mask: bool,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pipeline("boundary_pw_conv_f32")?;
        batch.set_pipeline(&pso);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b, 0);
        batch.set_buffer(3, res_buf, res_off);
        batch.set_buffer(4, out_buf, out_off);
        batch.set_bytes(5, &(t_mel as u32));
        batch.set_bytes(6, &(valid_t as u32));
        batch.set_bytes(7, &(c_in as u32));
        batch.set_bytes(8, &(c_out as u32));
        batch.set_bytes(9, &u32::from(add_residual));
        batch.set_bytes(10, &u32::from(apply_mask));
        batch.dispatch_threads((c_out, t_mel, 1), (16.min(c_out), 16.min(t_mel), 1));
        Ok(())
    }
}
