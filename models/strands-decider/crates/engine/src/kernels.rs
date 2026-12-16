//! GPU kernel wrappers and [`StrandsDeciderBackend`] trait for `strands-decider`
//! (`clade:RFC-135`). Works identically on Apple Metal (`tensa-metal`) and NVIDIA CUDA
//! (`tensa-cuda`).

use tensa_core::{
    Backend, DeviceBuffer, KernelEncoder, KernelLibrary, Placement, Result as CoreResult,
};

use crate::params::{
    ElemParams, EmbedGatherParams, GatherRowsParams, GemmParams, PleCombineParams,
    PrefixBidirSdpaParams, RmsNormParams, RopeParamsGpu, SharedPrefixSdpaParams,
};

/// Backend extension loading the Gemma 4 Strands Decider kernel library on Metal and CUDA.
pub trait StrandsDeciderBackend: Backend {
    /// Loads the crate's Gemma 4 Decider shader/kernel library on this GPU device.
    ///
    /// # Errors
    ///
    /// Propagates backend library load/compile errors.
    fn load_gemma4_decider_library(&self) -> CoreResult<Self::Library>;
}

#[cfg(target_os = "macos")]
mod metal_impl {
    use tensa_core::Result;
    use tensa_metal::{MetalContext, MetalLibrary};

    use super::StrandsDeciderBackend;

    include!(concat!(env!("OUT_DIR"), "/gemma4_decider_metallib.rs"));

    impl StrandsDeciderBackend for MetalContext {
        fn load_gemma4_decider_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&GEMMA4_DECIDER_METALLIB)
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use tensa_core::{CudaSourceBundle, Result};
    use tensa_cuda::{CudaContext, CudaLibrary};

    use super::StrandsDeciderBackend;

    /// Embedded Gemma 4 Decider CUDA kernel bundle compiled via NVRTC on first load.
    pub const GEMMA4_DECIDER_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
        name: "gemma4_decider.cu",
        prelude_name: "prelude.cuh",
        prelude: "",
        sources: &[(
            "gemma4_decider.cu",
            include_str!("../kernels/gemma4_decider.cu"),
        )],
    };

    impl StrandsDeciderBackend for CudaContext {
        fn load_gemma4_decider_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&GEMMA4_DECIDER_CUDA_BUNDLE)
        }
    }
}

/// Compiled GPU kernels for Gemma 4 Strands Decider v2.
pub struct Gemma4DeciderKernels<B: Backend> {
    bf16_gemm_sg: B::Kernel,
    bf16_gemm_nax_64x64: Option<B::Kernel>,
    bf16_gemm_nax_32x64: Option<B::Kernel>,
    bf16_gemv: B::Kernel,
    rmsnorm_bf16: B::Kernel,
    embed_gather_scaled_bf16: B::Kernel,
    ple_combine_bf16: B::Kernel,
    rope_half_bf16: B::Kernel,
    geglu_mul_bf16: B::Kernel,
    residual_add_scaled_bf16: B::Kernel,
    scale_inplace_bf16: B::Kernel,
    gather_rows_bf16: B::Kernel,
    prefix_bidir_sdpa_bf16: B::Kernel,
    shared_prefix_sdpa_bf16: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for Gemma4DeciderKernels<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4DeciderKernels")
            .finish_non_exhaustive()
    }
}

impl<B: StrandsDeciderBackend> Gemma4DeciderKernels<B> {
    /// Compiles/loads all Gemma 4 Decider GPU kernels on `dev`.
    ///
    /// # Errors
    ///
    /// Propagates GPU library load or kernel lookup errors.
    pub fn load(dev: &B) -> CoreResult<Self> {
        let lib = dev.load_gemma4_decider_library()?;
        Ok(Self {
            bf16_gemm_sg: lib.kernel("bf16_gemm_sg")?,
            bf16_gemm_nax_64x64: lib.kernel("bf16_gemm_nax_64x64").ok(),
            bf16_gemm_nax_32x64: lib.kernel("bf16_gemm_nax_32x64").ok(),
            bf16_gemv: lib.kernel("bf16_gemv")?,
            rmsnorm_bf16: lib.kernel("rmsnorm_bf16")?,
            embed_gather_scaled_bf16: lib.kernel("embed_gather_scaled_bf16")?,
            ple_combine_bf16: lib.kernel("ple_combine_bf16")?,
            rope_half_bf16: lib.kernel("rope_half_bf16")?,
            geglu_mul_bf16: lib.kernel("geglu_mul_bf16")?,
            residual_add_scaled_bf16: lib.kernel("residual_add_scaled_bf16")?,
            scale_inplace_bf16: lib.kernel("scale_inplace_bf16")?,
            gather_rows_bf16: lib.kernel("gather_rows_bf16")?,
            prefix_bidir_sdpa_bf16: lib.kernel("prefix_bidir_sdpa_bf16")?,
            shared_prefix_sdpa_bf16: lib.kernel("shared_prefix_sdpa_bf16")?,
            dummy_buf: dev.alloc_zeroed_buffer(16, Placement::Device)?,
        })
    }

    /// Encodes BF16 matrix multiply `out[m, n] = (x[m, k] @ w[n, k]^T) * scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        m: u32,
        n: u32,
        k: u32,
        scale: f32,
    ) -> CoreResult<()> {
        let params = GemmParams { m, n, k, scale };
        if m >= 48
            && n >= 64
            && k >= 32
            && let Some(nax) = &self.bf16_gemm_nax_64x64
        {
            batch.set_kernel(nax)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, out)?;
            batch.set_bytes(3, &params)?;
            let tg_x = (n as usize).div_ceil(64);
            let tg_y = (m as usize).div_ceil(64);
            return batch.dispatch_threadgroups((tg_x, tg_y, 1), (128, 1, 1));
        }
        if m >= 16
            && n >= 64
            && k >= 32
            && let Some(nax) = &self.bf16_gemm_nax_32x64
        {
            batch.set_kernel(nax)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, out)?;
            batch.set_bytes(3, &params)?;
            let tg_x = (n as usize).div_ceil(64);
            let tg_y = (m as usize).div_ceil(32);
            return batch.dispatch_threadgroups((tg_x, tg_y, 1), (128, 1, 1));
        }
        if m >= 16 && n >= 32 && k >= 32 {
            batch.set_kernel(&self.bf16_gemm_sg)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, out)?;
            batch.set_bytes(3, &params)?;
            let tg_x = (n as usize).div_ceil(32);
            let tg_y = (m as usize).div_ceil(32);
            return batch.dispatch_threadgroups((tg_x, tg_y, 1), (128, 1, 1));
        }
        batch.set_kernel(&self.bf16_gemv)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (n as usize).div_ceil(4);
        let tg_y = (m as usize).div_ceil(8);
        batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))
    }

    /// Encodes Gemma 4 RMSNorm (weighted when `w` is `Some`, parameter-free `v_norm` when `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: Option<B::View<'_>>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
    ) -> CoreResult<()> {
        let has_weight = u32::from(w.is_some());
        let params = RmsNormParams {
            s,
            d,
            has_weight,
            eps,
        };
        batch.set_kernel(&self.rmsnorm_bf16)?;
        batch.set_buffer(0, x)?;
        match w {
            Some(v) => batch.set_buffer(1, v)?,
            None => batch.set_buffer(1, self.dummy_buf.view())?,
        }
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes scaled BF16 embedding table lookup.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather_scaled(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        table: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        vocab: u32,
        scale: f32,
    ) -> CoreResult<()> {
        let params = EmbedGatherParams { s, d, vocab, scale };
        batch.set_kernel(&self.embed_gather_scaled_bf16)?;
        batch.set_buffer(0, token_ids)?;
        batch.set_buffer(1, table)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (d as usize).min(256);
        batch.dispatch_threads((d as usize, s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes fused PLE projection RMSNorm + token PLE combine + layer-major `[L, S, P]`
    /// transpose.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_combine(
        &self,
        batch: &mut B::Batch,
        ctx_ple: B::View<'_>,
        tok_ple: B::View<'_>,
        norm_w: B::View<'_>,
        out_layer_major: B::View<'_>,
        s: u32,
        num_layers: u32,
        ple_dim: u32,
        eps: f32,
    ) -> CoreResult<()> {
        let params = PleCombineParams {
            s,
            num_layers,
            ple_dim,
            eps,
        };
        batch.set_kernel(&self.ple_combine_bf16)?;
        batch.set_buffer(0, ctx_ple)?;
        batch.set_buffer(1, tok_ple)?;
        batch.set_buffer(2, norm_w)?;
        batch.set_buffer(3, out_layer_major)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, num_layers as usize, s as usize), (256, 1, 1))
    }

    /// Encodes in-place half-rotated RoPE on `[S, H, D]` using `pos_ids[s]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_half(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        s: u32,
        heads: u32,
        head_dim: u32,
    ) -> CoreResult<()> {
        let params = RopeParamsGpu {
            s,
            heads,
            head_dim,
            _pad: 0,
        };
        batch.set_kernel(&self.rope_half_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, pos_ids)?;
        batch.set_buffer(2, cos_tbl)?;
        batch.set_buffer(3, sin_tbl)?;
        batch.set_bytes(4, &params)?;
        let half_d = (head_dim / 2) as usize;
        batch.dispatch_threads(
            (half_d, heads as usize, s as usize),
            (half_d.min(128), 1, 1),
        )
    }

    /// Encodes `out[i] = gelu_pytorch_tanh(gate[i]) * up[i]`.
    pub fn geglu_mul(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: u32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar: 1.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.geglu_mul_bf16)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `hidden[i] = (hidden[i] + delta[i]) * scalar`.
    pub fn residual_add_scaled(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        count: u32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.residual_add_scaled_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes in-place `x[i] *= scalar`.
    pub fn scale_inplace(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        count: u32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.scale_inplace_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Gathers `num_rows` rows per slice (`num_slices = 1` for `hidden`, `num_layers` for PLE).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        row_indices: B::View<'_>,
        dst: B::View<'_>,
        num_rows: u32,
        width: u32,
        num_slices: u32,
        src_layer_stride: u32,
        dst_layer_stride: u32,
    ) -> CoreResult<()> {
        let params = GatherRowsParams {
            num_rows,
            width,
            src_layer_stride,
            dst_layer_stride,
        };
        batch.set_kernel(&self.gather_rows_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, row_indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (width as usize).min(256);
        batch.dispatch_threads(
            (width as usize, num_rows as usize, num_slices as usize),
            (tg_x, 1, 1),
        )
    }

    /// Encodes GQA-native `prefix_bidir` SDPA (`split == 0` -> full bidir, `split > 0` ->
    /// `StateSplit`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefix_bidir_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: PrefixBidirSdpaParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.prefix_bidir_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, v)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let tg_y = (params.q_len as usize).div_ceil(4);
        batch.dispatch_threadgroups((1, tg_y, params.n_heads as usize), (32, 4, 1))
    }

    /// Encodes zero-copy multi-question shared-prefix bidirectional SDPA.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_prefix_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q: B::View<'_>,
        v_q: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        out: B::View<'_>,
        params: SharedPrefixSdpaParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.shared_prefix_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k_state)?;
        batch.set_buffer(2, v_state)?;
        batch.set_buffer(3, k_q)?;
        batch.set_buffer(4, v_q)?;
        batch.set_buffer(5, q_owner)?;
        batch.set_buffer(6, q_starts)?;
        batch.set_buffer(7, q_lens)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        let tg_y = (params.total_q_tokens as usize).div_ceil(4);
        batch.dispatch_threadgroups((1, tg_y, params.n_heads as usize), (32, 4, 1))
    }
}
