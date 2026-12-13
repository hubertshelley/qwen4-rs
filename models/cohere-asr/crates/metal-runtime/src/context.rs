//! Thin model-specific GPU context wrapper reusing [`tensa_metal::model_runtime`] on Apple Metal
//! and [`tensa_cuda::model_runtime`] on NVIDIA CUDA (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

#[cfg(feature = "cuda")]
pub use tensa_cuda::{
    AtomicScratchArena as ScratchArena, BufferSlice, CudaContext as DeviceContext,
    CudaKernel as ComputePipeline, ScopedBatch as CommandBatch, SharedBuffer as MetalBuffer,
};
#[cfg(feature = "cuda")]
use tensa_cuda::{ModelCudaRuntime as ModelRuntimeImpl, ResidencyBuilder};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub use tensa_metal::{
    AtomicScratchArena as ScratchArena, BufferSlice, ComputePipeline,
    MetalContext as DeviceContext, ScopedBatch as CommandBatch, SharedBuffer as MetalBuffer,
};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_metal::{ModelMetalRuntime as ModelRuntimeImpl, ResidencyBuilder};

#[cfg(feature = "cuda")]
use crate::COHERE_TRANSCRIBE_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::COHERE_TRANSCRIBE_METALLIB;
use crate::MetalError;

/// GPU residency set tracking persistent model weights on the shared command queue.
pub type MetalResidencySet = ResidencyBuilder;

/// Shared GPU context paired with Cohere Transcribe's namespace-isolated shader library.
#[derive(Debug)]
pub struct MetalContext {
    rt: ModelRuntimeImpl,
}

impl Deref for MetalContext {
    type Target = ModelRuntimeImpl;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

impl MetalContext {
    /// Opens a standalone default GPU context and loads Cohere Transcribe's embedded shader
    /// library.
    ///
    /// # Errors
    /// Returns [`MetalError`] if device initialization or shader library loading fails.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::open(&COHERE_TRANSCRIBE_CUDA_BUNDLE)?,
            })
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::open(&COHERE_TRANSCRIBE_METALLIB, "", None)?,
            })
        }
    }

    /// Binds Cohere Transcribe's shader library onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::from_shared(shared, &COHERE_TRANSCRIBE_CUDA_BUNDLE)?,
            })
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::from_shared(shared, &COHERE_TRANSCRIBE_METALLIB, "")?,
            })
        }
    }

    /// Embedded shader library size in KiB (AOT `.metallib` on Metal, CUDA C++ bundle on CUDA).
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        self.rt.library_bytes() / 1024
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on [`MetalResidencySet::commit`].
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        Ok(self.rt.new_residency_set(initial_capacity))
    }

    /// Commits and attaches `residency` to the shared command queue.
    pub fn attach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.commit();
    }

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.end_residency();
    }
}

#[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn test_should_load_portable_metal3_library_and_compile_kernels() {
        let shared = Arc::new(
            tensa_metal::MetalContext::new_metal3().expect("Apple Silicon Metal 3 context"),
        );
        let ctx = MetalContext::from_shared(shared).expect("load Metal 3 metallib");
        assert!(ctx.aot_metallib_kb() > 0);
        for kernel in [
            "add_bias_rows_bf16",
            "requantize_bf16_q8",
            "subsampler_conv0_bf16",
            "embed_lookup_bf16",
            "ctc_head_bf16_to_f32",
        ] {
            assert!(
                ctx.pipeline(kernel).is_ok(),
                "portable Metal 3 library missing kernel {kernel}"
            );
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;

    #[test]
    fn test_should_embed_all_cohere_transcribe_cuda_kernels() {
        let tu = COHERE_TRANSCRIBE_CUDA_BUNDLE.translation_unit();
        assert!(!tu.is_empty());
        for kernel in [
            "add_bias_rows_bf16",
            "requantize_bf16_q8",
            "requantize_bf16_q4",
            "subsampler_conv0_bf16",
            "subsampler_dw_conv2d_bf16",
            "subsampler_pw_conv2d_silu_bf16",
            "subsampler_flatten_bf16",
            "conformer_glu_mask_bf16",
            "conformer_dw_conv1d_silu_bf16",
            "qk_norm_rope_bf16",
            "encoder_flash_attn_bf16",
            "embed_lookup_bf16",
            "qk_norm_only_bf16",
            "kv_cache_write_bf16",
            "decoder_causal_gqa_bf16",
            "decoder_cross_attn_bf16",
            "argmax_pass1_bf16",
            "argmax_pass2",
            "logits_bf16_to_f32",
            "ctc_head_bf16_to_f32",
            "boundary_projector_f32",
            "masked_groupnorm1_f32",
            "boundary_dilated_conv_gelu_f32",
            "boundary_pw_conv_f32",
        ] {
            assert!(
                tu.contains(kernel),
                "Cohere Transcribe CUDA bundle missing kernel {kernel}"
            );
        }
    }
}
