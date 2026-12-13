//! Thin model-specific Metal context wrapper reusing [`tensa_metal::model_runtime`]
//! (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

pub use tensa_metal::{
    AtomicScratchArena as ScratchArena, BufferSlice, ScopedBatch as CommandBatch,
    SharedBuffer as MetalBuffer,
};
use tensa_metal::{ModelMetalRuntime, ResidencyBuilder};

use crate::{COHERE_TRANSCRIBE_METALLIB, MetalError};

/// GPU residency set tracking persistent model weights on the shared command queue.
pub type MetalResidencySet = ResidencyBuilder;

/// Shared Metal GPU context paired with Cohere Transcribe's namespace-isolated AOT shader library.
#[derive(Debug)]
pub struct MetalContext {
    rt: ModelMetalRuntime,
}

impl Deref for MetalContext {
    type Target = ModelMetalRuntime;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

impl MetalContext {
    /// Opens a standalone default Metal context and loads Cohere Transcribe's embedded `.metallib`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    pub fn new() -> Result<Self, MetalError> {
        Ok(Self {
            rt: ModelMetalRuntime::open(&COHERE_TRANSCRIBE_METALLIB, "", None)?,
        })
    }

    /// Binds Cohere Transcribe's shader library onto a shared [`tensa_metal::MetalContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<tensa_metal::MetalContext>) -> Result<Self, MetalError> {
        Ok(Self {
            rt: ModelMetalRuntime::from_shared(shared, &COHERE_TRANSCRIBE_METALLIB, "")?,
        })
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

#[cfg(test)]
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
