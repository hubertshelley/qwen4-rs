//! Native Apple Metal 3/4 context wrapper over shared [`tensa_metal::MetalContext`] and
//! namespace-isolated [`tensa_metal::MetalLibrary`] (`clade:DES-401`, `clade:RFC-109`).

use std::sync::Arc;

pub use tensa_core::ResidencySet;
use tensa_core::{Backend, BatchOptions, KernelLibrary, MetalTier, TieredMetallib};
pub use tensa_metal::{ComputePipeline, MetalResidencySet};

use crate::{
    arena::ScratchArena,
    buffer::{MetalBuffer, StorageMode},
    encoder::CommandBatch,
    error::Result,
};

include!(concat!(env!("OUT_DIR"), "/unlimited_svg_metallib.rs"));

/// Top-level native Metal 3/4 execution context for Unlimited-SVG backed by the shared
/// `tensa_metal::MetalContext` and an isolated AOT [`tensa_metal::MetalLibrary`].
#[derive(Debug)]
pub struct MetalContext {
    inner: Arc<tensa_metal::MetalContext>,
    library: tensa_metal::MetalLibrary,
    aot_metallib_bytes: usize,
}

impl MetalContext {
    /// Initializes a standalone Metal context and loads the embedded Unlimited-SVG AOT metallib.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if no Metal device is present or the embedded library fails
    /// to load.
    pub fn new() -> Result<Self> {
        let shared = Arc::new(tensa_metal::MetalContext::new()?);
        Self::from_shared(shared)
    }

    /// Attaches Unlimited-SVG's embedded AOT shader library onto an existing shared
    /// [`tensa_metal::MetalContext`] so all `tensa` models share one GPU device and queue.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if the embedded metallib fails to load.
    pub fn from_shared(shared: Arc<tensa_metal::MetalContext>) -> Result<Self> {
        let metallib: &TieredMetallib = &UNLIMITED_SVG_METALLIB;
        let library = shared.load_tiered_library(metallib)?;
        let selected_bytes = match library.tier() {
            MetalTier::Metal4 => metallib.metal4.unwrap_or(metallib.metal3).len(),
            MetalTier::Metal2 => metallib.metal2.unwrap_or(metallib.metal3).len(),
            MetalTier::Metal3 => metallib.metal3.len(),
        };
        tracing::info!(
            device = %shared.device_name(),
            tier = ?library.tier(),
            metallib_kb = selected_bytes / 1024,
            "initialized shared Metal AOT runtime for Unlimited-SVG"
        );
        Ok(Self {
            inner: shared,
            library,
            aot_metallib_bytes: selected_bytes,
        })
    }

    /// Shared underlying `tensa_metal::MetalContext`.
    #[must_use]
    pub fn shared(&self) -> &Arc<tensa_metal::MetalContext> {
        &self.inner
    }

    /// Host GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.inner.device_name()
    }

    /// Embedded AOT Metal library size in bytes.
    #[must_use]
    pub const fn aot_metallib_bytes(&self) -> usize {
        self.aot_metallib_bytes
    }

    /// Current GPU memory allocated by this Metal device in bytes.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.inner.current_allocated_bytes()
    }

    /// Apple Silicon recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.inner.recommended_max_working_set_bytes()
    }

    /// Allocates a [`MetalBuffer`] on this device.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc_buffer(&self, len_bytes: usize, mode: StorageMode) -> Result<MetalBuffer> {
        Ok(self.inner.alloc_buffer(len_bytes, mode.into_placement())?)
    }

    /// Allocates a [`StorageMode::Shared`] buffer populated from `data`.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        Ok(self.inner.buffer_from_slice(data)?)
    }

    /// Allocates a static 256-byte-aligned [`ScratchArena`].
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc_arena(&self, capacity_bytes: usize, mode: StorageMode) -> Result<ScratchArena> {
        Ok(ScratchArena::new(
            &*self.inner,
            capacity_bytes,
            mode.into_placement(),
        )?)
    }

    /// Opens a single-encoder serial [`CommandBatch`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::CreationFailed`] on command buffer/encoder allocation failure.
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        Ok(self.inner.begin(BatchOptions::default())?)
    }

    /// Opens a single-encoder concurrent [`CommandBatch`] with optional unretained references.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::CreationFailed`] on command buffer/encoder allocation failure.
    pub fn begin_concurrent_batch(&self, unretained: bool) -> Result<CommandBatch> {
        Ok(self.inner.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: unretained,
        })?)
    }

    /// Looks up or compiles a named compute kernel from Unlimited-SVG's isolated AOT metallib.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Pipeline`] if the function does not exist or fails compilation.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        Ok(self.library.kernel(name)?)
    }

    /// Creates an `MTLResidencySet` wiring all supplied buffers onto the command queue.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::CreationFailed`] if residency set creation fails.
    pub fn create_residency_set(&self, buffers: &[&MetalBuffer]) -> Result<MetalResidencySet> {
        Ok(self.inner.wire_buffers(buffers)?)
    }
}
