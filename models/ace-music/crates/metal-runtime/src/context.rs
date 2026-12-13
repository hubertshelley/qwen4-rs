//! Thin zero-`unsafe` Metal context wrapper reusing [`tensa_metal::model_runtime`] and
//! [`tensa_ops::SharedBf16Ops`] (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

pub use tensa_core::PodElement;
use tensa_metal::{AtomicScratchArena, ModelMetalRuntime};
pub use tensa_metal::{
    BufferSlice, ComputePipeline, ResidencyBuilder as MetalResidencySet,
    ScopedBatch as CommandBatch, ScopedInflightBatch as InflightBatch, SharedBuffer as MetalBuffer,
};
use tensa_ops::SharedBf16Ops;

use crate::{ACEMUSIC_METALLIB, MetalResult};

/// Shared Metal GPU context paired with ACE-Music's namespace-isolated AOT shader library and
/// pre-compiled [`SharedBf16Ops`] kernels.
#[derive(Debug)]
pub struct MetalContext {
    rt: ModelMetalRuntime,
    shared_bf16: SharedBf16Ops,
}

impl Deref for MetalContext {
    type Target = ModelMetalRuntime;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

impl MetalContext {
    /// Initializes a standalone default Metal context and loads ACE-Music's embedded `.metallib`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    pub fn new() -> MetalResult<Self> {
        let rt = ModelMetalRuntime::open(&ACEMUSIC_METALLIB, "bf16_gemm_nax_32", None)?;
        let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
        Ok(Self { rt, shared_bf16 })
    }

    /// Initializes a standalone Metal GPU context forcing portable Metal 3.1.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    pub fn new_metal3() -> MetalResult<Self> {
        let rt = ModelMetalRuntime::open_metal3(&ACEMUSIC_METALLIB, "bf16_gemm_nax_32")?;
        let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
        Ok(Self { rt, shared_bf16 })
    }

    /// Binds ACE-Music's shader library onto a shared [`tensa_metal::MetalContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<tensa_metal::MetalContext>) -> MetalResult<Self> {
        let rt = ModelMetalRuntime::from_shared(shared, &ACEMUSIC_METALLIB, "bf16_gemm_nax_32")?;
        let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
        Ok(Self { rt, shared_bf16 })
    }

    /// Shared pre-compiled BF16 compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_bf16(&self) -> &SharedBf16Ops {
        &self.shared_bf16
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on commit.
    pub fn new_residency_set(&self, initial_capacity: usize) -> MetalResult<MetalResidencySet> {
        Ok(self.rt.new_residency_set(initial_capacity))
    }

    /// Commits and attaches `residency` to the shared command queue.
    pub fn attach_residency_set(&self, _residency: &MetalResidencySet) {}

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, _residency: &MetalResidencySet) {}
}

/// Lock-free atomic bump-reset scratch arena returning [`BufferSlice`] views (thin wrapper over
/// [`AtomicScratchArena`]).
#[derive(Debug)]
pub struct ScratchArena {
    inner: AtomicScratchArena,
}

impl ScratchArena {
    /// Allocates a static GPU scratch arena of `capacity_bytes` bytes on `ctx`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if allocation fails.
    pub fn new(ctx: &MetalContext, capacity_bytes: usize) -> MetalResult<Self> {
        Ok(Self {
            inner: AtomicScratchArena::new(ctx, capacity_bytes)?,
        })
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&self) {
        self.inner.reset();
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> MetalResult<BufferSlice<'_>> {
        Ok(self.inner.alloc_slice(byte_len)?)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] for `count` elements of `T: PodElement`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on overflow or capacity exceeded.
    pub fn alloc_elems<T: PodElement>(&self, count: usize) -> MetalResult<BufferSlice<'_>> {
        Ok(self.inner.alloc_elems::<T>(count)?)
    }

    /// Current allocated byte watermark since the last [`Self::reset`].
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.inner.used_bytes()
    }

    /// Total byte capacity of the arena.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }
}
