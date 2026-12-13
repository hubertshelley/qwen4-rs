//! Safe zero-`unsafe` adapter over the shared [`tensa_metal::MetalContext`] and an isolated
//! [`tensa_metal::MetalLibrary`] for Cohere Transcribe 2 compute shaders (`clade:RFC-109`).

use std::{cell::RefCell, sync::Arc};

use tensa_core::{
    Backend, BatchOptions, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, MetalTier,
    Placement,
};
use tensa_metal::{ComputePipeline, MetalLibrary};

use crate::{COHERE_TRANSCRIBE_METALLIB, MetalError};

/// Shared Metal GPU context paired with Cohere Transcribe's namespace-isolated AOT shader library.
#[derive(Debug)]
pub struct MetalContext {
    shared: Arc<tensa_metal::MetalContext>,
    library: MetalLibrary,
    supports_nax: bool,
}

impl MetalContext {
    /// Opens a standalone default Apple Silicon [`tensa_metal::MetalContext`] and loads the best
    /// compatible embedded Cohere Transcribe `.metallib`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new() -> Result<Self, MetalError> {
        let shared = Arc::new(tensa_metal::MetalContext::new()?);
        Self::from_shared(shared)
    }

    /// Binds Cohere Transcribe's shader library onto an existing shared
    /// [`tensa_metal::MetalContext`] owned by `tensa-runtime`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the embedded shader library cannot be loaded on `shared`.
    pub fn from_shared(shared: Arc<tensa_metal::MetalContext>) -> Result<Self, MetalError> {
        let library = shared.load_tiered_library(&COHERE_TRANSCRIBE_METALLIB)?;
        let supports_nax =
            library.tier() == MetalTier::Metal4 && library.has_function("bf16_gemm_nax");
        Ok(Self {
            shared,
            library,
            supports_nax,
        })
    }

    /// Returns the underlying shared [`tensa_metal::MetalContext`].
    #[must_use]
    pub fn shared_context(&self) -> Arc<tensa_metal::MetalContext> {
        Arc::clone(&self.shared)
    }

    /// Human-readable GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> String {
        self.shared.device_name().to_owned()
    }

    /// Recommended maximum GPU working set in MiB.
    #[must_use]
    pub fn recommended_max_working_set_mib(&self) -> u64 {
        self.shared.recommended_max_working_set_bytes() / (1024 * 1024)
    }

    /// Current GPU allocated bytes reported by `MTLDevice::currentAllocatedSize`.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.shared.current_allocated_bytes()
    }

    /// Embedded AOT `.metallib` size in KiB.
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        self.library.library_bytes() / 1024
    }

    /// Whether Metal 4 NAX tensor matmul acceleration is active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.supports_nax
    }

    /// Whether `MTLResidencySet` (macOS 15+) is available on this host.
    #[must_use]
    pub fn supports_residency_sets(&self) -> bool {
        self.shared.supports_residency_sets()
    }

    /// Allocates a unified-memory `MTLBuffer` (`StorageModeShared`) of `byte_len` bytes (minimum
    /// 16).
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<MetalBuffer, MetalError> {
        let size = byte_len.max(16);
        let inner = self.shared.alloc_buffer(size, Placement::Host)?;
        Ok(MetalBuffer { inner })
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `bytes`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<MetalBuffer, MetalError> {
        let mut buf = self.alloc_buffer(bytes.len())?;
        if !bytes.is_empty() {
            buf.write_bytes(0, bytes)?;
        }
        Ok(buf)
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `slice` of `T`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn buffer_from_slice<T: Copy>(&self, slice: &[T]) -> Result<MetalBuffer, MetalError> {
        let inner = self.shared.buffer_from_slice(slice)?;
        Ok(MetalBuffer { inner })
    }

    /// Creates a new [`MetalResidencySet`] builder backed by `shared`.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on [`MetalResidencySet::commit`].
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        Ok(MetalResidencySet {
            shared: Arc::clone(&self.shared),
            pending: Vec::with_capacity(initial_capacity.max(16)),
            wired: None,
            total_bytes: 0,
        })
    }

    /// Ensures `residency` is committed and attached to the shared command queue.
    pub fn attach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.commit();
    }

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.release();
    }

    /// Compiles/retrieves a cached [`ComputePipeline`] for `name`.
    ///
    /// # Errors
    /// Returns [`MetalError::MissingKernel`] or [`MetalError::Init`].
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline, MetalError> {
        Ok(self.library.pipeline(name)?)
    }

    /// Starts a new [`CommandBatch`] encoding multiple compute dispatches into one
    /// `MTLCommandBuffer`.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if command buffer or encoder creation fails.
    pub fn begin_batch(&self) -> Result<CommandBatch, MetalError> {
        let inner = self.shared.begin(BatchOptions::default())?;
        Ok(CommandBatch {
            inner: RefCell::new(inner),
        })
    }
}

/// Unified-memory Metal buffer wrapper with safe typed read/write helpers.
#[derive(Debug)]
pub struct MetalBuffer {
    inner: tensa_metal::MetalBuffer,
}

impl MetalBuffer {
    /// Total allocated size in bytes.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.inner.len_bytes()
    }

    pub(crate) fn inner(&self) -> &tensa_metal::MetalBuffer {
        &self.inner
    }

    /// Writes `data` at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `byte_offset + data.len() > byte_len`.
    pub fn write_bytes(&mut self, byte_offset: usize, data: &[u8]) -> Result<(), MetalError> {
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| MetalError::Shape("write_bytes offset overflow".to_owned()))?;
        let cap = self.byte_len();
        if end > cap {
            return Err(MetalError::Shape(format!(
                "write out of bounds: offset={byte_offset} len={} capacity={cap}",
                data.len()
            )));
        }
        if !data.is_empty() {
            let dst = self.inner.as_mut_bytes()?;
            dst[byte_offset..end].copy_from_slice(data);
        }
        Ok(())
    }

    /// Reads `T` elements into a new `Vec<T>` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn read_vec<T: Copy + Default>(
        &self,
        byte_offset: usize,
        count: usize,
    ) -> Result<Vec<T>, MetalError> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::Shape("read_vec size overflow".to_owned()))?;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let sub = self.inner.slice_owned(byte_offset, bytes)?;
        Ok(sub.to_vec::<T>()?)
    }

    /// Writes a typed slice `T` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn write_slice<T: Copy>(
        &mut self,
        byte_offset: usize,
        slice: &[T],
    ) -> Result<(), MetalError> {
        let bytes = std::mem::size_of_val(slice);
        if bytes == 0 {
            return Ok(());
        }
        let mut sub = self.inner.slice_owned(byte_offset, bytes)?;
        sub.write_slice(slice)?;
        Ok(())
    }
}

/// Manages GPU residency (`MTLResidencySet`) for all persistent model weights and static KV caches.
#[derive(Debug)]
pub struct MetalResidencySet {
    shared: Arc<tensa_metal::MetalContext>,
    pending: Vec<tensa_metal::MetalBuffer>,
    wired: Option<tensa_metal::MetalResidencySet>,
    total_bytes: u64,
}

impl MetalResidencySet {
    /// Adds `buf` to the pending residency set.
    pub fn add_buffer(&mut self, buf: &MetalBuffer) {
        if let Ok(handle) = buf.inner.slice_owned(0, buf.byte_len()) {
            self.pending.push(handle);
        }
        self.total_bytes = self.total_bytes.saturating_add(buf.byte_len() as u64);
    }

    /// Commits residency and attaches the set to the shared command queue.
    pub fn commit(&mut self) {
        if self.wired.is_some() || self.pending.is_empty() {
            return;
        }
        let refs: Vec<&tensa_metal::MetalBuffer> = self.pending.iter().collect();
        if let Ok(set) = self.shared.wire_buffers(&refs) {
            self.wired = Some(set);
        }
        // Clear pending buffer clones so dropping weights immediately frees GPU memory once
        // the residency set itself is dropped.
        self.pending.clear();
    }

    /// Releases GPU residency immediately (also happens automatically on `Drop`).
    pub fn release(&mut self) {
        self.pending.clear();
        self.wired = None;
    }

    /// Total resident bytes tracked in this set.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Total resident MiB tracked in this set.
    #[must_use]
    pub const fn total_mib(&self) -> u64 {
        self.total_bytes / (1024 * 1024)
    }
}

/// Pre-allocated bump-reset scratch arena inside a single `MTLBuffer` (zero runtime allocations).
#[derive(Debug)]
pub struct ScratchArena {
    buf: MetalBuffer,
    cursor: usize,
}

/// A view (`buffer`, `byte_offset`, `byte_len`) into a [`ScratchArena`] or standalone
/// [`MetalBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct BufferSlice<'a> {
    /// Backing Metal buffer.
    pub buffer: &'a MetalBuffer,
    /// Byte offset inside `buffer`.
    pub offset: usize,
    /// Logical byte length.
    pub len: usize,
}

impl<'a> BufferSlice<'a> {
    /// Wraps an entire [`MetalBuffer`] at offset 0.
    #[must_use]
    pub fn whole(buffer: &'a MetalBuffer) -> Self {
        Self {
            buffer,
            offset: 0,
            len: buffer.byte_len(),
        }
    }
}

impl ScratchArena {
    /// Allocates a static GPU scratch arena of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn new(ctx: &MetalContext, byte_len: usize) -> Result<Self, MetalError> {
        Ok(Self {
            buf: ctx.alloc_buffer(byte_len)?,
            cursor: 0,
        })
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Current cursor offset (for scoped save/restore).
    #[must_use]
    pub const fn mark(&self) -> usize {
        self.cursor
    }

    /// Restores the bump cursor to a previously saved mark.
    pub fn restore(&mut self, mark: usize) {
        self.cursor = mark;
    }

    /// Allocates a 256-byte-aligned slice of `byte_len` bytes from the arena.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if the arena capacity would be exceeded.
    pub fn alloc(&mut self, byte_len: usize) -> Result<usize, MetalError> {
        let aligned = (self.cursor + 255) & !255;
        let end = aligned.saturating_add(byte_len.max(16));
        if end > self.buf.byte_len() {
            return Err(MetalError::Shape(format!(
                "ScratchArena overflow: need {end} bytes, capacity {} bytes",
                self.buf.byte_len()
            )));
        }
        self.cursor = end;
        Ok(aligned)
    }

    /// Returns the underlying buffer.
    #[must_use]
    pub const fn buffer(&self) -> &MetalBuffer {
        &self.buf
    }
}

/// Encodes many compute dispatches into a single `MTLCommandBuffer` and commits once.
#[derive(Debug)]
pub struct CommandBatch {
    inner: RefCell<tensa_metal::CommandBatch>,
}

impl CommandBatch {
    /// Binds a compute pipeline state.
    pub fn set_pipeline(&self, pso: &ComputePipeline) {
        let _ = self.inner.borrow_mut().set_kernel(pso);
    }

    /// Binds a buffer at `index` with `offset`.
    pub fn set_buffer(&self, index: usize, buf: &MetalBuffer, offset: usize) {
        let remaining = buf.byte_len().saturating_sub(offset);
        if let Ok(view) = buf.inner().slice(offset, remaining) {
            let _ = self.inner.borrow_mut().set_buffer(index, view);
        }
    }

    /// Binds inline scalar bytes (`constant T&`) at `index`.
    pub fn set_bytes<T: Copy>(&self, index: usize, val: &T) {
        let _ = self.inner.borrow_mut().set_bytes(index, val);
    }

    /// Dispatches exact thread grid (`dispatchThreads`).
    pub fn dispatch_threads(&self, grid: (usize, usize, usize), tg: (usize, usize, usize)) {
        let g = (grid.0.max(1), grid.1.max(1), grid.2.max(1));
        let t = (tg.0.max(1), tg.1.max(1), tg.2.max(1));
        let _ = self.inner.borrow_mut().dispatch_threads(g, t);
    }

    /// Dispatches explicit threadgroup count (`dispatchThreadgroups`).
    pub fn dispatch_threadgroups(&self, groups: (usize, usize, usize), tg: (usize, usize, usize)) {
        let g = (groups.0.max(1), groups.1.max(1), groups.2.max(1));
        let t = (tg.0.max(1), tg.1.max(1), tg.2.max(1));
        let _ = self.inner.borrow_mut().dispatch_threadgroups(g, t);
    }

    /// Ends encoding, commits the command buffer, and waits synchronously until GPU completion.
    pub fn commit_and_wait(self) {
        let _ = self.inner.into_inner().commit_and_wait();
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
            "bf16_gemv",
            "bf16_gemm",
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
