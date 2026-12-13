//! Safe zero-`unsafe` adapter over the shared [`tensa_metal::MetalContext`] and an isolated
//! [`tensa_metal::MetalLibrary`] for VoxCPM2 compute shaders (`clade:RFC-109`, `clade:DES-418`).

use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

pub use tensa_core::PodElement;
use tensa_core::{
    Backend, BatchOptions, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, Placement,
};
use tensa_metal::{ComputePipeline, MetalLibrary};

use crate::{MetalError, VOXCPM_METALLIB};

/// Active embedded AOT Metal shader tier selected at runtime for the host GPU and macOS version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetalTier {
    /// Metal 4.0 NAX tensor matmul fast path (Apple M5+, macOS 26.0+).
    Metal4Nax,
    /// Metal 3.1 native `bfloat` + `simdgroup_matrix` acceleration (Apple M1–M5, macOS 14.0+).
    Metal3,
    /// Metal 2.4 software BF16 + `simdgroup_matrix` compatibility path (Apple M1–M5, macOS 12.0+).
    Metal2Compat,
}

impl MetalTier {
    /// Human-readable description of the active shader tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal4Nax => "Metal 4 NAX",
            Self::Metal3 => "Metal 3.1 (simdgroup_matrix + native BF16)",
            Self::Metal2Compat => "Metal 2.4 (macOS 12/13 compat + simdgroup_matrix)",
        }
    }
}

impl From<tensa_core::MetalTier> for MetalTier {
    fn from(tier: tensa_core::MetalTier) -> Self {
        match tier {
            tensa_core::MetalTier::Metal4 => Self::Metal4Nax,
            tensa_core::MetalTier::Metal3 => Self::Metal3,
            tensa_core::MetalTier::Metal2 => Self::Metal2Compat,
        }
    }
}

impl std::fmt::Display for MetalTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shared Metal GPU context paired with VoxCPM2's namespace-isolated AOT shader library.
#[derive(Debug)]
pub struct MetalContext {
    shared: Arc<tensa_metal::MetalContext>,
    library: MetalLibrary,
    tier: MetalTier,
    supports_nax: bool,
}

impl MetalContext {
    /// Initializes a standalone default Apple Silicon Metal GPU context and loads the best
    /// compatible embedded VoxCPM2 `.metallib` (honoring `VOXCPM_METAL_TIER`).
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new() -> Result<Self, MetalError> {
        let shared = match std::env::var("VOXCPM_METAL_TIER")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("metal3" | "3") => tensa_metal::MetalContext::new_metal3()?,
            Some("metal2" | "2") => tensa_metal::MetalContext::new_metal2()?,
            _ => tensa_metal::MetalContext::new()?,
        };
        Self::from_shared(Arc::new(shared))
    }

    /// Initializes a standalone Metal GPU context forcing portable Metal 3.1.
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new_metal3() -> Result<Self, MetalError> {
        Self::from_shared(Arc::new(tensa_metal::MetalContext::new_metal3()?))
    }

    /// Initializes a standalone Metal GPU context forcing Metal 2.4 compatibility.
    ///
    /// # Errors
    /// Returns [`MetalError`] if no Metal GPU is present or shader loading fails.
    pub fn new_metal2() -> Result<Self, MetalError> {
        Self::from_shared(Arc::new(tensa_metal::MetalContext::new_metal2()?))
    }

    /// Binds VoxCPM2's shader library onto an existing shared [`tensa_metal::MetalContext`]
    /// owned by `tensa-runtime`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the embedded shader library cannot be loaded on `shared`.
    pub fn from_shared(shared: Arc<tensa_metal::MetalContext>) -> Result<Self, MetalError> {
        let library = shared.load_tiered_library(&VOXCPM_METALLIB)?;
        let tier = MetalTier::from(library.tier());
        let supports_nax = tier == MetalTier::Metal4Nax && library.has_function("bf16_gemm_nax");
        Ok(Self {
            shared,
            library,
            tier,
            supports_nax,
        })
    }

    /// Returns the underlying shared [`tensa_metal::MetalContext`].
    #[must_use]
    pub fn shared_context(&self) -> Arc<tensa_metal::MetalContext> {
        Arc::clone(&self.shared)
    }

    /// Active embedded AOT Metal shader tier.
    #[must_use]
    pub const fn tier(&self) -> MetalTier {
        self.tier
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

    /// Allocates a unified-memory `MTLBuffer` (`StorageModeShared`) of at least `byte_len` bytes
    /// (minimum 16 bytes, zero-initialized by Metal).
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
    /// Returns [`MetalError::Init`] or [`MetalError::Shape`] if allocation or write fails.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<MetalBuffer, MetalError> {
        let mut buf = self.alloc_buffer(bytes.len())?;
        if !bytes.is_empty() {
            buf.write_bytes(0, bytes)?;
        }
        Ok(buf)
    }

    /// Allocates a unified-memory `MTLBuffer` initialized with `slice` of [`PodElement`].
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] or [`MetalError::Shape`] if allocation or write fails.
    pub fn buffer_from_slice<T: PodElement>(&self, slice: &[T]) -> Result<MetalBuffer, MetalError> {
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

    /// Commits and attaches `residency` to the shared command queue.
    pub fn attach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.commit();
    }

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.end_residency();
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

/// Unified-memory Metal buffer wrapper with bounds-checked typed read/write helpers.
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

    /// Returns a [`BufferSlice`] spanning the entire buffer.
    #[must_use]
    pub fn as_slice(&self) -> BufferSlice<'_> {
        BufferSlice::whole(self)
    }

    pub(crate) fn inner(&self) -> &tensa_metal::MetalBuffer {
        &self.inner
    }

    /// Exposes a mutable byte slice over `[0..byte_len]` for zero-copy `pread` inside this crate.
    pub(crate) fn as_mut_bytes(&mut self) -> Result<&mut [u8], MetalError> {
        Ok(self.inner.as_mut_bytes()?)
    }

    /// Zero-fills `len` bytes starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `byte_offset + len > self.byte_len()`.
    pub fn zero_range(&mut self, byte_offset: usize, len: usize) -> Result<(), MetalError> {
        let end = byte_offset
            .checked_add(len)
            .ok_or_else(|| MetalError::Shape("zero_range offset overflow".to_owned()))?;
        let cap = self.byte_len();
        if end > cap {
            return Err(MetalError::Shape(format!(
                "zero_range out of bounds: offset={byte_offset} len={len} capacity={cap}"
            )));
        }
        if len > 0 {
            let dst = self.inner.as_mut_bytes()?;
            dst[byte_offset..end].fill(0);
        }
        Ok(())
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

    /// Copies `byte_len` bytes from `src` at `src_offset` into `self` at `dst_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn copy_from(
        &mut self,
        dst_offset: usize,
        src: &MetalBuffer,
        src_offset: usize,
        byte_len: usize,
    ) -> Result<(), MetalError> {
        let dst_end = dst_offset
            .checked_add(byte_len)
            .ok_or_else(|| MetalError::Shape("copy_from dst overflow".to_owned()))?;
        let src_end = src_offset
            .checked_add(byte_len)
            .ok_or_else(|| MetalError::Shape("copy_from src overflow".to_owned()))?;
        if dst_end > self.byte_len() || src_end > src.byte_len() {
            return Err(MetalError::Shape(format!(
                "copy_from out of bounds: dst={dst_offset}+{byte_len}/{} \
                 src={src_offset}+{byte_len}/{}",
                self.byte_len(),
                src.byte_len()
            )));
        }
        if byte_len > 0 {
            let src_bytes = src.inner.as_bytes()?;
            let dst_bytes = self.inner.as_mut_bytes()?;
            dst_bytes[dst_offset..dst_end].copy_from_slice(&src_bytes[src_offset..src_end]);
        }
        Ok(())
    }

    /// Reads `count` elements of [`PodElement`] `T` into a new `Vec<T>` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn read_vec<T: PodElement>(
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

    /// Writes a typed slice of [`PodElement`] `T` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn write_slice<T: PodElement>(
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

/// Manages GPU residency (`MTLResidencySet`) for persistent model weights and static KV caches.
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

    /// Commits residency and attaches it to the shared command queue.
    pub fn commit(&mut self) {
        if self.wired.is_some() || self.pending.is_empty() {
            return;
        }
        let refs: Vec<&tensa_metal::MetalBuffer> = self.pending.iter().collect();
        if let Ok(set) = self.shared.wire_buffers(&refs) {
            self.wired = Some(set);
        }
        self.pending.clear();
    }

    /// Releases GPU residency for this set (also called automatically on drop).
    pub fn end_residency(&mut self) {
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

/// A bounds-validated borrowed view (`buffer`, `offset`, `len`) into a [`ScratchArena`] or
/// standalone [`MetalBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct BufferSlice<'a> {
    buffer: &'a MetalBuffer,
    offset: usize,
    len: usize,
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

    /// Underlying [`MetalBuffer`].
    #[must_use]
    pub const fn buffer(&self) -> &'a MetalBuffer {
        self.buffer
    }

    /// Byte offset inside the backing buffer.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Logical byte length of this slice.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this slice has zero byte length.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Creates a bounds-checked sub-slice starting at `rel_offset` with length `len`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if the requested range exceeds `self.len`.
    pub fn subslice(&self, rel_offset: usize, len: usize) -> Result<Self, MetalError> {
        let end = rel_offset
            .checked_add(len)
            .ok_or_else(|| MetalError::Shape("subslice overflow".to_owned()))?;
        if end > self.len {
            return Err(MetalError::Shape(format!(
                "subslice out of bounds: rel_offset={rel_offset} len={len} parent_len={}",
                self.len
            )));
        }
        let abs_offset = self
            .offset
            .checked_add(rel_offset)
            .ok_or_else(|| MetalError::Shape("subslice abs offset overflow".to_owned()))?;
        Ok(Self {
            buffer: self.buffer,
            offset: abs_offset,
            len,
        })
    }

    /// Reads `count` elements of [`PodElement`] `T` from this slice starting at relative byte
    /// offset 0.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds overflow.
    pub fn read_vec<T: PodElement>(&self, count: usize) -> Result<Vec<T>, MetalError> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| MetalError::Shape("slice read_vec size overflow".to_owned()))?;
        if bytes > self.len {
            return Err(MetalError::Shape(format!(
                "slice read_vec out of bounds: need {bytes} bytes, slice has {} bytes",
                self.len
            )));
        }
        self.buffer.read_vec(self.offset, count)
    }
}

/// Pre-allocated bump-reset scratch arena inside a single `MTLBuffer` (zero runtime allocations).
#[derive(Debug)]
pub struct ScratchArena {
    buf: MetalBuffer,
    cursor: AtomicUsize,
}

impl ScratchArena {
    /// Allocates a static GPU scratch arena of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`MetalError::Init`] if allocation fails.
    pub fn new(ctx: &MetalContext, byte_len: usize) -> Result<Self, MetalError> {
        Ok(Self {
            buf: ctx.alloc_buffer(byte_len)?,
            cursor: AtomicUsize::new(0),
        })
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&self) {
        self.cursor.store(0, Ordering::Release);
    }

    /// Current cursor offset (for scoped save/restore).
    #[must_use]
    pub fn mark(&self) -> usize {
        self.cursor.load(Ordering::Acquire)
    }

    /// Restores the bump cursor to a previously saved mark.
    pub fn restore(&self, mark: usize) {
        self.cursor.store(mark, Ordering::Release);
    }

    /// Allocates a 256-byte-aligned region of `byte_len` bytes and returns its byte offset.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if the arena capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> Result<usize, MetalError> {
        let mut aligned_out = 0usize;
        let alloc_size = byte_len.max(16);
        let cap = self.buf.byte_len();
        self.cursor
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let aligned = cur.checked_add(255)? & !255;
                let end = aligned.checked_add(alloc_size)?;
                if end > cap {
                    return None;
                }
                aligned_out = aligned;
                Some(end)
            })
            .map_err(|cur| {
                MetalError::Shape(format!(
                    "ScratchArena overflow: cursor={cur} req={byte_len} capacity={cap} bytes"
                ))
            })?;
        Ok(aligned_out)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] of `byte_len` bytes directly from the arena.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if the arena capacity would be exceeded.
    pub fn alloc_slice(&self, byte_len: usize) -> Result<BufferSlice<'_>, MetalError> {
        let offset = self.alloc(byte_len)?;
        Ok(BufferSlice {
            buffer: &self.buf,
            offset,
            len: byte_len,
        })
    }

    /// Builds a [`BufferSlice`] for a previously allocated `(offset, byte_len)` pair.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if out of bounds.
    pub fn slice(&self, offset: usize, byte_len: usize) -> Result<BufferSlice<'_>, MetalError> {
        BufferSlice::whole(&self.buf).subslice(offset, byte_len)
    }

    /// Returns the underlying buffer.
    #[must_use]
    pub const fn buffer(&self) -> &MetalBuffer {
        &self.buf
    }

    /// Total byte capacity of the arena.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buf.byte_len()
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

    /// Binds a buffer at `index` with validated `offset`.
    pub(crate) fn set_buffer(&self, index: usize, buf: &MetalBuffer, offset: usize) {
        let safe_offset = offset.min(buf.byte_len());
        let remaining = buf.byte_len().saturating_sub(safe_offset);
        if let Ok(view) = buf.inner().slice(safe_offset, remaining) {
            let _ = self.inner.borrow_mut().set_buffer(index, view);
        }
    }

    /// Binds a [`BufferSlice`] at `index`.
    pub fn set_slice(&self, index: usize, slice: BufferSlice<'_>) {
        self.set_buffer(index, slice.buffer, slice.offset);
    }

    /// Binds inline scalar bytes (`constant T&`) at `index`.
    pub fn set_bytes<T: PodElement>(&self, index: usize, val: &T) {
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

    /// Ends encoding, commits the command buffer, waits until completion, and checks GPU status.
    ///
    /// # Errors
    /// Returns [`MetalError::CommandBuffer`] if Metal reports a GPU execution error.
    pub fn commit_and_wait(self) -> Result<(), MetalError> {
        self.inner.into_inner().commit_and_wait()?;
        Ok(())
    }
}
