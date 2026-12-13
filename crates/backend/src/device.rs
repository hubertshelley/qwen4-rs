//! Device, buffer, and command-list contracts every GPU backend implements (`clade:DES-439` §4).
//!
//! The engine is generic over [`Backend`] and dispatches statically, so a backend's buffer views,
//! command lists, and kernels monomorphize into the decode hot path with zero indirection.

use std::fmt;

use crate::error::Result;

/// Intended use of a device allocation. Each backend maps it onto its own memory kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Host-visible memory the CPU reads and writes directly and kernels read (weights during
    /// load, uniforms, readback buffers). Unified memory on Apple Silicon; pinned host memory on
    /// discrete GPUs.
    Host,
    /// Device-only memory with the highest bandwidth (KV cache, recurrent state).
    Device,
    /// Device-only memory whose ordering the caller guarantees with explicit
    /// [`CommandList::barrier`] calls, so independent kernels writing disjoint ranges may overlap
    /// (scratch arenas). Backends without automatic hazard tracking treat it like [`Self::Device`].
    DeviceUntracked,
}

/// How a [`CommandList`] records and retains its work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BatchOptions {
    /// Kernels between two barriers may run concurrently; the caller places every
    /// [`CommandList::barrier`] a data dependency needs.
    pub concurrent: bool,
    /// The caller keeps every bound buffer alive until the batch completes, so the backend may
    /// skip per-batch reference retention.
    pub caller_keeps_alive: bool,
}

/// Backend-neutral hardware capabilities reported for telemetry and health endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCaps {
    /// Hardware matrix units are available to the quantized GEMM kernels (Apple M5 NAX, NVIDIA
    /// tensor cores).
    pub has_matrix_units: bool,
    /// The ALUs execute `bfloat16` natively instead of emulating it.
    pub has_native_bf16: bool,
    /// Wide die (many compute units) where the kernels pick narrower tiles to saturate the GPU.
    pub is_wide_gpu: bool,
}

/// Backend-specific launch heuristics consulted by the shared kernel launchers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchTuning {
    /// `m == 1` projections with at most this many output rows use the one-row-per-SIMD-group
    /// matrix-vector kernel, which launches 4x more threadgroups to keep wide GPUs busy.
    pub narrow_qmv_max_n: u32,
    /// Minimum input width for the narrow matrix-vector kernel (`0` disables the floor).
    pub narrow_qmv_min_k: u32,
    /// SIMD groups of one threadgroup that split the input dimension of an `m == 1` projection in
    /// the narrow range (`qmv_splitk_*` kernels, one output row per threadgroup), multiplying the
    /// parallelism of short, latency-bound matrix-vector products; `1` keeps `qmv_narrow`.
    pub qmv_split_k_warps: u32,
    /// Output rows per SIMD group of the warp-per-rows decode kernels.
    pub rows: SimdgroupRows,
    /// Open decode and MTP batches with `concurrent: true` so backends with DAG graphs (CUDA)
    /// overlap independent kernels between explicit barriers.
    pub concurrent_decode: bool,
    /// Fuse HC deferred inject + grouped RMSNorm + `hc.down` into one kernel (`S = 1..=4`).
    pub fuse_hc_inject_norm_down: bool,
    /// Fuse MoE router matvec + top-k softmax into one multi-block kernel (`S <= 16`).
    pub fuse_moe_router_topk: bool,
    /// Fuse `shared_expert.down_proj` into `moe_down_combine_4b` (`S = 1..=4`).
    pub fuse_moe_shared_down: bool,
    /// Use multi-block argmax over large vocabularies (`S <= 16`).
    pub multiblock_argmax: bool,
}

/// Output rows each SIMD group computes in the warp-per-rows decode kernels. The launchers size
/// their grids from these counts and each backend compiles its kernels for exactly them: few rows
/// per SIMD group multiply the parallelism of short, latency-bound products on wide GPUs, many rows
/// share each activation load on narrow ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimdgroupRows {
    /// `moe_router_matvec_bf16_native` router logits.
    pub moe_router: u32,
    /// `moe_gate_up_swiglu_qmv_4b` intermediate rows (one gate and one up row each).
    pub moe_gate_up: u32,
    /// `moe_down_combine_qmv_4b` output rows.
    pub moe_down: u32,
    /// `moe_shared_gate_up_swiglu_*` activation rows (one gate and one up row each).
    pub moe_shared: u32,
    /// `hc_up_post_mix_*` output columns, indexed by token count `S - 1` for `S = 1..=4`.
    pub hc_up: [u32; 4],
}

impl LaunchTuning {
    /// Whether an `m == 1` projection of shape `[out_dim, in_dim]` should use the narrow kernel.
    #[must_use]
    pub const fn prefer_narrow_qmv(self, out_dim: u32, in_dim: u32) -> bool {
        out_dim <= self.narrow_qmv_max_n && in_dim >= self.narrow_qmv_min_k
    }
}

/// A GPU device context: allocation, command submission, residency, and kernel loading.
pub trait Backend: fmt::Debug + Sized + 'static {
    /// Owned device allocation.
    type Buffer: DeviceBuffer<Self>;
    /// Borrowed, bounds-checked byte range of a [`Self::Buffer`] bound to kernels.
    type View<'a>: DeviceView;
    /// Recorder for one batch of kernel launches.
    type Batch: CommandList + KernelEncoder<Self>;
    /// A loaded kernel entry point, bound with [`KernelEncoder::set_kernel`].
    type Kernel: fmt::Debug;
    /// Handle keeping a set of buffers resident in device memory.
    type Residency: ResidencySet;

    /// Short backend name for diagnostics (e.g. `"Metal"`, `"CUDA"`).
    const NAME: &'static str;

    /// Opens the host's default GPU device.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::NoDevice`] when no device is usable, or a creation error.
    fn open() -> Result<Self>;

    /// Human-readable device name.
    fn device_name(&self) -> &str;

    /// Hardware capabilities of the device.
    fn caps(&self) -> DeviceCaps;

    /// Launch heuristics the shared kernel launchers consult on this device.
    fn launch_tuning(&self) -> LaunchTuning;

    /// Size in bytes of the embedded kernel library (compiled or source form).
    fn kernel_library_bytes(&self) -> usize;

    /// Bytes currently allocated on the device by this process.
    fn current_allocated_bytes(&self) -> usize;

    /// Recommended upper bound for the resident working set in bytes.
    fn recommended_max_working_set_bytes(&self) -> u64;

    /// Allocates `len_bytes` with the given placement. Contents are unspecified.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] when the device refuses the allocation.
    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> Result<Self::Buffer>;

    /// Allocates a zero-initialized buffer of `len_bytes` with the given placement (e.g. for
    /// recurrent/conv states and device atomic completion counters).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] when the device refuses the allocation.
    fn alloc_zeroed_buffer(&self, len_bytes: usize, placement: Placement) -> Result<Self::Buffer>;

    /// Allocates a [`Placement::Host`] buffer initialized from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] when the device refuses the allocation.
    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<Self::Buffer>;

    /// Starts recording a batch of kernel launches.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::CreationFailed`] when the driver cannot create a recorder.
    fn begin(&self, opts: BatchOptions) -> Result<Self::Batch>;

    /// Starts a serial batch that retains every bound buffer.
    ///
    /// # Errors
    ///
    /// See [`Self::begin`].
    fn begin_batch(&self) -> Result<Self::Batch> {
        self.begin(BatchOptions::default())
    }

    /// Starts a concurrent batch; `caller_keeps_alive` skips per-batch buffer retention.
    ///
    /// # Errors
    ///
    /// See [`Self::begin`].
    fn begin_concurrent_batch(&self, caller_keeps_alive: bool) -> Result<Self::Batch> {
        self.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive,
        })
    }

    /// Starts a serial batch whose buffers the caller keeps alive until completion.
    ///
    /// # Errors
    ///
    /// See [`Self::begin`].
    fn begin_unretained_batch(&self) -> Result<Self::Batch> {
        self.begin(BatchOptions {
            concurrent: false,
            caller_keeps_alive: true,
        })
    }

    /// Keeps `buffers` resident in device memory for as long as the returned handle lives.
    ///
    /// # Errors
    ///
    /// Returns a creation error when the driver cannot build the residency set.
    fn wire_buffers(&self, buffers: &[&Self::Buffer]) -> Result<Self::Residency>;

    /// Shortens the borrow of a view. Views are covariant in their lifetime, but a generic
    /// associated type cannot declare that, so code unifying views of different borrows (an
    /// optional caller view versus a scratch slot) goes through this identity coercion.
    fn reborrow<'short, 'long: 'short>(view: Self::View<'long>) -> Self::View<'short>;

    /// Loads the kernel entry point `name` from the backend's embedded kernel library.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Pipeline`] when the kernel is missing or fails to build.
    fn kernel(&self, name: &str) -> Result<Self::Kernel>;
}

/// An owned device allocation.
///
/// Host accessors ([`Self::as_bytes`], [`Self::write_slice`], ...) require
/// [`Placement::Host`] and expect the caller to have waited for every GPU write to the buffer.
pub trait DeviceBuffer<B: Backend>: fmt::Debug + Sized {
    /// Logical length in bytes.
    fn len_bytes(&self) -> usize;

    /// Placement the buffer was allocated with.
    fn placement(&self) -> Placement;

    /// View covering the whole buffer.
    fn view(&self) -> B::View<'_>;

    /// Bounds-checked view of `offset..offset + len_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] when the range exceeds the buffer.
    fn slice(&self, offset: usize, len_bytes: usize) -> Result<B::View<'_>>;

    /// Owned alias of `offset..offset + len_bytes` sharing the same allocation (no copy).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] when the range exceeds the buffer.
    fn slice_owned(&self, offset: usize, len_bytes: usize) -> Result<Self>;

    /// Host bytes of a [`Placement::Host`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers.
    fn as_bytes(&self) -> Result<&[u8]>;

    /// Mutable host bytes of a [`Placement::Host`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers.
    fn as_mut_bytes(&mut self) -> Result<&mut [u8]>;

    /// Copies the whole buffer into a typed host vector.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers or a length that is
    /// not a multiple of `size_of::<T>()`.
    fn to_vec<T: Copy + Default>(&self) -> Result<Vec<T>>;

    /// Writes `data` into the prefix of the buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers or oversized data.
    fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()>;

    /// Reads element `index` of type `T`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers or an out-of-range
    /// index.
    fn read_scalar<T: Copy + Default>(&self, index: usize) -> Result<T>;

    /// Copies the first `dst.len()` elements into `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers or a buffer smaller
    /// than `dst`.
    fn read_into<T: Copy>(&self, dst: &mut [T]) -> Result<()>;
}

/// A borrowed byte range of a device buffer, cheap to copy and bind. Two views are equal when
/// they cover the same byte range of the same allocation.
pub trait DeviceView: Copy + PartialEq + fmt::Debug {
    /// Length in bytes.
    fn len_bytes(&self) -> usize;

    /// Bounds-checked sub-range `rel_offset..rel_offset + len_bytes` of this view.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] when the range exceeds the view.
    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> Result<Self>;
}

/// Records kernel launches and submits them as one unit of GPU work.
pub trait CommandList: fmt::Debug + Sized {
    /// Handle to submitted, possibly still running work.
    type Pending: PendingWork;

    /// Orders every launch recorded after the barrier after every launch recorded before it.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open.
    fn barrier(&mut self) -> Result<()>;

    /// Number of kernel launches recorded so far.
    fn dispatch_count(&self) -> usize;

    /// Submits the recorded work without waiting.
    fn commit_async(self) -> Self::Pending;

    /// Submits the recorded work and blocks until it completes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Execution`] when the GPU reports a failure.
    fn commit_and_wait(self) -> Result<()>;
}

/// Records individual kernel launches for the shared [`crate::Qwen4Kernels`] launchers.
///
/// Arguments bound with [`Self::set_buffer`] and [`Self::set_bytes`] stay bound across
/// dispatches until rebound, like a Metal compute encoder. Argument `index` is the kernel's
/// parameter position.
pub trait KernelEncoder<B: Backend> {
    /// Selects the kernel subsequent dispatches launch.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open.
    fn set_kernel(&mut self, kernel: &B::Kernel) -> Result<()>;

    /// Binds a buffer view as argument `index`.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open or `index` is out of range.
    fn set_buffer(&mut self, index: usize, view: B::View<'_>) -> Result<()>;

    /// Binds a small `Copy` uniform (at most 4 KiB) by value as argument `index`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] when the value is too large.
    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()>;

    /// Launches the bound kernel over exactly `grid` threads in threadgroups of `threadgroup`.
    ///
    /// # Errors
    ///
    /// Returns an error when no kernel is bound or the grid exceeds device limits.
    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()>;

    /// Launches the bound kernel over `threadgroups` threadgroups of `threadgroup` threads.
    ///
    /// # Errors
    ///
    /// Returns an error when no kernel is bound or the grid exceeds device limits.
    fn dispatch_threadgroups(
        &mut self,
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()>;
}

/// Submitted GPU work that can be awaited.
pub trait PendingWork: fmt::Debug {
    /// Blocks until the work completes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Execution`] when the GPU reports a failure.
    fn wait(self) -> Result<()>;
}

/// A live residency set keeping buffers in device memory.
pub trait ResidencySet: fmt::Debug {
    /// Total bytes kept resident.
    fn allocated_bytes(&self) -> u64;

    /// Number of buffers in the set.
    fn buffer_count(&self) -> usize;
}
