//! CUDA device context: driver context, stream, kernel module, and the
//! [`qwen4_rs_backend::Backend`] implementation (`clade:DES-439` §8).

use std::{
    fmt,
    sync::{Arc, Mutex, OnceLock, atomic::AtomicUsize},
};

use cudarc::driver::{
    CudaContext as DriverContext, CudaFunction, CudaModule, CudaStream, result, sys,
};
use qwen4_rs_backend::{
    Backend, BackendError, BatchOptions, DeviceBuffer, DeviceCaps, LaunchTuning, Placement,
    ResidencySet, Result, SimdgroupRows,
};

use crate::{
    batch::{BatchStorage, CommandBatch},
    buffer::{Allocation, CudaBuffer, CudaView},
    graph::GraphCache,
    library,
};

/// Streaming multiprocessors at or above which a GPU counts as wide.
const WIDE_GPU_SM_COUNT: u32 = 64;
/// `m == 1` projections use the narrow matrix-vector kernel while they would otherwise launch
/// fewer than this many 16-row blocks per SM.
const NARROW_QMV_BLOCKS_PER_SM: u32 = 4;
/// Warps splitting the input dimension of a narrow `m == 1` projection (`qmv_splitk_*`).
const QMV_SPLIT_K_WARPS: u32 = 4;
/// Environment variable that disables CUDA graph replay when set to `0` (for A/B measurements).
const GRAPHS_ENV: &str = "QWEN4_CUDA_GRAPHS";

/// A loaded CUDA kernel entry point.
#[derive(Clone)]
pub struct CudaKernel {
    name: Arc<str>,
    module: Arc<CudaModule>,
    raw: sys::CUfunction,
    _function: CudaFunction,
}

impl fmt::Debug for CudaKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaKernel")
            .field("name", &self.name)
            .finish()
    }
}

impl CudaKernel {
    /// Kernel symbol name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    pub(crate) const fn cu_function(&self) -> sys::CUfunction {
        self.raw
    }

    pub(crate) const fn module(&self) -> &Arc<CudaModule> {
        &self.module
    }
}

/// NVIDIA CUDA execution context: one device, one in-order stream, and the NVRTC-compiled kernel
/// module.
pub struct CudaContext {
    // Dropped first: the cached graphs reference the module's functions.
    graphs: Arc<Mutex<GraphCache>>,
    batch_pool: Arc<Mutex<Option<BatchStorage>>>,
    ctx: Arc<DriverContext>,
    stream: Arc<CudaStream>,
    module: OnceLock<Arc<CudaModule>>,
    device_name: String,
    compute_capability: (i32, i32),
    sm_count: u32,
    total_mem: usize,
    allocated: Arc<AtomicUsize>,
}

impl fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaContext")
            .field("device_name", &self.device_name)
            .field("compute_capability", &self.compute_capability)
            .field("sm_count", &self.sm_count)
            .field("graphs", &self.graphs)
            .finish_non_exhaustive()
    }
}

/// Maps a driver error from `op` to a creation failure.
fn creation(op: &'static str) -> impl FnOnce(result::DriverError) -> BackendError {
    move |err| BackendError::CreationFailed(format!("{op} failed: {err}"))
}

impl CudaContext {
    /// Opens CUDA device `ordinal`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::NoDevice`] when the CUDA driver or NVRTC library is missing or the
    /// device does not exist, and [`BackendError::CreationFailed`] when the device lacks
    /// concurrent managed memory access (required by [`Placement::Host`]).
    pub fn with_ordinal(ordinal: usize) -> Result<Self> {
        // SAFETY: probing for the shared libraries only attempts to `dlopen` them.
        #[allow(unsafe_code)]
        let libraries_present = unsafe {
            cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
        };
        if !libraries_present {
            return Err(BackendError::NoDevice);
        }
        let count = DriverContext::device_count().map_err(|_| BackendError::NoDevice)?;
        if usize::try_from(count).map_or(true, |count| ordinal >= count) {
            return Err(BackendError::NoDevice);
        }
        let ctx = DriverContext::new(ordinal).map_err(creation("cuCtxCreate"))?;
        // Buffers are raw allocations ordered by the single stream; cudarc's per-slice event
        // tracking would only add overhead.
        // SAFETY: no cudarc `CudaSlice` is ever created on this context.
        #[allow(unsafe_code)]
        unsafe {
            ctx.disable_event_tracking();
        }
        let attr = |a| ctx.attribute(a).map_err(creation("cuDeviceGetAttribute"));
        if attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS)? == 0 {
            return Err(BackendError::CreationFailed(
                "device lacks concurrent managed memory access (requires Linux and Pascal or \
                 newer)"
                    .to_owned(),
            ));
        }
        let sm_count = u32::try_from(attr(
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?)
        .unwrap_or(1);
        let device_name = ctx.name().map_err(creation("cuDeviceGetName"))?;
        let compute_capability = ctx
            .compute_capability()
            .map_err(creation("cuDeviceGetAttribute"))?;
        let total_mem = ctx.total_mem().map_err(creation("cuDeviceTotalMem"))?;
        let stream = ctx.new_stream().map_err(creation("cuStreamCreate"))?;
        tracing::info!(
            device = %device_name,
            compute_capability = ?compute_capability,
            sm_count,
            total_mem_mib = total_mem / (1024 * 1024),
            "opened CUDA device"
        );
        let graphs_enabled = std::env::var(GRAPHS_ENV).map_or(true, |v| v != "0");
        Ok(Self {
            graphs: Arc::new(Mutex::new(GraphCache::new(
                Arc::clone(&ctx),
                graphs_enabled,
            ))),
            batch_pool: Arc::new(Mutex::new(None)),
            ctx,
            stream,
            module: OnceLock::new(),
            device_name,
            compute_capability,
            sm_count,
            total_mem,
            allocated: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Compute capability `(major, minor)` of the device.
    #[must_use]
    pub const fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Number of streaming multiprocessors.
    #[must_use]
    pub const fn sm_count(&self) -> u32 {
        self.sm_count
    }

    /// The kernel module, compiling it with NVRTC on first use.
    fn module(&self) -> Result<&Arc<CudaModule>> {
        if let Some(module) = self.module.get() {
            return Ok(module);
        }
        let (major, minor) = self.compute_capability;
        let started = std::time::Instant::now();
        let ptx = library::compile(major, minor)?;
        let module = self
            .ctx
            .load_module(ptx)
            .map_err(|err| BackendError::Pipeline {
                name: "qwen4_kernels".to_owned(),
                reason: format!("cuModuleLoadData failed: {err}"),
            })?;
        tracing::info!(
            compute_capability = %format_args!("{major}.{minor}"),
            elapsed_ms = started.elapsed().as_millis(),
            "compiled CUDA kernel library"
        );
        // A concurrent first use may have won the race; either module is equivalent.
        Ok(self.module.get_or_init(|| module))
    }
}

/// Bytes kept resident by [`CudaContext::wire_buffers`].
#[derive(Debug)]
pub struct CudaResidencySet {
    allocated_bytes: u64,
    buffer_count: usize,
}

impl ResidencySet for CudaResidencySet {
    fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    fn buffer_count(&self) -> usize {
        self.buffer_count
    }
}

impl Backend for CudaContext {
    type Buffer = CudaBuffer;
    type View<'a> = CudaView<'a>;
    type Batch = CommandBatch;
    type Kernel = CudaKernel;
    type Residency = CudaResidencySet;

    const NAME: &'static str = "CUDA";

    fn open() -> Result<Self> {
        Self::with_ordinal(0)
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            // The CUDA kernels run on the SIMT cores; none uses tensor cores.
            has_matrix_units: false,
            has_native_bf16: self.compute_capability.0 >= 8,
            is_wide_gpu: self.sm_count >= WIDE_GPU_SM_COUNT,
        }
    }

    fn launch_tuning(&self) -> LaunchTuning {
        // `qmv_affine` covers 16 rows per block: switch to the 4-row `qmv_narrow` blocks while
        // the wide kernel would leave SMs short of blocks.
        LaunchTuning {
            narrow_qmv_max_n: self.sm_count.saturating_mul(16 * NARROW_QMV_BLOCKS_PER_SM),
            narrow_qmv_min_k: 0,
            // A narrow row is short (K = 2048 is 2 KiB at 8 bits): four warps per row give the
            // A100 four times the memory-level parallelism of one warp per row.
            qmv_split_k_warps: QMV_SPLIT_K_WARPS,
            // Must match the CUDA kernels' compile-time row counts: one router logit, MoE gate/up,
            // MoE down row, shared-expert row, and HC column per warp so the A100 keeps thousands
            // of warps in flight with low register pressure.
            rows: SimdgroupRows {
                moe_router: 1,
                moe_gate_up: 1,
                moe_down: 1,
                moe_shared: 1,
                hc_up: [1; 4],
            },
            concurrent_decode: true,
            fuse_hc_inject_norm_down: true,
            fuse_moe_router_topk: true,
            fuse_moe_shared_down: true,
            multiblock_argmax: true,
        }
    }

    fn kernel_library_bytes(&self) -> usize {
        library::source_bytes()
    }

    fn current_allocated_bytes(&self) -> usize {
        self.allocated.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.total_mem as u64
    }

    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> Result<CudaBuffer> {
        let alloc = Allocation::new(&self.ctx, len_bytes, placement, &self.allocated)?;
        Ok(CudaBuffer::new(Arc::new(alloc), len_bytes))
    }

    fn alloc_zeroed_buffer(&self, len_bytes: usize, placement: Placement) -> Result<CudaBuffer> {
        let mut buf = self.alloc_buffer(len_bytes, placement)?;
        if buf.allocation().len_bytes() > 0 {
            if placement == Placement::Host {
                buf.as_mut_bytes()?.fill(0);
            } else {
                self.ctx.bind_to_thread().map_err(|err| {
                    BackendError::Allocation(format!("cuCtxSetCurrent failed: {err}"))
                })?;
                // SAFETY: `buf.allocation()` is a live device allocation of `len_bytes` bytes; the
                // context is bound and `self.stream` is valid. Ordering the memset on `self.stream`
                // guarantees every subsequent launch on this context sees zeroes.
                #[allow(unsafe_code)]
                unsafe {
                    sys::cuMemsetD8Async(
                        buf.allocation().ptr(),
                        0,
                        buf.allocation().len_bytes(),
                        self.stream.cu_stream(),
                    )
                }
                .result()
                .map_err(|err| {
                    BackendError::Allocation(format!("cuMemsetD8Async failed: {err}"))
                })?;
            }
        }
        Ok(buf)
    }

    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<CudaBuffer> {
        let mut buf = self.alloc_buffer(size_of_val(data), Placement::Host)?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    fn begin(&self, opts: BatchOptions) -> Result<CommandBatch> {
        Ok(CommandBatch::new(
            Arc::clone(&self.stream),
            Arc::clone(&self.graphs),
            Arc::clone(&self.batch_pool),
            opts,
        ))
    }

    /// Prefers device memory for every managed buffer and prefetches it there on the stream, so
    /// the first kernels touching the weights do not fault pages in one by one.
    fn wire_buffers(&self, buffers: &[&CudaBuffer]) -> Result<CudaResidencySet> {
        self.ctx
            .bind_to_thread()
            .map_err(creation("cuCtxSetCurrent"))?;
        let device = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: i32::try_from(self.ctx.ordinal()).unwrap_or(0),
        };
        let mut seen: Vec<sys::CUdeviceptr> = Vec::with_capacity(buffers.len());
        let mut allocated_bytes = 0_u64;
        for buf in buffers {
            let alloc = buf.allocation();
            if seen.contains(&alloc.ptr()) {
                continue;
            }
            seen.push(alloc.ptr());
            allocated_bytes = allocated_bytes.saturating_add(alloc.len_bytes() as u64);
            if alloc.placement() != Placement::Host {
                continue;
            }
            // SAFETY: `ptr`/`len_bytes` describe exactly one live managed allocation; the stream
            // belongs to this context.
            #[allow(unsafe_code)]
            unsafe {
                result::mem_advise(
                    alloc.ptr(),
                    alloc.len_bytes(),
                    sys::CUmem_advise::CU_MEM_ADVISE_SET_PREFERRED_LOCATION,
                    device,
                )
                .and_then(|()| {
                    result::mem_prefetch_async(
                        alloc.ptr(),
                        alloc.len_bytes(),
                        device,
                        self.stream.cu_stream(),
                    )
                })
            }
            .map_err(creation("cuMemPrefetchAsync"))?;
        }
        self.stream
            .synchronize()
            .map_err(creation("cuStreamSynchronize"))?;
        Ok(CudaResidencySet {
            allocated_bytes,
            buffer_count: seen.len(),
        })
    }

    fn reborrow<'short, 'long: 'short>(view: CudaView<'long>) -> CudaView<'short> {
        view
    }

    fn kernel(&self, name: &str) -> Result<CudaKernel> {
        let module = Arc::clone(self.module()?);
        let function = module
            .load_function(name)
            .map_err(|err| BackendError::Pipeline {
                name: name.to_owned(),
                reason: format!("kernel not found in the CUDA module: {err}"),
            })?;
        let raw = function.cu_function();
        Ok(CudaKernel {
            name: Arc::from(name),
            module,
            raw,
            _function: function,
        })
    }
}
