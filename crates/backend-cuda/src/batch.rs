//! Stream-ordered CUDA command lists (`clade:DES-439` §4.2).
//!
//! A [`CommandBatch`] records launches like a Metal compute encoder and submits them to the
//! context's stream on commit, so host writes made between recording and commit are visible to the
//! kernels exactly as on Metal. A batch whose launch sequence recurs is replayed as a CUDA graph
//! (see [`crate::graph`]); other batches issue their launches in order on the stream, which
//! satisfies every barrier the caller places.

use std::{
    ffi::c_void,
    fmt,
    sync::{Arc, Mutex, PoisonError},
};

use cudarc::driver::{CudaEvent, CudaFunction, CudaStream, result, sys};
use qwen4_rs_backend::{
    BackendError, BatchOptions, CommandList, KernelEncoder, PendingWork, Result,
};

use crate::{
    buffer::{Allocation, CudaView},
    context::{CudaContext, CudaKernel},
    graph::{GraphCache, Launch, Recorded},
};

/// Largest uniform accepted by [`KernelEncoder::set_bytes`] (CUDA's kernel parameter space is
/// 4 KiB; the Qwen4 uniforms are far smaller).
const MAX_UNIFORM_BYTES: usize = 256;
/// CUDA's limit on `gridDim.y` and `gridDim.z`.
const MAX_GRID_YZ: u32 = 65_535;
/// CUDA's limit on `gridDim.x`.
const MAX_GRID_X: u32 = i32::MAX as u32;
/// CUDA's limit on threads per block.
const MAX_BLOCK_THREADS: usize = 1024;

/// One bound kernel argument.
#[derive(Clone, Copy)]
enum Slot {
    Unbound,
    Ptr(sys::CUdeviceptr),
    /// `len` bytes stored at byte offset `start` of `CommandBatch::uniforms`.
    Bytes {
        start: usize,
        len: usize,
    },
}

/// Records kernel launches and submits them to the context's stream.
pub struct CommandBatch {
    stream: Arc<CudaStream>,
    graphs: Arc<Mutex<GraphCache>>,
    retain: bool,
    concurrent: bool,
    kernel: Option<CudaFunction>,
    slots: Vec<Slot>,
    /// Bytes of every uniform set on this batch, referenced by `Slot::Bytes`.
    uniforms: Vec<u8>,
    /// Kernel parameter storage (8-byte aligned words) for every recorded launch.
    args: Vec<u64>,
    /// Word offset of each kernel parameter, indexed by `Launch::params`.
    param_offsets: Vec<usize>,
    launches: Vec<Launch>,
    /// Launch indices at which a barrier was placed (sorted, deduplicated).
    barriers: Vec<usize>,
    /// Kernels referenced by recorded launches, kept loaded until submission.
    functions: Vec<CudaFunction>,
    /// Allocations bound while `retain` is set, kept alive until the batch completes.
    keep_alive: Vec<Arc<Allocation>>,
    dispatch_count: usize,
}

impl fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandBatch")
            .field("concurrent", &self.concurrent)
            .field("retain", &self.retain)
            .field("dispatch_count", &self.dispatch_count)
            .finish_non_exhaustive()
    }
}

impl CommandBatch {
    /// Opens an empty batch on `stream`.
    pub(crate) fn new(
        stream: Arc<CudaStream>,
        graphs: Arc<Mutex<GraphCache>>,
        opts: BatchOptions,
    ) -> Self {
        Self {
            stream,
            graphs,
            retain: !opts.caller_keeps_alive,
            concurrent: opts.concurrent,
            kernel: None,
            slots: Vec::with_capacity(16),
            uniforms: Vec::with_capacity(4096),
            args: Vec::with_capacity(4096),
            param_offsets: Vec::with_capacity(2048),
            launches: Vec::with_capacity(256),
            barriers: Vec::with_capacity(256),
            functions: Vec::with_capacity(256),
            keep_alive: Vec::new(),
            dispatch_count: 0,
        }
    }

    fn slot_mut(&mut self, index: usize) -> &mut Slot {
        if index >= self.slots.len() {
            self.slots.resize(index + 1, Slot::Unbound);
        }
        // `resize` above guarantees the index exists.
        &mut self.slots[index]
    }

    /// Appends `bytes` as one 8-byte aligned kernel parameter and records its offset.
    fn push_param(args: &mut Vec<u64>, param_offsets: &mut Vec<usize>, bytes: &[u8]) {
        param_offsets.push(args.len());
        let (words, tail) = bytes.as_chunks::<8>();
        args.extend(words.iter().map(|w| u64::from_ne_bytes(*w)));
        if !tail.is_empty() {
            let mut word = [0_u8; 8];
            word[..tail.len()].copy_from_slice(tail);
            args.push(u64::from_ne_bytes(word));
        }
    }

    /// Records the bound kernel over `blocks` blocks of `block` threads covering exactly
    /// `threads` Metal threads, splitting grids taller than CUDA's y/z limits into several launches
    /// that each pass their first block (`q4_block_offset`).
    fn record(
        &mut self,
        blocks: (usize, usize, usize),
        block: (usize, usize, usize),
        threads: (usize, usize, usize),
    ) -> Result<()> {
        let kernel = self
            .kernel
            .clone()
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CommandBatch::dispatch",
                reason: "no kernel bound".to_owned(),
            })?;
        let invalid = |reason: String| BackendError::InvalidArgs {
            kernel: "CommandBatch::dispatch",
            reason,
        };
        let block_threads = block
            .0
            .checked_mul(block.1)
            .and_then(|v| v.checked_mul(block.2));
        if block.0 == 0
            || block.1 == 0
            || block.2 == 0
            || block_threads.is_none_or(|t| t > MAX_BLOCK_THREADS)
        {
            return Err(invalid(format!("invalid threadgroup {block:?}")));
        }
        let to_u32 = |v: usize, what: &str| {
            u32::try_from(v).map_err(|_| invalid(format!("{what} {v} exceeds u32")))
        };
        let blocks = (
            to_u32(blocks.0, "grid.x")?,
            to_u32(blocks.1, "grid.y")?,
            to_u32(blocks.2, "grid.z")?,
        );
        let block = (
            to_u32(block.0, "block.x")?,
            to_u32(block.1, "block.y")?,
            to_u32(block.2, "block.z")?,
        );
        let threads = [
            to_u32(threads.0, "threads.x")?,
            to_u32(threads.1, "threads.y")?,
            to_u32(threads.2, "threads.z")?,
        ];
        if blocks.0 > MAX_GRID_X {
            return Err(invalid(format!("grid.x {} exceeds {MAX_GRID_X}", blocks.0)));
        }
        if blocks.0 == 0 || blocks.1 == 0 || blocks.2 == 0 {
            // Metal treats an empty grid as a no-op.
            self.dispatch_count = self.dispatch_count.saturating_add(1);
            return Ok(());
        }
        if let Some(i) = self.slots.iter().position(|s| matches!(s, Slot::Unbound)) {
            return Err(invalid(format!(
                "argument {i} of {} is not bound",
                self.slots.len()
            )));
        }

        let function = kernel.cu_function();
        let mut z0 = 0;
        while z0 < blocks.2 {
            let gz = (blocks.2 - z0).min(MAX_GRID_YZ);
            let mut y0 = 0;
            while y0 < blocks.1 {
                let gy = (blocks.1 - y0).min(MAX_GRID_YZ);
                let start = self.param_offsets.len();
                let grid_words = [threads[0], threads[1], threads[2], 0];
                let offset_words = [0_u32, y0, z0, 0];
                Self::push_param(
                    &mut self.args,
                    &mut self.param_offsets,
                    &u32s_to_bytes(&grid_words),
                );
                Self::push_param(
                    &mut self.args,
                    &mut self.param_offsets,
                    &u32s_to_bytes(&offset_words),
                );
                for slot in &self.slots {
                    match *slot {
                        Slot::Ptr(ptr) => {
                            Self::push_param(
                                &mut self.args,
                                &mut self.param_offsets,
                                &ptr.to_ne_bytes(),
                            );
                        }
                        Slot::Bytes { start, len } => {
                            let bytes = self.uniforms.get(start..start + len).unwrap_or_default();
                            Self::push_param(&mut self.args, &mut self.param_offsets, bytes);
                        }
                        Slot::Unbound => {}
                    }
                }
                self.launches.push(Launch {
                    function,
                    grid: (blocks.0, gy, gz),
                    block,
                    params: start..self.param_offsets.len(),
                });
                y0 += gy;
            }
            z0 += gz;
        }
        self.functions.push(kernel);
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(())
    }

    /// Issues every recorded launch on the stream.
    fn submit(&mut self) -> Result<()> {
        if self.launches.is_empty() {
            return Ok(());
        }
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let stream = self.stream.cu_stream();
        let mut recorded = Recorded {
            launches: &self.launches,
            param_offsets: &self.param_offsets,
            args: &mut self.args,
            barriers: &self.barriers,
            concurrent: self.concurrent,
        };
        if self
            .graphs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .launch(&mut recorded, stream)?
        {
            return Ok(());
        }
        let base = self.args.as_mut_ptr();
        let mut params: Vec<*mut c_void> = Vec::with_capacity(32);
        for launch in &self.launches {
            params.clear();
            for &word in self
                .param_offsets
                .get(launch.params.clone())
                .unwrap_or_default()
            {
                // SAFETY: every offset was recorded by `push_param` and indexes `self.args`, which
                // is not resized while the pointers are in use.
                #[allow(unsafe_code)]
                params.push(unsafe { base.add(word) }.cast::<c_void>());
            }
            // SAFETY: `function` belongs to a module kept loaded by `self.functions`; `params`
            // holds one pointer per kernel parameter in declaration order (grid, block offset, then
            // the Metal buffer indices), each pointing at storage of at least the parameter's size
            // that outlives the call (the driver copies parameters at launch). Buffer arguments are
            // live device addresses kept alive by the caller or `keep_alive`.
            #[allow(unsafe_code)]
            unsafe {
                result::launch_kernel(
                    launch.function,
                    launch.grid,
                    launch.block,
                    0,
                    stream,
                    &mut params,
                )
            }
            .map_err(|err| BackendError::Execution(format!("cuLaunchKernel failed: {err}")))?;
        }
        Ok(())
    }
}

/// Native-endian bytes of four `u32` words (one `uint3` parameter padded to 16 bytes).
fn u32s_to_bytes(words: &[u32; 4]) -> [u8; 16] {
    let mut out = [0_u8; 16];
    for (dst, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *dst = w.to_ne_bytes();
    }
    out
}

impl KernelEncoder<CudaContext> for CommandBatch {
    fn set_kernel(&mut self, kernel: &CudaKernel) -> Result<()> {
        self.kernel = Some(kernel.function().clone());
        Ok(())
    }

    fn set_buffer(&mut self, index: usize, view: CudaView<'_>) -> Result<()> {
        if self.retain {
            self.keep_alive.push(Arc::clone(view.allocation()));
        }
        *self.slot_mut(index) = Slot::Ptr(view.device_ptr());
        Ok(())
    }

    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        let len = size_of::<T>();
        if len > MAX_UNIFORM_BYTES {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::set_bytes",
                reason: format!("uniform of {len} bytes exceeds {MAX_UNIFORM_BYTES} bytes"),
            });
        }
        let start = self.uniforms.len();
        self.uniforms.resize(start + len, 0);
        let dst = self.uniforms.get_mut(start..).unwrap_or_default();
        // SAFETY: `T: Copy` has `len` initialized bytes (the Qwen4 uniforms are padding-free
        // `#[repr(C)]` structs and scalars); `dst` holds exactly `len` bytes and does not overlap
        // `value`.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::from_ref(value).cast::<u8>(),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        *self.slot_mut(index) = Slot::Bytes { start, len };
        Ok(())
    }

    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        let blocks = (
            grid.0.div_ceil(threadgroup.0.max(1)),
            grid.1.div_ceil(threadgroup.1.max(1)),
            grid.2.div_ceil(threadgroup.2.max(1)),
        );
        self.record(blocks, threadgroup, grid)
    }

    fn dispatch_threadgroups(
        &mut self,
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        let invalid = || BackendError::InvalidArgs {
            kernel: "CommandBatch::dispatch_threadgroups",
            reason: format!("grid {threadgroups:?} x {threadgroup:?} overflows"),
        };
        let threads = (
            threadgroups
                .0
                .checked_mul(threadgroup.0)
                .ok_or_else(invalid)?,
            threadgroups
                .1
                .checked_mul(threadgroup.1)
                .ok_or_else(invalid)?,
            threadgroups
                .2
                .checked_mul(threadgroup.2)
                .ok_or_else(invalid)?,
        );
        self.record(threadgroups, threadgroup, threads)
    }
}

impl CommandList for CommandBatch {
    type Pending = CommittedBatch;

    fn barrier(&mut self) -> Result<()> {
        // Direct submission runs launches in recording order anyway; graph replay of a concurrent
        // batch turns the barriers into dependencies.
        let at = self.launches.len();
        if at > 0 && self.barriers.last() != Some(&at) {
            self.barriers.push(at);
        }
        Ok(())
    }

    fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    fn commit_async(mut self) -> CommittedBatch {
        let event = self.submit().and_then(|()| {
            self.stream
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(|err| BackendError::Execution(format!("cuEventRecord failed: {err}")))
        });
        CommittedBatch {
            event,
            _keep_alive: std::mem::take(&mut self.keep_alive),
        }
    }

    fn commit_and_wait(self) -> Result<()> {
        self.commit_async().wait()
    }
}

/// Submitted CUDA work, tracked by an event recorded after its last launch.
pub struct CommittedBatch {
    event: Result<CudaEvent>,
    _keep_alive: Vec<Arc<Allocation>>,
}

impl fmt::Debug for CommittedBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommittedBatch")
            .field("submitted", &self.event.is_ok())
            .finish_non_exhaustive()
    }
}

impl PendingWork for CommittedBatch {
    fn wait(self) -> Result<()> {
        let event = self.event?;
        event
            .synchronize()
            .map_err(|err| BackendError::Execution(format!("CUDA batch failed: {err}")))
    }
}
