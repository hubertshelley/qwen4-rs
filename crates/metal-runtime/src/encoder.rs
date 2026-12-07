//! Single-encoder Metal command batch recorder (`clade:DES-398` Phase M0).
//!
//! Encodes an entire sequence of GPU dispatches into ONE `MTLCommandBuffer` + ONE
//! `MTLComputeCommandEncoder` without intermediate graph construction or memory-pool overhead.

use std::{fmt, ptr::NonNull};

use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLSize,
};

use crate::{
    buffer::BufferView,
    context::ComputePipeline,
    error::{MetalError, Result},
};

/// One in-flight `MTLCommandBuffer` paired with an open `MTLComputeCommandEncoder`.
pub struct CommandBatch {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    dispatch_count: usize,
}

impl fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandBatch")
            .field("dispatch_count", &self.dispatch_count)
            .field("open", &self.encoder.is_some())
            .finish()
    }
}

impl CommandBatch {
    /// Creates a new command buffer and opens its compute command encoder.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] if Metal fails to allocate the buffer or encoder.
    pub(crate) fn new(queue: &ProtocolObject<dyn MTLCommandQueue>) -> Result<Self> {
        autoreleasepool(|_| {
            let cmd_buf = queue.commandBuffer().ok_or_else(|| {
                MetalError::CreationFailed("commandBuffer returned nil".to_owned())
            })?;
            let encoder = cmd_buf.computeCommandEncoder().ok_or_else(|| {
                MetalError::CreationFailed("computeCommandEncoder returned nil".to_owned())
            })?;
            Ok(Self {
                cmd_buf,
                encoder: Some(encoder),
                dispatch_count: 0,
            })
        })
    }

    fn enc(&self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        self.encoder
            .as_deref()
            .ok_or_else(|| MetalError::Execution("compute encoder already ended".to_owned()))
    }

    /// Sets the active compute pipeline state on the encoder.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been finalized.
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) -> Result<()> {
        self.enc()?.setComputePipelineState(pipeline.raw());
        Ok(())
    }

    /// Binds a [`BufferView`] at shader argument index `index`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been finalized.
    pub fn set_buffer(&mut self, index: usize, view: BufferView<'_>) -> Result<()> {
        let enc = self.enc()?;
        // SAFETY: `view.raw()` is a valid `MTLBuffer` and `view.offset()` is bounds-checked at
        // `BufferView` construction time.
        #[allow(unsafe_code)]
        unsafe {
            enc.setBuffer_offset_atIndex(Some(view.raw()), view.offset(), index);
        }
        Ok(())
    }

    /// Copies a small `Copy` uniform struct (`<= 4 KiB`) inline into the Metal command stream at
    /// `index`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if `size_of::<T>() > 4096`.
    pub fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        let len = std::mem::size_of::<T>();
        if len > 4096 {
            return Err(MetalError::InvalidArgs {
                kernel: "CommandBatch::set_bytes",
                reason: format!("inline constant struct {len}B exceeds 4096B Metal limit"),
            });
        }
        let enc = self.enc()?;
        let ptr = NonNull::from(value).cast::<std::ffi::c_void>();
        // SAFETY: `value` is a live `Copy` reference of `len` bytes; Metal copies the bytes inline
        // during `setBytes_length_atIndex`.
        #[allow(unsafe_code)]
        unsafe {
            enc.setBytes_length_atIndex(ptr, len, index);
        }
        Ok(())
    }

    /// Dispatches a non-uniform thread grid `grid` with threadgroup dimensions `tg`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been finalized.
    pub fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        let enc = self.enc()?;
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: grid.0,
                height: grid.1,
                depth: grid.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
        self.dispatch_count += 1;
        Ok(())
    }

    /// Dispatches `tgs` threadgroups each containing `tg` threads.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been finalized.
    pub fn dispatch_threadgroups(
        &mut self,
        tgs: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        let enc = self.enc()?;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: tgs.0,
                height: tgs.1,
                depth: tgs.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
        self.dispatch_count += 1;
        Ok(())
    }

    /// Number of compute dispatches recorded in this batch so far.
    #[must_use]
    pub const fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    /// Finalizes the compute encoder, commits the command buffer asynchronously, and returns a
    /// completion handle so callers can overlap the next step's CPU work.
    pub fn commit_async(mut self) -> CommittedBatch {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
        self.cmd_buf.commit();
        CommittedBatch {
            cmd_buf: self.cmd_buf,
        }
    }

    /// Finalizes, commits, and synchronously waits for GPU completion, surfacing any Metal error.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the command buffer finishes in `Error` status.
    pub fn commit_and_wait(self) -> Result<()> {
        self.commit_async().wait()
    }
}

/// Handle to an already-committed asynchronous `MTLCommandBuffer`.
pub struct CommittedBatch {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl fmt::Debug for CommittedBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommittedBatch").finish()
    }
}

impl CommittedBatch {
    /// Blocks until the GPU completes execution and checks for Metal runtime errors.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if GPU execution failed.
    pub fn wait(self) -> Result<()> {
        autoreleasepool(|_| {
            self.cmd_buf.waitUntilCompleted();
            if self.cmd_buf.status() == MTLCommandBufferStatus::Error {
                let reason = self.cmd_buf.error().map_or_else(
                    || "unknown GPU error".to_owned(),
                    |e| e.localizedDescription().to_string(),
                );
                return Err(MetalError::Execution(reason));
            }
            Ok(())
        })
    }
}
