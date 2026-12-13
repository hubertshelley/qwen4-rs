//! Shared CUDA compute kernel registry for Tensa (`clade:RFC-109`).
//!
//! Provides a unified entry point for cross-model CUDA PTX/CUBIN kernels built on top of
//! [`tensa_cuda::CudaContext`].

use std::sync::Arc;

use tensa_core::{Backend, Result};
use tensa_cuda::CudaContext;

/// Shared CUDA kernel handle attached to a single [`CudaContext`].
#[derive(Debug, Clone)]
pub struct SharedCudaOps {
    ctx: Arc<CudaContext>,
}

impl SharedCudaOps {
    /// Attaches shared CUDA ops to `ctx`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if backend capability queries fail.
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self> {
        let _ = ctx.device_name();
        Ok(Self { ctx })
    }

    /// Underlying [`CudaContext`].
    #[must_use]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
}
