//! Error types for custom Metal kernel dispatch.

/// Errors returned by custom Metal kernel validation or execution.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum KernelError {
    /// Input tensor shapes, dtypes, or alignment failed preconditions before GPU dispatch.
    #[error("invalid kernel arguments for {kernel}: {reason}")]
    InvalidArgs {
        /// Kernel name.
        kernel: &'static str,
        /// Human-readable precondition violation.
        reason: String,
    },

    /// Underlying MLX execution or shader compilation error.
    #[error("MLX kernel error: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
}

/// Convenience result alias for `qwen4-rs-kernels`.
pub type Result<T> = std::result::Result<T, KernelError>;
