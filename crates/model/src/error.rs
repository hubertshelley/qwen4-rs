//! Error types for the Qwen4 model execution engine.

/// Errors returned while constructing or running `Qwen4Model`.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ModelError {
    /// Checkpoint loading or configuration error.
    #[error(transparent)]
    Loader(#[from] qwen4_rs_loader::LoaderError),

    /// Custom Metal kernel error.
    #[error(transparent)]
    Kernel(#[from] qwen4_rs_kernels::KernelError),

    /// MLX runtime exception.
    #[error("MLX exception: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),

    /// MLX quantization op error.
    #[error("MLX quantization error: {0}")]
    Quantization(#[from] mlx_rs::ops::QuantizationError),

    /// Required weight tensor was not found in the sanitized checkpoint map.
    #[error("missing model weight: {0}")]
    MissingWeight(String),

    /// Invalid runtime input (e.g. empty prompt or mismatched cache length).
    #[error("invalid model input: {0}")]
    InvalidInput(String),
}

/// Convenience result alias for `qwen4-rs-model`.
pub type Result<T> = std::result::Result<T, ModelError>;
