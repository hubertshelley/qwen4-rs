//! Error types for the zero-MLX native Metal 4 Qwen4 model crate (`clade:DES-398`).

use thiserror::Error;

/// Result alias for `qwen4-rs-model-metal`.
pub type Result<T> = std::result::Result<T, MetalModelError>;

/// Errors returned while loading or executing [`crate::MetalQwen4Model`].
#[derive(Debug, Error)]
pub enum MetalModelError {
    /// Underlying native Metal 4 runtime error.
    #[error("Metal 4 runtime error: {0}")]
    Runtime(#[from] qwen4_rs_metal_runtime::MetalError),

    /// Missing or invalid checkpoint configuration / weight tensor.
    #[error("model config/weight error: {0}")]
    InvalidConfig(String),

    /// Invalid inference input (empty prompt, out-of-range context length, etc.).
    #[error("invalid inference input: {0}")]
    InvalidInput(String),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
