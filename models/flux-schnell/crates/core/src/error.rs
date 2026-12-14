//! Error types for `flux-schnell-core`.

use thiserror::Error;

/// Errors returned by the FLUX.1-schnell image & LoRA engine.
#[derive(Debug, Error)]
pub enum FluxError {
    /// Invalid image geometry, step count, or LoRA configuration.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// Checkpoint or LoRA `.safetensors` error.
    #[error("safetensors error: {0}")]
    Safetensors(String),
    /// GPU backend error from `tensa-core`.
    #[error("GPU backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),
    /// Image encoding error.
    #[error("image encoding error: {0}")]
    Image(String),
    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `flux-schnell-core`.
pub type Result<T> = std::result::Result<T, FluxError>;
