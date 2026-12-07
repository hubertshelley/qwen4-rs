//! Error types for the native Apple Metal 4 runtime (`clade:DES-398`).

use thiserror::Error;

/// Result alias for `qwen4-rs-metal-runtime`.
pub type Result<T> = std::result::Result<T, MetalError>;

/// Errors returned by native Metal 4 device initialization, AOT shader loading, memory allocation,
/// safetensors mapping, or kernel dispatch.
#[derive(Debug, Error)]
pub enum MetalError {
    /// No Apple Silicon Metal device was detected on the host.
    #[error("no Metal GPU device available on this host")]
    NoDevice,

    /// Failed to create a Metal command queue, command buffer, or compute encoder.
    #[error("Metal object creation failed: {0}")]
    CreationFailed(String),

    /// Failed to load the embedded AOT Metal 4 library or compile a compute pipeline.
    #[error("Metal shader/pipeline error for '{name}': {reason}")]
    Pipeline {
        /// Kernel or library name.
        name: String,
        /// Underlying NSError / diagnostic description.
        reason: String,
    },

    /// Buffer allocation or arena reservation failed or overflowed.
    #[error("Metal buffer allocation failed: {0}")]
    Allocation(String),

    /// Invalid tensor shape, alignment, quantization spec, or dispatch parameter.
    #[error("invalid Metal kernel argument ({kernel}): {reason}")]
    InvalidArgs {
        /// Kernel or operation name.
        kernel: &'static str,
        /// Human-readable validation failure.
        reason: String,
    },

    /// GPU command buffer execution failed with a Metal runtime error.
    #[error("Metal command buffer execution failed: {0}")]
    Execution(String),

    /// Filesystem I/O or safetensors parsing failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
