//! Error types for Qwen4 configuration and checkpoint loading.

use std::path::PathBuf;

/// Errors returned while reading `config.json`, loading safetensors shards, or sanitizing
/// Qwen4 checkpoints.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoaderError {
    /// Filesystem I/O failure.
    #[error("failed to read {path}: {source}")]
    Io {
        /// File path that failed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// JSON parse error on `config.json` or `model.safetensors.index.json`.
    #[error("failed to parse JSON in {path}: {source}")]
    Json {
        /// JSON file path.
        path: PathBuf,
        /// Serde JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// Semantic validation error in `config.json`.
    #[error("invalid Qwen4 config: {0}")]
    InvalidConfig(String),

    /// N-gram hash constants in the checkpoint do not match values reconstructed from
    /// `config.json`.
    #[error("PLE n-gram hash constant mismatch for `{key}`: {details}")]
    NgramHashMismatch {
        /// Tensor key that mismatched.
        key: String,
        /// Expected vs checkpoint summary.
        details: String,
    },

    /// Required weight tensor missing from checkpoint.
    #[error("missing required weight tensor: {0}")]
    MissingWeight(String),

    /// Safetensors loader error from `mlx-rs`.
    #[error("MLX safetensors load error for {path}: {source}")]
    Safetensors {
        /// Safetensors file path.
        path: PathBuf,
        /// Underlying MLX I/O error.
        #[source]
        source: mlx_rs::error::IoError,
    },

    /// MLX tensor operation error during checkpoint sanitization.
    #[error("MLX array error during sanitization: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
}

/// Convenience result alias for `qwen4-rs-loader`.
pub type Result<T> = std::result::Result<T, LoaderError>;
