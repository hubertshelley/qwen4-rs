//! Error types for `strands-decider` (`clade:RFC-135`).

use thiserror::Error;

/// Result alias for `strands-decider`.
pub type Result<T> = std::result::Result<T, StrandsDeciderError>;

/// Errors produced while loading checkpoints, rendering prompts, or executing Gemma 4 decisions.
#[derive(Debug, Error)]
pub enum StrandsDeciderError {
    /// Underlying `tensa-core` GPU backend failure.
    #[error("gpu backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),
    /// Filesystem I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing or serialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// Tokenizer loading or encoding failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// Invalid or unsupported checkpoint configuration.
    #[error("config error: {0}")]
    Config(String),
    /// Missing or mismatched tensor weight.
    #[error("weight error for `{name}`: {reason}")]
    Weight {
        /// Tensor key name.
        name: String,
        /// Failure details.
        reason: String,
    },
    /// Invalid user decision request (schema, option bounds, context limit).
    #[error("invalid decision request: {0}")]
    InvalidRequest(String),
}
