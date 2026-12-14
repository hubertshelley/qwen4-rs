//! Domain error types for `tensa-kids`.

use thiserror::Error;

/// Errors raised by the pure-Rust kids content production pipeline.
#[derive(Debug, Error)]
pub enum KidsPipelineError {
    /// Storyboard or configuration validation failure.
    #[error("validation error: {0}")]
    Validation(String),
    /// Upstream `tensa serve` HTTP API failure.
    #[error("tensa API error: {0}")]
    Api(String),
    /// Serialization or JSON schema error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// Audio decoding, resampling, or WAV encoding error.
    #[error("audio error: {0}")]
    Audio(String),
    /// Image decoding or frame rendering error.
    #[error("image/video error: {0}")]
    Video(String),
    /// MP4 muxing / FFmpeg subprocess error.
    #[error("muxer error: {0}")]
    Muxer(String),
    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `tensa-kids`.
pub type Result<T> = std::result::Result<T, KidsPipelineError>;
