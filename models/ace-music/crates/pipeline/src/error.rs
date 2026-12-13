//! Error definitions for `ace-music-pipeline` (`clade:DES-438`).

use ace_music_decoder::DecoderError;
use ace_music_dit::DitError;
use ace_music_lm::LmError;
use ace_music_metal_runtime::MetalError;
use ace_music_rs_core::CoreError;
use thiserror::Error;

/// Unified error type for song generation orchestration, timeline scheduling, and actor control.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PipelineError {
    /// Core domain/config/manifest error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Metal runtime error.
    #[error(transparent)]
    Metal(#[from] MetalError),

    /// Language model error.
    #[error(transparent)]
    Lm(#[from] LmError),

    /// Flow-matching `DiT` or text encoder error.
    #[error(transparent)]
    Dit(#[from] DitError),

    /// Spectral audio decoder or mastering error.
    #[error(transparent)]
    Decoder(#[from] DecoderError),

    /// Invalid streaming timeline window, latent overlap, or PCM range.
    #[error("timeline error: {0}")]
    Timeline(String),

    /// Tokenizer loading or encoding failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Generation was cancelled by the caller or server shutdown.
    #[error("generation cancelled")]
    Cancelled,

    /// Requested session ID does not exist or was evicted.
    #[error("session not found: {0}")]
    SessionNotFound(String),

    /// Actor command queue or concurrency capacity exceeded.
    #[error("pipeline capacity exceeded: {0}")]
    CapacityExceeded(String),

    /// Actor command channel closed unexpectedly.
    #[error("pipeline actor is shut down")]
    ActorClosed,
}

impl From<tensa_core::BackendError> for PipelineError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(MetalError::from(err))
    }
}

/// Convenience `Result` alias for `ace-music-pipeline`.
pub type PipelineResult<T> = Result<T, PipelineError>;
