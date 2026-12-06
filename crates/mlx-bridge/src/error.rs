//! Error types for `qwen4-rs-mlx-bridge`.

use std::path::PathBuf;

/// Errors returned while probing Apple Silicon hardware, verifying M5 NAX kernels,
/// claiming exclusive GPU ownership, or configuring MLX memory budgets.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BridgeError {
    /// Host is NAX-capable (M5 or later), but the loaded `mlx.metallib` does not contain
    /// the expected `steel_gemm_fused_nax` kernel family.
    #[error(
        "M5+ host detected ({chip}), but {metallib} lacks NAX GEMM kernels (`{symbol}`); rebuild \
         MLX with MACOSX_DEPLOYMENT_TARGET=26.2 and MLX_SYS_SYSTEM_SDK=1, or opt out explicitly \
         with allow_missing_nax"
    )]
    MissingNaxKernels {
        /// Detected host chip brand string.
        chip: String,
        /// Path to the inspected `mlx.metallib`.
        metallib: PathBuf,
        /// Missing kernel family symbol.
        symbol: &'static str,
    },

    /// Host is NAX-capable, but `mlx.metallib` could not be located or read.
    #[error("failed to inspect MLX metallib at {path}: {source}")]
    MetallibIo {
        /// Path that failed to open or read.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Another `qwen4-rs` process already holds the single-process Metal GPU claim.
    #[error(
        "Metal GPU claim is already held by another process (lock: {path}, holder: {holder}); \
         stop the other instance before starting a second 35B+ MLX process"
    )]
    MetalAlreadyClaimed {
        /// Lock file path.
        path: PathBuf,
        /// Recorded holder info (PID/command) if readable.
        holder: String,
    },

    /// Underlying filesystem error when creating or locking the GPU claim file.
    #[error("failed to acquire Metal GPU claim at {path}: {source}")]
    ClaimIo {
        /// Lock file path.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Error returned by the underlying MLX runtime.
    #[error("MLX runtime error: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
}

/// Convenience result alias for `qwen4-rs-mlx-bridge`.
pub type Result<T> = std::result::Result<T, BridgeError>;
