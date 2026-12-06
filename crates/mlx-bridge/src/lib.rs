//! Safe MLX runtime bridge for `qwen4-rs`.
//!
//! Responsibilities:
//! - Probe Apple Silicon hardware and detect M5+ GPU Neural Accelerator (NAX) capability.
//! - Enforce the startup NAX metallib gate via safe [`mlx_rs::metal::metallib_path`].
//! - Hold a single-process RAII [`MetalClaim`] preventing GPU memory contention.
//! - Expose unified memory limit controls and telemetry snapshots.

pub mod claim;
pub mod error;
pub mod hardware;
pub mod memory;
pub mod nax;

use std::path::PathBuf;

pub use claim::{DEFAULT_METAL_CLAIM_PATH, MetalClaim};
pub use error::{BridgeError, Result};
pub use hardware::{AppleGpuGen, HostHardware};
pub use memory::{MemorySnapshot, clear_and_reset_peak, configure_memory_limits};
pub use nax::{
    NAX_GEMM_SYMBOL, NaxAuditReport, NaxStatus, audit_nax, audit_nax_at_path, check_nax_policy,
    enforce_nax_policy,
};

/// Startup configuration for initializing the local MLX GPU runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RuntimeConfig {
    /// Lock file path for single-process Metal ownership.
    pub claim_path: PathBuf,
    /// When `false` (default), startup fails fast on M5+ hosts if `mlx.metallib` lacks NAX.
    pub allow_missing_nax: bool,
    /// Optional wired GPU memory limit in bytes (e.g. 48 GiB on a 64 GiB M5 Pro).
    pub wired_limit_bytes: Option<usize>,
    /// Optional MLX buffer cache pool limit in bytes.
    pub cache_limit_bytes: Option<usize>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            claim_path: PathBuf::from(DEFAULT_METAL_CLAIM_PATH),
            allow_missing_nax: false,
            wired_limit_bytes: None,
            cache_limit_bytes: None,
        }
    }
}

/// Live handle returned by [`init_runtime`], holding the exclusive [`MetalClaim`] and startup
/// [`NaxAuditReport`] for the lifetime of the inference engine.
#[derive(Debug)]
#[non_exhaustive]
pub struct MlxRuntimeGuard {
    /// Exclusive single-process GPU claim (released automatically on drop).
    pub claim: MetalClaim,
    /// Startup NAX metallib audit report.
    pub nax_report: NaxAuditReport,
}

/// Initializes the local MLX runtime on the dedicated inference thread:
/// 1. Acquires the exclusive single-process [`MetalClaim`].
/// 2. Detects host hardware and enforces the M5 NAX metallib startup gate.
/// 3. Applies optional MLX wired/cache memory limits.
///
/// # Errors
///
/// Returns [`BridgeError`] if another process holds the Metal claim, if NAX kernels are
/// missing on an M5+ host (when `allow_missing_nax` is `false`), or if MLX memory setup fails.
pub fn init_runtime(config: &RuntimeConfig) -> Result<MlxRuntimeGuard> {
    let claim = MetalClaim::acquire(&config.claim_path)?;
    let hardware = HostHardware::detect();
    let nax_report = enforce_nax_policy(&hardware, config.allow_missing_nax)?;
    configure_memory_limits(config.wired_limit_bytes, config.cache_limit_bytes)?;
    Ok(MlxRuntimeGuard { claim, nax_report })
}
