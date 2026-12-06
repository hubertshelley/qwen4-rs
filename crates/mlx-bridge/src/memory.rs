//! Safe MLX unified memory inspection and wired/cache limit controls.

use serde::{Deserialize, Serialize};

use crate::error::Result;

/// Point-in-time snapshot of MLX GPU memory usage in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct MemorySnapshot {
    /// Currently allocated active MLX buffer bytes.
    pub active_bytes: usize,
    /// Cached reusable MLX pool bytes.
    pub cache_bytes: usize,
    /// Peak active bytes recorded since startup or last reset.
    pub peak_bytes: usize,
    /// Current MLX memory limit in bytes.
    pub memory_limit_bytes: usize,
}

impl MemorySnapshot {
    /// Reads the current MLX GPU memory counters.
    ///
    /// # Errors
    ///
    /// Propagates any [`mlx_rs::error::Exception`] from the MLX runtime.
    pub fn capture() -> Result<Self> {
        Ok(Self {
            active_bytes: mlx_rs::memory::active_memory()?,
            cache_bytes: mlx_rs::memory::cache_memory()?,
            peak_bytes: mlx_rs::memory::peak_memory()?,
            memory_limit_bytes: mlx_rs::memory::memory_limit()?,
        })
    }
}

/// Configures MLX wired GPU memory limit and allocator cache limit.
///
/// Passing `None` leaves the corresponding limit unchanged.
///
/// # Errors
///
/// Propagates any [`mlx_rs::error::Exception`] from the MLX runtime.
pub fn configure_memory_limits(
    wired_limit_bytes: Option<usize>,
    cache_limit_bytes: Option<usize>,
) -> Result<()> {
    if let Some(wired) = wired_limit_bytes {
        let prev = mlx_rs::memory::set_wired_limit(wired)?;
        tracing::info!(
            previous_wired_mb = prev / (1024 * 1024),
            wired_mb = wired / (1024 * 1024),
            "configured MLX wired GPU memory limit"
        );
    }
    if let Some(cache) = cache_limit_bytes {
        let prev = mlx_rs::memory::set_cache_limit(cache)?;
        tracing::info!(
            previous_cache_mb = prev / (1024 * 1024),
            cache_mb = cache / (1024 * 1024),
            "configured MLX cache pool limit"
        );
    }
    Ok(())
}

/// Clears MLX's reusable GPU buffer pool and resets peak memory tracking.
///
/// # Errors
///
/// Propagates any [`mlx_rs::error::Exception`] from the MLX runtime.
pub fn clear_and_reset_peak() -> Result<()> {
    mlx_rs::memory::clear_cache()?;
    mlx_rs::memory::reset_peak_memory()?;
    Ok(())
}
