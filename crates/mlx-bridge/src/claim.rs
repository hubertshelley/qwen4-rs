//! RAII exclusive Metal GPU claim preventing concurrent large-model MLX processes from
//! colliding on the same Mac's unified memory.
//!
//! Runs synchronously during dedicated OS inference thread startup (never on a Tokio async
//! worker); OS `try_lock()` file-descriptor locks require `std::fs::File`.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{
    fs::{File, OpenOptions, TryLockError},
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use crate::error::{BridgeError, Result};

/// Default lock file path used to enforce single-process Metal ownership.
pub const DEFAULT_METAL_CLAIM_PATH: &str = "/tmp/qwen4-rs.metal.lock";

/// Exclusive RAII guard claiming the local Apple Silicon GPU for this process.
///
/// Dropping the guard automatically releases the OS-level exclusive lock held on the open
/// file descriptor (even if the process unwinds or exits abnormally, the kernel releases the
/// lock when the descriptor closes).
#[derive(Debug)]
pub struct MetalClaim {
    path: PathBuf,
    _file: File,
}

impl MetalClaim {
    /// Acquires the exclusive Metal GPU claim at [`DEFAULT_METAL_CLAIM_PATH`].
    ///
    /// # Errors
    ///
    /// Returns [`BridgeError::MetalAlreadyClaimed`] if another process holds the lock, or
    /// [`BridgeError::ClaimIo`] if the lock file cannot be opened.
    pub fn acquire_default() -> Result<Self> {
        Self::acquire(Path::new(DEFAULT_METAL_CLAIM_PATH))
    }

    /// Acquires the exclusive Metal GPU claim at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`BridgeError::MetalAlreadyClaimed`] if another process holds the lock, or
    /// [`BridgeError::ClaimIo`] if the lock file cannot be opened or written.
    pub fn acquire(path: &Path) -> Result<Self> {
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|source| BridgeError::ClaimIo {
                path: path.to_path_buf(),
                source,
            })?;

        match file.try_lock() {
            Ok(()) => {
                // Record holder PID for actionable error messages if a second process attempts
                // to acquire the lock while this instance is alive.
                let _ = file.set_len(0);
                let _ = file.seek(SeekFrom::Start(0));
                let _ = writeln!(file, "pid={}", std::process::id());
                let _ = file.flush();
                tracing::debug!(lock = %path.display(), pid = std::process::id(), "acquired Metal GPU claim");
                Ok(Self {
                    path: path.to_path_buf(),
                    _file: file,
                })
            }
            Err(TryLockError::WouldBlock) => {
                let holder = std::fs::read_to_string(path)
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "unknown".to_owned());
                Err(BridgeError::MetalAlreadyClaimed {
                    path: path.to_path_buf(),
                    holder,
                })
            }
            Err(TryLockError::Error(source)) => Err(BridgeError::ClaimIo {
                path: path.to_path_buf(),
                source,
            }),
        }
    }

    /// Returns the lock file path held by this claim.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::MetalClaim;
    use crate::error::BridgeError;

    #[test]
    fn test_should_prevent_double_claim_and_release_on_drop() {
        let path = std::env::temp_dir().join(format!(
            "qwen4-metal-claim-test-{}.lock",
            std::process::id()
        ));
        let claim = MetalClaim::acquire(&path).expect("first claim should succeed");
        let second = MetalClaim::acquire(&path);
        assert!(matches!(
            second,
            Err(BridgeError::MetalAlreadyClaimed { .. })
        ));

        drop(claim);

        let reacquired = MetalClaim::acquire(&path);
        assert!(reacquired.is_ok(), "claim must be releasable after drop");
        drop(reacquired);
        let _ = std::fs::remove_file(&path);
    }
}
