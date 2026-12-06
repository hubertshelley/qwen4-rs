//! Startup verification that the loaded `mlx.metallib` includes M5 NAX GEMM kernels.
//!
//! When MLX is built on macOS with `MACOSX_DEPLOYMENT_TARGET < 26.2`, CMake and the Metal
//! compiler silently drop NAX (`steel_gemm_fused_nax`) kernels without any compile error or
//! runtime warning. Decode stays flat while prefill / TTFT slows down by 2.2x-3.7x.
//!
//! This module resolves the active `mlx.metallib` via safe [`mlx_rs::metal::metallib_path`]
//! and streams it in bounded 1 MiB chunks to verify NAX kernel presence at startup.
//!
//! Runs once synchronously at inference-engine startup on the dedicated OS thread (never on
//! a Tokio async worker), so synchronous `std::fs` streaming I/O is intentionally used here.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    error::{BridgeError, Result},
    hardware::HostHardware,
};

/// Kernel family symbol emitted only when MLX is compiled with M5 NAX support enabled.
pub const NAX_GEMM_SYMBOL: &str = "steel_gemm_fused_nax";

/// Streaming scan chunk size (1 MiB) so a ~175 MiB metallib is never loaded fully into RAM.
const SCAN_CHUNK_BYTES: usize = 1 << 20;

/// Threshold below which `mlx.metallib` is likely a `metal-jit` stub rather than a precompiled
/// AOT library (AOT metallibs are typically 120-220 MiB; JIT stubs are ~1-3 MiB).
const JIT_STUB_MAX_BYTES: u64 = 8 << 20;

/// Result of inspecting the active MLX Metal library for M5 NAX kernels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum NaxStatus {
    /// Host GPU has no Neural Accelerators (pre-M5); NAX kernels are not applicable.
    NotApplicable,
    /// NAX GEMM kernel symbols were found inside the precompiled `mlx.metallib`.
    Present,
    /// `mlx.metallib` is a small JIT stub (`metal-jit` build); NAX kernels compile on demand
    /// and cannot be verified statically from the metallib binary.
    JitStubUnverified,
    /// Precompiled `mlx.metallib` was scanned and lacks `steel_gemm_fused_nax` kernels.
    Missing,
}

/// Detailed audit report produced by [`audit_nax`] or [`enforce_nax_policy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct NaxAuditReport {
    /// Detected host hardware.
    pub hardware: HostHardware,
    /// Resolved path to `mlx.metallib`, if queried.
    pub metallib_path: Option<PathBuf>,
    /// Size of `mlx.metallib` in bytes, if readable.
    pub metallib_bytes: Option<u64>,
    /// Outcome of the NAX kernel check.
    pub status: NaxStatus,
}

/// Audits whether the active `mlx.metallib` contains M5 NAX GEMM kernels.
///
/// Mirrors MLX's own Metal library lookup order (`mlx/backend/metal/device.cpp`):
/// 1. Explicit runtime override from [`mlx_rs::metal::metallib_path`] (if non-empty).
/// 2. Colocated `mlx.metallib` or `Resources/mlx.metallib` next to the current executable.
/// 3. Compiled-in `default_mtllib_path` embedded in the statically linked `libmlx` binary.
///
/// # Errors
///
/// Returns [`BridgeError::Mlx`] if MLX cannot be queried, or [`BridgeError::MetallibIo`] if
/// no active `mlx.metallib` can be located or read on a NAX-capable host.
pub fn audit_nax(hardware: &HostHardware) -> Result<NaxAuditReport> {
    if !hardware.is_nax_capable() {
        return Ok(NaxAuditReport {
            hardware: hardware.clone(),
            metallib_path: None,
            metallib_bytes: None,
            status: NaxStatus::NotApplicable,
        });
    }

    let path = resolve_active_metallib_path()?;
    audit_nax_at_path(hardware, &path)
}

fn resolve_active_metallib_path() -> Result<PathBuf> {
    let override_path = mlx_rs::metal::metallib_path()?;
    if !override_path.is_empty() {
        return Ok(resolve_metallib_file(Path::new(&override_path)));
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["mlx.metallib", "Resources/mlx.metallib"] {
                let candidate = dir.join(rel);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
        if let Some(embedded) = extract_embedded_metallib_path(&exe) {
            return Ok(embedded);
        }
    }

    Err(BridgeError::MetallibIo {
        path: PathBuf::from("mlx.metallib"),
        source: std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "unable to locate active mlx.metallib via override, colocated path, or embedded \
             default_mtllib_path",
        ),
    })
}

/// Scans the current executable's binary strings for MLX's statically compiled
/// `default_mtllib_path` (an absolute path ending with `/mlx.metallib` that exists on disk).
fn extract_embedded_metallib_path(exe_path: &Path) -> Option<PathBuf> {
    const SUFFIX: &[u8] = b"/mlx.metallib";
    let bytes = std::fs::read(exe_path).ok()?;
    let mut search_start = 0_usize;

    while let Some(rel_pos) = bytes
        .get(search_start..)?
        .windows(SUFFIX.len())
        .position(|w| w == SUFFIX)
    {
        let suffix_pos = search_start + rel_pos;
        let end = suffix_pos + SUFFIX.len();
        // Walk backwards to the start of the C-string (NUL or non-printable byte).
        let mut start = suffix_pos;
        while start > 0 {
            let b = *bytes.get(start - 1)?;
            if b == 0 || !b.is_ascii_graphic() && b != b' ' {
                break;
            }
            start -= 1;
        }
        // Trim any non-slash prefix (e.g., if another ASCII literal immediately preceded `/`).
        if let Some(candidate_bytes) = bytes.get(start..end)
            && let Some(slash_offset) = candidate_bytes.iter().position(|&b| b == b'/')
            && let Some(path_bytes) = candidate_bytes.get(slash_offset..)
            && let Ok(path_str) = std::str::from_utf8(path_bytes)
        {
            let candidate = PathBuf::from(path_str);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        search_start = end;
    }

    None
}

/// Audits a specific `mlx.metallib` path against `hardware`.
///
/// # Errors
///
/// Returns [`BridgeError::MetallibIo`] if `metallib_path` cannot be opened or read on a
/// NAX-capable host.
pub fn audit_nax_at_path(hardware: &HostHardware, metallib_path: &Path) -> Result<NaxAuditReport> {
    if !hardware.is_nax_capable() {
        return Ok(NaxAuditReport {
            hardware: hardware.clone(),
            metallib_path: Some(metallib_path.to_path_buf()),
            metallib_bytes: std::fs::metadata(metallib_path).ok().map(|m| m.len()),
            status: NaxStatus::NotApplicable,
        });
    }

    let (found, size) =
        scan_file_for_bytes(metallib_path, NAX_GEMM_SYMBOL.as_bytes()).map_err(|source| {
            BridgeError::MetallibIo {
                path: metallib_path.to_path_buf(),
                source,
            }
        })?;

    let status = if found {
        NaxStatus::Present
    } else if size <= JIT_STUB_MAX_BYTES {
        NaxStatus::JitStubUnverified
    } else {
        NaxStatus::Missing
    };

    Ok(NaxAuditReport {
        hardware: hardware.clone(),
        metallib_path: Some(metallib_path.to_path_buf()),
        metallib_bytes: Some(size),
        status,
    })
}

/// Audits and enforces the NAX startup gate.
///
/// On M5+ hosts, refuses startup with [`BridgeError::MissingNaxKernels`] when the precompiled
/// `mlx.metallib` lacks `steel_gemm_fused_nax` unless `allow_missing_nax` is `true`.
///
/// # Errors
///
/// Returns [`BridgeError::MissingNaxKernels`] when NAX kernels are absent on an M5+ host and
/// `allow_missing_nax` is `false`, or propagates MLX/I/O errors from [`audit_nax`].
pub fn enforce_nax_policy(
    hardware: &HostHardware,
    allow_missing_nax: bool,
) -> Result<NaxAuditReport> {
    let report = audit_nax(hardware)?;
    check_nax_policy(&report, allow_missing_nax)?;
    Ok(report)
}

/// Validates a precomputed [`NaxAuditReport`] against the startup policy.
///
/// # Errors
///
/// Returns [`BridgeError::MissingNaxKernels`] when [`NaxStatus::Missing`] is observed and
/// `allow_missing_nax` is `false`.
pub fn check_nax_policy(report: &NaxAuditReport, allow_missing_nax: bool) -> Result<()> {
    match report.status {
        NaxStatus::Present => {
            let runtime_nax = mlx_rs::metal::is_nax_available().unwrap_or(false);
            tracing::info!(
                chip = %report.hardware.chip_brand,
                metallib = ?report.metallib_path,
                metallib_mb = report.metallib_bytes.unwrap_or(0) / (1024 * 1024),
                symbol = NAX_GEMM_SYMBOL,
                runtime_nax,
                "verified M5 NAX GEMM kernels in mlx.metallib"
            );
            Ok(())
        }
        NaxStatus::NotApplicable => {
            tracing::debug!(
                chip = %report.hardware.chip_brand,
                "host is not NAX-capable; skipping NAX metallib enforcement"
            );
            Ok(())
        }
        NaxStatus::JitStubUnverified => {
            tracing::warn!(
                chip = %report.hardware.chip_brand,
                metallib = ?report.metallib_path,
                metallib_bytes = report.metallib_bytes,
                "mlx.metallib appears to be a metal-jit stub; prefer AOT metal build for deterministic NAX startup verification"
            );
            Ok(())
        }
        NaxStatus::Missing if allow_missing_nax => {
            tracing::warn!(
                chip = %report.hardware.chip_brand,
                metallib = ?report.metallib_path,
                "M5 NAX GEMM kernels missing in mlx.metallib, continuing because allow_missing_nax=true (expect 2.2x-3.7x slower prefill)"
            );
            Ok(())
        }
        NaxStatus::Missing => Err(BridgeError::MissingNaxKernels {
            chip: report.hardware.chip_brand.clone(),
            metallib: report
                .metallib_path
                .clone()
                .unwrap_or_else(|| PathBuf::from("mlx.metallib")),
            symbol: NAX_GEMM_SYMBOL,
        }),
    }
}

/// Resolves `mlx_rs::metal::metallib_path()` which may return either a directory containing
/// `mlx.metallib` or the file path itself.
fn resolve_metallib_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("mlx.metallib")
    } else {
        path.to_path_buf()
    }
}

/// Streams `path` in fixed 1 MiB chunks with needle-length overlap so a symbol straddling a
/// chunk boundary is still matched reliably without allocating the whole file.
fn scan_file_for_bytes(path: &Path, needle: &[u8]) -> std::io::Result<(bool, u64)> {
    let mut file = File::open(path)?;
    let total_size = file.metadata()?.len();
    if needle.is_empty() {
        return Ok((true, total_size));
    }

    let overlap = needle.len().saturating_sub(1);
    let mut buf = vec![0_u8; overlap.saturating_add(SCAN_CHUNK_BYTES)];
    let mut carry = 0_usize;

    loop {
        let Some(read_slice) = buf.get_mut(carry..) else {
            return Ok((false, total_size));
        };
        let n = file.read(read_slice)?;
        if n == 0 {
            return Ok((false, total_size));
        }
        let valid_len = carry.saturating_add(n);
        if let Some(window) = buf.get(..valid_len) {
            if window.windows(needle.len()).any(|w| w == needle) {
                return Ok((true, total_size));
            }
            if overlap > 0 && valid_len >= overlap {
                let src_start = valid_len - overlap;
                buf.copy_within(src_start..valid_len, 0);
                carry = overlap;
            } else {
                carry = valid_len;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::{
        NAX_GEMM_SYMBOL, NaxStatus, audit_nax_at_path, check_nax_policy, scan_file_for_bytes,
    };
    use crate::{
        error::BridgeError,
        hardware::{AppleGpuGen, HostHardware},
    };

    fn m5_hw() -> HostHardware {
        HostHardware {
            chip_brand: "Apple M5 Pro".to_owned(),
            gpu_gen: AppleGpuGen::M5OrLater { generation: 5 },
            unified_memory_bytes: 64 << 30,
            macos_version: Some("27.0.1".to_owned()),
        }
    }

    fn m4_hw() -> HostHardware {
        HostHardware {
            chip_brand: "Apple M4 Max".to_owned(),
            gpu_gen: AppleGpuGen::PreM5,
            unified_memory_bytes: 64 << 30,
            macos_version: Some("26.0".to_owned()),
        }
    }

    #[test]
    fn test_should_detect_symbol_across_chunk_boundary() -> std::io::Result<()> {
        let path =
            std::env::temp_dir().join(format!("qwen4-nax-boundary-{}.bin", std::process::id()));
        let mut f = std::fs::File::create(&path)?;
        // Place symbol straddling the 1 MiB chunk boundary.
        let prefix_len = (1 << 20) - 5;
        f.write_all(&vec![b'x'; prefix_len])?;
        f.write_all(NAX_GEMM_SYMBOL.as_bytes())?;
        f.write_all(b"_float16")?;
        f.flush()?;

        let (found, size) = scan_file_for_bytes(&path, NAX_GEMM_SYMBOL.as_bytes())?;
        let _ = std::fs::remove_file(&path);

        assert!(found);
        assert!(size > (1 << 20));
        Ok(())
    }

    #[test]
    fn test_should_fail_fast_when_m5_aot_metallib_lacks_nax() -> std::io::Result<()> {
        let path =
            std::env::temp_dir().join(format!("qwen4-nax-missing-{}.metallib", std::process::id()));
        // Create a >8 MiB sparse file with no NAX symbol.
        let f = std::fs::File::create(&path)?;
        f.set_len(10 << 20)?;

        let report = audit_nax_at_path(&m5_hw(), &path).expect("audit should succeed");
        let _ = std::fs::remove_file(&path);

        assert_eq!(report.status, NaxStatus::Missing);
        let err = check_nax_policy(&report, false).expect_err("must reject missing NAX");
        assert!(matches!(err, BridgeError::MissingNaxKernels { .. }));
        assert!(check_nax_policy(&report, true).is_ok());
        Ok(())
    }

    #[test]
    fn test_should_skip_nax_enforcement_on_pre_m5() -> std::io::Result<()> {
        let path =
            std::env::temp_dir().join(format!("qwen4-nax-prem5-{}.metallib", std::process::id()));
        let f = std::fs::File::create(&path)?;
        f.set_len(10 << 20)?;

        let report = audit_nax_at_path(&m4_hw(), &path).expect("audit should succeed");
        let _ = std::fs::remove_file(&path);

        assert_eq!(report.status, NaxStatus::NotApplicable);
        assert!(check_nax_policy(&report, false).is_ok());
        Ok(())
    }
}
