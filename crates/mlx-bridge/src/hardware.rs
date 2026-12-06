//! Apple Silicon host hardware detection for M5 NAX gating and telemetry.
//!
//! Runs once synchronously at inference-engine startup on the dedicated OS thread (never on
//! a Tokio async worker), so `std::process::Command` is intentionally used here.
#![allow(clippy::disallowed_types)]

use std::process::Command;

use serde::{Deserialize, Serialize};

/// Coarse Apple Silicon GPU generation used to determine GPU Neural Accelerator (NAX) support.
///
/// Apple introduced per-core GPU Neural Accelerators (Metal 4 `matmul2d` TensorOps,
/// Apple GPU Family 10) starting with the M5 generation. This is distinct from the
/// 16-core Apple Neural Engine (ANE) present on all M1+ chips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum AppleGpuGen {
    /// Apple M1–M4 family (no GPU Neural Accelerators; uses `simdgroup_matrix` 8×8).
    PreM5,
    /// Apple M5 or newer (per-core GPU Neural Accelerators; Metal 4 `matmul2d` 16×32×16).
    M5OrLater {
        /// Parsed numeric generation (e.g. `5` for M5 Pro).
        generation: u32,
    },
    /// Unknown or non-Apple-Silicon host.
    Unknown,
}

impl AppleGpuGen {
    /// Returns `true` when the host GPU includes per-core Neural Accelerators (M5+).
    #[must_use]
    pub const fn is_nax_capable(self) -> bool {
        matches!(self, Self::M5OrLater { .. })
    }

    /// Parses an Apple Silicon brand string such as `"Apple M5 Pro"` or `"Apple M4 Max"`.
    #[must_use]
    pub fn from_brand_string(brand: &str) -> Self {
        for token in brand.split_whitespace() {
            if let Some(rest) = token.strip_prefix('M')
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
                && let Ok(gen_num) = rest.parse::<u32>()
            {
                return if gen_num >= 5 {
                    Self::M5OrLater {
                        generation: gen_num,
                    }
                } else {
                    Self::PreM5
                };
            }
        }
        Self::Unknown
    }
}

/// Detected host hardware capabilities relevant to MLX inference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct HostHardware {
    /// CPU/SoC brand string (e.g. `"Apple M5 Pro"`).
    pub chip_brand: String,
    /// Detected Apple GPU generation.
    pub gpu_gen: AppleGpuGen,
    /// Total unified memory in bytes.
    pub unified_memory_bytes: u64,
    /// macOS product version (e.g. `"27.0.1"`), if available.
    pub macos_version: Option<String>,
}

impl HostHardware {
    /// Probes the current macOS host via standard read-only system utilities (`sysctl`, `sw_vers`).
    #[must_use]
    pub fn detect() -> Self {
        let chip_brand = run_stdout("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"])
            .unwrap_or_else(|| "Unknown".to_owned());
        let gpu_gen = AppleGpuGen::from_brand_string(&chip_brand);
        let unified_memory_bytes = run_stdout("/usr/sbin/sysctl", &["-n", "hw.memsize"])
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let macos_version = run_stdout("/usr/bin/sw_vers", &["-productVersion"]);

        Self {
            chip_brand,
            gpu_gen,
            unified_memory_bytes,
            macos_version,
        }
    }

    /// Returns `true` when the host GPU has per-core Neural Accelerators (M5+).
    #[must_use]
    pub const fn is_nax_capable(&self) -> bool {
        self.gpu_gen.is_nax_capable()
    }
}

fn run_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!text.is_empty()).then_some(text)
}

#[cfg(test)]
mod tests {
    use super::{AppleGpuGen, HostHardware};

    #[test]
    fn test_should_classify_apple_silicon_generations() {
        assert_eq!(
            AppleGpuGen::from_brand_string("Apple M5 Pro"),
            AppleGpuGen::M5OrLater { generation: 5 }
        );
        assert!(AppleGpuGen::from_brand_string("Apple M5 Max").is_nax_capable());
        assert!(AppleGpuGen::from_brand_string("Apple M6 Ultra").is_nax_capable());
        assert_eq!(
            AppleGpuGen::from_brand_string("Apple M4 Max"),
            AppleGpuGen::PreM5
        );
        assert!(!AppleGpuGen::from_brand_string("Apple M3 Ultra").is_nax_capable());
        assert_eq!(
            AppleGpuGen::from_brand_string("Intel Core i9"),
            AppleGpuGen::Unknown
        );
    }

    #[test]
    fn test_should_detect_host_hardware() {
        let hw = HostHardware::detect();
        assert!(!hw.chip_brand.is_empty());
        assert!(hw.unified_memory_bytes > 0);
    }
}
