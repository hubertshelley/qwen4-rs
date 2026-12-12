//! Embedded CUDA C++ kernel sources and their NVRTC compilation (`clade:DES-439` §8).
//!
//! The kernels ship as source inside the binary and are compiled once per process for the
//! device's compute capability, so the crate builds without a CUDA toolkit and the generated PTX
//! always targets the exact GPU. `common.cuh` and every kernel file form one translation unit.

use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use qwen4_rs_backend::{BackendError, Result};

/// Shared prelude (Metal vocabulary, launch ABI) included by every kernel file.
const COMMON: &str = include_str!("../kernels/common.cuh");

/// Kernel files in translation-unit order.
const SOURCES: [(&str, &str); 10] = [
    ("qmv_affine.cu", include_str!("../kernels/qmv_affine.cu")),
    ("requantize.cu", include_str!("../kernels/requantize.cu")),
    ("hc_ops.cu", include_str!("../kernels/hc_ops.cu")),
    ("gdn_ops.cu", include_str!("../kernels/gdn_ops.cu")),
    ("mtp_ops.cu", include_str!("../kernels/mtp_ops.cu")),
    ("moe_ops.cu", include_str!("../kernels/moe_ops.cu")),
    ("qsa_ops.cu", include_str!("../kernels/qsa_ops.cu")),
    ("qsa_indexer.cu", include_str!("../kernels/qsa_indexer.cu")),
    (
        "ple_and_sample.cu",
        include_str!("../kernels/ple_and_sample.cu"),
    ),
    ("sampler.cu", include_str!("../kernels/sampler.cu")),
];

/// Name NVRTC reports in diagnostics for the combined translation unit.
const PROGRAM_NAME: &str = "qwen4_kernels.cu";

/// Total size of the embedded kernel sources in bytes.
pub(crate) fn source_bytes() -> usize {
    SOURCES
        .iter()
        .fold(COMMON.len(), |acc, (_, src)| acc.saturating_add(src.len()))
}

/// Concatenates the prelude and every kernel file into one translation unit, dropping the
/// per-file `#include "common.cuh"` lines and keeping `#line` markers so NVRTC diagnostics point
/// at the original files.
fn translation_unit() -> String {
    let mut unit = String::with_capacity(source_bytes().saturating_add(SOURCES.len() * 64));
    unit.push_str("#line 1 \"common.cuh\"\n");
    unit.push_str(COMMON);
    for (name, src) in SOURCES {
        unit.push_str("\n#line 1 \"");
        unit.push_str(name);
        unit.push_str("\"\n");
        for line in src.lines() {
            if line.trim() == "#include \"common.cuh\"" {
                // Keep the line count stable for the #line marker.
                unit.push('\n');
            } else {
                unit.push_str(line);
                unit.push('\n');
            }
        }
    }
    unit
}

/// Compiles every kernel to PTX for compute capability `major.minor`.
///
/// # Errors
///
/// Returns [`BackendError::Pipeline`] with the NVRTC log when compilation fails.
pub(crate) fn compile(major: i32, minor: i32) -> Result<Ptx> {
    let opts = CompileOptions {
        options: vec![
            format!("--gpu-architecture=compute_{major}{minor}"),
            "--std=c++17".to_owned(),
        ],
        name: Some(PROGRAM_NAME.to_owned()),
        ..CompileOptions::default()
    };
    compile_ptx_with_opts(translation_unit(), opts).map_err(|err| BackendError::Pipeline {
        name: PROGRAM_NAME.to_owned(),
        reason: format!("NVRTC compilation failed: {err}"),
    })
}

#[cfg(test)]
mod tests {
    use super::{SOURCES, translation_unit};

    #[test]
    fn test_should_strip_includes_and_mark_every_file_in_translation_unit() {
        let unit = translation_unit();
        assert!(!unit.contains("#include \"common.cuh\""));
        for (name, _) in SOURCES {
            assert!(
                unit.contains(&format!("#line 1 \"{name}\"")),
                "missing {name}"
            );
        }
    }
}
