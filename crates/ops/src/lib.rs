//! Shared cross-model GPU compute kernels for Tensa (`clade:RFC-109`).
//!
//! `tensa-ops` consolidates the core dense, quantized, normalization, embedding, and elementwise
//! GPU kernels shared across Tensa model crates (`cohere-asr`, `voxcpm`, `index-tts`, and upcoming
//! `ltx` / `ace-music` / `unlimited-svg` backends):
//! - **BF16 + MLX affine Q8/Q4** ([`metal::SharedBf16Ops`]): `bf16_gemv`, `simdgroup_matrix`
//!   `bf16_gemm`, Metal 4 NAX `bf16_gemm_nax`, `qmv_affine_{8b,4b}`, `simdgroup_matrix`
//!   `qmm_affine_{8b,4b}`, Metal 4 NAX `qmm_nax_{8b,4b}`, `embed_lookup_{bf16,q8,q4}`,
//!   `rmsnorm_bf16`, `swiglu_bf16`, `silu_bf16`, `add_scaled_bf16`, `f32_to_bf16`, `bf16_to_f32`.
//! - **FP32 + MLX affine Q8** ([`metal::SharedF32Ops`]): `f32_gemv`, `simdgroup_matrix` `f32_gemm`,
//!   Metal 4 NAX `f32_gemm_nax`, `qmv_affine_8b_f32`, `qmm_affine_8b_f32`, `layernorm_f32`,
//!   `rmsnorm_f32`, `swiglu_f32`.
//!
//! All pipelines are compiled once at load time and cached directly in struct fields so hot-path
//! dispatches incur zero allocations, zero locks, and zero string lookups.
#![forbid(unsafe_code)]

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(target_os = "macos")]
pub mod metal;

#[cfg(feature = "cuda")]
pub use cuda::SharedCudaOps;
#[cfg(target_os = "macos")]
pub use metal::{SharedBf16Ops, SharedF32Ops, SharedOpsLibrary, TENSA_OPS_METALLIB};
