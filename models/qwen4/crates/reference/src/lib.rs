//! Backend-agnostic pure Rust CPU reference oracle for `qwen4-rs` GPU kernels.
//!
//! Every GPU backend (Metal today, CUDA later) validates its kernels against this crate instead of
//! against another GPU framework, so a parity failure always points at the kernel under test
//! (`clade:DEC-4`).
//!
//! - [`Rng`]: deterministic seeded Gaussian generator producing bf16-representable values.
//! - [`AffineQuant`]: MLX-compatible affine quantization (the on-disk `mlx-community` format):
//!   per-row little-endian bitstream packing for `bits ∈ {2, 3, 4, 6, 8}` with bf16 scales/biases.
//! - [`ops`]: f32 reference math (`matmul_nt`, `quantized_matmul_nt`, `softmax`, `top_k`,
//!   `rms_norm`, `silu`, `sigmoid`, `argmax`).
//! - [`bf16`]: bf16 rounding and bit conversions mirroring GPU storage.
//!
//! ```
//! use qwen4_rs_reference::{AffineQuant, Rng, ops};
//!
//! let mut rng = Rng::new(7);
//! let w = rng.normal(4 * 64, 0.1);
//! let q = AffineQuant::quantize(&w, 4, 64, 4, 64)?;
//! let x = rng.normal(64, 0.25);
//! let y = ops::quantized_matmul_nt(&x, 1, &q)?;
//! assert_eq!(y.len(), 4);
//! # Ok::<(), qwen4_rs_reference::ReferenceError>(())
//! ```

pub mod bf16;
pub mod error;
pub mod ops;
pub mod quant;
pub mod rng;

pub use error::{ReferenceError, Result};
pub use quant::AffineQuant;
pub use rng::Rng;
