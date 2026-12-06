//! Custom Metal 4 and MSL compute kernels for `qwen4-rs`.
//!
//! This crate is the sole workspace member permitted to call `unsafe { MetalKernel::apply(..) }`,
//! isolating every GPU shader dispatch behind validated safe Rust wrappers with documented
//! memory and shape invariants.

pub mod error;
pub mod gated_delta;
pub mod ple_hash;
pub mod sparse_attention;

pub use error::{KernelError, Result};
pub use gated_delta::{gated_delta_reference, gated_delta_step};
pub use ple_hash::ple_ngram_hash;
pub use sparse_attention::{SparseAttnVariant, qsa_indexed_attention, supports_qsa_indexed};
