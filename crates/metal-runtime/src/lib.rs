//! Native Apple Metal 4 backend for `qwen4-rs` (`clade:DES-398`, `clade:DES-439`): implements
//! the [`qwen4_rs_backend::Backend`] contract with an AOT-compiled Metal 4 kernel library.
//!
//! This crate is the isolated `unsafe` FFI boundary over `objc2-metal`, exposing
//! bounds-validated safe Rust APIs so higher-level crates (`crates/engine`, `apps/*`) keep
//! `#![forbid(unsafe_code)]`.

pub mod buffer;
pub mod context;
pub mod encoder;
pub mod ops;
pub mod quant;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod weights_tests;

pub use buffer::{BufferView, MetalBuffer};
pub use context::{ComputePipeline, GpuProfile, HostSystemInfo, MetalContext, MetalResidencySet};
pub use encoder::{CommandBatch, CommittedBatch};
pub use ops::NativePipelines;
pub use quant::QuantPipelines;
