//! Native Apple Metal 4 backend for `qwen4-rs` (`clade:DES-398`, `clade:DES-439`): implements
//! the [`qwen4_rs_backend::Backend`] contract with an AOT-compiled Metal 4 kernel library.
//!
//! This crate is the isolated `unsafe` FFI boundary over `objc2-metal`, exposing
//! bounds-validated safe Rust APIs so higher-level crates (`crates/engine`, `apps/*`) keep
//! `#![forbid(unsafe_code)]`. The kernel launchers themselves are backend-neutral
//! ([`qwen4_rs_backend::Qwen4Kernels`]); this crate records them through
//! [`qwen4_rs_backend::KernelEncoder`].

pub mod buffer;
pub mod context;
pub mod encoder;

pub use buffer::{BufferView, MetalBuffer};
pub use context::{ComputePipeline, GpuProfile, MetalContext, MetalResidencySet};
pub use encoder::{CommandBatch, CommittedBatch};
