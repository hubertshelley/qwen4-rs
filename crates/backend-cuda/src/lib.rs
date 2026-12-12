//! NVIDIA CUDA backend for `qwen4-rs` (`clade:DES-439` §8): implements the
//! [`qwen4_rs_backend::Backend`] contract on the CUDA driver API.
//!
//! - Kernels are CUDA C++ ports of the Metal shaders with the same names, arguments, and launch
//!   geometry, embedded as source and compiled with NVRTC for the device on first use, so the
//!   shared [`qwen4_rs_backend::Qwen4Kernels`] launchers drive both backends.
//! - [`qwen4_rs_backend::Placement::Host`] buffers are CUDA managed memory, giving the engine the
//!   same CPU-visible weight and readback buffers it relies on with Apple's unified memory.
//! - Command lists record launches and submit them in order on one stream at commit; recurring
//!   batches (every decode step) are replayed as CUDA graphs with only changed parameters
//!   rewritten.
//!
//! The driver and NVRTC libraries are loaded at runtime, so this crate builds on any host;
//! [`qwen4_rs_backend::Backend::open`] reports [`qwen4_rs_backend::BackendError::NoDevice`] where
//! CUDA is unavailable. This crate is the isolated `unsafe` FFI boundary over `cudarc`; every
//! higher-level crate keeps `#![forbid(unsafe_code)]`.

mod batch;
mod buffer;
mod context;
mod graph;
mod library;

pub use batch::{CommandBatch, CommittedBatch};
pub use buffer::{CudaBuffer, CudaView};
pub use context::{CudaContext, CudaKernel, CudaResidencySet};
