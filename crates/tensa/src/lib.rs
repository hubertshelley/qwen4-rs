//! Unified native GPU runtime facade for `tensa` (`clade:RFC-109`).
//!
//! Re-exports [`tensa_core`] unconditionally, [`tensa_metal`] on macOS, and [`tensa_cuda`] when
//! the `cuda` feature is enabled.
#![forbid(unsafe_code)]

pub use tensa_core as core;
pub use tensa_core::{
    ARENA_ALIGN, ArenaSlot, Backend, BackendError, BatchOptions, CommandList, CudaSourceBundle,
    DeviceBuffer, DeviceCaps, DeviceKind, DeviceView, KernelEncoder, KernelLibrary, MetalTier,
    PendingWork, Placement, PodElement, QuantView, QuantWeight, ResidencySet, Result,
    SafetensorsRepo, ScratchArena, ShardTensorMeta, TieredMetallib,
};
#[cfg(feature = "cuda")]
pub use tensa_cuda as cuda;
#[cfg(target_os = "macos")]
pub use tensa_metal as metal;
pub use tensa_ops as ops;

/// Default platform GPU backend: Apple Metal on macOS.
#[cfg(target_os = "macos")]
pub type DefaultBackend = tensa_metal::MetalContext;

/// Default platform GPU backend: NVIDIA CUDA on non-macOS hosts with the `cuda` feature enabled.
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub type DefaultBackend = tensa_cuda::CudaContext;
