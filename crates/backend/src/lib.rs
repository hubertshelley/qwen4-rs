//! GPU backend abstraction for `qwen4-rs` (`clade:DES-439`).
//!
//! The inference engine is generic over [`Backend`]: a device context with its buffers
//! ([`DeviceBuffer`], [`DeviceView`]), command lists ([`CommandList`]), residency
//! ([`ResidencySet`]), and kernel launches ([`KernelEncoder`]). Backends (Apple Metal and NVIDIA
//! CUDA) implement these traits in their own crates, which are the only places allowed to contain
//! `unsafe` FFI code, and compile the same set of kernels; the launchers for those kernels
//! ([`Qwen4Kernels`]) are shared. Everything here is backend-neutral and safe:
//! the uniform parameter ABI ([`params`]), the scratch arena, MLX-packed quantized weights with
//! their load-time transforms, and the safetensors loader.
#![forbid(unsafe_code)]

pub mod arena;
pub mod device;
pub mod error;
pub mod kernels;
pub mod params;
pub mod quant;
pub mod weights;

pub use arena::{ARENA_ALIGN, ArenaSlot, ScratchArena};
pub use device::{
    Backend, BatchOptions, CommandList, DeviceBuffer, DeviceCaps, DeviceView, KernelEncoder,
    LaunchTuning, PendingWork, Placement, ResidencySet, SimdgroupRows,
};
pub use error::{BackendError, Result};
pub use kernels::Qwen4Kernels;
pub use params::{
    EmbedParams, GdnParams, HcMixParams, HcNormParams, IndexerParams, MoeParams, PleGateParams,
    PleHashParams, QsaParams, RequantParams, SampleParams,
};
pub use quant::{QuantView, QuantWeight};
pub use weights::{SafetensorsRepo, ShardTensorMeta};
