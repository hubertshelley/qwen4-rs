//! Backend-neutral GPU device, buffer, command list, kernel library, scratch arena,
//! affine-quantized weight, and direct-`pread` safetensors contracts (`clade:RFC-109`,
//! `clade:DES-439`).
//!
//! All model crates and higher-level runtimes code against these traits with
//! `#![forbid(unsafe_code)]`; concrete backends (`tensa-metal`, `tensa-cuda`) isolate all `unsafe`
//! FFI code behind them.
#![forbid(unsafe_code)]

pub mod arena;
pub mod device;
pub mod error;
pub mod model_runtime;
pub mod pod;
pub mod quant;
pub mod weights;

pub use arena::{ARENA_ALIGN, ArenaSlot, ScratchArena};
pub use device::{
    Backend, BatchOptions, CommandList, CudaSourceBundle, DeviceBuffer, DeviceCaps, DeviceKind,
    DeviceView, KernelEncoder, KernelLibrary, MetalTier, PendingWork, Placement, ResidencySet,
    TieredMetallib,
};
pub use error::{BackendError, Result};
pub use model_runtime::{
    AtomicScratchArena, BufferSlice, ModelRuntime, ResidencyBuilder, ScopedBatch,
    ScopedInflightBatch, SharedBuffer,
};
pub use pod::PodElement;
pub use quant::{QuantView, QuantWeight};
pub use weights::{SafetensorsRepo, ShardTensorMeta};
