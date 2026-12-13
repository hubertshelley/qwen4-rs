//! Zero-MLX native Apple Metal 3/4 AOT runtime for `unlimited-svg` built on `tensa-metal` and
//! `tensa-core` (`clade:DES-401`, `clade:RFC-109`).
//!
//! All `objc2-metal` FFI stays strictly inside `tensa-metal`; this crate enforces
//! `#![forbid(unsafe_code)]`.

pub mod arena;
pub mod buffer;
pub mod context;
pub mod encoder;
pub mod error;
pub mod loader;
pub mod ops;
pub mod quant;

pub use arena::{ARENA_ALIGN, ArenaSlot, ScratchArena};
pub use buffer::{BufferView, DeviceBuffer, DeviceView, MetalBuffer, StorageMode};
pub use context::{ComputePipeline, MetalContext, MetalResidencySet, ResidencySet};
pub use encoder::{CommandBatch, CommandList, KernelEncoder};
pub use error::{MetalError, Result};
pub use loader::{SafetensorsReader, TensorInfo};
pub use quant::{QUANT_GROUP_SIZE, WeightMatrix};
