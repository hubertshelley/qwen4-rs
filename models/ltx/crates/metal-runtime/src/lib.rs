//! Zero-MLX, zero-`unsafe` native Apple Metal 3/4 NAX runtime, unified-memory residency/arena
//! management, direct-`pread` safetensors loader (`.comfy_quant` INT8-ConvRot + BF16), and
//! LTX-2.5 compute kernels backed by `tensa-metal`, `tensa-core`, and `tensa-ops`
//! (`clade:RFC-109`, `clade:DES-419`).
#![forbid(unsafe_code)]

pub mod context;
pub mod error;
pub mod loader;
pub mod ops;
pub mod vae_ops;

pub use context::{
    BufferSlice, CommandBatch, InflightBatch, MetalBuffer, MetalContext, MetalResidencySet,
    PodElement, ScratchArena,
};
pub use error::MetalError;
pub use loader::{
    CheckpointSummary, ComfyQuantConfig, LinearWeight, SafetensorsReader, TensorInfo,
};
pub use ops::MetalOps;
pub use vae_ops::VaeMetalOps;

include!(concat!(env!("OUT_DIR"), "/ltx_metallib.rs"));
