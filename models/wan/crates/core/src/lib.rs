//! Core configurations, FlowMatch UniPC/Euler scheduler, 3D RoPE, distilled LoRA loader, and
//! dual-backend Metal/CUDA compute primitives for Wan 2.2 (`specs/wan-2.2-fp8-design.md`).
#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod gpu;
pub mod lora;
pub mod rope;
pub mod scheduler;

pub use config::{
    RgbFrame, WanDitConfig, WanGenerationRequest, WanModelPaths, WanUmt5Config, WanVaeConfig,
    WanVaeVersion, WanVariant,
};
pub use error::{Result, WanError};
pub use gpu::{
    ActiveBackend, ActiveKernel, ActiveRuntime, BufferSlice, ScopedBatch, SharedBuffer,
    WanConv3dParams, WanGpu, WanIm2Col3dParams, WanLinear,
};
pub use lora::{WanLoraDelta, WanLoraSet};
pub use rope::{build_wan_rope_3d_tables, sinusoidal_timestep_embedding, wan_rope_axis_dims};
pub use scheduler::{FlowMatchScheduler, WanExpertSlot, build_flow_sigmas, select_moe_expert};
