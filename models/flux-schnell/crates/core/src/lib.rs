//! Pure-Rust FLUX.1-schnell (Apache 2.0) text-to-image & runtime `.safetensors` LoRA engine
//! built on `tensa-core` + `tensa-ops` (Apple Metal & NVIDIA CUDA).
#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod lora;
pub mod pipeline;
pub mod rope;

pub use config::{
    FluxConfig, ImageGenConfig, LoraSpec, SCHNELL_4STEP_SIGMAS, flux_euler_step_f32, parse_size_str,
};
pub use error::{FluxError, Result};
pub use lora::{LoraAdapter, LoraLayer, merge_loras_into_bf16};
pub use pipeline::{FluxCheckpointPaths, FluxPipeline, GeneratedImage};
pub use rope::{FluxRopeTable, precompute_flux_rope};
