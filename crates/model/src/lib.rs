//! Complete `Qwen4-35B-A3B` (`qwen4_moe`) inference model, hybrid state cache, and async
//! Metal decode loop.

pub mod cache;
pub mod error;
pub mod layers;
pub mod linear;
pub mod qwen4;

pub use cache::{ChunkedKvCache, DeltaNetLayerCache, HybridModelCache, LayerCache};
pub use error::{ModelError, Result};
pub use qwen4::{GenerationReport, Qwen4Model};
