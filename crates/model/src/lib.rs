//! Complete `Qwen4-35B-A3B` (`qwen4_moe`) inference model, hybrid state cache, and async
//! Metal decode loop.

pub mod cache;
pub mod error;
pub mod layers;
pub mod linear;
pub mod mtp;
pub mod qwen4;
pub mod sampler;

pub use cache::{
    ChunkedKvCache, DeltaNetLayerCache, HybridModelCache, IndexerCache, LayerCache, VerifyTrace,
};
pub use error::{ModelError, Result};
pub use mtp::MtpDraftHead;
pub use qwen4::{
    FirstTokenOutcome, GenerationReport, GrammarDriver, MaskAction, ModelLoadOptions,
    MtpGenerationReport, NoopGrammar, Qwen4Model, StreamGenerationStats,
};
pub use sampler::sample_next_token;
