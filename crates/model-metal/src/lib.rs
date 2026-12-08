//! Complete zero-MLX, `#![forbid(unsafe_code)]` Native Apple Metal 4 inference engine for
//! `Qwen4-35B-A3B` (`clade:DES-398` Phases M2 & M3).
//!
//! - Zero runtime dependency on `mlx-rs`, `libmlx`, or `mlx.metallib`!
//! - Encodes all 40 decoder layers (30 Gated DeltaNet + 10 QSA with automatic long-context sparse
//!   indexer + Layer-1 PLE + 81 Hyper-Connections + 40 End-to-End Fused MoE + 6-bit `lm_head` + GPU
//!   Top-P/Argmax) + Single-CommandBuffer Lightning MTP (`K` draft + `K + 1` verify) directly onto
//!   Apple Silicon Metal 4.
#![forbid(unsafe_code)]

pub mod cache;
pub mod config;
pub mod error;
pub mod model;
pub mod mtp;
pub mod session;
pub mod vocab;

pub use cache::{MetalLayerCache, MetalModelCache, MetalScratch, MetalVerifyTrace};
pub use config::{NgramLayout, QuantConfig, Qwen4MetalConfig, RopeParams, TextConfig};
pub use error::{MetalModelError, Result};
pub use model::{MetalGenReport, MetalQwen4Model};
pub use mtp::{
    DRAFT_SHORTLIST_VOCAB, DegenerateLoopDetector, MetalGrammarDriver, MetalMaskAction,
    MetalMtpHead, MetalMtpReport, MetalSamplingConfig, PromptLookupDrafter, StreamGenerationStats,
};
pub use session::{MetalStreamSession, StreamStepOutcome};
pub use vocab::{ModelLoadOptions, VocabProjectionMap, build_zh_en_vocab_keep_ids};
