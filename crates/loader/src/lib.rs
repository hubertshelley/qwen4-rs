//! Qwen4 configuration parser, mixed-precision metadata, PLE n-gram layout, and safetensors
//! checkpoint loader/sanitizer.

pub mod config;
pub mod error;
pub mod ngram;
pub mod sanitize;
pub mod weights;

pub use config::{
    EosTokenIds, LayerKind, ModuleQuantSpec, QuantModeName, QuantizationConfig, Qwen4Config,
    RopeParameters, TextConfig,
};
pub use error::{LoaderError, Result};
pub use ngram::{NgramLayout, ngram_multipliers, nth_prime_after, splitmix64};
pub use sanitize::{SanitizeOptions, sanitize_weights};
pub use weights::{LoadedCheckpoint, load_checkpoint};
