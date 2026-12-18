//! Core domain types, validated boundary primitives, and YAML configuration for `qwen4-rs`.

pub mod config;
pub mod error;
pub mod types;

pub use config::{
    DEFAULT_PAGED_KV_THRESHOLD, DenseBits, LmHeadBits, PagedKvPolicy, PleBits, RuntimeProfile,
    ServerConfig, VirtualModelAlias, VocabFilter, default_aliases,
};
pub use error::{CoreError, Result};
pub use types::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, FinishReason, MAX_CHAT_MESSAGES,
    MAX_GENERATION_TOKENS, MAX_STATE_ID_BYTES, MAX_STOP_SEQUENCE_BYTES, MAX_STOP_SEQUENCES,
    ReasoningEffort, ResponseConstraint, SamplingParams, StateId, ToolCall, ToolDefinition,
};

/// Crate version, taken from `Cargo.toml` at compile time.
///
/// # Examples
///
/// ```
/// assert!(!qwen4_rs_core::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn test_should_expose_package_version() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }
}
