//! Zero-Python Qwen4 tokenizer, Jinja chat template renderer, incremental `<think>` /
//! `<tool_call>` stream parser, and in-process `llguidance` structured output engine.

pub mod chat;
pub mod error;
pub mod guidance;
pub mod parser;

pub use chat::{EncodedChatPrompt, IncrementalDecoder, Qwen4Tokenizer};
pub use error::{Result, TokenizerError};
pub use guidance::{GuidanceFactory, GuidanceMatcher};
pub use parser::{
    ParseStep, StreamDelta, StreamEventParser, ToolParamSchemas, extract_tool_param_types,
};
