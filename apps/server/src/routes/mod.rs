//! HTTP route handlers for OpenAI, Anthropic, `/v1/state/*`, health, and Prometheus metrics.

pub mod anthropic;
pub mod openai;
pub mod state;

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{
    Json,
    extract::State,
    http::{StatusCode, header},
    response::IntoResponse,
};
use qwen4_rs_core::{ChatMessage, ReasoningEffort, ResponseConstraint, ToolDefinition, VERSION};
use qwen4_rs_tokenizer::{EncodedChatPrompt, GuidanceFactory, GuidanceMatcher, Qwen4Tokenizer};
use serde_json::json;
use tokio::{sync::OwnedSemaphorePermit, task};

use crate::{AppState, metrics::ServerMetrics, middleware::ApiError};

/// Byte threshold above which chat template rendering + BPE tokenization is offloaded to
/// Tokio's blocking pool so concurrent SSE streams and `/health` probes stay jitter-free.
const INLINE_TOKENIZE_BYTE_LIMIT: usize = 2048;

/// Estimates total character payload of a chat request to choose inline vs `spawn_blocking`.
fn estimate_chat_bytes(messages: &[ChatMessage], tools: &[ToolDefinition]) -> usize {
    let msg_bytes: usize = messages
        .iter()
        .map(|m| m.content.len() + m.reasoning_content.as_ref().map_or(0, String::len))
        .sum();
    msg_bytes + tools.len().saturating_mul(256)
}

/// Tokenizes a chat conversation and optionally compiles an `llguidance` matcher, running
/// inline for tiny low-latency prompts (`<= 2 KiB` without grammar) and offloading heavier work
/// to `tokio::task::spawn_blocking` so Tokio workers never stall active SSE streams.
///
/// When `is_continuation == true` (`state_id` is present), renders only the incremental messages
/// without duplicating the leading system/tools header (`clade:REV-57` C3). Otherwise computes
/// mid-prefill prefix-cache checkpoint offsets (`clade:REV-57` C2).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare_prompt_and_guidance(
    tokenizer: &Qwen4Tokenizer,
    guidance: Option<&GuidanceFactory>,
    messages: Vec<ChatMessage>,
    tools: Vec<ToolDefinition>,
    effort: ReasoningEffort,
    add_generation_prompt: bool,
    is_continuation: bool,
    constraint: Option<ResponseConstraint>,
) -> Result<(EncodedChatPrompt, Option<GuidanceMatcher>), ApiError> {
    let encode_sync = move |tok: &Qwen4Tokenizer,
                            msgs: &[ChatMessage],
                            ts: &[ToolDefinition]|
          -> Result<EncodedChatPrompt, ApiError> {
        if is_continuation {
            let token_ids = tok
                .encode_chat_continuation(msgs, effort, add_generation_prompt)
                .map_err(|e| ApiError::bad_request(e.to_string()))?;
            Ok(EncodedChatPrompt {
                token_ids,
                checkpoint_offsets: Vec::new(),
            })
        } else {
            tok.encode_chat_with_checkpoints(msgs, ts, effort, add_generation_prompt)
                .map_err(|e| ApiError::bad_request(e.to_string()))
        }
    };

    if constraint.is_none() && estimate_chat_bytes(&messages, &tools) <= INLINE_TOKENIZE_BYTE_LIMIT
    {
        let encoded = encode_sync(tokenizer, &messages, &tools)?;
        return Ok((encoded, None));
    }

    let tok = tokenizer.clone();
    let gf = guidance.cloned();
    task::spawn_blocking(move || {
        let matcher = match constraint {
            Some(ref c) => {
                let factory = gf.as_ref().ok_or_else(|| {
                    ApiError::bad_request("structured output guidance engine is unavailable")
                })?;
                Some(
                    factory
                        .create_matcher(c)
                        .map_err(|e| ApiError::bad_request(e.to_string()))?,
                )
            }
            None => None,
        };
        let encoded = encode_sync(&tok, &messages, &tools)?;
        Ok((encoded, matcher))
    })
    .await
    .map_err(|e| ApiError::internal(format!("prompt preparation task failed: {e}")))?
}

/// RAII guard held for the lifetime of an inference request or SSE stream.
///
/// Automatically triggers GPU cancellation when a streaming client disconnects mid-response,
/// releases the concurrency semaphore permit, and decrements the in-flight gauge.
#[derive(Debug)]
pub struct RequestGuard {
    cancel: Arc<AtomicBool>,
    metrics: Arc<ServerMetrics>,
    _permit: OwnedSemaphorePermit,
}

impl RequestGuard {
    /// Creates a new request guard and increments the in-flight metric.
    #[must_use]
    pub fn new(
        cancel: Arc<AtomicBool>,
        metrics: Arc<ServerMetrics>,
        permit: OwnedSemaphorePermit,
    ) -> Self {
        metrics.inc_in_flight();
        Self {
            cancel,
            metrics,
            _permit: permit,
        }
    }

    /// Signals cancellation explicitly (e.g. on stop-sequence match).
    pub fn cancel_now(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.metrics.dec_in_flight();
    }
}

/// `GET /health` readiness endpoint reporting live Metal actor status, hardware, NAX, and loaded
/// model info (`clade:REV-57` N4: returns `503 Service Unavailable` if the actor thread exited).
pub async fn health(State(state): State<AppState>) -> impl IntoResponse {
    if !state.actor.is_alive() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "unhealthy",
                "version": VERSION,
                "error": "inference actor thread is not running",
            })),
        );
    }
    let info = state.actor.info();
    let cfg = state.config.load();
    let mut aliases: Vec<&str> = cfg.aliases.keys().map(String::as_str).collect();
    aliases.sort_unstable();
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "version": VERSION,
            "engine": info,
            "models": aliases,
        })),
    )
}

/// `GET /metrics` Prometheus text exposition endpoint.
pub async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        state.metrics.render_prometheus(),
    )
}
