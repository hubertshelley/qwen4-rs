//! Pure Rust Apple M5 Pro Qwen4-35B-A3B local inference server (`clade:RFC-62`).
//!
//! Exposes dual-protocol OpenAI (`/v1/models`, `/v1/chat/completions`) and Anthropic
//! (`/v1/messages`) HTTP/SSE endpoints, private zero-copy hybrid state fork endpoints
//! (`/v1/state/*`), Prometheus metrics (`/metrics`), and health readiness (`/health`)
//! backed by a dedicated single-thread Metal inference actor (`qwen4-metal`).

pub mod actor;
pub mod metrics;
pub mod middleware;
pub(crate) mod routes;
pub mod telemetry;

use std::sync::Arc;

use arc_swap::ArcSwap;
use axum::{
    Router,
    extract::DefaultBodyLimit,
    middleware as axum_mw,
    routing::{delete, get, post},
};
use qwen4_rs_core::ServerConfig;
use qwen4_rs_tokenizer::{GuidanceFactory, Qwen4Tokenizer};
use tokio::sync::Semaphore;
use tower_http::{cors::CorsLayer, trace::TraceLayer};

use crate::{actor::ActorHandle, metrics::ServerMetrics};

/// Shared lock-free state cloned into every Axum route handler.
#[derive(Debug, Clone)]
pub struct AppState {
    /// Lock-free hot-readable server configuration.
    pub config: Arc<ArcSwap<ServerConfig>>,
    /// Async handle to the dedicated OS Metal inference actor thread.
    pub actor: ActorHandle,
    /// Pure Rust Qwen4 BPE tokenizer + Jinja chat template renderer.
    pub tokenizer: Qwen4Tokenizer,
    /// Optional in-process `llguidance` structured output factory.
    pub guidance: Option<GuidanceFactory>,
    /// Atomic Prometheus telemetry counters and latency sums.
    pub metrics: Arc<ServerMetrics>,
    /// Bounded in-flight concurrency gate protecting the single Metal queue.
    pub concurrency: Arc<Semaphore>,
}

/// Builds the complete Axum HTTP router with auth, body size limits, CORS, and tracing.
pub fn build_router(state: AppState) -> Router {
    let max_body_bytes = state.config.load().max_body_bytes;

    let api_v1 = Router::new()
        .route("/v1/models", get(routes::openai::list_models))
        .route(
            "/v1/chat/completions",
            post(routes::openai::chat_completions),
        )
        .route("/v1/messages", post(routes::anthropic::create_message))
        .route("/v1/state/snapshot", post(routes::state::snapshot_state))
        .route("/v1/state/fork", post(routes::state::fork_state))
        .route("/v1/state", get(routes::state::list_states))
        .route("/v1/state/{id}", delete(routes::state::delete_state))
        .route_layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::auth_middleware,
        ));

    let trace_layer = TraceLayer::new_for_http().make_span_with(|req: &axum::http::Request<_>| {
        tracing::debug_span!(
            "http",
            method = %req.method(),
            path = req.uri().path(),
        )
    });

    Router::new()
        .route("/health", get(routes::health))
        .route("/metrics", get(routes::metrics))
        .merge(api_v1)
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(CorsLayer::permissive())
        .layer(trace_layer)
        .with_state(state)
}
