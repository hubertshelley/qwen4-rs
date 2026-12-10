//! Pure Rust Apple M5 Pro Qwen4-35B-A3B local inference server (`clade:RFC-62`).
//!
//! Exposes dual-protocol OpenAI (`/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`,
//! `/v1/completions`, `/v1/responses`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`)
//! HTTP/SSE endpoints, private zero-copy hybrid state fork endpoints (`/v1/state/*`), Prometheus
//! metrics (`/metrics`), and health readiness (`/health`) backed by a dedicated single-thread
//! Metal inference actor (`qwen4-metal`).

pub mod actor;
pub mod metrics;
pub mod middleware;
pub mod registry;
pub(crate) mod routes;
pub mod runtime;
pub mod store;
pub mod telemetry;

use std::sync::Arc;

use arc_swap::ArcSwap;
use axum::{
    Router,
    extract::DefaultBodyLimit,
    http::{HeaderName, HeaderValue, Method, header},
    middleware as axum_mw,
    routing::{delete, get, post, put},
};
use qwen4_rs_core::ServerConfig;
use qwen4_rs_tokenizer::{GuidanceFactory, Qwen4Tokenizer};
use tokio::sync::Semaphore;
use tower_http::{
    cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer},
    services::{ServeDir, ServeFile},
    trace::TraceLayer,
};

use crate::{
    actor::ActorHandle, metrics::ServerMetrics, middleware::ApiRateLimiter,
    store::ConversationStore,
};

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
    /// Optional hot-reloadable GCRA request rate limiter (`rate_limit_rpm`).
    pub rate_limiter: Arc<ArcSwap<Option<Arc<ApiRateLimiter>>>>,
    /// Optional actor-isolated SQLite persistence store for Web Studio conversations & settings.
    pub store: Option<ConversationStore>,
}

/// Builds the complete Axum HTTP router with auth, rate limiting, DNS-rebinding `Host` guard,
/// body size limits, optional explicit-allowlist CORS (`clade:REV-57` H5), optional disk static
/// UI (`cfg.web_dir`), and tracing.
pub fn build_router(state: AppState) -> Router {
    build_router_with_web(state, None)
}

/// Builds the complete Axum HTTP router with an optional embedded web UI fallback router (used by
/// `qwen4 serve` when `cfg.web_dir` is unset).
pub fn build_router_with_web(state: AppState, embedded_web_fallback: Option<Router>) -> Router {
    let cfg = state.config.load();
    let max_body_bytes = cfg.max_body_bytes;
    let cors_origins: Vec<HeaderValue> = cfg
        .cors_allowed_origins
        .iter()
        .filter_map(|origin| HeaderValue::from_str(origin).ok())
        .collect();

    let api_v1 = Router::new()
        .route("/models", get(routes::openai::list_models))
        .route("/models/{id}", get(routes::openai::get_model))
        .route("/chat/completions", post(routes::openai::chat_completions))
        .route("/completions", post(routes::openai::completions))
        .route("/responses", post(routes::responses::create_response))
        .route("/messages", post(routes::anthropic::create_message))
        .route(
            "/messages/count_tokens",
            post(routes::anthropic::count_tokens),
        )
        .route("/state/snapshot", post(routes::state::snapshot_state))
        .route("/state/fork", post(routes::state::fork_state))
        .route("/state", get(routes::state::list_states))
        .route("/state/{id}", delete(routes::state::delete_state))
        .route("/sandbox/run", post(routes::sandbox::run_sandbox))
        .route(
            "/conversations",
            get(routes::conversations::list_conversations),
        )
        .route(
            "/conversations/{id}",
            put(routes::conversations::upsert_conversation)
                .delete(routes::conversations::delete_conversation),
        )
        .route(
            "/studio/settings",
            get(routes::conversations::get_studio_settings)
                .put(routes::conversations::put_studio_settings),
        )
        .fallback(|| async { middleware::ApiError::not_found("unknown API endpoint") })
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::rate_limit_middleware,
        ))
        .layer(axum_mw::from_fn_with_state(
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

    let mut router = Router::new()
        .route("/health", get(routes::health))
        .route("/metrics", get(routes::metrics))
        .nest("/v1", api_v1);

    if let Some(ref web_dir) = cfg.web_dir
        && web_dir.join("index.html").is_file()
    {
        let index = web_dir.join("index.html");
        router = router.fallback_service(ServeDir::new(web_dir).fallback(ServeFile::new(index)));
    } else if let Some(web_router) = embedded_web_fallback {
        router = router.fallback_service(web_router);
    }

    router = router
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::host_validation_middleware,
        ))
        .layer(DefaultBodyLimit::max(max_body_bytes));

    if !cors_origins.is_empty() {
        let cors = CorsLayer::new()
            .allow_origin(AllowOrigin::list(cors_origins))
            .allow_methods(AllowMethods::list([
                Method::GET,
                Method::POST,
                Method::DELETE,
                Method::OPTIONS,
            ]))
            .allow_headers(AllowHeaders::list([
                header::CONTENT_TYPE,
                header::AUTHORIZATION,
                HeaderName::from_static("x-api-key"),
                HeaderName::from_static("anthropic-version"),
                HeaderName::from_static("anthropic-beta"),
            ]));
        router = router.layer(cors);
    }

    router.layer(trace_layer).with_state(state)
}
