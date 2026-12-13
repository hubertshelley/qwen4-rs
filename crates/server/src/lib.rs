//! Unified HTTP/SSE/UDS platform server for `tensa` (`clade:RFC-109`).
//!
//! Exposes the three-tier API architecture in one server:
//! 1. Ecosystem-compatible endpoints (`/v1/models`, OpenAI `/v1/chat/completions`,
//!    `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages`, plus future TTS/ASR routes).
//! 2. Unified multimodal async jobs, media artifacts, and private hybrid-state endpoints
//!    (`/v1/jobs/*`, `/v1/artifacts/*`, `/v1/history`, `/v1/state/*`, `/v1/conversations*`).
//! 3. Live runtime & GPU memory control plane (`/v1/runtime/status`, `/v1/runtime/events`,
//!    `/v1/runtime/models`, `/v1/runtime/models/{load,unload}`).
#![forbid(unsafe_code)]

#[cfg(feature = "asr")]
pub mod asr;
#[cfg(feature = "indextts")]
pub mod indextts;
#[cfg(feature = "music")]
pub mod music;
pub mod plugin;
#[cfg(feature = "qwen4")]
pub mod qwen4;
pub mod registry;
pub mod routes;
#[cfg(feature = "svg")]
pub mod svg;
#[cfg(feature = "tts")]
pub mod tts;
#[cfg(feature = "video")]
pub mod video;

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{get, post},
};
pub use plugin::{
    AppliedPlugins, CapabilityPlugin, PluginContext, PluginRegistration, PluginRegistry,
    RouterExtensions,
};
pub use registry::{EndpointRecord, EndpointRegistryGuard};
use tensa_runtime::{ArtifactStore, JobManager, ModelManager};
use tokio::net::{TcpListener, UnixListener};
use tower_http::trace::TraceLayer;

/// Default HTTP body limit (128 MiB to accommodate audio/image uploads while bounding DoS).
const DEFAULT_MAX_BODY_BYTES: usize = 128 * 1024 * 1024;

/// Shared state injected into all `tensa-server` control-plane, job, and artifact handlers.
#[derive(Debug, Clone)]
pub struct TensaServerState {
    /// On-demand model lifecycle manager.
    pub models: ModelManager,
    /// Unified async job state machine and SSE progress channels.
    pub jobs: JobManager,
    /// Unified SQLite + disk artifact & history store.
    pub artifacts: ArtifactStore,
    /// Package version reported in `/health`.
    pub version: &'static str,
    /// Optional Qwen4 chat/state/conversation capability state backed by `models`.
    #[cfg(feature = "qwen4")]
    pub chat: Option<qwen4::AppState>,
}

impl TensaServerState {
    /// Creates a new platform server state bundle (without chat routes attached).
    #[must_use]
    pub const fn new(
        models: ModelManager,
        jobs: JobManager,
        artifacts: ArtifactStore,
        version: &'static str,
    ) -> Self {
        Self {
            models,
            jobs,
            artifacts,
            version,
            #[cfg(feature = "qwen4")]
            chat: None,
        }
    }

    /// Attaches Qwen4 chat / responses / Anthropic / state / conversation capability state.
    #[cfg(feature = "qwen4")]
    #[must_use]
    pub fn with_chat(mut self, chat: qwen4::AppState) -> Self {
        self.chat = Some(chat);
        self
    }
}

/// Builds the platform router exposing `/health`, `/v1/models`, `/v1/runtime/*`, `/v1/jobs/*`,
/// `/v1/artifacts/*`, and `/v1/history` (plus Qwen4 chat/state routes when `state.chat` is set).
pub fn build_platform_router(state: TensaServerState) -> Router {
    build_unified_router(state, None)
}

/// Builds the unified `tensa` Axum router combining all platform control-plane APIs, attached
/// model capability routes (such as Qwen4 OpenAI/Anthropic/State APIs), and the optional Studio
/// SPA fallback router.
pub fn build_unified_router(state: TensaServerState, studio_fallback: Option<Router>) -> Router {
    build_unified_router_with_extensions(state, RouterExtensions::default(), studio_fallback)
}

/// Builds the unified `tensa` Axum router with additional [`RouterExtensions`] contributed by
/// [`CapabilityPlugin`]s (Open-Closed extension point for new model families).
pub fn build_unified_router_with_extensions(
    state: TensaServerState,
    extensions: RouterExtensions,
    studio_fallback: Option<Router>,
) -> Router {
    let mut v1 = Router::new()
        .route("/models", get(routes::list_models))
        .route("/models/{id}", get(routes::get_model))
        .route("/runtime/status", get(routes::runtime_status))
        .route("/runtime/events", get(routes::runtime_events))
        .route("/runtime/models", get(routes::runtime_models))
        .route("/runtime/models/load", post(routes::runtime_load_model))
        .route("/runtime/models/unload", post(routes::runtime_unload_model))
        .route("/jobs", get(routes::list_jobs))
        .route("/jobs/{id}", get(routes::get_job))
        .route("/jobs/{id}/events", get(routes::job_events))
        .route("/jobs/{id}/cancel", post(routes::cancel_job))
        .route(
            "/artifacts/{id}",
            get(routes::get_artifact).delete(routes::delete_artifact),
        )
        .route("/history", get(routes::list_history))
        .with_state(state.clone());

    #[cfg_attr(not(feature = "qwen4"), allow(unused_mut))]
    let mut max_body_bytes = extensions
        .max_body_bytes
        .map_or(DEFAULT_MAX_BODY_BYTES, |limit| {
            DEFAULT_MAX_BODY_BYTES.max(limit)
        });

    #[cfg(feature = "qwen4")]
    let chat_for_metrics = state.chat.clone();

    #[cfg(feature = "qwen4")]
    if let Some(ref chat_state) = state.chat {
        max_body_bytes = max_body_bytes.max(chat_state.config.load().max_body_bytes);
        v1 = v1.merge(qwen4::build_chat_v1_router(chat_state.clone()));
    }

    #[cfg(feature = "asr")]
    {
        v1 = v1.merge(asr::build_asr_v1_router(state.clone()));
    }

    #[cfg(feature = "tts")]
    {
        v1 = v1.merge(tts::build_tts_v1_router(state.clone()));
    }

    #[cfg(feature = "music")]
    {
        v1 = v1.merge(music::build_music_v1_router(state.clone()));
    }

    #[cfg(feature = "video")]
    {
        v1 = v1.merge(video::build_video_v1_router(state.clone()));
    }

    #[cfg(feature = "svg")]
    {
        v1 = v1.merge(svg::build_svg_v1_router(state.clone()));
    }

    for extra_v1 in extensions.v1_routers {
        v1 = v1.merge(extra_v1);
    }

    let mut router = Router::new()
        .route("/health", get(routes::health))
        .with_state(state)
        .nest("/v1", v1);

    #[cfg(feature = "qwen4")]
    if let Some(chat_state) = chat_for_metrics {
        let metrics_router = Router::new()
            .route("/metrics", get(qwen4::routes::metrics))
            .with_state(chat_state);
        router = router.merge(metrics_router);
    }

    for extra_root in extensions.root_routers {
        router = router.merge(extra_root);
    }

    if let Some(studio) = studio_fallback {
        router = router.merge(studio);
    }

    router
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(TraceLayer::new_for_http())
}

/// Serves `router` over TCP (and optionally a Unix Domain Socket for zero-port local CLI access),
/// atomically registering the bound endpoint in `local-ai/endpoints` until graceful shutdown.
///
/// # Errors
///
/// Returns an I/O error if binding TCP or Unix listeners fails.
pub async fn serve(
    router: Router,
    addr: SocketAddr,
    uds_path: Option<PathBuf>,
    capabilities: Vec<String>,
    model_summary: String,
) -> std::io::Result<()> {
    let tcp_listener = TcpListener::bind(addr).await?;
    let local_addr = tcp_listener.local_addr()?;
    tracing::info!(addr = %local_addr, "tensa HTTP server listening");

    let _registry = EndpointRegistryGuard::register(
        "tensa",
        local_addr,
        &model_summary,
        "native",
        capabilities,
    )
    .await;

    let uds_task = if let Some(path) = uds_path {
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let _ = tokio::fs::remove_file(&path).await;
        let uds_listener = UnixListener::bind(&path)?;
        tracing::info!(socket = %path.display(), "tensa UDS listener ready");
        let uds_router = router.clone();
        let path_cleanup = path.clone();
        Some((
            tokio::spawn(async move {
                let _ = axum::serve(uds_listener, uds_router).await;
            }),
            path_cleanup,
        ))
    } else {
        None
    };

    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
        tracing::info!("received shutdown signal, draining tensa server");
    };

    let res = axum::serve(tcp_listener, router)
        .with_graceful_shutdown(shutdown)
        .await;

    if let Some((handle, path)) = uds_task {
        handle.abort();
        let _ = tokio::time::timeout(Duration::from_secs(1), handle).await;
        let _ = tokio::fs::remove_file(&path).await;
    }

    res
}
