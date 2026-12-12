//! Reusable HTTP/Metal server runtime shared by `qwen4-rs-server` and `qwen4 serve`.

use std::{fmt, io::ErrorKind, net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use axum::{Router, serve::Listener};
use qwen4_rs_core::{ServerConfig, VERSION};
use qwen4_rs_tokenizer::{GuidanceFactory, Qwen4Tokenizer};
use secrecy::SecretString;
use tokio::{
    net::{TcpListener, TcpStream},
    signal,
    sync::Semaphore,
    task,
};

use crate::{
    AppState,
    actor::EngineActor,
    build_router_with_web,
    metrics::ServerMetrics,
    middleware,
    store::{ConversationStore, default_db_path},
};

/// Optional hooks and reload metadata passed to [`run_server`].
#[derive(Default)]
pub struct ServeOptions {
    /// Optional YAML config file path watched on `SIGHUP` for zero-downtime hot reload.
    pub config_path: Option<PathBuf>,
    /// Optional CLI-pinned API key preserved across `SIGHUP` reloads.
    pub cli_api_key: Option<SecretString>,
    /// Optional CLI-pinned rate limit preserved across `SIGHUP` reloads.
    pub cli_rate_limit_rpm: Option<u32>,
    /// Optional embedded web UI fallback router used when `cfg.web_dir` is unset.
    pub embedded_web_fallback: Option<Router>,
    /// Human-readable description of the active web UI source (for startup logging).
    pub web_ui_label: Option<String>,
    /// When `true`, automatically binds an OS-assigned random free port on the same IP if the
    /// configured default port is already in use (`EADDRINUSE`).
    pub fallback_random_port: bool,
    /// Optional callback invoked once the Metal actor is warm and the TCP listener is bound.
    pub on_ready: Option<Box<dyn FnOnce(SocketAddr) + Send>>,
}

impl fmt::Debug for ServeOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServeOptions")
            .field("config_path", &self.config_path)
            .field(
                "cli_api_key",
                &self.cli_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("cli_rate_limit_rpm", &self.cli_rate_limit_rpm)
            .field("has_embedded_web", &self.embedded_web_fallback.is_some())
            .field("web_ui_label", &self.web_ui_label)
            .field("fallback_random_port", &self.fallback_random_port)
            .field("has_on_ready", &self.on_ready.is_some())
            .finish()
    }
}

/// `TcpListener` wrapper enabling `TCP_NODELAY` on every accepted connection to eliminate
/// Nagle / delayed-ACK stalls (up to 40 ms) on small SSE token chunks.
struct NoDelayListener(TcpListener);

impl Listener for NoDelayListener {
    type Io = TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.0.accept().await {
                Ok((stream, addr)) => {
                    let _ = stream.set_nodelay(true);
                    return (stream, addr);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "TCP accept error; backing off briefly");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.0.local_addr()
    }
}

/// Validates `cfg`, initializes the tokenizer + `llguidance` + dedicated Metal inference actor,
/// binds the TCP listener, serves HTTP/SSE + optional Web UI until `SIGINT`/`SIGTERM`, and shuts
/// down cleanly.
///
/// # Errors
///
/// Propagates configuration, tokenizer, Metal runtime, or TCP bind/serve errors.
pub async fn run_server(mut cfg: ServerConfig, opts: ServeOptions) -> Result<()> {
    cfg.validate().context("invalid server configuration")?;

    // Bind TCP listener up front before loading 30+ GiB of weights so port conflicts either fall
    // back to a random free port immediately or fail fast without wasting GPU warm-up time.
    let (listener, bound_addr) =
        bind_listener_with_fallback(cfg.listen_addr, opts.fallback_random_port).await?;
    cfg.listen_addr = bound_addr;

    let tok_path = cfg.resolved_tokenizer_path();
    let tmpl_path = cfg.resolved_chat_template_path();
    let tmpl_opt = tmpl_path.exists().then_some(tmpl_path);

    let (tokenizer, guidance) = task::spawn_blocking(move || -> Result<_> {
        let tokenizer = Qwen4Tokenizer::from_files(&tok_path, tmpl_opt.as_deref())
            .with_context(|| format!("failed to load tokenizer from {}", tok_path.display()))?;
        let guidance = match GuidanceFactory::from_tokenizer_file(&tok_path, None) {
            Ok(factory) => {
                tracing::info!("llguidance structured output engine initialized");
                Some(factory)
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "llguidance structured output engine unavailable; response_format constraints will be rejected"
                );
                None
            }
        };
        Ok((tokenizer, guidance))
    })
    .await
    .context("tokenizer initialization task panicked")??;

    let message_end_tokens = tokenizer
        .message_end_tokens()
        .context("failed to encode <|im_end|> message boundary tokens")?;
    let metrics = Arc::new(ServerMetrics::new());
    let actor_cfg = cfg.clone();
    let actor_metrics = Arc::clone(&metrics);
    let actor = task::spawn_blocking(move || {
        EngineActor::spawn(actor_cfg, actor_metrics, message_end_tokens)
    })
    .await
    .context("Metal actor startup task panicked")??;

    let info = actor.handle().info().clone();
    let max_concurrency = cfg.max_concurrency;
    let mut alias_names: Vec<String> = cfg.aliases.keys().cloned().collect();
    alias_names.sort();

    let has_embedded_web = opts.embedded_web_fallback.is_some();
    let web_ui = match cfg.web_dir.as_ref() {
        Some(dir) if dir.join("index.html").is_file() => Some(dir.display().to_string()),
        Some(dir) => {
            tracing::warn!(
                path = %dir.display(),
                "configured web_dir does not contain index.html; falling back"
            );
            has_embedded_web
                .then(|| opts.web_ui_label.clone())
                .flatten()
        }
        None => has_embedded_web
            .then(|| opts.web_ui_label.clone())
            .flatten(),
    };
    let db_path = default_db_path();
    let store = match ConversationStore::open(&db_path) {
        Ok(s) => {
            tracing::info!(path = %db_path.display(), "SQLite conversation store ready");
            Some(s)
        }
        Err(err) => {
            tracing::warn!(
                path = %db_path.display(),
                error = %err,
                "failed to open SQLite conversation store; falling back to browser-only storage"
            );
            None
        }
    };
    let has_guidance = guidance.is_some();
    let model_label = cfg
        .model_dir
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .or_else(|| alias_names.first().cloned())
        .unwrap_or_else(|| "qwen4".to_owned());
    let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
    let config_arc = Arc::new(ArcSwap::from_pointee(cfg));
    let state = AppState {
        config: Arc::clone(&config_arc),
        actor: actor.handle(),
        tokenizer,
        guidance,
        metrics,
        concurrency: Arc::new(Semaphore::new(max_concurrency)),
        rate_limiter: Arc::clone(&rate_limiter),
        store,
    };

    #[cfg(unix)]
    let reload_handle = opts.config_path.map(|cfg_path| {
        tokio::spawn(run_sighup_reloader(
            cfg_path,
            opts.cli_api_key,
            opts.cli_rate_limit_rpm,
            config_arc,
            rate_limiter,
        ))
    });

    let router = build_router_with_web(state, opts.embedded_web_fallback);

    let _registry_guard = match crate::registry::EndpointRegistryGuard::register(
        bound_addr,
        model_label,
        info.chip_brand.clone(),
        has_guidance,
    )
    .await
    {
        Ok(guard) => {
            tracing::info!(path = %guard.path().display(), "registered qwen4 runtime endpoint");
            Some(guard)
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed to register qwen4 runtime endpoint; continuing without registry file"
            );
            None
        }
    };

    tracing::info!(
        version = VERSION,
        listen = %bound_addr,
        chip = %info.chip_brand,
        nax_verified = info.nax_verified,
        mtp_available = info.mtp_available,
        mtp_draft_depth = info.mtp_draft_depth,
        models = ?alias_names,
        web_ui = ?web_ui,
        "qwen4-rs-server listening"
    );

    if let Some(cb) = opts.on_ready {
        cb(bound_addr);
    }

    axum::serve(NoDelayListener(listener), router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server exited with error")?;

    #[cfg(unix)]
    if let Some(handle) = reload_handle {
        handle.abort();
    }

    tracing::info!("shutting down Metal inference actor...");
    let _ = task::spawn_blocking(move || actor.shutdown()).await;
    tracing::info!("qwen4-rs-server stopped cleanly");
    Ok(())
}

/// Binds `listen_addr`, falling back to an OS-assigned ephemeral port (`:0`) on the same IP when
/// `fallback_random_port` is enabled and `listen_addr` is already in use.
async fn bind_listener_with_fallback(
    listen_addr: SocketAddr,
    fallback_random_port: bool,
) -> Result<(TcpListener, SocketAddr)> {
    match TcpListener::bind(listen_addr).await {
        Ok(listener) => {
            let bound = listener.local_addr().unwrap_or(listen_addr);
            Ok((listener, bound))
        }
        Err(err) if err.kind() == ErrorKind::AddrInUse && fallback_random_port => {
            let fallback_addr = SocketAddr::new(listen_addr.ip(), 0);
            let listener = TcpListener::bind(fallback_addr).await.with_context(|| {
                format!(
                    "port {listen_addr} is already in use and binding a random fallback port on \
                     {} failed",
                    listen_addr.ip()
                )
            })?;
            let bound = listener.local_addr().unwrap_or(fallback_addr);
            tracing::warn!(
                requested = %listen_addr,
                bound = %bound,
                "default port is already in use; selected random free port"
            );
            Ok((listener, bound))
        }
        Err(err) => {
            Err(err).with_context(|| format!("failed to bind HTTP listener on {listen_addr}"))
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = signal::unix::signal(signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => tracing::info!("received SIGINT"),
        () = terminate => tracing::info!("received SIGTERM"),
    }
}

/// Hot-reloads runtime-mutable YAML config fields (`aliases`, `api_key`, `request_timeout_secs`,
/// `max_context_tokens`, `rate_limit_rpm`, `rate_limit_burst`) on `SIGHUP` without disturbing
/// the resident Metal weights (`clade:RFC-62` §5.2).
#[cfg(unix)]
async fn run_sighup_reloader(
    config_path: PathBuf,
    cli_api_key: Option<SecretString>,
    cli_rpm: Option<u32>,
    config_arc: Arc<ArcSwap<ServerConfig>>,
    rate_limiter: Arc<ArcSwap<Option<Arc<middleware::ApiRateLimiter>>>>,
) {
    let Ok(mut sighup) = signal::unix::signal(signal::unix::SignalKind::hangup()) else {
        tracing::warn!("failed to register SIGHUP handler for live config reload");
        return;
    };
    while sighup.recv().await.is_some() {
        let path_clone = config_path.clone();
        let loaded = task::spawn_blocking(move || ServerConfig::load(Some(&path_clone))).await;
        match loaded {
            Ok(Ok(mut next_cfg)) => {
                let current = config_arc.load();
                next_cfg.listen_addr = current.listen_addr;
                next_cfg.model_dir.clone_from(&current.model_dir);
                next_cfg.tokenizer_path.clone_from(&current.tokenizer_path);
                next_cfg
                    .chat_template_path
                    .clone_from(&current.chat_template_path);
                next_cfg.wired_limit_gib = current.wired_limit_gib;
                next_cfg.mtp_enabled = current.mtp_enabled;
                next_cfg.mtp_draft_depth = current.mtp_draft_depth;
                next_cfg.max_concurrency = current.max_concurrency;
                next_cfg.max_states = current.max_states;
                next_cfg.max_prefix_cache = current.max_prefix_cache;
                next_cfg.max_prefix_cache_tokens = current.max_prefix_cache_tokens;
                next_cfg.web_dir.clone_from(&current.web_dir);
                next_cfg.allow_unauthenticated_remote = current.allow_unauthenticated_remote;
                if let Some(ref key) = cli_api_key {
                    next_cfg.api_key = Some(key.clone());
                }
                if let Some(rpm) = cli_rpm {
                    next_cfg.rate_limit_rpm = Some(rpm);
                }
                if let Err(err) = next_cfg.validate() {
                    tracing::warn!(
                        error = %err,
                        path = %config_path.display(),
                        "ignoring invalid SIGHUP config reload"
                    );
                    continue;
                }
                let rate_limit_changed = next_cfg.rate_limit_rpm != current.rate_limit_rpm
                    || next_cfg.rate_limit_burst != current.rate_limit_burst;
                let next_limiter =
                    rate_limit_changed.then(|| middleware::build_rate_limiter(&next_cfg));
                let mut aliases: Vec<String> = next_cfg.aliases.keys().cloned().collect();
                aliases.sort();
                config_arc.store(Arc::new(next_cfg));
                if let Some(limiter) = next_limiter {
                    rate_limiter.store(Arc::new(limiter));
                }
                tracing::info!(
                    path = %config_path.display(),
                    models = ?aliases,
                    "hot-reloaded server configuration via SIGHUP"
                );
            }
            Ok(Err(err)) => {
                tracing::warn!(
                    error = %err,
                    path = %config_path.display(),
                    "failed to parse YAML during SIGHUP config reload"
                );
            }
            Err(err) => {
                tracing::warn!(error = %err, "SIGHUP config reload task panicked");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio::net::TcpListener;

    use super::bind_listener_with_fallback;

    #[tokio::test]
    async fn test_should_fallback_to_random_port_when_default_port_in_use() {
        let Ok(occupier) = TcpListener::bind("127.0.0.1:0").await else {
            return;
        };
        let Ok(occupied_addr) = occupier.local_addr() else {
            return;
        };

        // Explicit port (`fallback_random_port = false`) must fail fast.
        let strict = bind_listener_with_fallback(occupied_addr, false).await;
        assert!(strict.is_err());

        // Default port (`fallback_random_port = true`) must automatically pick another free port.
        let fallback = bind_listener_with_fallback(occupied_addr, true).await;
        assert!(fallback.is_ok(), "random fallback failed: {fallback:?}");
        if let Ok((_listener, bound)) = fallback {
            assert_eq!(bound.ip(), occupied_addr.ip());
            assert_ne!(bound.port(), occupied_addr.port());
            assert_ne!(bound.port(), 0);
        }
    }
}
