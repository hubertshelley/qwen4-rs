//! Entry point for `qwen4-rs-server`, the pure Rust Apple M5 Pro Qwen4-35B-A3B inference server.

use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use axum::serve::Listener;
use clap::Parser;
use qwen4_rs_core::{ServerConfig, VERSION};
use qwen4_rs_server::{
    AppState, actor::MetalActor, build_router, metrics::ServerMetrics, telemetry,
};
use qwen4_rs_tokenizer::{GuidanceFactory, Qwen4Tokenizer};
use secrecy::SecretString;
use tokio::{
    net::{TcpListener, TcpStream},
    signal,
    sync::Semaphore,
    task,
};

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

/// CLI arguments for `qwen4-rs-server` (override YAML config and `QWEN4_*` environment variables).
#[derive(Debug, Parser)]
#[command(
    name = "qwen4-rs-server",
    version = VERSION,
    about = "Pure Rust Apple M5 Pro Qwen4-35B-A3B local inference server (OpenAI + Anthropic + /v1/state/fork)"
)]
struct Cli {
    /// Optional YAML configuration file path (e.g. `config/server.yaml`).
    #[arg(short, long, env = "QWEN4_CONFIG")]
    config: Option<PathBuf>,

    /// Path to the Qwen4 MLX weights directory (e.g. `Qwen4-35B-A3B-oQ4e-mtp`).
    #[arg(long, env = "QWEN4_MODEL_DIR")]
    model_dir: Option<PathBuf>,

    /// Explicit path to `tokenizer.json` (defaults to `<model_dir>/tokenizer.json`).
    #[arg(long, env = "QWEN4_TOKENIZER")]
    tokenizer: Option<PathBuf>,

    /// Explicit path to `chat_template.jinja` (defaults to sibling of `tokenizer.json`).
    #[arg(long, env = "QWEN4_CHAT_TEMPLATE")]
    chat_template: Option<PathBuf>,

    /// Socket address to bind (e.g. `127.0.0.1:8080`).
    #[arg(long, env = "QWEN4_LISTEN")]
    listen: Option<SocketAddr>,

    /// Wired Metal memory ceiling in GiB (recommended: `48` on 64 GB M5 Pro).
    #[arg(long, env = "QWEN4_WIRED_LIMIT_GIB")]
    wired_limit_gib: Option<usize>,

    /// Disable embedded Lightning MTP speculative decoding even when checkpoint supports it.
    #[arg(long)]
    no_mtp: bool,

    /// Lightning MTP draft depth `K` per verification pass (`1..=8`, M5 Pro optimum: `2`).
    #[arg(long, env = "QWEN4_DRAFT_DEPTH")]
    draft_depth: Option<usize>,

    /// Optional API key required via `Authorization: Bearer <key>` or `x-api-key`.
    #[arg(long, env = "QWEN4_API_KEY")]
    api_key: Option<String>,

    /// Allow binding a non-loopback address without an API key (unsafe on untrusted networks).
    #[arg(long)]
    allow_unauthenticated_remote: bool,

    /// Allow startup when Metal 4 NAX GEMM kernels are unavailable (testing only).
    #[arg(long)]
    allow_missing_nax: bool,

    /// Emit structured JSON logs instead of human-readable console logs.
    #[arg(long, env = "QWEN4_LOG_JSON")]
    log_json: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    telemetry::init(cli.log_json)?;

    let mut cfg =
        ServerConfig::load(cli.config.as_deref()).context("failed to load server configuration")?;
    apply_cli_overrides(&mut cfg, &cli);
    cfg.validate().context("invalid server configuration")?;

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
        MetalActor::spawn(actor_cfg, actor_metrics, message_end_tokens)
    })
    .await
    .context("Metal actor startup task panicked")??;

    let info = actor.handle().info().clone();
    let listen_addr = cfg.listen_addr;
    let max_concurrency = cfg.max_concurrency;
    let mut alias_names: Vec<String> = cfg.aliases.keys().cloned().collect();
    alias_names.sort();

    let state = AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        actor: actor.handle(),
        tokenizer,
        guidance,
        metrics,
        concurrency: Arc::new(Semaphore::new(max_concurrency)),
    };

    let router = build_router(state);
    let listener = TcpListener::bind(listen_addr)
        .await
        .with_context(|| format!("failed to bind HTTP listener on {listen_addr}"))?;

    tracing::info!(
        version = VERSION,
        listen = %listen_addr,
        chip = %info.chip_brand,
        nax_verified = info.nax_verified,
        mtp_available = info.mtp_available,
        mtp_draft_depth = info.mtp_draft_depth,
        models = ?alias_names,
        "qwen4-rs-server listening"
    );

    axum::serve(NoDelayListener(listener), router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server exited with error")?;

    tracing::info!("shutting down Metal inference actor...");
    let _ = task::spawn_blocking(move || actor.shutdown()).await;
    tracing::info!("qwen4-rs-server stopped cleanly");
    Ok(())
}

fn apply_cli_overrides(cfg: &mut ServerConfig, cli: &Cli) {
    if let Some(ref model_dir) = cli.model_dir {
        cfg.model_dir.clone_from(model_dir);
    }
    if let Some(ref tokenizer) = cli.tokenizer {
        cfg.tokenizer_path = Some(tokenizer.clone());
    }
    if let Some(ref chat_template) = cli.chat_template {
        cfg.chat_template_path = Some(chat_template.clone());
    }
    if let Some(listen) = cli.listen {
        cfg.listen_addr = listen;
    }
    if let Some(wired) = cli.wired_limit_gib {
        cfg.wired_limit_gib = wired;
    }
    if cli.no_mtp {
        cfg.mtp_enabled = false;
    }
    if let Some(depth) = cli.draft_depth {
        cfg.mtp_draft_depth = depth;
    }
    if let Some(ref key) = cli.api_key {
        cfg.api_key = Some(SecretString::from(key.clone()));
    }
    if cli.allow_unauthenticated_remote {
        cfg.allow_unauthenticated_remote = true;
    }
    if cli.allow_missing_nax {
        cfg.allow_missing_nax = true;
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
