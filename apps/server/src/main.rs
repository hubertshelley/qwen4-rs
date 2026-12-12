//! Entry point for `qwen4-rs-server`, the pure Rust Apple M5 Pro Qwen4-35B-A3B inference server.

use std::{net::SocketAddr, path::PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use qwen4_rs_core::{ServerConfig, VERSION};
use qwen4_rs_server::{
    runtime::{ServeOptions, run_server},
    telemetry,
};
use secrecy::{ExposeSecret, SecretString};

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

    /// Path to the Qwen4 MLX-format quantized safetensors directory (e.g.
    /// `Qwen4-35B-A3B-oQ4e-mtp`).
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
    api_key: Option<SecretString>,

    /// Optional API request rate limit (requests per minute; omitted = unlimited).
    #[arg(long, env = "QWEN4_RATE_LIMIT_RPM")]
    rate_limit_rpm: Option<u32>,

    /// Optional directory containing built React chat UI static assets (`apps/web/dist`).
    #[arg(long, env = "QWEN4_WEB_DIR")]
    web_dir: Option<PathBuf>,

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

    let cli_api_key = cli
        .api_key
        .clone()
        .filter(|k| !k.expose_secret().trim().is_empty());
    let mut cfg =
        ServerConfig::load(cli.config.as_deref()).context("failed to load server configuration")?;
    apply_cli_overrides(&mut cfg, &cli, cli_api_key.as_ref());
    if cfg.web_dir.is_none() {
        let default_dist = PathBuf::from("apps/web/dist");
        if default_dist.join("index.html").is_file() {
            cfg.web_dir = Some(default_dist);
        }
    }

    run_server(
        cfg,
        ServeOptions {
            config_path: cli.config,
            cli_api_key,
            cli_rate_limit_rpm: cli.rate_limit_rpm,
            fallback_random_port: cli.listen.is_none(),
            ..Default::default()
        },
    )
    .await
}

fn apply_cli_overrides(cfg: &mut ServerConfig, cli: &Cli, cli_api_key: Option<&SecretString>) {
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
    if let Some(key) = cli_api_key {
        cfg.api_key = Some(key.clone());
    }
    if let Some(rpm) = cli.rate_limit_rpm {
        cfg.rate_limit_rpm = Some(rpm);
    }
    if let Some(ref web_dir) = cli.web_dir {
        cfg.web_dir = Some(web_dir.clone());
    }
    if cli.allow_unauthenticated_remote {
        cfg.allow_unauthenticated_remote = true;
    }
    if cli.allow_missing_nax {
        cfg.allow_missing_nax = true;
    }
}
