//! Unified `qwen4` CLI for running Qwen4-35B-A3B locally on Apple Silicon:
//! - `qwen4 serve`  — auto-downloads missing Hugging Face weights + starts HTTP/SSE API & Web UI
//! - `qwen4 pull`   — explicitly downloads / verifies a model & companion tokenizer from HF Hub
//! - `qwen4 models` — lists built-in presets, local cache status, and virtual model aliases
//! - `qwen4 chat`   — one-shot or interactive terminal chat streaming from `qwen4 serve`
//! - `qwen4 doctor` — inspects the GPU backend (Metal or CUDA), Hugging Face cache, and embedded UI

mod chat;
mod hub;
mod web;

use std::{
    io::{self, Write},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::PathBuf,
};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use qwen4_rs_backend::Backend;
use qwen4_rs_core::{ServerConfig, VERSION, default_aliases};
use qwen4_rs_engine::DefaultBackend;
use qwen4_rs_server::{
    runtime::{ServeOptions, run_server},
    store::{default_db_path, inspect_saved_conversation_count},
    telemetry,
};
use secrecy::{ExposeSecret, SecretString};

use crate::{
    chat::{ChatCliOptions, run_chat},
    hub::{
        DEFAULT_MODEL_PRESET, DEFAULT_TOKENIZER_REPO, HubOptions, MODEL_PRESETS,
        find_cached_snapshot, find_cached_tokenizer, format_bytes, resolve_or_download_model,
    },
};

#[derive(Debug, Parser)]
#[command(
    name = "qwen4",
    version = VERSION,
    about = "Apple Silicon local Qwen4-35B-A3B inference CLI (server, Web UI, auto HF download, terminal chat)",
    propagate_version = true
)]
struct Cli {
    /// Emit structured JSON logs instead of human-readable console logs.
    #[arg(long, global = true, env = "QWEN4_LOG_JSON")]
    log_json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Start the local OpenAI + Anthropic HTTP/SSE server and Anthropic-style Web Chat UI.
    ///
    /// Automatically downloads missing model weights and companion tokenizer from Hugging Face Hub
    /// into `~/.cache/huggingface/hub` unless `--offline` is set.
    Serve(ServeArgs),

    /// Download or verify a Qwen4 model preset (or Hugging Face repo ID) into the local cache.
    Pull(PullArgs),

    /// List built-in Qwen4 presets, local Hugging Face cache status, and virtual model aliases.
    Models(ModelsArgs),

    /// Chat with a running `qwen4 serve` instance (one-shot prompt or interactive terminal REPL).
    Chat(ChatArgs),

    /// Inspect the GPU backend, Hugging Face cache, and embedded UI.
    Doctor(DoctorArgs),
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Model preset (`oq4e-mtp`, `4bit`, `oq6e-mtp`), HF repo ID (`org/repo`), or local path.
    /// Defaults to YAML `modelDir` when `--config` specifies one, otherwise `oq4e-mtp`.
    #[arg(short, long, env = "QWEN4_MODEL")]
    model: Option<String>,

    /// Optional YAML configuration file path (e.g. `config/server.yaml`).
    #[arg(short, long, env = "QWEN4_CONFIG")]
    config: Option<PathBuf>,

    /// Explicit path to `tokenizer.json` (auto-resolved / auto-downloaded when omitted).
    #[arg(long, env = "QWEN4_TOKENIZER")]
    tokenizer: Option<PathBuf>,

    /// Explicit path to `chat_template.jinja` (defaults to sibling of `tokenizer.json`).
    #[arg(long, env = "QWEN4_CHAT_TEMPLATE")]
    chat_template: Option<PathBuf>,

    /// Socket address to bind (e.g. `127.0.0.1:8080`).
    #[arg(short, long, env = "QWEN4_LISTEN")]
    listen: Option<SocketAddr>,

    /// Automatically open the Web Chat UI in the default browser once the server is ready.
    #[arg(long)]
    open: bool,

    /// Disable serving the Web Chat UI (API-only mode).
    #[arg(long)]
    no_web: bool,

    /// Override the embedded Web Chat UI with a custom built directory (e.g. `apps/web/dist`).
    #[arg(long, env = "QWEN4_WEB_DIR")]
    web_dir: Option<PathBuf>,

    /// Wired Metal memory ceiling in GiB (recommended: `48` on 64 GB M5 Pro).
    #[arg(long, env = "QWEN4_WIRED_LIMIT_GIB")]
    wired_limit_gib: Option<usize>,

    /// Disable embedded Lightning MTP speculative decoding even when checkpoint supports it.
    #[arg(long)]
    no_mtp: bool,

    /// Lightning MTP draft depth `K` per verification pass (`1..=8`, M5 Pro optimum: `2`).
    #[arg(long, env = "QWEN4_DRAFT_DEPTH")]
    draft_depth: Option<usize>,

    /// High-level tuning profile preset (`native`, `balanced`, `fast`, `compact`).
    /// - `balanced`: 6-bit dense + zh-en vocab + non-resident PLE (recommended daily driver, ~20
    ///   GiB wired)
    /// - `fast`: 4-bit dense + zh-en vocab + 4-bit lm_head + non-resident PLE (max speed, ~19.6
    ///   GiB wired)
    /// - `compact`: `fast` + 3-bit PLE (-3.6 GiB RAM, 36 GB Macs, ~7s load)
    /// - `native`: lossless checkpoint defaults
    ///
    /// Explicit individual flags (`--dense-bits`, `--vocab-filter`, etc.) override the profile.
    #[arg(long, short = 'p', env = "QWEN4_PROFILE")]
    profile: Option<qwen4_rs_core::RuntimeProfile>,

    /// Optional load-time bit-width compression for 8-bit dense projections (`native`, `6`, `4`).
    /// `6` saves ~470 MB/step with near-lossless quality; `4` saves ~950 MB/step for max speed.
    #[arg(long, env = "QWEN4_DENSE_BITS")]
    dense_bits: Option<qwen4_rs_core::DenseBits>,

    /// Optional output-head language filter (`all`, `zh-en`). `zh-en` prunes ~65K non-EN/ZH
    /// output rows from `lm_head` & `draft_lm_head` (26.2% less `lm_head` bandwidth, lossless
    /// for EN/ZH/Code, preserves original token IDs for PLE integrity).
    #[arg(long, env = "QWEN4_VOCAB_FILTER")]
    vocab_filter: Option<qwen4_rs_core::VocabFilter>,

    /// Optional load-time GPU compression for `lm_head` (`native`, `4`). Combined with
    /// `--vocab-filter zh-en`, cuts `lm_head` bandwidth in half (`394 MiB -> ~194 MiB/step`).
    #[arg(long, env = "QWEN4_LM_HEAD_BITS")]
    lm_head_bits: Option<qwen4_rs_core::LmHeadBits>,

    /// Optional load-time GPU compression for the 12.23 GiB Layer-1 PLE n-gram table
    /// (`native`, `3`). `3` streams 4-bit g32 -> 3-bit g64 (~4.58 GiB RAM saved).
    #[arg(long, env = "QWEN4_PLE_BITS")]
    ple_bits: Option<qwen4_rs_core::PleBits>,

    /// Whether to wire the 12.23 GiB PLE n-gram table into `MTLResidencySet` (`true` | `false`).
    /// Setting `false` releases ~12.2 GiB of wired GPU lock with near-zero decode speed impact.
    #[arg(long, env = "QWEN4_PLE_RESIDENT")]
    ple_resident: Option<bool>,

    /// Optional API key required via `Authorization: Bearer <key>` or `x-api-key`.
    #[arg(long, env = "QWEN4_API_KEY")]
    api_key: Option<SecretString>,

    /// Optional API request rate limit (requests per minute; omitted = unlimited).
    #[arg(long, env = "QWEN4_RATE_LIMIT_RPM")]
    rate_limit_rpm: Option<u32>,

    /// Hugging Face Hub endpoint / mirror (e.g. `https://hf-mirror.com`).
    #[arg(long, env = "HF_ENDPOINT")]
    hf_endpoint: Option<String>,

    /// Git revision / branch / commit SHA when resolving Hugging Face repos.
    #[arg(long, default_value = "main")]
    revision: String,

    /// Do not download missing models from Hugging Face; fail if not already cached.
    #[arg(long)]
    offline: bool,

    /// Allow binding a non-loopback address without an API key (unsafe on untrusted networks).
    #[arg(long)]
    allow_unauthenticated_remote: bool,

    /// Allow startup when Metal 4 NAX GEMM kernels are unavailable (testing only).
    #[arg(long)]
    allow_missing_nax: bool,
}

#[derive(Debug, Args)]
struct PullArgs {
    /// Model preset (`oq4e-mtp`, `4bit`, `oq6e-mtp`) or Hugging Face repo ID (`org/repo`).
    #[arg(default_value = DEFAULT_MODEL_PRESET)]
    model: String,

    /// Git revision / branch / commit SHA.
    #[arg(long, default_value = "main")]
    revision: String,

    /// Check Hugging Face Hub for a newer commit on this revision and incrementally download only
    /// changed weight shards (reusing unchanged local blobs).
    #[arg(short = 'u', long)]
    update: bool,

    /// Hugging Face Hub endpoint / mirror (e.g. `https://hf-mirror.com`).
    #[arg(long, env = "HF_ENDPOINT")]
    hf_endpoint: Option<String>,
}

#[derive(Debug, Args)]
struct ModelsArgs {
    /// Override Hugging Face Hub cache directory.
    #[arg(long, env = "HF_HUB_CACHE")]
    cache_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct ChatArgs {
    /// Optional one-shot prompt (omit to start an interactive multi-turn terminal chat).
    prompt: Option<String>,

    /// Base URL of the running `qwen4 serve` server.
    #[arg(long, env = "QWEN4_URL", default_value = "http://127.0.0.1:8080")]
    url: String,

    /// Virtual model alias (`qwen4-instant`, `qwen4-reasoner`, `qwen4-35b-a3b`).
    #[arg(short, long, default_value = "qwen4-instant")]
    model: String,

    /// Optional system prompt.
    #[arg(short, long)]
    system: Option<String>,

    /// Sampling temperature (`0.0..=2.0`).
    #[arg(short, long)]
    temperature: Option<f32>,

    /// Maximum new tokens per reply.
    #[arg(long, default_value_t = 2048)]
    max_tokens: usize,

    /// Override reasoning effort (`off`, `low`, `high`, `xhigh`).
    #[arg(long)]
    reasoning_effort: Option<String>,

    /// Optional Bearer API key.
    #[arg(long, env = "QWEN4_API_KEY")]
    api_key: Option<SecretString>,
}

#[derive(Debug, Args)]
struct DoctorArgs {
    /// Override Hugging Face Hub cache directory.
    #[arg(long, env = "HF_HUB_CACHE")]
    cache_dir: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Serve(args) => {
            telemetry::init(cli.log_json)?;
            cmd_serve(args).await
        }
        Commands::Pull(args) => {
            telemetry::init(cli.log_json)?;
            cmd_pull(args).await
        }
        Commands::Models(args) => cmd_models(args),
        Commands::Chat(args) => cmd_chat(args).await,
        Commands::Doctor(args) => cmd_doctor(args),
    }
}

async fn cmd_serve(args: ServeArgs) -> Result<()> {
    let mut cfg = ServerConfig::load(args.config.as_deref())
        .context("failed to load server configuration")?;

    // Resolve model & companion tokenizer (auto-downloading from Hugging Face if missing).
    // Precedence: explicit `--model` / `QWEN4_MODEL` > YAML `modelDir` > `DEFAULT_MODEL_PRESET`.
    let model_spec = if let Some(explicit) = args
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        explicit.to_owned()
    } else if !cfg.model_dir.as_os_str().is_empty() {
        cfg.model_dir.display().to_string()
    } else {
        DEFAULT_MODEL_PRESET.to_owned()
    };

    let mut hub_opts = HubOptions::from_env(args.hf_endpoint.clone(), args.offline);
    hub_opts.revision = args.revision.clone();

    let resolved = resolve_or_download_model(
        &model_spec,
        args.tokenizer.as_deref().or(cfg.tokenizer_path.as_deref()),
        args.chat_template
            .as_deref()
            .or(cfg.chat_template_path.as_deref()),
        &hub_opts,
    )
    .await?;

    cfg.model_dir = resolved.model_dir;
    cfg.tokenizer_path = Some(resolved.tokenizer_path);
    cfg.chat_template_path = resolved.chat_template_path;

    if let Some(listen) = args.listen {
        cfg.listen_addr = listen;
    }
    if let Some(wired) = args.wired_limit_gib {
        cfg.wired_limit_gib = wired;
    }
    if args.no_mtp {
        cfg.mtp_enabled = false;
    }
    if let Some(depth) = args.draft_depth {
        cfg.mtp_draft_depth = depth;
    }
    if let Some(profile) = args.profile {
        cfg.apply_profile(profile);
    }
    if let Some(dense_bits) = args.dense_bits {
        cfg.dense_bits = dense_bits;
    }
    if let Some(vocab_filter) = args.vocab_filter {
        cfg.vocab_filter = vocab_filter;
    }
    if let Some(lm_head_bits) = args.lm_head_bits {
        cfg.lm_head_bits = lm_head_bits;
    }
    if let Some(ple_bits) = args.ple_bits {
        cfg.ple_bits = ple_bits;
    }
    if let Some(ple_resident) = args.ple_resident {
        cfg.ple_resident = ple_resident;
    }
    let cli_api_key = args
        .api_key
        .filter(|k| !k.expose_secret().trim().is_empty());
    if let Some(ref key) = cli_api_key {
        cfg.api_key = Some(key.clone());
    }
    if let Some(rpm) = args.rate_limit_rpm {
        cfg.rate_limit_rpm = Some(rpm);
    }
    if args.allow_unauthenticated_remote {
        cfg.allow_unauthenticated_remote = true;
    }
    if args.allow_missing_nax {
        cfg.allow_missing_nax = true;
    }

    // Configure Web Chat UI: explicit `--web-dir` / YAML `webDir` > embedded bundle > local
    // `apps/web/dist`.
    let (embedded_web_fallback, web_ui_label) = if args.no_web {
        cfg.web_dir = None;
        (None, None)
    } else if let Some(ref dir) = args.web_dir {
        if !dir.join("index.html").is_file() {
            bail!(
                "`--web-dir` {} does not contain index.html (run `make web-build` first)",
                dir.display()
            );
        }
        cfg.web_dir = Some(dir.clone());
        (None, Some(dir.display().to_string()))
    } else if let Some(ref dir) = cfg.web_dir {
        if dir.join("index.html").is_file() {
            (None, Some(dir.display().to_string()))
        } else {
            bail!(
                "configured `webDir` {} does not contain index.html",
                dir.display()
            );
        }
    } else if let Some(embedded) = web::embedded_web_router() {
        (Some(embedded), Some("embedded-react-ui".to_owned()))
    } else {
        let fallback_dist = PathBuf::from("apps/web/dist");
        if fallback_dist.join("index.html").is_file() {
            cfg.web_dir = Some(fallback_dist.clone());
            (None, Some(fallback_dist.display().to_string()))
        } else {
            tracing::info!(
                "web UI bundle not embedded and apps/web/dist not found; run `make web-build` to \
                 enable Web UI"
            );
            (None, None)
        }
    };

    let has_ui = web_ui_label.is_some();
    let open_browser = args.open;
    let source_label = resolved.source_label;
    let from_cache = resolved.from_cache;

    let on_ready: Option<Box<dyn FnOnce(SocketAddr) + Send>> = Some(Box::new(move |addr| {
        let url = browsable_http_url(addr);
        let mut out = io::stderr().lock();
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "qwen4 ready ({source_label}, {})",
            if from_cache { "cached" } else { "downloaded" }
        );
        if has_ui {
            let _ = writeln!(out, "  Web Chat UI : {url}");
        }
        let _ = writeln!(
            out,
            "  OpenAI API  : {url}/v1/chat/completions  |  {url}/v1/responses"
        );
        let _ = writeln!(out, "  Anthropic   : {url}/v1/messages");
        let _ = writeln!(out, "  Health/Prom : {url}/health  |  {url}/metrics");
        let _ = writeln!(out);
        drop(out);

        if open_browser && has_ui {
            open_url_in_browser(&url);
        }
    }));

    run_server(
        cfg,
        ServeOptions {
            config_path: args.config,
            cli_api_key,
            cli_rate_limit_rpm: args.rate_limit_rpm,
            embedded_web_fallback,
            web_ui_label,
            fallback_random_port: args.listen.is_none(),
            on_ready,
        },
    )
    .await
}

async fn cmd_pull(args: PullArgs) -> Result<()> {
    let mut hub_opts = HubOptions::from_env(args.hf_endpoint, false);
    hub_opts.revision = args.revision;
    hub_opts.check_updates = args.update;

    let resolved = resolve_or_download_model(&args.model, None, None, &hub_opts).await?;
    let mut out = io::stdout().lock();
    let status = if resolved.from_cache {
        if args.update {
            "already up to date"
        } else {
            "already cached; pass --update to check Hugging Face for newer weights"
        }
    } else if args.update {
        "updated"
    } else {
        "downloaded"
    };
    writeln!(out, "Ready ({status}): {}", resolved.source_label)?;
    writeln!(out, "  model_dir     : {}", resolved.model_dir.display())?;
    writeln!(
        out,
        "  tokenizer     : {}",
        resolved.tokenizer_path.display()
    )?;
    if let Some(ref tmpl) = resolved.chat_template_path {
        writeln!(out, "  chat_template : {}", tmpl.display())?;
    }
    Ok(())
}

fn cmd_models(args: ModelsArgs) -> Result<()> {
    let mut hub_opts = HubOptions::from_env(None, true);
    hub_opts.cache_dir = args.cache_dir;
    let cache_dir = hub_opts.resolved_cache_dir();

    let mut out = io::stdout().lock();
    writeln!(out, "Hugging Face cache: {}\n", cache_dir.display())?;
    writeln!(
        out,
        "{:<10} | {:<42} | {:<16} | DESCRIPTION",
        "PRESET", "HUGGING FACE REPO", "LOCAL STATUS"
    )?;
    writeln!(out, "{}", "-".repeat(114))?;
    for preset in MODEL_PRESETS {
        let status = match find_cached_snapshot(&cache_dir, preset.repo_id, "main") {
            Some((_, bytes)) => format!("cached {}", format_bytes(bytes)),
            None => format!("remote {}", preset.approx_size),
        };
        writeln!(
            out,
            "{:<10} | {:<42} | {:<16} | {}",
            preset.name, preset.repo_id, status, preset.description
        )?;
    }

    let tok_cached = find_cached_tokenizer(&cache_dir, DEFAULT_TOKENIZER_REPO, "main").is_some();
    writeln!(
        out,
        "\nCompanion tokenizer ({DEFAULT_TOKENIZER_REPO}): {}",
        if tok_cached {
            "cached"
        } else {
            "will auto-download (~15 MiB)"
        }
    )?;

    writeln!(out, "\nRuntime Profiles (`qwen4 serve --profile <name>`):")?;
    for profile in qwen4_rs_core::RuntimeProfile::ALL {
        let name = profile.to_string();
        writeln!(out, "  - {name:<10} {}", profile.description())?;
    }

    writeln!(
        out,
        "\nVirtual model aliases served on single resident weights:"
    )?;
    let aliases = default_aliases();
    let mut names: Vec<&String> = aliases.keys().collect();
    names.sort();
    for name in names {
        if let Some(a) = aliases.get(name) {
            writeln!(
                out,
                "  - {:<16} effort={:<5} temp={:.1}  {}",
                name,
                a.reasoning_effort.as_template_str(),
                a.default_temperature,
                a.description
            )?;
        }
    }
    Ok(())
}

async fn cmd_chat(args: ChatArgs) -> Result<()> {
    let api_key = args
        .api_key
        .filter(|k| !k.expose_secret().trim().is_empty());
    run_chat(ChatCliOptions {
        url: args.url,
        model: args.model,
        system: args.system,
        temperature: args.temperature,
        max_tokens: args.max_tokens,
        reasoning_effort: args.reasoning_effort,
        api_key,
        prompt: args.prompt,
    })
    .await
}

/// Renders a capability flag for `qwen4 doctor`.
const fn yes_no(flag: bool) -> &'static str {
    if flag { "yes" } else { "no" }
}

fn cmd_doctor(args: DoctorArgs) -> Result<()> {
    let mut hub_opts = HubOptions::from_env(None, true);
    hub_opts.cache_dir = args.cache_dir;
    let cache_dir = hub_opts.resolved_cache_dir();

    let mut out = io::stdout().lock();
    writeln!(out, "qwen4 doctor (v{VERSION})\n")?;

    writeln!(out, "Hardware:")?;
    match DefaultBackend::open() {
        Ok(dev) => {
            let caps = dev.caps();
            writeln!(out, "  GPU           : {}", dev.device_name())?;
            writeln!(
                out,
                "  GPU memory    : {:.1} GiB working set",
                dev.recommended_max_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
            )?;
            writeln!(
                out,
                "  Engine        : {} ({} KB embedded kernel library, native bf16 {}, matrix \
                 units {})",
                DefaultBackend::NAME,
                dev.kernel_library_bytes() / 1024,
                yes_no(caps.has_native_bf16),
                yes_no(caps.has_matrix_units),
            )?;
        }
        Err(err) => {
            writeln!(out, "  {:<14}: unavailable ({err})", DefaultBackend::NAME)?;
        }
    }

    let embedded_ui = web::embedded_web_router().is_some();
    let disk_ui = PathBuf::from("apps/web/dist/index.html").is_file();
    writeln!(out, "\nWeb Chat UI:")?;
    writeln!(
        out,
        "  Embedded      : {}",
        if embedded_ui {
            "yes (bundled in binary)"
        } else {
            "no"
        }
    )?;
    writeln!(
        out,
        "  Disk fallback : {}",
        if disk_ui {
            "apps/web/dist"
        } else {
            "not found"
        }
    )?;
    let db_path = default_db_path();
    let saved_chats = inspect_saved_conversation_count(&db_path);
    writeln!(
        out,
        "  SQLite DB     : {} ({})",
        db_path.display(),
        match saved_chats {
            Some(n) => format!("{n} saved chats"),
            None => "will be created on first `qwen4 serve`".to_owned(),
        }
    )?;

    writeln!(out, "\nHugging Face Hub:")?;
    writeln!(out, "  Endpoint      : {}", hub_opts.endpoint)?;
    writeln!(
        out,
        "  HF_TOKEN      : {}",
        if hub_opts.token.is_some() {
            "set"
        } else {
            "not set (public mlx-community repos do not require a token)"
        }
    )?;
    writeln!(out, "  Cache dir     : {}", cache_dir.display())?;
    for preset in MODEL_PRESETS {
        let status = match find_cached_snapshot(&cache_dir, preset.repo_id, "main") {
            Some((dir, bytes)) => format!("cached ({}, {})", format_bytes(bytes), dir.display()),
            None => "not cached (auto-downloads on `qwen4 serve` or `qwen4 pull`)".to_owned(),
        };
        writeln!(out, "  {:<10}    : {status}", preset.name)?;
    }

    Ok(())
}

/// Maps unspecified bind addresses (`0.0.0.0`, `::`) to loopback so printed & `--open` URLs
/// are directly clickable in browsers.
fn browsable_http_url(addr: SocketAddr) -> String {
    let display_addr = match addr.ip() {
        IpAddr::V4(v4) if v4.is_unspecified() => {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), addr.port())
        }
        IpAddr::V6(v6) if v6.is_unspecified() => {
            SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), addr.port())
        }
        _ => addr,
    };
    format!("http://{display_addr}")
}

/// Opens `url` in the default desktop browser using argv execution (never `sh -c`).
fn open_url_in_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let _ = tokio::process::Command::new("open").arg(url).spawn();
    #[cfg(target_os = "linux")]
    let _ = tokio::process::Command::new("xdg-open").arg(url).spawn();
}
