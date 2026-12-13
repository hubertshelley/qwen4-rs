//! Unified `tensa` CLI and multi-model local inference daemon (`clade:RFC-109`).
//!
//! Single binary hosting:
//! - Unified GPU runtime (`tensa serve`) with on-demand model loading, RAII lease protection,
//!   memory-budget LRU eviction, idle TTL auto-unloading, and embedded Tensa Studio UI.
//! - Platform control commands (`hardware`, `ps`, `models`, `load`, `unload`, `jobs`, `pull`).
//! - Capability commands (`chat`, plus `tts`, `asr`, `music`, `video`, `svg` wired for P2–P4).
#![forbid(unsafe_code)]

mod audio;
mod chat;
mod client;
mod hub;
mod web;

use std::{
    io::{self, Write},
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use secrecy::SecretString;
use tensa_core::Backend;
use tensa_runtime::{ArtifactStore, BackendMemoryDriver, JobManager, ModelManager, RuntimeConfig};
use tensa_server::{TensaServerState, build_unified_router};
use tower_http::services::{ServeDir, ServeFile};

use crate::{
    audio::{
        AsrCliOptions, MusicCliOptions, SvgCliOptions, TtsCliOptions, VideoCliOptions, run_asr,
        run_music, run_svg, run_tts, run_video,
    },
    chat::{ChatCliOptions, run_chat},
    client::TensaClient,
    hub::{DEFAULT_MODEL_PRESET, HubOptions, resolve_or_download_model},
};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_URL: &str = "http://127.0.0.1:8420";
const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Parser)]
#[command(
    name = "tensa",
    version = VERSION,
    about = "Unified native Rust multi-model AI runtime (LLM, TTS, ASR, Music, Video, SVG)"
)]
struct Cli {
    /// Base URL of a running `tensa serve` daemon.
    #[arg(long, env = "TENSA_URL", default_value = DEFAULT_URL, global = true)]
    url: String,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Bind address (`host:port`).
    #[arg(long, default_value = "127.0.0.1:8420")]
    bind: SocketAddr,
    /// Explicit GPU memory budget in GiB (defaults to 78% of recommended working set).
    #[arg(long)]
    memory_budget_gib: Option<u64>,
    /// Default idle TTL in seconds before unpinned models are automatically unloaded.
    #[arg(long, default_value_t = 300)]
    keep_alive_s: u64,
    /// Pre-load registered models immediately at startup instead of waiting for first request.
    #[arg(long)]
    preload: bool,
    /// Local data directory for SQLite history, conversations, and generated artifacts.
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// Optional Unix Domain Socket path for zero-port local CLI access.
    #[arg(long)]
    uds: Option<PathBuf>,
    /// Optional YAML configuration file for Qwen4 chat server parameters.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Optional local Qwen4 checkpoint directory (auto-detects local HF cache when omitted).
    #[arg(long)]
    qwen4_model_dir: Option<PathBuf>,
    /// Optional explicit `tokenizer.json` path for Qwen4.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Qwen4.
    #[arg(long, default_value = "qwen4-35b-a3b")]
    qwen4_model_id: String,
    /// Optional local Cohere Transcribe 2 ASR checkpoint directory (auto-detects HF cache).
    #[arg(long)]
    asr_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Cohere ASR.
    #[arg(long, default_value = "cohere-transcribe-nano")]
    asr_model_id: String,
    /// Optional VoxCPM2 TTS local directory or HF repo ID (auto-detects HF cache).
    #[arg(long)]
    tts_model: Option<String>,
    /// Model ID exposed in `/v1/runtime/models` for VoxCPM2 TTS.
    #[arg(long, default_value = "voxcpm2-8bit")]
    tts_model_id: String,
    /// Optional VoxCPM2 LoRA adapter checkpoint directory or `.safetensors` file.
    #[arg(long)]
    tts_lora: Option<PathBuf>,
    /// Optional IndexTTS-2.5 local checkpoint directory (auto-detects local HF cache).
    #[arg(long)]
    indextts_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for IndexTTS-2.5.
    #[arg(long, default_value = "indextts-2.5")]
    indextts_model_id: String,
    /// Optional ACE-Music-V1-Flash local model directory (auto-detects `ACEMUSIC_MODELS_DIR`).
    #[arg(long, env = "ACEMUSIC_MODELS_DIR")]
    music_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for ACE-Music.
    #[arg(long, default_value = "ace-music-v1-flash")]
    music_model_id: String,
    /// Optional LTX-2.5 local checkpoint directory (auto-detects `LTX_MODELS_DIR`).
    #[arg(long, env = "LTX_MODELS_DIR")]
    video_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for LTX-2.5 video generation.
    #[arg(long, default_value = "ltx-2.5")]
    video_model_id: String,
    /// Optional Unlimited-SVG local snapshot directory (auto-detects cached
    /// `baidu/Unlimited-SVG`).
    #[arg(long, env = "UNLIMITED_SVG_MODEL_DIR")]
    svg_model_dir: Option<PathBuf>,
    /// Model ID exposed in `/v1/runtime/models` for Unlimited-SVG vectorization.
    #[arg(long, default_value = "unlimited-svg")]
    svg_model_id: String,
    /// Decoder weight precision for Unlimited-SVG (`bf16`, `q8`, `q4`).
    #[arg(long, default_value = "q8")]
    svg_precision: String,
    /// Optional Studio static frontend directory (falls back to embedded Studio UI).
    #[arg(long)]
    studio_dir: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect local GPU hardware, backend tier, embedded Studio UI, and default memory budget.
    Hardware,
    /// Start the unified HTTP/SSE/UDS inference server and Tensa Studio UI.
    Serve(Box<ServeArgs>),
    /// Show live GPU memory usage and resident models on the running daemon.
    Ps,
    /// List all registered models and their capabilities/load states.
    Models,
    /// Pre-load a model into GPU memory on the running daemon.
    Load {
        /// Model identifier.
        model_id: String,
        /// Pin the model against LRU eviction and idle TTL expiry.
        #[arg(long)]
        pin: bool,
        /// Override idle TTL in seconds (`0` unloads immediately after each request).
        #[arg(long)]
        keep_alive_s: Option<u64>,
    },
    /// Unload one model (or `--all` idle models) to reclaim GPU memory immediately.
    Unload {
        /// Model identifier to unload.
        model_id: Option<String>,
        /// Unload every idle model.
        #[arg(long)]
        all: bool,
    },
    /// List or cancel asynchronous multimodal jobs.
    Jobs {
        /// Cancel the specified job ID.
        #[arg(long)]
        cancel: Option<String>,
    },
    /// Download a model preset or Hugging Face repository into the local cache.
    Pull {
        /// Preset name (`oq4e-mtp`, `4bit`) or Hugging Face `owner/repo`.
        #[arg(default_value = DEFAULT_MODEL_PRESET)]
        model: String,
        /// List built-in downloadable presets and exit.
        #[arg(long)]
        list: bool,
        /// Optional Hugging Face endpoint override.
        #[arg(long)]
        hf_endpoint: Option<String>,
        /// Query Hub for updates even when a local snapshot is cached.
        #[arg(long)]
        update: bool,
    },
    /// Interactive or one-shot terminal chat backed by `tensa serve` (`/v1/chat/completions`).
    Chat {
        /// Model alias or ID (`qwen4-35b-a3b`, `qwen4-instant`, `qwen4-reasoner`).
        #[arg(long, short, default_value = "qwen4-35b-a3b")]
        model: String,
        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Sampling temperature.
        #[arg(long)]
        temperature: Option<f32>,
        /// Maximum output tokens per reply.
        #[arg(long, default_value_t = 4096)]
        max_tokens: usize,
        /// Reasoning effort (`off`, `low`, `high`, `xhigh`).
        #[arg(long)]
        reasoning_effort: Option<String>,
        /// Optional Bearer API key.
        #[arg(long, env = "TENSA_API_KEY")]
        api_key: Option<String>,
        /// Optional one-shot prompt (enters interactive REPL when omitted).
        prompt: Option<String>,
    },
    /// Text-to-speech synthesis and voice cloning backed by `tensa serve` (`/v1/audio/speech`).
    Tts {
        /// Text to synthesize (omit when using `--list-voices`).
        text: Option<String>,
        /// List available built-in presets and saved cloned voices.
        #[arg(long)]
        list_voices: bool,
        /// Model ID override (defaults to the registered TTS model).
        #[arg(long, short)]
        model: Option<String>,
        /// Built-in preset ID or saved voice library name.
        #[arg(long, short = 'v')]
        voice: Option<String>,
        /// Natural-language style / voice-design instruction.
        #[arg(long)]
        instruct: Option<String>,
        /// Reference WAV file for zero-shot timbre cloning.
        #[arg(long)]
        ref_audio: Option<PathBuf>,
        /// Prompt WAV file for continuation ("Ultimate Cloning", pair with `--prompt-text`).
        #[arg(long)]
        prompt_audio: Option<PathBuf>,
        /// Verbatim transcript corresponding to `--prompt-audio`.
        #[arg(long)]
        prompt_text: Option<String>,
        /// Playback speed multiplier (`0.5..=2.0`).
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        /// Pitch fine-tuning in semitones (`-6.0..=+6.0`).
        #[arg(long, default_value_t = 0.0)]
        pitch: f32,
        /// 8-class emotion vector for IndexTTS-2.5 (`happy:0.6,calm:0.2` or 8 floats).
        #[arg(long)]
        emo: Option<String>,
        /// Emotion blending alpha for IndexTTS-2.5 (`0.0..=2.0`, default `1.0`).
        #[arg(long)]
        emo_alpha: Option<f32>,
        /// GPT sampling temperature for IndexTTS-2.5 (`0.05..=2.0`).
        #[arg(long)]
        temperature: Option<f32>,
        /// GPT top-k for IndexTTS-2.5 (`0..=8194`, default `3`).
        #[arg(long)]
        top_k: Option<u32>,
        /// Language hint (`zh` or `en`).
        #[arg(long, short)]
        language: Option<String>,
        /// Output audio format (`wav` or `pcm`).
        #[arg(long, default_value = "wav")]
        format: String,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output file path.
        #[arg(long, short, default_value = "out.wav")]
        output: PathBuf,
    },
    /// Automatic speech recognition, dual filler diff, and 10 ms alignment backed by `tensa serve`.
    Asr {
        /// Audio file path (WAV, MP3, FLAC, M4A/AAC, OGG, etc.).
        audio: PathBuf,
        /// Model ID override (defaults to the registered ASR model).
        #[arg(long, short)]
        model: Option<String>,
        /// Spoken language code (`auto`, `en`, `zh`, `ja`, `ko`, `de`, `fr`, `es`, ...).
        #[arg(long, short)]
        language: Option<String>,
        /// Response format (`text`, `json`, `verbose_json`, `srt`, `vtt`).
        #[arg(long, short, default_value = "text")]
        format: String,
        /// Use verbatim transcription mode (keeps fillers and hesitations).
        #[arg(long)]
        verbatim: bool,
        /// Include 10 ms word-level timestamps.
        #[arg(long)]
        timestamps: bool,
        /// Run single-encode dual-track (`verbatim` + `clean` + filler diff) transcription.
        #[arg(long)]
        dual: bool,
        /// Run decoder-free forced alignment against this reference transcript.
        #[arg(long)]
        align_text: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Optional file path to save the output (prints to stdout when omitted).
        #[arg(long, short)]
        output: Option<PathBuf>,
    },
    /// Music generation (ACE-Music-V1-Flash) backed by `tensa serve` (`/v1/music/generations`).
    Music {
        /// Musical prompt / caption (omit when using `--preset` or `--list-presets`).
        prompt: Option<String>,
        /// Built-in style preset ID (e.g. `motif-tech`, `lofi-chill`).
        #[arg(long)]
        preset: Option<String>,
        /// List curated built-in music presets and exit.
        #[arg(long)]
        list_presets: bool,
        /// Optional lyrics (omit for instrumental music).
        #[arg(long)]
        lyrics: Option<String>,
        /// Target duration in seconds (`1..=600`).
        #[arg(long, short)]
        duration: Option<u16>,
        /// Target tempo in BPM (`20..=300`).
        #[arg(long)]
        bpm: Option<u16>,
        /// Optional deterministic RNG seed.
        #[arg(long)]
        seed: Option<u64>,
        /// Model ID override (defaults to the registered music model).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output 24-bit stereo 48 kHz WAV file path.
        #[arg(long, short, default_value = "song.wav")]
        output: PathBuf,
    },
    /// Video + audio generation (LTX-2.5) backed by `tensa serve` (`/v1/videos/generations`).
    Video {
        /// Video scene description prompt.
        prompt: String,
        /// Quality preset (`draft`, `balanced`, `cinema`).
        #[arg(long, default_value = "balanced")]
        quality: String,
        /// Number of pixel video frames (`8 * k + 1`, e.g. 25, 49, 97, 121).
        #[arg(long, default_value_t = 49)]
        frames: usize,
        /// Output frame rate in Hz.
        #[arg(long, default_value_t = 24.0)]
        fps: f32,
        /// Random seed.
        #[arg(long, default_value_t = 10)]
        seed: u64,
        /// Disable synchronized 48 kHz stereo audio generation.
        #[arg(long)]
        no_audio: bool,
        /// Model ID override (defaults to the registered video model).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output MP4 file path.
        #[arg(long, short, default_value = "out.mp4")]
        output: PathBuf,
    },
    /// Image-to-SVG vectorization (Unlimited-SVG) backed by `tensa serve` (`/v1/svg/vectorize`).
    Svg {
        /// Input raster image path (PNG, JPEG, WebP, etc.).
        image: PathBuf,
        /// Maximum SVG tokens to generate (default: `8192`).
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Sampling temperature (`0.0` for greedy deterministic output).
        #[arg(long)]
        temperature: Option<f32>,
        /// Nucleus sampling top-p (`0.0..=1.0`).
        #[arg(long)]
        top_p: Option<f32>,
        /// Optional deterministic RNG seed.
        #[arg(long)]
        seed: Option<u64>,
        /// Model ID override (defaults to the registered SVG model).
        #[arg(long, short)]
        model: Option<String>,
        /// Optional per-request `X-Tensa-Keep-Alive` override (e.g. `0`, `60s`, `-1`).
        #[arg(long)]
        keep_alive: Option<String>,
        /// Output `.svg` file path.
        #[arg(long, short, default_value = "out.svg")]
        output: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Command::Hardware => cmd_hardware(),
        Command::Serve(args) => cmd_serve(*args).await,
        Command::Ps => cmd_ps(&cli.url).await,
        Command::Models => cmd_models(&cli.url).await,
        Command::Load {
            model_id,
            pin,
            keep_alive_s,
        } => cmd_load(&cli.url, &model_id, pin, keep_alive_s).await,
        Command::Unload { model_id, all } => cmd_unload(&cli.url, model_id.as_deref(), all).await,
        Command::Jobs { cancel } => cmd_jobs(&cli.url, cancel.as_deref()).await,
        Command::Pull {
            model,
            list,
            hf_endpoint,
            update,
        } => cmd_pull(&model, list, hf_endpoint, update).await,
        Command::Chat {
            model,
            system,
            temperature,
            max_tokens,
            reasoning_effort,
            api_key,
            prompt,
        } => {
            run_chat(ChatCliOptions {
                url: cli.url,
                model,
                system,
                temperature,
                max_tokens,
                reasoning_effort,
                api_key: api_key.map(SecretString::from),
                prompt,
            })
            .await
        }
        Command::Tts {
            text,
            list_voices,
            model,
            voice,
            instruct,
            ref_audio,
            prompt_audio,
            prompt_text,
            speed,
            pitch,
            emo,
            emo_alpha,
            temperature,
            top_k,
            language,
            format,
            keep_alive,
            output,
        } => {
            run_tts(TtsCliOptions {
                url: cli.url,
                text,
                list_voices,
                model,
                voice,
                instruct,
                ref_audio,
                prompt_audio,
                prompt_text,
                speed,
                pitch,
                emo,
                emo_alpha,
                temperature,
                top_k,
                language,
                format,
                keep_alive,
                output,
            })
            .await
        }
        Command::Asr {
            audio,
            model,
            language,
            format,
            verbatim,
            timestamps,
            dual,
            align_text,
            keep_alive,
            output,
        } => {
            run_asr(AsrCliOptions {
                url: cli.url,
                audio,
                model,
                language,
                format,
                verbatim,
                timestamps,
                dual,
                align_text,
                keep_alive,
                output,
            })
            .await
        }
        Command::Music {
            prompt,
            preset,
            list_presets,
            lyrics,
            duration,
            bpm,
            seed,
            model,
            keep_alive,
            output,
        } => {
            run_music(MusicCliOptions {
                url: cli.url,
                prompt,
                preset,
                list_presets,
                lyrics,
                duration,
                bpm,
                seed,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Video {
            prompt,
            quality,
            frames,
            fps,
            seed,
            no_audio,
            model,
            keep_alive,
            output,
        } => {
            run_video(VideoCliOptions {
                url: cli.url,
                prompt,
                quality,
                frames,
                fps,
                seed,
                no_audio,
                model,
                keep_alive,
                output,
            })
            .await
        }
        Command::Svg {
            image,
            max_tokens,
            temperature,
            top_p,
            seed,
            model,
            keep_alive,
            output,
        } => {
            run_svg(SvgCliOptions {
                url: cli.url,
                image,
                max_tokens,
                temperature,
                top_p,
                seed,
                model,
                keep_alive,
                output,
            })
            .await
        }
    }
}

fn cmd_hardware() -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "tensa hardware (v{VERSION})\n")?;
    let dev = tensa::DefaultBackend::open().context("failed to open default GPU backend")?;
    let caps = dev.caps();
    let max_ws = dev.recommended_max_working_set_bytes();
    let budget = max_ws.saturating_mul(78).saturating_div(100);
    writeln!(out, "  Backend       : {}", tensa::DefaultBackend::NAME)?;
    writeln!(out, "  Device        : {}", dev.device_name())?;
    if let Some(tier) = caps.metal_tier {
        writeln!(out, "  Metal tier    : {}", tier.as_str())?;
    }
    if let Some((maj, min)) = caps.compute_capability {
        writeln!(
            out,
            "  CUDA SM       : {maj}.{min} ({} SMs)",
            caps.compute_units
        )?;
    }
    writeln!(
        out,
        "  Features      : native_bf16={} matrix_units={} wide_gpu={}",
        caps.has_native_bf16, caps.has_matrix_units, caps.is_wide_gpu
    )?;
    writeln!(
        out,
        "  Working set   : {:.1} GiB (default 78% budget: {:.1} GiB)",
        max_ws as f64 / GIB as f64,
        budget as f64 / GIB as f64
    )?;
    writeln!(
        out,
        "  Allocated now : {:.2} MiB",
        dev.current_allocated_bytes() as f64 / (1024.0 * 1024.0)
    )?;
    writeln!(
        out,
        "  Studio UI     : embedded={}",
        web::embedded_web_router().is_some()
    )?;
    Ok(())
}

async fn cmd_pull(
    model: &str,
    list: bool,
    hf_endpoint: Option<String>,
    update: bool,
) -> Result<()> {
    if list {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "{:<14} {:<10} {:<42} DESCRIPTION",
            "PRESET", "SIZE", "REPO"
        )?;
        for preset in hub::MODEL_PRESETS {
            writeln!(
                out,
                "{:<14} {:<10} {:<42} {}",
                preset.name, preset.approx_size, preset.repo_id, preset.description
            )?;
        }
        return Ok(());
    }
    let mut hub_opts = HubOptions::from_env(hf_endpoint, false);
    hub_opts.check_updates = update;
    let resolved = resolve_or_download_model(model, None, None, &hub_opts).await?;
    let mut out = io::stdout().lock();
    let source_kind = if resolved.from_cache {
        "cached"
    } else {
        "downloaded"
    };
    writeln!(
        out,
        "Model ready ({}, {source_kind}):",
        resolved.source_label
    )?;
    writeln!(out, "  model_dir : {}", resolved.model_dir.display())?;
    writeln!(out, "  tokenizer : {}", resolved.tokenizer_path.display())?;
    if let Some(ref tmpl) = resolved.chat_template_path {
        writeln!(out, "  template  : {}", tmpl.display())?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn cmd_serve(args: ServeArgs) -> Result<()> {
    let ServeArgs {
        bind,
        memory_budget_gib,
        keep_alive_s,
        preload,
        data_dir,
        uds,
        config: config_path,
        qwen4_model_dir,
        tokenizer: tokenizer_override,
        qwen4_model_id,
        asr_model_dir,
        asr_model_id,
        tts_model,
        tts_model_id,
        tts_lora,
        indextts_model_dir,
        indextts_model_id,
        music_model_dir,
        music_model_id,
        video_model_dir,
        video_model_id,
        svg_model_dir,
        svg_model_id,
        svg_precision,
        studio_dir,
    } = args;
    let backend =
        Arc::new(tensa::DefaultBackend::open().context("failed to initialize shared GPU backend")?);
    let driver = Arc::new(BackendMemoryDriver::new(Arc::clone(&backend)));
    let models = ModelManager::new(
        driver,
        RuntimeConfig {
            memory_budget_bytes: memory_budget_gib.map(|g| g.saturating_mul(GIB)),
            default_keep_alive: Duration::from_secs(keep_alive_s),
            ..RuntimeConfig::default()
        },
    );

    let resolved_data_dir = data_dir.unwrap_or_else(default_data_dir);
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(&resolved_data_dir).with_context(|| {
        format!(
            "failed to open artifact store at {}",
            resolved_data_dir.display()
        )
    })?;

    #[cfg_attr(
        not(any(feature = "qwen4", feature = "asr", feature = "tts")),
        allow(unused_mut)
    )]
    let mut advertised_caps = Vec::new();
    #[cfg_attr(not(feature = "qwen4"), allow(unused_mut))]
    let mut server_state = TensaServerState::new(models.clone(), jobs, artifacts, VERSION);

    #[cfg(feature = "qwen4")]
    {
        let resolved_qwen4 = resolve_qwen4_paths(qwen4_model_dir, tokenizer_override).await;
        if let Some((model_dir, tok_path, chat_tmpl)) = resolved_qwen4 {
            let mut server_cfg = if let Some(ref cfg_file) = config_path {
                qwen4_rs_core::ServerConfig::load(Some(cfg_file))
                    .with_context(|| format!("failed to load config {}", cfg_file.display()))?
            } else {
                qwen4_rs_core::ServerConfig::default()
            };
            server_cfg.model_dir = model_dir.clone();
            server_cfg.tokenizer_path = Some(tok_path.clone());
            server_cfg.chat_template_path = chat_tmpl.or(server_cfg.chat_template_path);
            server_cfg.listen_addr = bind;

            let tokenizer = qwen4_rs_tokenizer::Qwen4Tokenizer::from_files(
                &tok_path,
                server_cfg.chat_template_path.as_deref(),
            )
            .with_context(|| format!("failed to load tokenizer {}", tok_path.display()))?;
            let guidance = qwen4_rs_tokenizer::GuidanceFactory::from_tokenizer_file(
                &tok_path, None,
            )
            .map_err(|err| {
                tracing::warn!(error = %err, "structured output guidance factory unavailable");
                err
            })
            .ok();
            let message_end_tokens = tokenizer
                .encode("<|im_end|>\n")
                .unwrap_or_else(|_| vec![248_046]);

            let metrics = Arc::new(tensa_server::qwen4::metrics::ServerMetrics::new());
            let loader = Arc::new(tensa_server::qwen4::actor::Qwen4EngineLoader::new(
                Arc::clone(&backend),
                server_cfg.clone(),
                Arc::clone(&metrics),
                message_end_tokens,
            ));
            models.register_model(
                tensa_runtime::ModelDescriptor {
                    id: qwen4_model_id.clone(),
                    family: "qwen4".to_owned(),
                    capabilities: vec![tensa_runtime::ModelCapability::Chat],
                    estimated_bytes: 20 * GIB,
                    source_path: Some(model_dir),
                    default_keep_alive_s: Some(keep_alive_s),
                },
                loader,
            );

            let conv_db = resolved_data_dir.join("conversations.sqlite3");
            let conv_store = tensa_server::qwen4::store::ConversationStore::open(&conv_db)
                .map_err(|err| {
                    tracing::warn!(error = %err, "failed to open conversations store");
                    err
                })
                .ok();
            let rate_limiter = tensa_server::qwen4::middleware::build_rate_limiter(&server_cfg);
            let max_concurrency = server_cfg.max_concurrency.max(1);

            let chat_state = tensa_server::qwen4::AppState {
                config: Arc::new(arc_swap::ArcSwap::from_pointee(server_cfg)),
                backend: tensa_server::qwen4::ChatBackend::OnDemand {
                    manager: models.clone(),
                    model_id: qwen4_model_id.clone(),
                },
                tokenizer,
                guidance,
                metrics,
                concurrency: Arc::new(tokio::sync::Semaphore::new(max_concurrency)),
                rate_limiter: Arc::new(arc_swap::ArcSwap::from_pointee(rate_limiter)),
                store: conv_store,
            };
            server_state = server_state.with_chat(chat_state);
            advertised_caps.push("chat".to_owned());

            if preload {
                tracing::info!(model = %qwen4_model_id, "pre-loading Qwen4 model on startup");
                models
                    .preload(
                        &qwen4_model_id,
                        tensa_runtime::AcquireOptions {
                            keep_alive: Some(Duration::from_secs(keep_alive_s)),
                            pin: false,
                        },
                    )
                    .await
                    .context("failed to pre-load Qwen4 model")?;
            }
        }
    }
    #[cfg(not(feature = "qwen4"))]
    let _ = (
        config_path,
        qwen4_model_dir,
        tokenizer_override,
        qwen4_model_id,
        preload,
    );

    #[cfg(all(feature = "asr", target_os = "macos", not(feature = "cuda")))]
    {
        let resolved_asr = asr_model_dir
            .or_else(|| hub::find_cached_hf_snapshot(cohere_transcribe::NANO_MODEL))
            .or_else(|| hub::find_cached_hf_snapshot(cohere_transcribe::FULL_MODEL));
        if let Some(dir) = resolved_asr {
            let estimated_bytes = if dir.to_string_lossy().contains("cohere-transcribe-2.0-nano") {
                1_200 * 1024 * 1024
            } else {
                4_200 * 1024 * 1024
            };
            let loader = Arc::new(tensa_server::asr::CohereAsrLoader::new(
                Arc::clone(&backend),
                cohere_transcribe::Precision::Bf16,
            ));
            models.register_model(
                tensa_runtime::ModelDescriptor {
                    id: asr_model_id.clone(),
                    family: "cohere-asr".to_owned(),
                    capabilities: vec![tensa_runtime::ModelCapability::Asr],
                    estimated_bytes,
                    source_path: Some(dir.clone()),
                    default_keep_alive_s: Some(keep_alive_s),
                },
                loader,
            );
            advertised_caps.push("asr".to_owned());
            tracing::info!(
                model = %asr_model_id,
                dir = %dir.display(),
                "registered on-demand Cohere Transcribe 2 ASR model"
            );
        }
    }
    #[cfg(not(all(feature = "asr", target_os = "macos", not(feature = "cuda"))))]
    let _ = (asr_model_dir, asr_model_id);

    #[cfg(all(feature = "tts", target_os = "macos", not(feature = "cuda")))]
    {
        let resolved_tts: Option<(String, Option<PathBuf>, u64)> = if let Some(spec) = tts_model {
            let expanded = voxcpm_rs_core::expand_model_shorthand(&spec);
            let p = PathBuf::from(&expanded);
            let src_path = if p.is_dir() {
                Some(p)
            } else {
                hub::find_cached_hf_snapshot(&expanded)
            };
            let est = if expanded.contains("4bit") {
                900 * 1024 * 1024
            } else if expanded.contains("bf16") {
                2_400 * 1024 * 1024
            } else {
                1_400 * 1024 * 1024
            };
            Some((expanded, src_path, est))
        } else if let Some(dir) = hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-8bit") {
            Some((
                "mlx-community/VoxCPM2-8bit".to_owned(),
                Some(dir),
                1_400 * 1024 * 1024,
            ))
        } else if let Some(dir) = hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-4bit") {
            Some((
                "mlx-community/VoxCPM2-4bit".to_owned(),
                Some(dir),
                900 * 1024 * 1024,
            ))
        } else {
            hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-bf16").map(|dir| {
                (
                    "mlx-community/VoxCPM2-bf16".to_owned(),
                    Some(dir),
                    2_400 * 1024 * 1024,
                )
            })
        };

        if let Some((spec, src_path, estimated_bytes)) = resolved_tts {
            let loader = Arc::new(tensa_server::tts::VoxCpmLoader::new(
                Arc::clone(&backend),
                spec.clone(),
                tts_lora,
            ));
            models.register_model(
                tensa_runtime::ModelDescriptor {
                    id: tts_model_id.clone(),
                    family: "voxcpm".to_owned(),
                    capabilities: vec![tensa_runtime::ModelCapability::Tts],
                    estimated_bytes,
                    source_path: src_path,
                    default_keep_alive_s: Some(keep_alive_s),
                },
                loader,
            );
            advertised_caps.push("tts".to_owned());
            tracing::info!(
                model = %tts_model_id,
                spec = %spec,
                "registered on-demand VoxCPM2 TTS model"
            );
        }
    }
    #[cfg(not(all(feature = "tts", target_os = "macos", not(feature = "cuda"))))]
    let _ = (tts_model, tts_model_id, tts_lora);

    #[cfg(all(feature = "indextts", target_os = "macos", not(feature = "cuda")))]
    {
        let resolved_itts = indextts_model_dir.or_else(|| {
            index_tts_rs_core::models::resolve_model_dir(
                None,
                index_tts_rs_core::config::DEFAULT_MODEL_REPO,
            )
            .ok()
        });
        if let Some(dir) = resolved_itts {
            let loader = Arc::new(tensa_server::indextts::IndexTtsLoader::new(
                Arc::clone(&backend),
                dir.clone(),
                None,
            ));
            models.register_model(
                tensa_runtime::ModelDescriptor {
                    id: indextts_model_id.clone(),
                    family: "index-tts".to_owned(),
                    capabilities: vec![tensa_runtime::ModelCapability::Tts],
                    estimated_bytes: 2_200 * 1024 * 1024,
                    source_path: Some(dir.clone()),
                    default_keep_alive_s: Some(keep_alive_s),
                },
                loader,
            );
            if !advertised_caps.iter().any(|c| c == "tts") {
                advertised_caps.push("tts".to_owned());
            }
            tracing::info!(
                model = %indextts_model_id,
                dir = %dir.display(),
                "registered on-demand IndexTTS-2.5 expressive TTS model"
            );
        }
    }
    #[cfg(not(all(feature = "indextts", target_os = "macos", not(feature = "cuda"))))]
    let _ = (indextts_model_dir, indextts_model_id);

    #[cfg(all(feature = "music", target_os = "macos", not(feature = "cuda")))]
    {
        let resolved_music = music_model_dir.or_else(|| {
            let home = PathBuf::from(std::env::var_os("HOME")?);
            let candidates = [
                home.join("Library/Caches/ace-music/models/ace-music-v1-flash"),
                home.join(".cache/ace-music/models/ace-music-v1-flash"),
                home.join("models/ACE-Music-V1-Flash"),
            ];
            candidates
                .into_iter()
                .find(|p| p.join("config.json").is_file())
        });
        if let Some(dir) = resolved_music {
            let loader = Arc::new(tensa_server::music::AceMusicLoader::new(
                Arc::clone(&backend),
                dir.clone(),
                ace_music_rs_core::WeightPrecision::Int4,
                ace_music_rs_core::LoopDepth::Two,
            ));
            models.register_model(
                tensa_runtime::ModelDescriptor {
                    id: music_model_id.clone(),
                    family: "ace-music".to_owned(),
                    capabilities: vec![tensa_runtime::ModelCapability::Music],
                    estimated_bytes: 7_200 * 1024 * 1024,
                    source_path: Some(dir.clone()),
                    default_keep_alive_s: Some(keep_alive_s),
                },
                loader,
            );
            advertised_caps.push("music".to_owned());
            tracing::info!(
                model = %music_model_id,
                dir = %dir.display(),
                "registered on-demand ACE-Music-V1-Flash music generation model"
            );
        }
    }
    #[cfg(not(all(feature = "music", target_os = "macos", not(feature = "cuda"))))]
    let _ = (music_model_dir, music_model_id);

    #[cfg(all(feature = "video", target_os = "macos", not(feature = "cuda")))]
    {
        let resolved_video = video_model_dir.or_else(|| {
            let dir = ltx_pipeline::default_models_dir();
            if dir.join(ltx_pipeline::models::DIT_DISTILLED_REL).is_file() {
                Some(dir)
            } else {
                None
            }
        });
        if let Some(dir) = resolved_video {
            let loader = Arc::new(tensa_server::video::LtxLoader::new(
                Arc::clone(&backend),
                dir.clone(),
                ltx_pipeline::ResidencyPolicy::Auto,
            ));
            models.register_model(
                tensa_runtime::ModelDescriptor {
                    id: video_model_id.clone(),
                    family: "ltx".to_owned(),
                    capabilities: vec![tensa_runtime::ModelCapability::Video],
                    estimated_bytes: 22 * GIB,
                    source_path: Some(dir.clone()),
                    default_keep_alive_s: Some(keep_alive_s),
                },
                loader,
            );
            advertised_caps.push("video".to_owned());
            tracing::info!(
                model = %video_model_id,
                dir = %dir.display(),
                "registered on-demand LTX-2.5 audio-video generation model"
            );
        }
    }
    #[cfg(not(all(feature = "video", target_os = "macos", not(feature = "cuda"))))]
    let _ = (video_model_dir, video_model_id);

    #[cfg(all(feature = "svg", target_os = "macos", not(feature = "cuda")))]
    {
        let resolved_svg = svg_model_dir
            .or_else(|| hub::find_cached_hf_snapshot(unlimited_svg_core::DEFAULT_MODEL_REPO));
        if let Some(dir) = resolved_svg {
            let precision = match svg_precision.trim().to_ascii_lowercase().as_str() {
                "bf16" => unlimited_svg_core::Precision::Bf16,
                "q4" => unlimited_svg_core::Precision::Q4,
                _ => unlimited_svg_core::Precision::Q8,
            };
            let estimated_bytes = match precision {
                unlimited_svg_core::Precision::Bf16 => 7_200 * 1024 * 1024,
                unlimited_svg_core::Precision::Q8 => 4_000 * 1024 * 1024,
                unlimited_svg_core::Precision::Q4 => 2_500 * 1024 * 1024,
                _ => 4_000 * 1024 * 1024,
            };
            let loader = Arc::new(tensa_server::svg::UnlimitedSvgLoader::new(
                Arc::clone(&backend),
                dir.clone(),
                precision,
                18_432,
            ));
            models.register_model(
                tensa_runtime::ModelDescriptor {
                    id: svg_model_id.clone(),
                    family: "unlimited-svg".to_owned(),
                    capabilities: vec![tensa_runtime::ModelCapability::Svg],
                    estimated_bytes,
                    source_path: Some(dir.clone()),
                    default_keep_alive_s: Some(keep_alive_s),
                },
                loader,
            );
            advertised_caps.push("svg".to_owned());
            tracing::info!(
                model = %svg_model_id,
                dir = %dir.display(),
                precision = precision.as_str(),
                "registered on-demand Unlimited-SVG image-to-SVG model"
            );
        }
    }
    #[cfg(not(all(feature = "svg", target_os = "macos", not(feature = "cuda"))))]
    let _ = (svg_model_dir, svg_model_id, svg_precision);

    let watchdog = models.spawn_watchdog();

    let studio_fallback = if let Some(dir) = studio_dir {
        if tokio::fs::try_exists(dir.join("index.html"))
            .await
            .unwrap_or(false)
        {
            tracing::info!(dir = %dir.display(), "serving Tensa Studio UI from disk");
            let index = dir.join("index.html");
            Some(
                axum::Router::new()
                    .fallback_service(ServeDir::new(dir).fallback(ServeFile::new(index))),
            )
        } else {
            web::embedded_web_router()
        }
    } else if tokio::fs::try_exists(PathBuf::from("apps/studio/dist/index.html"))
        .await
        .unwrap_or(false)
    {
        tracing::info!("serving Tensa Studio UI from apps/studio/dist");
        Some(
            axum::Router::new().fallback_service(
                ServeDir::new("apps/studio/dist")
                    .fallback(ServeFile::new("apps/studio/dist/index.html")),
            ),
        )
    } else {
        web::embedded_web_router()
    };

    let router = build_unified_router(server_state, studio_fallback);

    let model_summary = models
        .list_models()
        .into_iter()
        .map(|m| m.descriptor.id)
        .collect::<Vec<_>>()
        .join(",");

    let result = tensa_server::serve(router, bind, uds, advertised_caps, model_summary).await;
    watchdog.stop().await;
    let _ = models.unload_all_idle().await;
    result.context("tensa server exited with error")
}

#[cfg(feature = "qwen4")]
async fn resolve_qwen4_paths(
    explicit_dir: Option<PathBuf>,
    explicit_tok: Option<PathBuf>,
) -> Option<(PathBuf, PathBuf, Option<PathBuf>)> {
    if let Some(dir) = explicit_dir {
        let tok = explicit_tok.unwrap_or_else(|| dir.join("tokenizer.json"));
        let tmpl = dir.join("chat_template.jinja");
        let tmpl_opt = tokio::fs::try_exists(&tmpl)
            .await
            .unwrap_or(false)
            .then_some(tmpl);
        return Some((dir, tok, tmpl_opt));
    }
    // Check offline HF cache for the default Qwen4 preset so `tensa serve` picks it up
    // automatically without triggering any network download or loading weights at startup.
    let hub_opts = HubOptions::from_env(None, true);
    match resolve_or_download_model(
        DEFAULT_MODEL_PRESET,
        explicit_tok.as_deref(),
        None,
        &hub_opts,
    )
    .await
    {
        Ok(resolved) => Some((
            resolved.model_dir,
            resolved.tokenizer_path,
            resolved.chat_template_path,
        )),
        Err(_) => None,
    }
}

async fn cmd_ps(url: &str) -> Result<()> {
    let client = TensaClient::new(url)?;
    let status = client.status().await?;
    let models = client.models().await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "GPU: {} ({})  Allocated: {:.2} GiB / Budget: {:.1} GiB  Loaded: {}/{}",
        status.device_name,
        status.backend,
        status.device_allocated_bytes as f64 / GIB as f64,
        status.memory_budget_bytes as f64 / GIB as f64,
        status.loaded_models,
        status.registered_models
    )?;
    writeln!(
        out,
        "\n{:<28} {:<10} {:>10} {:>7} {:>6} {:>10}",
        "MODEL", "STATE", "MEMORY", "LEASES", "PIN", "IDLE"
    )?;
    for m in models {
        let mem = format!("{:.2} GiB", m.allocated_bytes as f64 / GIB as f64);
        let idle = m
            .idle_seconds
            .map_or_else(|| "-".to_owned(), |s| format!("{s}s"));
        writeln!(
            out,
            "{:<28} {:<10} {:>10} {:>7} {:>6} {:>10}",
            m.descriptor.id,
            format!("{:?}", m.state),
            mem,
            m.active_leases,
            if m.pinned { "yes" } else { "no" },
            idle
        )?;
    }
    Ok(())
}

async fn cmd_models(url: &str) -> Result<()> {
    let client = TensaClient::new(url)?;
    let models = client.models().await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{:<28} {:<16} {:<18} {:<10}",
        "MODEL", "FAMILY", "CAPABILITIES", "STATE"
    )?;
    for m in models {
        let caps = m
            .descriptor
            .capabilities
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            out,
            "{:<28} {:<16} {:<18} {:?}",
            m.descriptor.id, m.descriptor.family, caps, m.state
        )?;
    }
    Ok(())
}

async fn cmd_load(url: &str, model_id: &str, pin: bool, keep_alive_s: Option<u64>) -> Result<()> {
    let client = TensaClient::new(url)?;
    let snap = client.load_model(model_id, pin, keep_alive_s).await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Loaded `{}` ({:?}, {:.2} GiB, pinned={})",
        snap.descriptor.id,
        snap.state,
        snap.allocated_bytes as f64 / GIB as f64,
        snap.pinned
    )?;
    Ok(())
}

async fn cmd_unload(url: &str, model_id: Option<&str>, all: bool) -> Result<()> {
    let client = TensaClient::new(url)?;
    let val = client.unload_model(model_id, all).await?;
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string_pretty(&val)?)?;
    Ok(())
}

async fn cmd_jobs(url: &str, cancel: Option<&str>) -> Result<()> {
    let client = TensaClient::new(url)?;
    let mut out = io::stdout().lock();
    if let Some(id) = cancel {
        let rec = client.cancel_job(id).await?;
        writeln!(out, "Cancelled job {} ({:?})", rec.id, rec.state)?;
        return Ok(());
    }
    let jobs = client.jobs().await?;
    writeln!(
        out,
        "{:<38} {:<10} {:<16} {:>7} STAGE",
        "JOB ID", "CAP", "STATE", "PROG"
    )?;
    for j in jobs {
        writeln!(
            out,
            "{:<38} {:<10} {:<16} {:>6.0}% {}",
            j.id,
            j.capability.as_str(),
            format!("{:?}", j.state),
            j.progress * 100.0,
            j.stage
        )?;
    }
    Ok(())
}

fn default_data_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home)
        .join("Library")
        .join("Application Support")
        .join("tensa")
}
