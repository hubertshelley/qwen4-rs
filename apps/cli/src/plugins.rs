//! Built-in Open-Closed [`tensa_server::CapabilityPlugin`] implementations for the 7 model
//! families shipped in `tensa` (`clade:RFC-109`).
//!
//! Adding an 8th model family requires only adding one new struct implementing
//! [`CapabilityPlugin`] and pushing it into [`build_default_registry`] — zero edits to
//! `cmd_serve` or `tensa_server::build_unified_router_with_extensions`.
#![forbid(unsafe_code)]

use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use tensa_server::PluginRegistry;
#[cfg(any(
    feature = "qwen4",
    all(
        any(
            feature = "asr",
            feature = "tts",
            feature = "indextts",
            feature = "music",
            feature = "video",
            feature = "svg"
        ),
        target_os = "macos",
        not(feature = "cuda")
    )
))]
use tensa_server::{CapabilityPlugin, PluginContext, PluginRegistration};

#[cfg(feature = "qwen4")]
use crate::hub::{DEFAULT_MODEL_PRESET, HubOptions, resolve_or_download_model};

#[cfg(any(
    feature = "qwen4",
    all(feature = "video", target_os = "macos", not(feature = "cuda"))
))]
const GIB: u64 = 1024 * 1024 * 1024;

/// Model discovery and override arguments parsed by `tensa serve`.
#[derive(Debug)]
#[cfg_attr(
    not(all(
        feature = "qwen4",
        feature = "asr",
        feature = "tts",
        feature = "indextts",
        feature = "music",
        feature = "video",
        feature = "svg",
        target_os = "macos",
        not(feature = "cuda")
    )),
    allow(dead_code)
)]
pub struct ModelServeOptions {
    pub bind: SocketAddr,
    pub config: Option<PathBuf>,
    pub qwen4_model_dir: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub qwen4_model_id: String,
    pub asr_model_dir: Option<PathBuf>,
    pub asr_model_id: String,
    pub tts_model: Option<String>,
    pub tts_model_id: String,
    pub tts_lora: Option<PathBuf>,
    pub indextts_model_dir: Option<PathBuf>,
    pub indextts_model_id: String,
    pub music_model_dir: Option<PathBuf>,
    pub music_model_id: String,
    pub video_model_dir: Option<PathBuf>,
    pub video_model_id: String,
    pub svg_model_dir: Option<PathBuf>,
    pub svg_model_id: String,
    pub svg_precision: String,
}

/// Builds the default [`PluginRegistry`] containing every model family enabled at compile time.
#[allow(unused_variables)]
pub async fn build_default_registry(
    backend: Arc<tensa::DefaultBackend>,
    opts: ModelServeOptions,
) -> PluginRegistry {
    #[allow(unused_mut)]
    let mut registry = PluginRegistry::new();

    #[cfg(feature = "qwen4")]
    {
        let resolved = resolve_qwen4_paths(opts.qwen4_model_dir, opts.tokenizer).await;
        registry.push(Box::new(Qwen4Plugin {
            backend: Arc::clone(&backend),
            bind: opts.bind,
            config_path: opts.config,
            model_id: opts.qwen4_model_id,
            resolved,
        }));
    }

    #[cfg(all(feature = "asr", target_os = "macos", not(feature = "cuda")))]
    {
        registry.push(Box::new(CohereAsrPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.asr_model_dir,
            model_id: opts.asr_model_id,
        }));
    }

    #[cfg(all(feature = "tts", target_os = "macos", not(feature = "cuda")))]
    {
        registry.push(Box::new(VoxCpmPlugin {
            backend: Arc::clone(&backend),
            model_spec: opts.tts_model,
            model_id: opts.tts_model_id,
            lora: opts.tts_lora,
        }));
    }

    #[cfg(all(feature = "indextts", target_os = "macos", not(feature = "cuda")))]
    {
        registry.push(Box::new(IndexTtsPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.indextts_model_dir,
            model_id: opts.indextts_model_id,
        }));
    }

    #[cfg(all(feature = "music", target_os = "macos", not(feature = "cuda")))]
    {
        registry.push(Box::new(AceMusicPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.music_model_dir,
            model_id: opts.music_model_id,
        }));
    }

    #[cfg(all(feature = "video", target_os = "macos", not(feature = "cuda")))]
    {
        registry.push(Box::new(LtxPlugin {
            backend: Arc::clone(&backend),
            model_dir: opts.video_model_dir,
            model_id: opts.video_model_id,
        }));
    }

    #[cfg(all(feature = "svg", target_os = "macos", not(feature = "cuda")))]
    {
        registry.push(Box::new(UnlimitedSvgPlugin {
            backend,
            model_dir: opts.svg_model_dir,
            model_id: opts.svg_model_id,
            precision: opts.svg_precision,
        }));
    }

    registry
}

// ---------------------------------------------------------------------------
// 1. Qwen4 Chat / Reasoning / Anthropic / OpenAI Responses plugin
// ---------------------------------------------------------------------------

#[cfg(feature = "qwen4")]
#[derive(Debug)]
struct Qwen4Plugin {
    backend: Arc<tensa::DefaultBackend>,
    bind: SocketAddr,
    config_path: Option<PathBuf>,
    model_id: String,
    resolved: Option<(PathBuf, PathBuf, Option<PathBuf>)>,
}

#[cfg(feature = "qwen4")]
impl CapabilityPlugin for Qwen4Plugin {
    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some((model_dir, tok_path, chat_tmpl)) = self.resolved.clone() else {
            return Ok(None);
        };

        let mut server_cfg = if let Some(ref cfg_file) = self.config_path {
            qwen4_rs_core::ServerConfig::load(Some(cfg_file))
                .map_err(|err| format!("failed to load config {}: {err}", cfg_file.display()))?
        } else {
            qwen4_rs_core::ServerConfig::default()
        };
        server_cfg.model_dir = model_dir.clone();
        server_cfg.tokenizer_path = Some(tok_path.clone());
        server_cfg.chat_template_path = chat_tmpl.or(server_cfg.chat_template_path);
        server_cfg.listen_addr = self.bind;

        let tokenizer = qwen4_rs_tokenizer::Qwen4Tokenizer::from_files(
            &tok_path,
            server_cfg.chat_template_path.as_deref(),
        )
        .map_err(|err| format!("failed to load tokenizer {}: {err}", tok_path.display()))?;
        let guidance = qwen4_rs_tokenizer::GuidanceFactory::from_tokenizer_file(&tok_path, None)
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
            Arc::clone(&self.backend),
            server_cfg.clone(),
            Arc::clone(&metrics),
            message_end_tokens,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "qwen4".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Chat],
                estimated_bytes: 20 * GIB,
                source_path: Some(model_dir),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );

        let conv_db = ctx.data_dir.join("conversations.sqlite3");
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
                manager: ctx.models.clone(),
                model_id: self.model_id.clone(),
            },
            tokenizer,
            guidance,
            metrics,
            concurrency: Arc::new(tokio::sync::Semaphore::new(max_concurrency)),
            rate_limiter: Arc::new(arc_swap::ArcSwap::from_pointee(rate_limiter)),
            store: conv_store,
        };
        ctx.server_state.chat = Some(chat_state);

        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["chat".to_owned()],
            preload_models: vec![self.model_id.clone()],
            ..PluginRegistration::default()
        }))
    }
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

// ---------------------------------------------------------------------------
// 2. Cohere Transcribe 2 ASR plugin
// ---------------------------------------------------------------------------

#[cfg(all(feature = "asr", target_os = "macos", not(feature = "cuda")))]
#[derive(Debug)]
struct CohereAsrPlugin {
    backend: Arc<tensa_metal::MetalContext>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(all(feature = "asr", target_os = "macos", not(feature = "cuda")))]
impl CapabilityPlugin for CohereAsrPlugin {
    fn name(&self) -> &'static str {
        "cohere-asr"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self
            .model_dir
            .clone()
            .or_else(|| crate::hub::find_cached_hf_snapshot(cohere_transcribe::NANO_MODEL))
            .or_else(|| crate::hub::find_cached_hf_snapshot(cohere_transcribe::FULL_MODEL))
        else {
            return Ok(None);
        };
        let estimated_bytes = if dir.to_string_lossy().contains("cohere-transcribe-2.0-nano") {
            1_200 * 1024 * 1024
        } else {
            4_200 * 1024 * 1024
        };
        let loader = Arc::new(tensa_server::asr::CohereAsrLoader::new(
            Arc::clone(&self.backend),
            cohere_transcribe::Precision::Bf16,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "cohere-asr".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Asr],
                estimated_bytes,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand Cohere Transcribe 2 ASR model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["asr".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 3. VoxCPM2 48 kHz TTS + Voice Cloning plugin
// ---------------------------------------------------------------------------

#[cfg(all(feature = "tts", target_os = "macos", not(feature = "cuda")))]
#[derive(Debug)]
struct VoxCpmPlugin {
    backend: Arc<tensa_metal::MetalContext>,
    model_spec: Option<String>,
    model_id: String,
    lora: Option<PathBuf>,
}

#[cfg(all(feature = "tts", target_os = "macos", not(feature = "cuda")))]
impl CapabilityPlugin for VoxCpmPlugin {
    fn name(&self) -> &'static str {
        "voxcpm"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let resolved: Option<(String, Option<PathBuf>, u64)> = if let Some(ref spec) =
            self.model_spec
        {
            let expanded = voxcpm_rs_core::expand_model_shorthand(spec);
            let p = PathBuf::from(&expanded);
            let src_path = if p.is_dir() {
                Some(p)
            } else {
                crate::hub::find_cached_hf_snapshot(&expanded)
            };
            let est = if expanded.contains("4bit") {
                900 * 1024 * 1024
            } else if expanded.contains("bf16") {
                2_400 * 1024 * 1024
            } else {
                1_400 * 1024 * 1024
            };
            Some((expanded, src_path, est))
        } else if let Some(dir) = crate::hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-8bit")
        {
            Some((
                "mlx-community/VoxCPM2-8bit".to_owned(),
                Some(dir),
                1_400 * 1024 * 1024,
            ))
        } else if let Some(dir) = crate::hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-4bit")
        {
            Some((
                "mlx-community/VoxCPM2-4bit".to_owned(),
                Some(dir),
                900 * 1024 * 1024,
            ))
        } else {
            crate::hub::find_cached_hf_snapshot("mlx-community/VoxCPM2-bf16").map(|dir| {
                (
                    "mlx-community/VoxCPM2-bf16".to_owned(),
                    Some(dir),
                    2_400 * 1024 * 1024,
                )
            })
        };

        let Some((spec, src_path, estimated_bytes)) = resolved else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::tts::VoxCpmLoader::new(
            Arc::clone(&self.backend),
            spec.clone(),
            self.lora.clone(),
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "voxcpm".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Tts],
                estimated_bytes,
                source_path: src_path,
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            spec = %spec,
            "registered on-demand VoxCPM2 TTS model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["tts".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 4. IndexTTS-2.5 Expressive Emotion + Director TTS plugin
// ---------------------------------------------------------------------------

#[cfg(all(feature = "indextts", target_os = "macos", not(feature = "cuda")))]
#[derive(Debug)]
struct IndexTtsPlugin {
    backend: Arc<tensa_metal::MetalContext>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(all(feature = "indextts", target_os = "macos", not(feature = "cuda")))]
impl CapabilityPlugin for IndexTtsPlugin {
    fn name(&self) -> &'static str {
        "index-tts"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            index_tts_rs_core::models::resolve_model_dir(
                None,
                index_tts_rs_core::config::DEFAULT_MODEL_REPO,
            )
            .ok()
        }) else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::indextts::IndexTtsLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
            None,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "index-tts".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Tts],
                estimated_bytes: 2_200 * 1024 * 1024,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand IndexTTS-2.5 expressive TTS model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["tts".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 5. ACE-Music-V1-Flash Music Generation plugin
// ---------------------------------------------------------------------------

#[cfg(all(feature = "music", target_os = "macos", not(feature = "cuda")))]
#[derive(Debug)]
struct AceMusicPlugin {
    backend: Arc<tensa_metal::MetalContext>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(all(feature = "music", target_os = "macos", not(feature = "cuda")))]
impl CapabilityPlugin for AceMusicPlugin {
    fn name(&self) -> &'static str {
        "ace-music"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            let home = PathBuf::from(std::env::var_os("HOME")?);
            let candidates = [
                home.join("Library/Caches/ace-music/models/ace-music-v1-flash"),
                home.join(".cache/ace-music/models/ace-music-v1-flash"),
                home.join("models/ACE-Music-V1-Flash"),
            ];
            candidates
                .into_iter()
                .find(|p| p.join("config.json").is_file())
        }) else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::music::AceMusicLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
            ace_music_rs_core::WeightPrecision::Int4,
            ace_music_rs_core::LoopDepth::Two,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "ace-music".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Music],
                estimated_bytes: 7_200 * 1024 * 1024,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand ACE-Music-V1-Flash music generation model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["music".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 6. LTX-2.5 Audio-Video Generation plugin
// ---------------------------------------------------------------------------

#[cfg(all(feature = "video", target_os = "macos", not(feature = "cuda")))]
#[derive(Debug)]
struct LtxPlugin {
    backend: Arc<tensa_metal::MetalContext>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

#[cfg(all(feature = "video", target_os = "macos", not(feature = "cuda")))]
impl CapabilityPlugin for LtxPlugin {
    fn name(&self) -> &'static str {
        "ltx"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            let dir = ltx_pipeline::default_models_dir();
            if dir.join(ltx_pipeline::models::DIT_DISTILLED_REL).is_file() {
                Some(dir)
            } else {
                None
            }
        }) else {
            return Ok(None);
        };
        let loader = Arc::new(tensa_server::video::LtxLoader::new(
            Arc::clone(&self.backend),
            dir.clone(),
            ltx_pipeline::ResidencyPolicy::Auto,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "ltx".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Video],
                estimated_bytes: 22 * GIB,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            "registered on-demand LTX-2.5 audio-video generation model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["video".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}

// ---------------------------------------------------------------------------
// 7. Unlimited-SVG Image-to-SVG Vectorization plugin
// ---------------------------------------------------------------------------

#[cfg(all(feature = "svg", target_os = "macos", not(feature = "cuda")))]
#[derive(Debug)]
struct UnlimitedSvgPlugin {
    backend: Arc<tensa_metal::MetalContext>,
    model_dir: Option<PathBuf>,
    model_id: String,
    precision: String,
}

#[cfg(all(feature = "svg", target_os = "macos", not(feature = "cuda")))]
impl CapabilityPlugin for UnlimitedSvgPlugin {
    fn name(&self) -> &'static str {
        "unlimited-svg"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let Some(dir) = self.model_dir.clone().or_else(|| {
            crate::hub::find_cached_hf_snapshot(unlimited_svg_core::DEFAULT_MODEL_REPO)
        }) else {
            return Ok(None);
        };
        let precision = match self.precision.trim().to_ascii_lowercase().as_str() {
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
            Arc::clone(&self.backend),
            dir.clone(),
            precision,
            18_432,
        ));
        ctx.models.register_model(
            tensa_runtime::ModelDescriptor {
                id: self.model_id.clone(),
                family: "unlimited-svg".to_owned(),
                capabilities: vec![tensa_runtime::ModelCapability::Svg],
                estimated_bytes,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            },
            loader,
        );
        tracing::info!(
            model = %self.model_id,
            dir = %dir.display(),
            precision = precision.as_str(),
            "registered on-demand Unlimited-SVG image-to-SVG model"
        );
        Ok(Some(PluginRegistration {
            registered_models: vec![self.model_id.clone()],
            advertised_capabilities: vec!["svg".to_owned()],
            ..PluginRegistration::default()
        }))
    }
}
