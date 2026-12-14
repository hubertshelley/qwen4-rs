//! On-demand LTX-2.5 Audio-Video generation loader and async `/v1/videos/generations` endpoint
//! backed by [`tensa_runtime::ModelManager`], [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{any::Any, path::PathBuf, sync::Arc};

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use base64::Engine as _;
use ltx_core::{FrameImage, ImageConditioning, QualityPreset};
use ltx_metal_runtime::MetalContext as LtxMetalContext;
use ltx_pipeline::{LtxPipeline, ModelRegistry, ResidencyPolicy};
use serde::Deserialize;
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};

use crate::{
    TensaServerState,
    routes::{api_error, parse_keep_alive_header},
};

/// Resident LTX-2.5 Audio-Video pipeline registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle evicts all cached Gemma/DiT/VAE weights inside `with_autoreleasepool`
/// so unified GPU memory is reclaimed immediately.
#[derive(Debug)]
pub struct LoadedLtx {
    pipeline: Option<Arc<LtxPipeline>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedLtx {
    /// Initializes an [`LtxPipeline`] sharing the daemon's [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if Metal shader compilation fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        policy: ResidencyPolicy,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let ctx = Arc::new(
            LtxMetalContext::from_shared(Arc::clone(&backend)).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: format!("failed to bind shared MetalContext for LTX-2.5: {err}"),
                }
            })?,
        );
        let registry = ModelRegistry::new(model_dir);
        let pipeline =
            LtxPipeline::with_residency_policy(ctx, registry, policy).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: err.to_string(),
                }
            })?;
        Ok(Self {
            pipeline: Some(Arc::new(pipeline)),
            backend,
            model_id,
            memory_bytes: estimated_floor_bytes,
            capabilities: vec![ModelCapability::Video],
        })
    }

    /// Clones the thread-safe [`LtxPipeline`] handle.
    #[must_use]
    pub fn pipeline(&self) -> Option<Arc<LtxPipeline>> {
        self.pipeline.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedLtx {
    fn drop(&mut self) {
        if let Some(pipeline) = self.pipeline.take() {
            self.backend.with_autoreleasepool(|| {
                let _ = pipeline.evict_cache();
                drop(pipeline);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "LTX-2.5 pipeline evicted and reclaimed Metal GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedLtx {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for LTX-2.5 sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct LtxLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    policy: ResidencyPolicy,
}

impl LtxLoader {
    /// Creates a new on-demand LTX-2.5 loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        policy: ResidencyPolicy,
    ) -> Self {
        Self {
            backend,
            model_dir,
            policy,
        }
    }
}

impl ModelLoader for LtxLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedLtx::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.policy,
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` video generation sub-router (`/videos/generations`).
pub fn build_video_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/videos/generations", post(handle_create_video_job))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VideoGenerationApiRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    /// Quality preset: `draft`, `balanced` (default), or `cinema`.
    #[serde(default = "default_balanced")]
    quality: String,
    /// Optional explicit Stage-1 pixel width (multiple of 64; overrides preset).
    #[serde(default, alias = "stage1_width")]
    stage1_width: Option<usize>,
    /// Optional explicit Stage-1 pixel height (multiple of 64; overrides preset).
    #[serde(default, alias = "stage1_height")]
    stage1_height: Option<usize>,
    /// Number of pixel video frames (`8*k + 1`, default `49` -> ~2s at 24 fps).
    #[serde(default = "default_frames", alias = "num_frames")]
    num_frames: usize,
    /// Output frame rate in Hz (default `24.0`).
    #[serde(default = "default_fps", alias = "frame_rate")]
    frame_rate: f32,
    /// Random seed (default `10`).
    #[serde(default = "default_seed")]
    seed: u64,
    /// Optional override for Stage-2 x2 spatial upscale + refinement.
    #[serde(default, alias = "two_stage")]
    two_stage: Option<bool>,
    /// Optional override for fast 2-step Stage-2 refinement schedule.
    #[serde(default, alias = "fast_stage2")]
    fast_stage2: Option<bool>,
    /// Optional override for Gemma text context length (128..=1024, multiple of 128).
    #[serde(default, alias = "text_context_len")]
    text_context_len: Option<usize>,
    /// Generate synchronized 48 kHz stereo audio (default `true`).
    #[serde(default = "default_true", alias = "enable_audio")]
    enable_audio: bool,
    /// Optional first-frame keyframe image (base64 or `data:image/...;base64,...`) for I2V.
    #[serde(default, alias = "first_image")]
    image: Option<String>,
    /// Optional last-frame keyframe image (base64 or data URI) for first-to-last interpolation.
    #[serde(default, alias = "last_image")]
    last_image: Option<String>,
    /// When `true` with `image`, anchors both first and last frames to `image` for a seamless
    /// loop.
    #[serde(default, alias = "loop_image")]
    loop_image: bool,
    /// Conditioning strength in `(0.0, 1.0]` (default `0.95`).
    #[serde(default, alias = "conditioning_strength")]
    conditioning_strength: Option<f32>,
}

/// Maximum allowed base64 image payload size (16 MiB) to bound request memory.
const MAX_IMAGE_BASE64_BYTES: usize = 16 * 1024 * 1024;

fn decode_base64_frame(raw: &str) -> Result<FrameImage, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_IMAGE_BASE64_BYTES {
        return Err(format!(
            "image payload must be non-empty and <= {MAX_IMAGE_BASE64_BYTES} bytes"
        ));
    }
    let b64 = trimmed
        .split_once(";base64,")
        .map_or(trimmed, |(_, rest)| rest);
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("invalid base64 image payload: {e}"))?;
    let dyn_img =
        image::load_from_memory(&bytes).map_err(|e| format!("failed to decode image: {e}"))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    FrameImage::new(w as usize, h as usize, rgb.into_raw()).map_err(|e| e.to_string())
}

fn default_balanced() -> String {
    "balanced".to_owned()
}

const fn default_frames() -> usize {
    49
}

const fn default_fps() -> f32 {
    24.0
}

const fn default_seed() -> u64 {
    10
}

const fn default_true() -> bool {
    true
}

fn resolve_video_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    crate::routes::resolve_model_for_capability(
        state,
        requested,
        ModelCapability::Video,
        "video_model_unavailable",
        "no LTX video model is registered on this tensa daemon; run `tensa pull ltx`, pass \
         `--video-model-dir`, or set `LTX_MODELS_DIR`",
    )
}

/// `POST /v1/videos/generations` — submit an async LTX-2.5 joint audio-video generation job.
async fn handle_create_video_job(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<VideoGenerationApiRequest>,
) -> Response {
    let prompt = req.prompt.trim().to_owned();
    if prompt.is_empty() || prompt.len() > 8192 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "`prompt` must be non-empty and <= 8192 bytes",
        );
    }
    if req.num_frames < 9 || !(req.num_frames - 1).is_multiple_of(8) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_num_frames",
            "`num_frames` must satisfy `8 * k + 1` (e.g. 9, 25, 49, 97, 121)",
        );
    }
    if !(1.0..=60.0).contains(&req.frame_rate) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_frame_rate",
            "`frame_rate` must be within 1.0..=60.0",
        );
    }

    let preset = match req.quality.trim().to_ascii_lowercase().as_str() {
        "draft" => QualityPreset::Draft,
        "cinema" | "high" => QualityPreset::Cinema,
        _ => QualityPreset::Balanced,
    };
    let mut gen_cfg = preset.to_config(req.seed, req.num_frames, req.frame_rate, req.enable_audio);
    if let Some(w) = req.stage1_width {
        if !(128..=1024).contains(&w) || !w.is_multiple_of(64) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_stage1_width",
                "`stage1Width` must be a multiple of 64 within 128..=1024",
            );
        }
        gen_cfg.stage1_width = w;
    }
    if let Some(h) = req.stage1_height {
        if !(128..=1024).contains(&h) || !h.is_multiple_of(64) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_stage1_height",
                "`stage1Height` must be a multiple of 64 within 128..=1024",
            );
        }
        gen_cfg.stage1_height = h;
    }
    if let Some(two_stage) = req.two_stage {
        gen_cfg.two_stage = two_stage;
    }
    if let Some(fast_s2) = req.fast_stage2 {
        gen_cfg.fast_stage2 = fast_s2;
    }
    if let Some(ctx_len) = req.text_context_len {
        if !(128..=1024).contains(&ctx_len) || !ctx_len.is_multiple_of(128) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_text_context_len",
                "`textContextLen` must be a multiple of 128 within 128..=1024",
            );
        }
        gen_cfg.text_context_len = ctx_len;
    }

    if req.image.is_some() || req.last_image.is_some() {
        let strength = req.conditioning_strength.unwrap_or(0.95);
        if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_conditioning_strength",
                "`conditioningStrength` must be within (0.0, 1.0]",
            );
        }
        let first_frame = match req.image.as_deref() {
            Some(raw) => match decode_base64_frame(raw) {
                Ok(f) => Some(f),
                Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_image", msg),
            },
            None => None,
        };
        let last_frame = if req.loop_image {
            first_frame.clone()
        } else {
            match req.last_image.as_deref() {
                Some(raw) => match decode_base64_frame(raw) {
                    Ok(f) => Some(f),
                    Err(msg) => {
                        return api_error(StatusCode::BAD_REQUEST, "invalid_last_image", msg);
                    }
                },
                None => None,
            }
        };
        gen_cfg.conditioning = Some(ImageConditioning {
            first_frame,
            last_frame,
            strength,
        });
    }

    let model_id = match resolve_video_model_id(&state, req.model.as_deref()) {
        Ok(id) => id,
        Err(resp) => return resp,
    };

    let keep_alive = parse_keep_alive_header(&headers);
    let (record, cancel_token) = state.jobs.create(ModelCapability::Video, &model_id);
    let job_id = record.id.clone();
    let title: String = prompt.chars().take(120).collect();

    let bg_state = state.clone();
    let bg_job_id = job_id.clone();
    let bg_model_id = model_id.clone();

    tokio::spawn(async move {
        if cancel_token.is_cancelled() {
            return;
        }
        let _ = bg_state.jobs.update_progress_with_meta(
            &bg_job_id,
            JobState::LoadingModel,
            0.02,
            format!("loading {bg_model_id}"),
            Some(serde_json::json!({
                "stageKey": "loading",
                "message": format!("Loading {bg_model_id}..."),
                "stage1Width": gen_cfg.stage1_width,
                "stage1Height": gen_cfg.stage1_height,
                "twoStage": gen_cfg.two_stage,
                "fastStage2": gen_cfg.fast_stage2,
                "textContextLen": gen_cfg.text_context_len,
                "numFrames": gen_cfg.num_frames,
                "frameRate": gen_cfg.frame_rate,
                "seed": gen_cfg.seed,
                "enableAudio": gen_cfg.enable_audio,
            })),
        );
        let opts = AcquireOptions {
            keep_alive,
            ..AcquireOptions::default()
        };
        let lease = match bg_state.models.acquire(&bg_model_id, opts).await {
            Ok(l) => l,
            Err(err) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                return;
            }
        };
        if cancel_token.is_cancelled() {
            drop(lease);
            return;
        }
        let Some(pipeline) = lease
            .downcast_ref::<LoadedLtx>()
            .and_then(LoadedLtx::pipeline)
        else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` is not an LTX-2.5 video pipeline"),
            );
            return;
        };

        let tmp_dir = match tempfile::Builder::new().prefix("tensa-ltx-").tempdir() {
            Ok(d) => d,
            Err(err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("tempdir creation failed: {err}"));
                return;
            }
        };
        let out_mp4 = tmp_dir.path().join("output.mp4");
        let out_mp4_bg = out_mp4.clone();
        let jobs_handle = bg_state.jobs.clone();
        let progress_job_id = bg_job_id.clone();
        let prompt_for_bg = prompt.clone();
        let cfg_for_bg = gen_cfg.clone();

        let run_res = tokio::task::spawn_blocking(move || {
            pipeline.generate(&prompt_for_bg, &cfg_for_bg, &out_mp4_bg, |ev| {
                let frac = (ev.progress_pct / 100.0).clamp(0.03, 0.99);
                let _ = jobs_handle.update_progress_with_meta(
                    &progress_job_id,
                    JobState::Running,
                    frac,
                    format!("{}: {}", ev.stage, ev.message),
                    Some(serde_json::json!({
                        "stageKey": ev.stage,
                        "step": ev.step,
                        "totalSteps": ev.total_steps,
                        "progressPct": ev.progress_pct,
                        "message": ev.message,
                        "gpuAllocatedMib": ev.gpu_allocated_mib,
                        "elapsedSecs": ev.elapsed_secs,
                    })),
                );
            })
        })
        .await;

        drop(lease);
        if cancel_token.is_cancelled() {
            return;
        }

        match run_res {
            Ok(Ok(gen_meta)) => match tokio::fs::read(&out_mp4).await {
                Ok(mp4_bytes) => {
                    let video_meta = serde_json::json!({
                        "prompt": prompt,
                        "width": gen_meta.width,
                        "height": gen_meta.height,
                        "numFrames": gen_meta.num_frames,
                        "frameRate": gen_meta.frame_rate,
                        "seed": gen_meta.seed,
                        "twoStage": gen_cfg.two_stage,
                        "fastStage2": gen_cfg.fast_stage2,
                        "textContextLen": gen_cfg.text_context_len,
                        "enableAudio": gen_meta.enable_audio,
                        "generationSecs": gen_meta.generation_secs,
                        "deviceName": gen_meta.device_name,
                        "metal4Nax": gen_meta.metal4_nax,
                    });
                    match bg_state
                        .artifacts
                        .put_bytes_with_metadata(
                            ModelCapability::Video,
                            &bg_model_id,
                            "video/mp4",
                            "mp4",
                            &title,
                            &mp4_bytes,
                            Some(video_meta.clone()),
                        )
                        .await
                    {
                        Ok(meta) => {
                            let _ = bg_state.jobs.complete_with_meta(
                                &bg_job_id,
                                Some(meta.id),
                                Some(serde_json::json!({ "result": video_meta })),
                            );
                        }
                        Err(err) => {
                            let _ = bg_state
                                .jobs
                                .fail(&bg_job_id, format!("failed to persist MP4 artifact: {err}"));
                        }
                    }
                }
                Err(err) => {
                    let _ = bg_state
                        .jobs
                        .fail(&bg_job_id, format!("failed reading output MP4: {err}"));
                }
            },
            Ok(Err(err)) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
            }
            Err(join_err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("video worker panicked: {join_err}"));
            }
        }
    });

    (StatusCode::ACCEPTED, Json(record)).into_response()
}
