//! On-demand ACE-Music-V1-Flash loader and unified async music generation endpoints
//! (`/v1/music/generations`, `/v1/music/presets`) backed by [`tensa_runtime::ModelManager`],
//! [`tensa_runtime::JobManager`], and [`tensa_runtime::ArtifactStore`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{any::Any, path::PathBuf, sync::Arc};

use ace_music_metal_runtime::MetalContext as AceMetalContext;
use ace_music_pipeline::{GenerationBackend, MetalMusicEngine, SessionEvent};
use ace_music_rs_core::{
    BUILTIN_PRESETS, Bpm, Caption, DurationSecs, ExecutionMode, GenerationRequest, LoopDepth,
    Lyrics, ModelManifest, PresetItem, Seed, WeightPrecision, find_preset,
};
use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};

use crate::{
    TensaServerState,
    routes::{api_error, error_response, parse_keep_alive_header},
};

/// Resident ACE-Music-V1-Flash engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle releases all Metal weight buffers and residency sets inside
/// `with_autoreleasepool` so GPU memory is reclaimed immediately upon unload.
#[derive(Debug)]
pub struct LoadedAceMusic {
    engine: Option<Arc<MetalMusicEngine>>,
    backend: Arc<tensa_metal::MetalContext>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedAceMusic {
    /// Loads ACE-Music-V1-Flash from `model_dir` onto the shared daemon
    /// [`tensa_metal::MetalContext`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if manifest discovery or Metal loading fails.
    pub fn load_on(
        backend: Arc<tensa_metal::MetalContext>,
        model_id: String,
        model_dir: PathBuf,
        precision: WeightPrecision,
        loop_depth: LoopDepth,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let before = backend.current_allocated_bytes() as u64;
        let manifest = ModelManifest::load(&model_dir, precision, loop_depth).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to load ACE-Music manifest: {err}"),
            }
        })?;
        let ctx = Arc::new(
            AceMetalContext::from_shared(Arc::clone(&backend)).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: format!("failed to bind shared MetalContext for ACE-Music: {err}"),
                }
            })?,
        );
        let engine = MetalMusicEngine::load(ctx, manifest, false).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: err.to_string(),
            }
        })?;
        let after = backend.current_allocated_bytes() as u64;
        let memory_bytes = after.saturating_sub(before).max(estimated_floor_bytes);
        Ok(Self {
            engine: Some(Arc::new(engine)),
            backend,
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Music],
        })
    }

    /// Clones the thread-safe [`MetalMusicEngine`] handle.
    #[must_use]
    pub fn engine(&self) -> Option<Arc<MetalMusicEngine>> {
        self.engine.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedAceMusic {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            self.backend.with_autoreleasepool(|| {
                drop(engine);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "ACE-Music engine dropped and reclaimed Metal GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedAceMusic {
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

/// On-demand [`ModelLoader`] for ACE-Music-V1-Flash sharing a single [`tensa_metal::MetalContext`].
#[derive(Debug)]
pub struct AceMusicLoader {
    backend: Arc<tensa_metal::MetalContext>,
    model_dir: PathBuf,
    precision: WeightPrecision,
    loop_depth: LoopDepth,
}

impl AceMusicLoader {
    /// Creates a new on-demand ACE-Music loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa_metal::MetalContext>,
        model_dir: PathBuf,
        precision: WeightPrecision,
        loop_depth: LoopDepth,
    ) -> Self {
        Self {
            backend,
            model_dir,
            precision,
            loop_depth,
        }
    }
}

impl ModelLoader for AceMusicLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedAceMusic::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.precision,
            self.loop_depth,
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` music generation sub-router (`/music/generations`, `/music/presets`).
pub fn build_music_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/music/generations", post(handle_create_music_job))
        .route("/music/presets", get(handle_list_music_presets))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MusicGenerationApiRequest {
    #[serde(default)]
    model: Option<String>,
    /// Musical style prompt / caption (alias `caption`).
    #[serde(default, alias = "caption")]
    prompt: Option<String>,
    /// Optional built-in preset ID (e.g. `motif-tech`, `lofi-chill`).
    #[serde(default)]
    preset: Option<String>,
    /// Optional lyrics (empty produces instrumental music).
    #[serde(default)]
    lyrics: Option<String>,
    /// Optional target duration in seconds (`1..=600`).
    #[serde(default, alias = "duration_secs")]
    duration_secs: Option<u16>,
    /// Optional tempo in BPM (`20..=300`).
    #[serde(default)]
    bpm: Option<u16>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    seed: Option<u64>,
    /// Optional scheduling mode (`streamed`, `wholeSong`, `staged`).
    #[serde(default)]
    mode: Option<ExecutionMode>,
    /// Optional ABC symbolic score stage toggle.
    #[serde(default, alias = "use_abc")]
    use_abc: bool,
}

fn resolve_music_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    let snapshots = state.models.list_models();
    if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty())
        && snapshots.iter().any(|m| {
            m.descriptor.id == req && m.descriptor.capabilities.contains(&ModelCapability::Music)
        })
    {
        return Ok(req.to_owned());
    }
    snapshots
        .into_iter()
        .find(|m| m.descriptor.capabilities.contains(&ModelCapability::Music))
        .map(|m| m.descriptor.id)
        .ok_or_else(|| {
            api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "music_model_unavailable",
                "no music model is registered on this tensa daemon; pass `--music-model-dir` or \
                 set `ACEMUSIC_MODELS_DIR`",
            )
        })
}

/// `GET /v1/music/presets` — list built-in ACE-Music style presets.
async fn handle_list_music_presets() -> impl IntoResponse {
    let presets: Vec<PresetItem> = BUILTIN_PRESETS.iter().map(PresetItem::from).collect();
    Json(serde_json::json!({ "presets": presets }))
}

/// `POST /v1/music/generations` — submit an async music generation job (`202 Accepted`).
///
/// Clients monitor progress via `GET /v1/jobs/{id}` or `GET /v1/jobs/{id}/events` (SSE), cancel
/// via `POST /v1/jobs/{id}/cancel`, and download the mastered 24-bit 48 kHz WAV via
/// `GET /v1/artifacts/{artifactId}`.
async fn handle_create_music_job(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<MusicGenerationApiRequest>,
) -> Response {
    let model_id = match resolve_music_model_id(&state, req.model.as_deref()) {
        Ok(id) => id,
        Err(resp) => return resp,
    };

    let preset = req
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(find_preset);
    if req.preset.as_deref().is_some_and(|s| !s.trim().is_empty()) && preset.is_none() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "unknown_preset",
            format!(
                "unknown music preset `{}`",
                req.preset.as_deref().unwrap_or("")
            ),
        );
    }

    let raw_caption = req
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| preset.map(|p| p.caption))
        .unwrap_or("");
    if raw_caption.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "provide non-empty `prompt` (or `caption`) or a valid `preset`",
        );
    }

    let caption = match Caption::new(raw_caption.to_owned()) {
        Ok(c) => c,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_prompt", err.to_string()),
    };
    let lyrics = match Lyrics::new(req.lyrics.unwrap_or_default()) {
        Ok(l) => l,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_lyrics", err.to_string()),
    };
    let duration = match req
        .duration_secs
        .or_else(|| preset.map(|p| p.default_duration_secs))
    {
        Some(secs) => match DurationSecs::new(secs) {
            Ok(d) => Some(d),
            Err(err) => {
                return api_error(StatusCode::BAD_REQUEST, "invalid_duration", err.to_string());
            }
        },
        None => None,
    };
    let bpm = match req.bpm.or_else(|| preset.map(|p| p.default_bpm)) {
        Some(val) => match Bpm::new(val) {
            Ok(b) => Some(b),
            Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_bpm", err.to_string()),
        },
        None => None,
    };

    let gen_req = GenerationRequest::builder()
        .caption(caption)
        .lyrics(lyrics)
        .duration(duration)
        .bpm(bpm)
        .use_abc(req.use_abc)
        .seed(req.seed.map(Seed))
        .mode(req.mode.unwrap_or_default())
        .build();

    let keep_alive = parse_keep_alive_header(&headers);
    let (record, cancel_token) = state.jobs.create(ModelCapability::Music, &model_id);
    let job_id = record.id.clone();
    let title: String = raw_caption.chars().take(120).collect();

    let bg_state = state.clone();
    let bg_job_id = job_id.clone();
    let bg_model_id = model_id.clone();

    tokio::spawn(async move {
        let _ = bg_state.jobs.update_progress(
            &bg_job_id,
            JobState::LoadingModel,
            0.02,
            format!("loading {bg_model_id}"),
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
        let Some(engine) = lease
            .downcast_ref::<LoadedAceMusic>()
            .and_then(LoadedAceMusic::engine)
        else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` is not an ACE-Music engine"),
            );
            return;
        };

        let _ = bg_state
            .jobs
            .update_progress(&bg_job_id, JobState::Running, 0.05, "planning song");

        let jobs_handle = bg_state.jobs.clone();
        let progress_job_id = bg_job_id.clone();
        let cancel_flag = cancel_token.as_atomic();

        let run_res = tokio::task::spawn_blocking(move || {
            let mut on_event = |event: SessionEvent| match event {
                SessionEvent::StageChanged { stage } => {
                    let _ = jobs_handle.update_progress(
                        &progress_job_id,
                        JobState::Running,
                        0.1,
                        format!("stage: {stage}"),
                    );
                }
                SessionEvent::Progress {
                    phase,
                    detail,
                    percent,
                    ..
                } => {
                    let frac = (f32::from(percent) / 100.0).clamp(0.05, 0.98);
                    let _ = jobs_handle.update_progress(
                        &progress_job_id,
                        JobState::Running,
                        frac,
                        format!("{phase}: {detail}"),
                    );
                }
                _ => {}
            };
            engine.generate(&progress_job_id, &gen_req, &cancel_flag, &mut on_event)
        })
        .await;

        drop(lease);

        match run_res {
            Ok(Ok(output)) => {
                match bg_state
                    .artifacts
                    .put_bytes(
                        ModelCapability::Music,
                        &bg_model_id,
                        "audio/wav",
                        "wav",
                        &title,
                        &output.wav_bytes,
                    )
                    .await
                {
                    Ok(meta) => {
                        let _ = bg_state.jobs.complete(&bg_job_id, Some(meta.id));
                    }
                    Err(err) => {
                        let _ = bg_state
                            .jobs
                            .fail(&bg_job_id, format!("failed to persist WAV artifact: {err}"));
                    }
                }
            }
            Ok(Err(ace_music_pipeline::PipelineError::Cancelled)) => {
                let _ = bg_state.jobs.cancel(&bg_job_id);
            }
            Ok(Err(err)) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
            }
            Err(join_err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("music worker panicked: {join_err}"));
            }
        }
    });

    let _ = error_response;
    (StatusCode::ACCEPTED, Json(record)).into_response()
}
