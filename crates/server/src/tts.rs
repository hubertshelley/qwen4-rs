//! On-demand VoxCPM2 TTS loader and OpenAI-compatible HTTP endpoints (`/v1/audio/speech`,
//! `/v1/audio/voices`) backed by [`tensa_runtime::ModelManager`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use axum::{
    Json, Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use futures_util::StreamExt as _;
use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use tokio::sync::{mpsc, oneshot};
use voxcpm_rs_core::{
    BUILTIN_PRESETS, GenerationStats, SaveVoiceInput, StreamEvent, SynthesisRequest, VoiceName,
    VoicePrompt, VoiceStore, VoxCpm2Model,
    audio::encode_wav_pcm16_bytes,
    model::{MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES},
    presets::find_preset,
};

use crate::{
    TensaServerState,
    routes::{api_error, error_response, parse_keep_alive_header},
};

/// Maximum single base64 voice prompt payload (20 MiB raw audio).
const MAX_VOICE_PROMPT_BYTES: usize = 20 * 1024 * 1024;

/// Commands handled by the dedicated `voxcpm-tts-gpu` OS worker thread.
enum TtsCommand {
    Synthesize {
        request: Box<SynthesisRequest>,
        reply: oneshot::Sender<Result<(Vec<f32>, GenerationStats), String>>,
    },
    SynthesizeStream {
        request: Box<SynthesisRequest>,
        stream_tx: mpsc::Sender<StreamEvent>,
    },
    Shutdown,
}

/// Cloneable async handle to an active VoxCPM2 GPU worker thread.
#[derive(Debug, Clone)]
pub struct TtsActorHandle {
    tx: mpsc::Sender<TtsCommand>,
    sample_rate: u32,
    model_id: String,
}

impl TtsActorHandle {
    /// Output PCM sample rate in Hz (48 000 for VoxCPM2).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Model identifier reported by this worker.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Synthesizes full mono `f32` PCM samples on the GPU worker thread.
    pub async fn synthesize(
        &self,
        request: SynthesisRequest,
    ) -> Result<(Vec<f32>, GenerationStats), String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(TtsCommand::Synthesize {
                request: Box::new(request),
                reply: tx,
            })
            .await
            .map_err(|_| "TTS GPU worker stopped".to_owned())?;
        rx.await
            .map_err(|_| "TTS GPU worker dropped reply".to_owned())?
    }

    /// Starts streaming chunked synthesis on the GPU worker thread.
    pub async fn synthesize_stream(
        &self,
        request: SynthesisRequest,
    ) -> Result<mpsc::Receiver<StreamEvent>, String> {
        let (stream_tx, stream_rx) = mpsc::channel(8);
        self.tx
            .send(TtsCommand::SynthesizeStream {
                request: Box::new(request),
                stream_tx,
            })
            .await
            .map_err(|_| "TTS GPU worker stopped".to_owned())?;
        Ok(stream_rx)
    }
}

/// Resident VoxCPM2 synthesis engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle signals explicit shutdown, joins the dedicated `voxcpm-tts-gpu` thread,
/// and reclaims all Metal buffers and residency sets inside `with_autoreleasepool`.
#[derive(Debug)]
pub struct LoadedVoxCpm {
    handle: TtsActorHandle,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedVoxCpm {
    /// Spawns a dedicated `voxcpm-tts-gpu` OS thread that loads `model_spec` onto `backend`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if loading or thread spawn fails.
    pub fn spawn_on(
        backend: Arc<tensa_metal::MetalContext>,
        model_id: String,
        model_spec: String,
        lora_path: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let (tx, mut rx) = mpsc::channel::<TtsCommand>(16);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(u64, u32), String>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);

        let join = thread::Builder::new()
            .name("voxcpm-tts-gpu".to_owned())
            .spawn(move || {
                let model =
                    match VoxCpm2Model::from_pretrained_on(Arc::clone(&backend), &model_spec) {
                        Ok(mut m) => {
                            if let Some(ref lora) = lora_path
                                && let Err(err) = m.load_lora(lora)
                            {
                                backend.with_autoreleasepool(|| drop(m));
                                let _ = ready_tx.send(Err(format!("failed to load LoRA: {err}")));
                                return;
                            }
                            let mem = m.residency_bytes().max(estimated_floor_bytes);
                            let sr = m.sample_rate();
                            if ready_tx.send(Ok((mem, sr))).is_err() {
                                backend.with_autoreleasepool(|| drop(m));
                                return;
                            }
                            m
                        }
                        Err(err) => {
                            let _ = ready_tx.send(Err(err.to_string()));
                            return;
                        }
                    };

                while !shutdown_bg.load(Ordering::Acquire) {
                    let Some(cmd) = rx.blocking_recv() else {
                        break;
                    };
                    match cmd {
                        TtsCommand::Shutdown => break,
                        TtsCommand::Synthesize { request, reply } => {
                            let res = model.synthesize(&request).map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        TtsCommand::SynthesizeStream { request, stream_tx } => {
                            let res = model.synthesize_streaming(&request, |chunk| {
                                if shutdown_bg.load(Ordering::Acquire) {
                                    return false;
                                }
                                stream_tx.blocking_send(StreamEvent::Chunk(chunk)).is_ok()
                            });
                            match res {
                                Ok(stats) => {
                                    let _ = stream_tx.blocking_send(StreamEvent::Done(stats));
                                }
                                Err(err) => {
                                    let _ = stream_tx.blocking_send(StreamEvent::Error(err));
                                }
                            }
                        }
                    }
                }

                backend.with_autoreleasepool(|| {
                    drop(model);
                });
                tracing::info!(
                    allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                    "voxcpm-tts-gpu actor shut down cleanly and reclaimed GPU memory"
                );
            })
            .map_err(|err| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to spawn voxcpm-tts-gpu thread: {err}"),
            })?;

        let (memory_bytes, sample_rate) = ready_rx
            .blocking_recv()
            .map_err(|_| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: "voxcpm-tts-gpu thread exited before readiness".to_owned(),
            })?
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;

        Ok(Self {
            handle: TtsActorHandle {
                tx,
                sample_rate,
                model_id,
            },
            shutdown,
            join: Some(join),
            memory_bytes,
            capabilities: vec![ModelCapability::Tts],
        })
    }

    /// Clones the async [`TtsActorHandle`].
    #[must_use]
    pub fn handle(&self) -> TtsActorHandle {
        self.handle.clone()
    }
}

impl Drop for LoadedVoxCpm {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self.handle.tx.try_send(TtsCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl LoadedModel for LoadedVoxCpm {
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

/// On-demand [`ModelLoader`] for VoxCPM2 sharing a single [`tensa_metal::MetalContext`].
#[derive(Debug)]
pub struct VoxCpmLoader {
    backend: Arc<tensa_metal::MetalContext>,
    model_spec: String,
    lora_path: Option<PathBuf>,
}

impl VoxCpmLoader {
    /// Creates a new on-demand VoxCPM2 loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa_metal::MetalContext>,
        model_spec: String,
        lora_path: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_spec,
            lora_path,
        }
    }
}

impl ModelLoader for VoxCpmLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let spec = desc
            .source_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| self.model_spec.clone());
        let loaded = LoadedVoxCpm::spawn_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            spec,
            self.lora_path.clone(),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` TTS sub-router (`/audio/speech`, `/audio/voices`, `/audio/voices/{name}`).
pub fn build_tts_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/audio/speech", post(handle_audio_speech))
        .route(
            "/audio/voices",
            get(handle_list_voices).post(handle_save_voice),
        )
        .route("/audio/voices/{name}", delete(handle_delete_voice))
        .with_state(state)
}

fn resolve_tts_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    let snapshots = state.models.list_models();
    if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty())
        && snapshots.iter().any(|m| {
            m.descriptor.id == req && m.descriptor.capabilities.contains(&ModelCapability::Tts)
        })
    {
        return Ok(req.to_owned());
    }
    snapshots
        .into_iter()
        .find(|m| m.descriptor.capabilities.contains(&ModelCapability::Tts))
        .map(|m| m.descriptor.id)
        .ok_or_else(|| {
            api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "tts_model_unavailable",
                "no TTS model is registered on this tensa daemon; run `tensa pull voxcpm` and \
                 restart `tensa serve`",
            )
        })
}

async fn acquire_tts_lease(
    state: &TensaServerState,
    headers: &HeaderMap,
    requested_model: Option<&str>,
) -> Result<(String, tensa_runtime::ModelLease), Response> {
    let model_id = resolve_tts_model_id(state, requested_model)?;
    let opts = AcquireOptions {
        keep_alive: parse_keep_alive_header(headers),
        ..AcquireOptions::default()
    };
    let lease = state
        .models
        .acquire(&model_id, opts)
        .await
        .map_err(error_response)?;
    Ok((model_id, lease))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpeechRequest {
    #[serde(default)]
    model: Option<String>,
    /// Text to synthesize (OpenAI `input` or alias `text`).
    #[serde(alias = "text")]
    input: String,
    /// Built-in preset ID or saved voice library name.
    #[serde(default)]
    voice: Option<String>,
    /// Output format: `wav` (default) or `pcm` (48 kHz mono signed 16-bit LE).
    #[serde(default = "default_wav", alias = "response_format")]
    response_format: String,
    /// Playback speed multiplier (`0.5..=2.0`, default `1.0`).
    #[serde(default = "default_speed")]
    speed: f32,
    /// Pitch shift in semitones (`-6.0..=+6.0`, default `0.0`).
    #[serde(default, alias = "pitch_semitones")]
    pitch_semitones: f32,
    /// Preserve pitch when `speed != 1.0` (default `true`).
    #[serde(default = "default_true", alias = "preserve_pitch")]
    preserve_pitch: bool,
    /// Optional natural-language style / voice-design instruction.
    #[serde(default)]
    instruct: Option<String>,
    /// Optional CFM guidance scale (`0.5..=6.0`, default `2.0`).
    #[serde(default, alias = "cfg_value")]
    cfg_value: Option<f32>,
    /// Optional CFM ODE steps (`1..=50`, default `10`).
    #[serde(default, alias = "inference_timesteps")]
    inference_timesteps: Option<usize>,
    /// Optional base64-encoded WAV reference voice for zero-shot cloning.
    #[serde(default, alias = "ref_audio_base64")]
    ref_audio_base64: Option<String>,
    /// Optional base64-encoded WAV prompt audio for continuation ("Ultimate Cloning").
    #[serde(default, alias = "prompt_audio_base64")]
    prompt_audio_base64: Option<String>,
    /// Verbatim transcript corresponding to `prompt_audio_base64`.
    #[serde(default, alias = "prompt_text")]
    prompt_text: Option<String>,
    /// Stream raw 48 kHz mono s16le PCM chunks as they are generated.
    #[serde(default)]
    stream: bool,
    /// Save synthesized WAV to `ArtifactStore` history (defaults to `true` for non-streaming WAV).
    #[serde(default, alias = "save_artifact")]
    save_artifact: Option<bool>,
    /// Optional 8-class emotion vector for IndexTTS-2.5
    /// (`[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`).
    #[serde(default, alias = "emo_vec", alias = "emo_vector")]
    emo_vector: Option<[f32; 8]>,
    /// Optional emotion blending multiplier for IndexTTS-2.5 (`0.0..=2.0`, default `1.0`).
    #[serde(default, alias = "emo_alpha")]
    emo_alpha: Option<f32>,
    /// Optional base64-encoded emotion reference audio for IndexTTS-2.5.
    #[serde(default, alias = "emo_audio_base64")]
    emo_audio_base64: Option<String>,
    /// Optional GPT sampling temperature for IndexTTS-2.5 (`0.05..=2.0`).
    #[serde(default)]
    temperature: Option<f32>,
    /// Optional GPT top-k for IndexTTS-2.5 (`0..=8194`, default `3`).
    #[serde(default, alias = "top_k")]
    top_k: Option<u32>,
    /// Optional explicit language hint (`"zh"` or `"en"`).
    #[serde(default)]
    language: Option<String>,
}

fn default_wav() -> String {
    "wav".to_owned()
}

const fn default_speed() -> f32 {
    1.0
}

const fn default_true() -> bool {
    true
}

fn decode_optional_audio_b64(raw: Option<&str>) -> Result<Option<Vec<u8>>, Response> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let bytes = BASE64.decode(s).map_err(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_base64",
            "audio base64 field is malformed",
        )
    })?;
    if bytes.len() > MAX_VOICE_PROMPT_BYTES {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            "voice prompt audio exceeds 20 MiB limit",
        ));
    }
    Ok(Some(bytes))
}

fn f32_pcm_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let i16_val = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&i16_val.to_le_bytes());
    }
    out
}

/// `POST /v1/audio/speech` — OpenAI-compatible TTS + voice cloning endpoint.
async fn handle_audio_speech(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let text = req.input.trim();
    if text.is_empty() || text.len() > MAX_TEXT_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_input",
            format!("`input` must be non-empty and <= {MAX_TEXT_BYTES} bytes"),
        );
    }
    if let Some(ref inst) = req.instruct
        && inst.len() > MAX_INSTRUCT_BYTES
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_instruct",
            format!("`instruct` exceeds {MAX_INSTRUCT_BYTES} bytes"),
        );
    }
    if !(0.5..=2.0).contains(&req.speed) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_speed",
            "`speed` must be in 0.5..=2.0",
        );
    }
    if !(-6.0..=6.0).contains(&req.pitch_semitones) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_pitch",
            "`pitch_semitones` must be in -6.0..=6.0",
        );
    }

    let ref_wav = match decode_optional_audio_b64(req.ref_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let prompt_wav = match decode_optional_audio_b64(req.prompt_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let emo_wav = match decode_optional_audio_b64(req.emo_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    let (model_id, lease) = match acquire_tts_lease(&state, &headers, req.model.as_deref()).await {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };

    #[cfg(feature = "indextts")]
    if let Some(loaded_itts) = lease.downcast_ref::<crate::indextts::LoadedIndexTts>() {
        let engine = loaded_itts.engine();
        let format = req.response_format.trim().to_ascii_lowercase();
        let outcome = match crate::indextts::synthesize_indextts(
            &engine,
            crate::indextts::IndexTtsSynthParams {
                text,
                voice: req.voice.as_deref(),
                ref_wav: ref_wav.as_deref(),
                emo_wav: emo_wav.as_deref(),
                emo_vector: req.emo_vector,
                emo_alpha: req.emo_alpha,
                speed: req.speed,
                temperature: req.temperature,
                top_k: req.top_k,
                language: req.language.as_deref(),
                format: &format,
            },
        )
        .await
        {
            Ok(out) => out,
            Err(err) => return api_error(StatusCode::BAD_REQUEST, "tts_failed", err),
        };
        drop(lease);

        let artifact_id = if outcome.ext == "wav" && req.save_artifact.unwrap_or(true) {
            let preview: String = text.chars().take(120).collect();
            state
                .artifacts
                .put_bytes(
                    ModelCapability::Tts,
                    &model_id,
                    outcome.content_type,
                    outcome.ext,
                    &preview,
                    &outcome.payload,
                )
                .await
                .ok()
                .map(|meta| meta.id)
        } else {
            None
        };

        let mut resp = (
            [(header::CONTENT_TYPE, outcome.content_type)],
            outcome.payload,
        )
            .into_response();
        if let Ok(sr) = HeaderValue::from_str(&outcome.sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        if let Ok(dur) = HeaderValue::from_str(&outcome.duration_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-duration-ms", dur);
        }
        if let Ok(elapsed) = HeaderValue::from_str(&outcome.elapsed_ms.to_string()) {
            resp.headers_mut().insert("x-tensa-elapsed-ms", elapsed);
        }
        if let Some(id) = artifact_id
            && let Ok(val) = HeaderValue::from_str(&id)
        {
            resp.headers_mut().insert("x-tensa-artifact-id", val);
        }
        return resp;
    }

    let _ = emo_wav;
    let Some(loaded_vox) = lease.downcast_ref::<LoadedVoxCpm>() else {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "wrong_model_type",
            format!("model `{model_id}` is not a supported TTS engine"),
        );
    };
    let handle = loaded_vox.handle();

    let mut resolved_instruct = req.instruct.clone();
    let mut voice_prompt = match VoicePrompt::from_wav_bytes(
        ref_wav.as_deref(),
        prompt_wav.as_deref(),
        req.prompt_text.clone(),
        true,
    ) {
        Ok(vp) => vp,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_audio",
                err.to_string(),
            );
        }
    };

    // Resolve named voice (built-in preset or saved VoiceStore profile) when no inline WAV was
    // supplied.
    if voice_prompt.is_none()
        && let Some(voice_id) = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
    {
        if let Some(preset) = find_preset(voice_id) {
            if resolved_instruct.is_none() {
                resolved_instruct = Some(preset.instruct.to_owned());
            }
        } else if let Ok(vname) = VoiceName::parse(voice_id) {
            let store = VoiceStore::open(VoiceStore::default_dir());
            if let Ok(store) = store
                && let Ok((vp, default_inst)) = store.load_for_synthesis(&vname)
            {
                voice_prompt = vp;
                if resolved_instruct.is_none() {
                    resolved_instruct = default_inst;
                }
            }
        }
    }

    let mut synth = SynthesisRequest::builder()
        .text(text.to_owned())
        .speed(req.speed)
        .preserve_pitch(req.preserve_pitch)
        .pitch_semitones(req.pitch_semitones)
        .cfg_value(req.cfg_value.unwrap_or(2.0).clamp(0.5, 6.0))
        .inference_timesteps(req.inference_timesteps.unwrap_or(10).clamp(1, 50))
        .build();
    synth.instruct = resolved_instruct;
    synth.voice_prompt = voice_prompt;

    let sample_rate = handle.sample_rate();

    if req.stream {
        let stream_rx = match handle.synthesize_stream(synth).await {
            Ok(rx) => rx,
            Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err),
        };
        let byte_stream = futures_util::stream::unfold(
            (stream_rx, Some(lease)),
            |(mut rx, lease_guard)| async move {
                match rx.recv().await {
                    Some(StreamEvent::Chunk(chunk)) => {
                        let bytes = f32_pcm_to_s16le(&chunk.samples);
                        Some((Ok::<_, std::io::Error>(bytes), (rx, lease_guard)))
                    }
                    Some(StreamEvent::Done(_) | StreamEvent::Error(_)) | None => {
                        drop(lease_guard);
                        None
                    }
                }
            },
        )
        .boxed();

        let mut resp = Response::new(Body::from_stream(byte_stream));
        resp.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/pcm"));
        if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
            resp.headers_mut().insert("x-audio-sample-rate", sr);
        }
        return resp;
    }

    let (samples, stats) = match handle.synthesize(synth).await {
        Ok(res) => res,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "tts_failed", err),
    };
    drop(lease);

    let format = req.response_format.trim().to_ascii_lowercase();
    let (content_type, payload, ext) = if format == "pcm" {
        ("audio/pcm", f32_pcm_to_s16le(&samples), "pcm")
    } else {
        match encode_wav_pcm16_bytes(&samples, sample_rate) {
            Ok(wav) => ("audio/wav", wav, "wav"),
            Err(err) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "wav_encode_failed",
                    err.to_string(),
                );
            }
        }
    };

    let artifact_id = if ext == "wav" && req.save_artifact.unwrap_or(true) {
        let preview: String = text.chars().take(120).collect();
        state
            .artifacts
            .put_bytes(
                ModelCapability::Tts,
                handle.model_id(),
                content_type,
                ext,
                &preview,
                &payload,
            )
            .await
            .ok()
            .map(|meta| meta.id)
    } else {
        None
    };

    let mut resp = ([(header::CONTENT_TYPE, content_type)], payload).into_response();
    if let Ok(sr) = HeaderValue::from_str(&sample_rate.to_string()) {
        resp.headers_mut().insert("x-audio-sample-rate", sr);
    }
    if let Ok(dur) = HeaderValue::from_str(&format!("{:.0}", stats.audio_duration_secs * 1000.0)) {
        resp.headers_mut().insert("x-tensa-duration-ms", dur);
    }
    if let Some(id) = artifact_id
        && let Ok(val) = HeaderValue::from_str(&id)
    {
        resp.headers_mut().insert("x-tensa-artifact-id", val);
    }
    resp
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PresetVoiceDto {
    id: &'static str,
    label: &'static str,
    label_zh: &'static str,
    category: &'static str,
    category_zh: &'static str,
    instruct: &'static str,
    sample_text: &'static str,
    sample_text_zh: &'static str,
}

/// `GET /v1/audio/voices` — list built-in presets and saved cloned voice profiles.
async fn handle_list_voices() -> impl IntoResponse {
    let presets: Vec<PresetVoiceDto> = BUILTIN_PRESETS
        .iter()
        .map(|p| PresetVoiceDto {
            id: p.id,
            label: p.label,
            label_zh: p.label_zh,
            category: p.category,
            category_zh: p.category_zh,
            instruct: p.instruct,
            sample_text: p.sample_text,
            sample_text_zh: p.sample_text_zh,
        })
        .collect();
    let saved = VoiceStore::open(VoiceStore::default_dir())
        .and_then(|store| store.list())
        .unwrap_or_default();
    #[cfg(feature = "indextts")]
    let indextts_voices = crate::indextts::list_indextts_voices().await;
    #[cfg(not(feature = "indextts"))]
    let indextts_voices: Vec<serde_json::Value> = Vec::new();
    Json(serde_json::json!({
        "presets": presets,
        "voices": saved,
        "indexttsVoices": indextts_voices,
    }))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveVoiceRequest {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    instruct: Option<String>,
    #[serde(default, alias = "ref_audio_base64")]
    ref_audio_base64: Option<String>,
    #[serde(default, alias = "prompt_audio_base64")]
    prompt_audio_base64: Option<String>,
    #[serde(default, alias = "prompt_text")]
    prompt_text: Option<String>,
    #[serde(default = "default_true", alias = "trim_silence_vad")]
    trim_silence_vad: bool,
}

/// `POST /v1/audio/voices` — save a reusable cloned voice profile into `VoiceStore`.
async fn handle_save_voice(Json(req): Json<SaveVoiceRequest>) -> Response {
    let name = match VoiceName::parse(&req.name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    let ref_wav_bytes = match decode_optional_audio_b64(req.ref_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let prompt_wav_bytes = match decode_optional_audio_b64(req.prompt_audio_base64.as_deref()) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let store = match VoiceStore::open(VoiceStore::default_dir()) {
        Ok(s) => s,
        Err(err) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "voice_store_error",
                err.to_string(),
            );
        }
    };
    match store.save(SaveVoiceInput {
        name,
        description: req.description,
        instruct: req.instruct,
        ref_wav_bytes,
        prompt_wav_bytes,
        prompt_text: req.prompt_text,
        trim_silence_vad: req.trim_silence_vad,
    }) {
        Ok(meta) => (StatusCode::CREATED, Json(meta)).into_response(),
        Err(err) => api_error(
            StatusCode::BAD_REQUEST,
            "voice_save_failed",
            err.to_string(),
        ),
    }
}

/// `DELETE /v1/audio/voices/{name}` — delete a saved voice profile.
async fn handle_delete_voice(AxumPath(raw_name): AxumPath<String>) -> Response {
    let name = match VoiceName::parse(&raw_name) {
        Ok(n) => n,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_voice_name",
                err.to_string(),
            );
        }
    };
    let store = match VoiceStore::open(VoiceStore::default_dir()) {
        Ok(s) => s,
        Err(err) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "voice_store_error",
                err.to_string(),
            );
        }
    };
    match store.delete(&name) {
        Ok(()) => {
            Json(serde_json::json!({ "deleted": true, "name": name.as_str() })).into_response()
        }
        Err(err) => api_error(StatusCode::NOT_FOUND, "voice_not_found", err.to_string()),
    }
}
