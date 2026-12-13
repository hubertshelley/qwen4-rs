//! On-demand Unlimited-SVG image-to-SVG vectorization loader and async `/v1/svg/vectorize`
//! endpoint backed by [`tensa_runtime::ModelManager`], [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{FromRequest, Multipart, Request, State},
    http::{HeaderMap, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
    routing::post,
};
use base64::Engine as _;
use serde::Deserialize;
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use unlimited_svg::{EngineConfig, SvgEngine};
use unlimited_svg_core::{Precision, StreamEvent, TraceOptions};

use crate::{
    TensaServerState,
    routes::{api_error, parse_keep_alive_header},
};

/// Maximum accepted image payload size for SVG vectorization (32 MiB).
const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;

/// Resident Unlimited-SVG engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle releases the DeepEncoder + 12-layer MoE decoder + KV cache inside
/// `with_autoreleasepool` so Apple Silicon unified GPU memory returns to the OS immediately.
#[derive(Debug)]
pub struct LoadedUnlimitedSvg {
    engine: Option<Arc<Mutex<SvgEngine>>>,
    backend: Arc<tensa_metal::MetalContext>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedUnlimitedSvg {
    /// Loads `baidu/Unlimited-SVG` from `model_dir` onto the shared [`tensa_metal::MetalContext`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if safetensors or Metal initialization fails.
    pub fn load_on(
        backend: Arc<tensa_metal::MetalContext>,
        model_id: String,
        model_dir: PathBuf,
        precision: Precision,
        max_seq_len: usize,
    ) -> RuntimeResult<Self> {
        let cfg = EngineConfig::default()
            .with_model(model_dir.display().to_string())
            .with_precision(precision)
            .with_max_seq_len(max_seq_len);
        let engine = SvgEngine::from_local_on(Arc::clone(&backend), cfg).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: err.to_string(),
            }
        })?;
        let diag = engine.diagnostics();
        let memory_bytes =
            (diag.vision_weight_bytes + diag.decoder_weight_bytes + diag.kv_cache_bytes) as u64;
        tracing::info!(
            model_id = %model_id,
            precision = precision.as_str(),
            memory_mib = memory_bytes / (1024 * 1024),
            load_ms = format!("{:.1}", diag.load_ms),
            "Unlimited-SVG engine loaded on shared MetalContext"
        );
        Ok(Self {
            engine: Some(Arc::new(Mutex::new(engine))),
            backend,
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Svg],
        })
    }

    /// Clones the synchronized [`SvgEngine`] handle.
    #[must_use]
    pub fn engine(&self) -> Option<Arc<Mutex<SvgEngine>>> {
        self.engine.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedUnlimitedSvg {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            self.backend.with_autoreleasepool(|| {
                drop(engine);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "Unlimited-SVG unloaded and reclaimed Metal GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedUnlimitedSvg {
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

/// On-demand [`ModelLoader`] for Unlimited-SVG sharing a single [`tensa_metal::MetalContext`].
#[derive(Debug)]
pub struct UnlimitedSvgLoader {
    backend: Arc<tensa_metal::MetalContext>,
    model_dir: PathBuf,
    precision: Precision,
    max_seq_len: usize,
}

impl UnlimitedSvgLoader {
    /// Creates a new on-demand Unlimited-SVG loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa_metal::MetalContext>,
        model_dir: PathBuf,
        precision: Precision,
        max_seq_len: usize,
    ) -> Self {
        Self {
            backend,
            model_dir,
            precision,
            max_seq_len,
        }
    }
}

impl ModelLoader for UnlimitedSvgLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedUnlimitedSvg::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.precision,
            self.max_seq_len,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` SVG vectorization sub-router (`/svg/vectorize`).
pub fn build_svg_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/svg/vectorize", post(handle_vectorize_svg))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct JsonVectorizeRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(alias = "image_base64")]
    image_base64: String,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default, alias = "max_new_tokens", alias = "max_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default, alias = "top_p")]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

struct ParsedVectorizeInput {
    model: Option<String>,
    image_bytes: Vec<u8>,
    title: String,
    options: TraceOptions,
}

fn parse_vectorize_json(bytes: &[u8]) -> Result<ParsedVectorizeInput, Response> {
    let req: JsonVectorizeRequest = serde_json::from_slice(bytes).map_err(|err| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_json",
            format!("invalid JSON body: {err}"),
        )
    })?;
    let trimmed = req
        .image_base64
        .trim()
        .split_once(',')
        .map_or(req.image_base64.trim(), |(_, rhs)| rhs);
    let image_bytes = base64::engine::general_purpose::STANDARD
        .decode(trimmed)
        .map_err(|err| {
            api_error(
                StatusCode::BAD_REQUEST,
                "invalid_base64",
                format!("failed to decode `imageBase64`: {err}"),
            )
        })?;
    if image_bytes.is_empty() || image_bytes.len() > MAX_IMAGE_BYTES {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_image_size",
            format!("image payload must be 1..={MAX_IMAGE_BYTES} bytes"),
        ));
    }
    let mut options = TraceOptions::default();
    if let Some(m) = req.max_tokens {
        options.max_new_tokens = m;
    }
    if let Some(t) = req.temperature {
        options.temperature = t;
    }
    if let Some(p) = req.top_p {
        options.top_p = p;
    }
    if let Some(s) = req.seed {
        options.seed = Some(s);
    }
    options
        .validate()
        .map_err(|err| api_error(StatusCode::BAD_REQUEST, "invalid_options", err.to_string()))?;
    let title = req
        .filename
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "vectorized-image".to_owned());
    Ok(ParsedVectorizeInput {
        model: req.model,
        image_bytes,
        title,
        options,
    })
}

async fn parse_vectorize_multipart(
    mut multipart: Multipart,
) -> Result<ParsedVectorizeInput, Response> {
    let mut model = None;
    let mut image_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut options = TraceOptions::default();

    while let Some(field) = multipart.next_field().await.map_err(|err| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_multipart",
            format!("multipart parse error: {err}"),
        )
    })? {
        let name = field.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "image" | "file" => {
                if filename.is_none() {
                    filename = field.file_name().map(str::to_owned);
                }
                let data = field.bytes().await.map_err(|err| {
                    api_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_multipart_file",
                        format!("failed reading image field: {err}"),
                    )
                })?;
                if data.len() > MAX_IMAGE_BYTES {
                    return Err(api_error(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "image_too_large",
                        format!("image exceeds {MAX_IMAGE_BYTES} byte limit"),
                    ));
                }
                image_bytes = Some(data.to_vec());
            }
            "model" => {
                if let Ok(text) = field.text().await {
                    let t = text.trim();
                    if !t.is_empty() {
                        model = Some(t.to_owned());
                    }
                }
            }
            "maxTokens" | "max_tokens" | "max_new_tokens" => {
                if let Ok(text) = field.text().await
                    && let Ok(val) = text.trim().parse::<usize>()
                {
                    options.max_new_tokens = val;
                }
            }
            "temperature" => {
                if let Ok(text) = field.text().await
                    && let Ok(val) = text.trim().parse::<f32>()
                {
                    options.temperature = val;
                }
            }
            "topP" | "top_p" => {
                if let Ok(text) = field.text().await
                    && let Ok(val) = text.trim().parse::<f32>()
                {
                    options.top_p = val;
                }
            }
            "seed" => {
                if let Ok(text) = field.text().await
                    && let Ok(val) = text.trim().parse::<u64>()
                {
                    options.seed = Some(val);
                }
            }
            _ => {}
        }
    }

    let Some(image_bytes) = image_bytes.filter(|b| !b.is_empty()) else {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "missing_image",
            "multipart form must include a non-empty `image` or `file` field",
        ));
    };
    options
        .validate()
        .map_err(|err| api_error(StatusCode::BAD_REQUEST, "invalid_options", err.to_string()))?;
    let title = filename
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "vectorized-image".to_owned());
    Ok(ParsedVectorizeInput {
        model,
        image_bytes,
        title,
        options,
    })
}

fn resolve_svg_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    let snapshots = state.models.list_models();
    if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty())
        && snapshots.iter().any(|m| {
            m.descriptor.id == req && m.descriptor.capabilities.contains(&ModelCapability::Svg)
        })
    {
        return Ok(req.to_owned());
    }
    snapshots
        .into_iter()
        .find(|m| m.descriptor.capabilities.contains(&ModelCapability::Svg))
        .map(|m| m.descriptor.id)
        .ok_or_else(|| {
            api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "svg_model_unavailable",
                "no Unlimited-SVG model is registered on this tensa daemon; download \
                 `baidu/Unlimited-SVG` or pass `--svg-model-dir`",
            )
        })
}

/// `POST /v1/svg/vectorize` — submit an async image-to-SVG vectorization job (supports both
/// `multipart/form-data` and `application/json`).
async fn handle_vectorize_svg(
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    request: Request,
) -> Response {
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();

    let parsed = if content_type.starts_with("multipart/form-data") {
        match Multipart::from_request(request, &state).await {
            Ok(mp) => match parse_vectorize_multipart(mp).await {
                Ok(p) => p,
                Err(resp) => return resp,
            },
            Err(err) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_multipart",
                    err.to_string(),
                );
            }
        }
    } else {
        match Bytes::from_request(request, &state).await {
            Ok(bytes) => match parse_vectorize_json(&bytes) {
                Ok(p) => p,
                Err(resp) => return resp,
            },
            Err(err) => {
                return api_error(StatusCode::BAD_REQUEST, "invalid_body", err.to_string());
            }
        }
    };

    let model_id = match resolve_svg_model_id(&state, parsed.model.as_deref()) {
        Ok(id) => id,
        Err(resp) => return resp,
    };

    let keep_alive = parse_keep_alive_header(&headers);
    let (record, cancel_token) = state.jobs.create(ModelCapability::Svg, &model_id);
    let job_id = record.id.clone();

    let bg_state = state.clone();
    let bg_job_id = job_id.clone();
    let bg_model_id = model_id.clone();
    let title: String = parsed.title.chars().take(120).collect();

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
        let Some(engine_arc) = lease
            .downcast_ref::<LoadedUnlimitedSvg>()
            .and_then(LoadedUnlimitedSvg::engine)
        else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` is not an Unlimited-SVG engine"),
            );
            return;
        };

        let jobs_handle = bg_state.jobs.clone();
        let progress_job_id = bg_job_id.clone();
        let max_tokens = parsed.options.max_new_tokens.max(1) as f32;
        let cancel_bg = cancel_token.clone();
        let image_bytes = parsed.image_bytes;
        let options = parsed.options;

        let run_res = tokio::task::spawn_blocking(move || {
            let mut guard = engine_arc
                .lock()
                .map_err(|_| "Unlimited-SVG engine mutex poisoned".to_owned())?;
            guard
                .trace_stream(&image_bytes, &options, |ev| {
                    if cancel_bg.is_cancelled() {
                        return false;
                    }
                    match ev {
                        StreamEvent::VisionComplete {
                            vision_ms,
                            prefill_ms,
                            ..
                        } => {
                            let _ = jobs_handle.update_progress(
                                &progress_job_id,
                                JobState::Running,
                                0.12,
                                format!(
                                    "vision+prefill complete ({:.0}ms + {:.0}ms); decoding SVG",
                                    vision_ms, prefill_ms
                                ),
                            );
                        }
                        StreamEvent::Token {
                            tokens_generated,
                            tokens_per_sec,
                            ..
                        } => {
                            if tokens_generated == 1 || tokens_generated.is_multiple_of(32) {
                                let frac = (0.12 + 0.86 * (tokens_generated as f32 / max_tokens))
                                    .clamp(0.12, 0.98);
                                let _ = jobs_handle.update_progress(
                                    &progress_job_id,
                                    JobState::Running,
                                    frac,
                                    format!(
                                        "{tokens_generated} SVG tokens ({tokens_per_sec:.1} tok/s)"
                                    ),
                                );
                            }
                        }
                        StreamEvent::Done { .. } | _ => {}
                    }
                    true
                })
                .map_err(|err| err.to_string())
        })
        .await;

        drop(lease);

        if cancel_token.is_cancelled() {
            let _ = bg_state.jobs.cancel(&bg_job_id);
            return;
        }

        match run_res {
            Ok(Ok(trace_result)) => {
                let svg_xml = trace_result.svg.unwrap_or(trace_result.raw_text);
                match bg_state
                    .artifacts
                    .put_bytes(
                        ModelCapability::Svg,
                        &bg_model_id,
                        "image/svg+xml",
                        "svg",
                        &title,
                        svg_xml.as_bytes(),
                    )
                    .await
                {
                    Ok(meta) => {
                        let _ = bg_state.jobs.complete(&bg_job_id, Some(meta.id));
                    }
                    Err(err) => {
                        let _ = bg_state
                            .jobs
                            .fail(&bg_job_id, format!("failed to persist SVG artifact: {err}"));
                    }
                }
            }
            Ok(Err(err)) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err);
            }
            Err(join_err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("SVG worker panicked: {join_err}"));
            }
        }
    });

    (StatusCode::ACCEPTED, Json(record)).into_response()
}
