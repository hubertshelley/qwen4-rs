//! On-demand Strands Decider v2 System-1 structured decision plugin (`POST /v1/decide`) backed by
//! [`tensa_runtime::ModelManager`] (`clade:RFC-135`).
#![forbid(unsafe_code)]

use std::{any::Any, path::PathBuf, sync::Arc};

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use strands_decider::{DecideRequest, StrandsDeciderModel};
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};

use crate::{
    plugin::{CapabilityPlugin, PluginContext, PluginRegistration},
    routes::{api_error, parse_keep_alive_header},
};

const GIB: u64 = 1024 * 1024 * 1024;

/// Built-in Strands Decider v2 catalog `(model_id, hf_repo_id, estimated_gib)`.
const BUILTIN_DECIDER_REPOS: &[(&str, &str, u64)] = &[
    (
        "strands-decider-e2b",
        "StrandsAgents/strands-decider-E2B-gemma4-v2-2611",
        9,
    ),
    (
        "strands-decider-e4b",
        "StrandsAgents/strands-decider-E4B-gemma4-v2-2611",
        15,
    ),
    (
        "strands-decider-12b",
        "StrandsAgents/strands-decider-12B-gemma4-v2-2611",
        23,
    ),
];

/// Resident GPU Strands Decider v2 handle managed by [`ModelManager`].
pub struct LoadedStrandsDecider {
    model: Option<Arc<StrandsDeciderModel<tensa::DefaultBackend>>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl std::fmt::Debug for LoadedStrandsDecider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedStrandsDecider")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl LoadedStrandsDecider {
    fn model(&self) -> Option<Arc<StrandsDeciderModel<tensa::DefaultBackend>>> {
        self.model.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedStrandsDecider {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.model.take();
        });
    }
}

impl LoadedModel for LoadedStrandsDecider {
    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand loader for a Gemma 4 Strands Decider v2 checkpoint directory.
#[derive(Debug)]
pub struct StrandsDeciderLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl ModelLoader for StrandsDeciderLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let model =
            StrandsDeciderModel::load(Arc::clone(&self.backend), &model_dir).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: err.to_string(),
                }
            })?;
        let memory_bytes = model.memory_bytes() as u64;
        tracing::info!(
            model_id = %model_id,
            memory_mib = memory_bytes / (1024 * 1024),
            dir = %model_dir.display(),
            "loaded Strands Decider v2 model"
        );
        Ok(Box::new(LoadedStrandsDecider {
            model: Some(Arc::new(model)),
            backend: Arc::clone(&self.backend),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Decide],
        }))
    }
}

/// Shared router state for `POST /v1/decide`.
#[derive(Debug, Clone)]
pub struct DecideRouterState {
    models: ModelManager,
    default_model_id: Option<String>,
}

/// Builds the `/v1` sub-router exposing `POST /v1/decide`.
pub fn decide_v1_router(state: DecideRouterState) -> Router {
    Router::new()
        .route("/decide", post(post_decide))
        .with_state(state)
}

const NO_DECIDER_MODEL_HINT: &str = "no Strands Decider v2 model is cached locally; run `tensa \
                                     pull strands-decider-e2b` (or `strands-decider-e4b` / \
                                     `strands-decider-12b`) and restart `tensa serve`";

async fn post_decide(
    State(state): State<DecideRouterState>,
    headers: HeaderMap,
    Json(req): Json<DecideRequest>,
) -> Response {
    let keep_alive = parse_keep_alive_header(&headers);
    let requested_id = match req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "strands-decider-latest")
    {
        Some(id) => id.to_owned(),
        None => match state.default_model_id.as_deref() {
            Some(id) => id.to_owned(),
            None => {
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "model_unavailable",
                    NO_DECIDER_MODEL_HINT,
                );
            }
        },
    };

    let lease = match state
        .models
        .acquire(
            &requested_id,
            AcquireOptions {
                keep_alive,
                pin: false,
            },
        )
        .await
    {
        Ok(l) => l,
        Err(err) => {
            let msg = if state.default_model_id.is_none() {
                format!("{err}; {NO_DECIDER_MODEL_HINT}")
            } else {
                err.to_string()
            };
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "model_unavailable", msg);
        }
    };

    let Some(loaded) = lease.downcast_ref::<LoadedStrandsDecider>() else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{requested_id}` does not support /v1/decide"),
        );
    };
    let Some(model) = loaded.model() else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            format!("model `{requested_id}` is unloading"),
        );
    };

    let model_id_for_resp = requested_id.clone();
    let result = tokio::task::spawn_blocking(move || model.decide(&req, &model_id_for_resp)).await;
    drop(lease);

    match result {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(err)) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            err.to_string(),
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("decide worker failed: {err}"),
        ),
    }
}

/// Resolves the newest cached HuggingFace snapshot containing `decision_config.json` and
/// `readout.safetensors`. Called once synchronously during startup plugin registration.
#[allow(clippy::disallowed_methods)]
fn find_cached_decider_snapshot(model_id: &str, repo_id: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    let folder = format!("models--{}", repo_id.replace('/', "--"));
    let snapshots = hub.join(folder).join("snapshots");
    let entries = std::fs::read_dir(&snapshots).ok()?;
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut missing_decision_cfg: Option<PathBuf> = None;
    for p in entries.flatten().map(|e| e.path()) {
        if !p.is_dir()
            || !p.join("config.json").is_file()
            || !p.join("readout.safetensors").is_file()
        {
            continue;
        }
        if p.join("decision_config.json").is_file() {
            dirs.push(p);
        } else {
            missing_decision_cfg = Some(p);
        }
    }
    dirs.sort();
    if let Some(found) = dirs.pop() {
        return Some(found);
    }
    if let Some(incomplete) = missing_decision_cfg {
        tracing::warn!(
            model_id,
            dir = %incomplete.display(),
            "cached Strands Decider v2 snapshot is missing `decision_config.json`; re-run `tensa \
             pull {model_id}` to fetch it"
        );
    }
    None
}

/// Open-Closed [`CapabilityPlugin`] registering cached Strands Decider v2 checkpoints
/// (`E2B` / `E4B` / `12B`) and mounting `POST /v1/decide`.
#[derive(Debug)]
pub struct StrandsDeciderPlugin {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: Option<PathBuf>,
    model_id: String,
}

impl StrandsDeciderPlugin {
    /// Creates a new Strands Decider v2 plugin with optional explicit local checkpoint override.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: Option<PathBuf>,
        model_id: String,
    ) -> Self {
        Self {
            backend,
            model_dir,
            model_id,
        }
    }
}

impl CapabilityPlugin for StrandsDeciderPlugin {
    fn name(&self) -> &'static str {
        "strands-decider"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let mut registered: Vec<String> = Vec::new();

        if let Some(ref explicit_dir) = self.model_dir {
            let loader = Arc::new(StrandsDeciderLoader {
                backend: Arc::clone(&self.backend),
                model_dir: explicit_dir.clone(),
            });
            ctx.models.register_model(
                ModelDescriptor {
                    id: self.model_id.clone(),
                    family: "strands-decider".to_owned(),
                    capabilities: vec![ModelCapability::Decide],
                    estimated_bytes: 9 * GIB,
                    source_path: Some(explicit_dir.clone()),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                loader,
            );
            registered.push(self.model_id.clone());
        } else {
            for &(id, repo, est_gib) in BUILTIN_DECIDER_REPOS {
                if let Some(dir) = find_cached_decider_snapshot(id, repo) {
                    let loader = Arc::new(StrandsDeciderLoader {
                        backend: Arc::clone(&self.backend),
                        model_dir: dir.clone(),
                    });
                    ctx.models.register_model(
                        ModelDescriptor {
                            id: id.to_owned(),
                            family: "strands-decider".to_owned(),
                            capabilities: vec![ModelCapability::Decide],
                            estimated_bytes: est_gib * GIB,
                            source_path: Some(dir),
                            default_keep_alive_s: Some(ctx.default_keep_alive_s),
                        },
                        loader,
                    );
                    registered.push(id.to_owned());
                }
            }
        }

        let default_model_id = registered.first().cloned();
        let advertised_capabilities = if default_model_id.is_some() {
            vec!["decide".to_owned()]
        } else {
            Vec::new()
        };

        // Always mount `POST /v1/decide` so callers receive a structured JSON 503 error instead of
        // falling through to the Studio SPA fallback (405 Method Not Allowed with an empty body)
        // when no Strands Decider checkpoint is cached locally yet.
        Ok(Some(PluginRegistration {
            registered_models: registered,
            advertised_capabilities,
            preload_models: Vec::new(),
            v1_router: Some(decide_v1_router(DecideRouterState {
                models: ctx.models.clone(),
                default_model_id,
            })),
            root_router: None,
            max_body_bytes: None,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode},
    };
    use tensa_runtime::{MemoryDriver, ModelManager, RuntimeConfig};
    use tower::ServiceExt;

    use super::{DecideRouterState, decide_v1_router};

    #[derive(Debug)]
    struct DummyDriver;

    impl MemoryDriver for DummyDriver {
        fn device_name(&self) -> String {
            "TestGPU".to_owned()
        }
        fn device_kind(&self) -> tensa_core::DeviceKind {
            tensa_core::DeviceKind::Metal
        }
        fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
            None
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            16 * 1024 * 1024 * 1024
        }
        fn current_allocated_bytes(&self) -> u64 {
            0
        }
        fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
            f();
        }
    }

    #[tokio::test]
    async fn test_should_return_json_503_when_no_decider_model_is_registered() {
        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());

        for payload in [
            serde_json::json!({
                "model": "strands-decider-e2b",
                "state": "test ticket",
                "questions": {
                    "urgent": {
                        "type": "noul",
                        "instructions": "Is this urgent?"
                    }
                }
            }),
            serde_json::json!({
                "state": "test ticket",
                "questions": {
                    "urgent": {
                        "type": "noul",
                        "instructions": "Is this urgent?"
                    }
                }
            }),
        ] {
            let app = decide_v1_router(DecideRouterState {
                models: models.clone(),
                default_model_id: None,
            });

            let req = Request::builder()
                .method("POST")
                .uri("/decide")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .expect("build request");

            let resp = app.oneshot(req).await.expect("service call");
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

            let body = to_bytes(resp.into_body(), 64 * 1024)
                .await
                .expect("read body");
            let json: serde_json::Value =
                serde_json::from_slice(&body).expect("response must be valid JSON");
            let msg = json.get("error").and_then(|v| v.as_str()).unwrap_or("");
            assert!(
                msg.contains("tensa pull strands-decider-e2b"),
                "unexpected error message: {json}"
            );
            assert_eq!(
                json.get("code").and_then(|v| v.as_str()),
                Some("model_unavailable")
            );
        }
    }
}
