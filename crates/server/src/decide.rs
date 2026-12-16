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
    default_model_id: String,
}

/// Builds the `/v1` sub-router exposing `POST /v1/decide`.
pub fn decide_v1_router(state: DecideRouterState) -> Router {
    Router::new()
        .route("/decide", post(post_decide))
        .with_state(state)
}

async fn post_decide(
    State(state): State<DecideRouterState>,
    headers: HeaderMap,
    Json(req): Json<DecideRequest>,
) -> Response {
    let keep_alive = parse_keep_alive_header(&headers);
    let requested_id = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "strands-decider-latest")
        .unwrap_or(&state.default_model_id)
        .to_owned();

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
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_unavailable",
                err.to_string(),
            );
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
fn find_cached_decider_snapshot(repo_id: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    let folder = format!("models--{}", repo_id.replace('/', "--"));
    let snapshots = hub.join(folder).join("snapshots");
    let entries = std::fs::read_dir(&snapshots).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.join("config.json").is_file()
                && p.join("decision_config.json").is_file()
                && p.join("readout.safetensors").is_file()
        })
        .collect();
    dirs.sort();
    dirs.pop()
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
                if let Some(dir) = find_cached_decider_snapshot(repo) {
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

        let Some(default_model_id) = registered.first().cloned() else {
            return Ok(None);
        };

        Ok(Some(PluginRegistration {
            registered_models: registered,
            advertised_capabilities: vec!["decide".to_owned()],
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
