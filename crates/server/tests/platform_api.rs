//! End-to-end integration tests for `tensa-server` three-tier platform APIs.

use std::{
    any::Any,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use axum::{
    body::Body,
    http::{Method, Request, StatusCode},
};
use serde_json::Value;
use tensa_core::{DeviceKind, MetalTier};
use tensa_runtime::{
    ArtifactStore, JobManager, LoadedModel, MemoryDriver, ModelCapability, ModelDescriptor,
    ModelLoader, ModelManager, Result as RuntimeResult, RuntimeConfig,
};
use tensa_server::{TensaServerState, build_platform_router};
use tower::ServiceExt;

#[derive(Debug)]
struct TestDriver {
    allocated: Arc<AtomicU64>,
}

impl MemoryDriver for TestDriver {
    fn device_name(&self) -> String {
        "Apple M5 Max (Test)".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn current_allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        48 * 1024 * 1024 * 1024
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        f();
    }
}

#[derive(Debug)]
struct DummyModel {
    bytes: u64,
    caps: Vec<ModelCapability>,
    allocated: Arc<AtomicU64>,
}

impl Drop for DummyModel {
    fn drop(&mut self) {
        self.allocated.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl LoadedModel for DummyModel {
    fn memory_bytes(&self) -> u64 {
        self.bytes
    }
    fn capabilities(&self) -> &[ModelCapability] {
        &self.caps
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct DummyLoader {
    allocated: Arc<AtomicU64>,
}

impl ModelLoader for DummyLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        self.allocated
            .fetch_add(desc.estimated_bytes, Ordering::Relaxed);
        Ok(Box::new(DummyModel {
            bytes: desc.estimated_bytes,
            caps: desc.capabilities.clone(),
            allocated: Arc::clone(&self.allocated),
        }))
    }
}

async fn read_json(resp: axum::response::Response) -> anyhow::Result<Value> {
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await?;
    Ok(serde_json::from_slice(&bytes)?)
}

#[tokio::test]
async fn test_should_serve_runtime_load_unload_jobs_and_artifacts() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let allocated = Arc::new(AtomicU64::new(0));
    let driver = Arc::new(TestDriver {
        allocated: Arc::clone(&allocated),
    });
    let models = ModelManager::new(driver, RuntimeConfig::default());
    models.register_model(
        ModelDescriptor {
            id: "qwen4-35b-a3b".to_owned(),
            family: "qwen4".to_owned(),
            capabilities: vec![ModelCapability::Chat],
            estimated_bytes: 16 * 1024 * 1024,
            source_path: None,
            default_keep_alive_s: Some(300),
        },
        Arc::new(DummyLoader {
            allocated: Arc::clone(&allocated),
        }),
    );
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(tmp.path())?;
    let artifact = artifacts
        .put_bytes(
            ModelCapability::Tts,
            "voxcpm2",
            "audio/wav",
            "wav",
            "hello world",
            b"RIFF....WAVE",
        )
        .await?;
    let (job, _) = jobs.create(ModelCapability::Music, "acemusic-v1");

    let app = build_platform_router(TensaServerState::new(models, jobs, artifacts, "0.1.0"));

    // 1. Load model via runtime API
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/runtime/models/load")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"modelId":"qwen4-35b-a3b","pin":false}"#))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let loaded = read_json(resp).await?;
    assert_eq!(loaded["state"], "ready");
    assert_eq!(allocated.load(Ordering::Relaxed), 16 * 1024 * 1024);

    // 2. OpenAI /v1/models reflects live loaded state
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let list = read_json(resp).await?;
    assert_eq!(list["data"][0]["id"], "qwen4-35b-a3b");
    assert_eq!(list["data"][0]["tensa"]["state"], "ready");

    // 3. Unload model and verify memory drops back to zero
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/runtime/models/unload")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"modelId":"qwen4-35b-a3b"}"#))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(allocated.load(Ordering::Relaxed), 0);

    // 4. Cancel job & verify artifact download + history filter
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/v1/jobs/{}/cancel", job.id))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let cancelled = read_json(resp).await?;
    assert_eq!(cancelled["state"], "cancelled");

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/artifacts/{}", artifact.id))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024).await?;
    assert_eq!(&body[..], b"RIFF....WAVE");

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/v1/history?capability=tts")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let hist = read_json(resp).await?;
    assert_eq!(hist["items"].as_array().map(Vec::len), Some(1));
    Ok(())
}
