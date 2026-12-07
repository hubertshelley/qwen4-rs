//! End-to-end HTTP integration tests for `qwen4-rs-server` using an in-memory mock Metal actor
//! and a lightweight synthetic `Qwen4Tokenizer` (zero 35 GB model dependency, sub-second runtime).

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{collections::HashMap, sync::Arc, time::Instant};

use arc_swap::ArcSwap;
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode, header},
};
use qwen4_rs_core::{FinishReason, ServerConfig, StateId};
use qwen4_rs_model::StreamGenerationStats;
use qwen4_rs_server::{
    AppState,
    actor::{
        ActorCommand, ActorHandle, EngineInfo, ForkResult, SnapshotResult, StateSummary, TokenEvent,
    },
    build_router,
    metrics::ServerMetrics,
};
use qwen4_rs_tokenizer::Qwen4Tokenizer;
use secrecy::SecretString;
use serde_json::{Value, json};
use tokenizers::Tokenizer;
use tokio::sync::Semaphore;
use tower::ServiceExt;

/// Minimal deterministic tokenizer vocabulary covering Qwen4 control tags, thinking, text,
/// and XML tool calls so HTTP/SSE routes run end-to-end without reading a 10 MB HF file.
fn build_test_tokenizer() -> (Qwen4Tokenizer, HashMap<&'static str, u32>) {
    let tokens: &[&str] = &[
        "<unk>",
        "Thinking",
        "...",
        "</think>",
        "Hello",
        "Tokyo",
        "<tool_call>",
        "<function=get_weather>",
        "<parameter=city>",
        "</parameter>",
        "</function>",
        "</tool_call>",
        "Hi",
        "there",
    ];
    let mut vocab = serde_json::Map::new();
    let mut ids = HashMap::new();
    for (idx, &tok) in tokens.iter().enumerate() {
        vocab.insert(tok.to_owned(), json!(idx));
        ids.insert(tok, idx as u32);
    }

    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let hf = Tokenizer::from_bytes(tok_json.to_string().as_bytes())
        .expect("synthetic WordLevel tokenizer must parse");

    let template = r#"{%- set effort = reasoning_effort | default('high') -%}
{%- for message in messages -%}{{ message.role }}:{{ message.content }} {%- endfor -%}"#;

    let qwen_tok = Qwen4Tokenizer::from_parts(hf, template).expect("test Qwen4Tokenizer");
    (qwen_tok, ids)
}

/// Spawns a lightweight in-memory mock actor supporting Generate + full `/v1/state/*` lifecycle.
fn spawn_mock_actor(reply_tokens: Vec<u32>) -> ActorHandle {
    let (tx, rx) = flume::unbounded::<ActorCommand>();
    tokio::spawn(async move {
        let mut states: HashMap<StateId, (usize, Instant)> = HashMap::new();
        while let Ok(cmd) = rx.recv_async().await {
            match cmd {
                ActorCommand::Generate(req) => {
                    let prompt_tokens = req.prompt_ids.len();
                    for &tid in &reply_tokens {
                        let _ = req.tx.send(TokenEvent::Token(tid));
                    }
                    let saved_state_id = if req.save_state {
                        let id = StateId::generate();
                        states.insert(
                            id.clone(),
                            (prompt_tokens + reply_tokens.len(), Instant::now()),
                        );
                        Some(id)
                    } else {
                        None
                    };
                    let mut stats = StreamGenerationStats::default();
                    stats.prompt_tokens = prompt_tokens;
                    stats.cached_prefix_tokens = usize::from(req.base_state_id.is_some()) * 32;
                    stats.generated_tokens = reply_tokens.len();
                    stats.generated_ids.clone_from(&reply_tokens);
                    stats.ttft_secs = 0.0045;
                    stats.decode_secs = 0.018;
                    stats.finish_reason = FinishReason::Stop;
                    stats.mtp_used = true;
                    let _ = req.tx.send(TokenEvent::Done {
                        stats,
                        saved_state_id,
                    });
                }
                ActorCommand::Snapshot {
                    requested_id,
                    token_ids,
                    reply,
                    ..
                } => {
                    let id = requested_id.unwrap_or_else(StateId::generate);
                    let tokens = token_ids.len();
                    states.insert(id.clone(), (tokens, Instant::now()));
                    let _ = reply.send(Ok(SnapshotResult {
                        state_id: id,
                        tokens,
                        prefill_ms: 3.2,
                    }));
                }
                ActorCommand::Fork {
                    source_id,
                    count,
                    reply,
                } => {
                    if let Some(&(tokens, _)) = states.get(&source_id) {
                        let mut forked = Vec::with_capacity(count);
                        for _ in 0..count {
                            let new_id = StateId::generate();
                            states.insert(new_id.clone(), (tokens, Instant::now()));
                            forked.push(new_id);
                        }
                        let _ = reply.send(Ok(ForkResult {
                            source_state_id: source_id,
                            forked_state_ids: forked,
                            tokens,
                            fork_ms: 0.04,
                        }));
                    } else {
                        let _ = reply.send(Err(format!("state `{source_id}` not found")));
                    }
                }
                ActorCommand::ListStates { reply } => {
                    let list = states
                        .iter()
                        .map(|(id, (tokens, created))| StateSummary {
                            state_id: id.clone(),
                            tokens: *tokens,
                            age_secs: created.elapsed().as_secs(),
                        })
                        .collect();
                    let _ = reply.send(list);
                }
                ActorCommand::DeleteState { state_id, reply } => {
                    let removed = states.remove(&state_id).is_some();
                    let _ = reply.send(removed);
                }
            }
        }
    });

    ActorHandle::from_parts(
        tx,
        EngineInfo {
            chip_brand: "Apple M5 Pro".to_owned(),
            nax_verified: true,
            mtp_available: true,
            mtp_draft_depth: 2,
            num_layers: 40,
            vocab_size: 248_320,
        },
    )
}

fn test_app(cfg: ServerConfig, reply_tokens: Vec<u32>) -> Router {
    let (tokenizer, _) = build_test_tokenizer();
    let state = AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        actor: spawn_mock_actor(reply_tokens),
        tokenizer,
        guidance: None,
        metrics: Arc::new(ServerMetrics::new()),
        concurrency: Arc::new(Semaphore::new(4)),
    };
    build_router(state)
}

async fn send_json(
    app: &Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
    auth_header: Option<(&str, &str)>,
) -> (StatusCode, String) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some((k, v)) = auth_header {
        builder = builder.header(k, v);
    }
    let req = if let Some(val) = body {
        builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(val.to_string()))
            .expect("request build")
    } else {
        builder.body(Body::empty()).expect("request build")
    };
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("read response body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn test_should_serve_health_metrics_and_virtual_models() {
    let app = test_app(ServerConfig::default(), vec![]);

    let (status, body) = send_json(&app, Method::GET, "/health", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let health: Value = serde_json::from_str(&body).expect("valid health json");
    assert_eq!(health["status"], "ok");
    assert_eq!(health["engine"]["naxVerified"], true);
    assert_eq!(health["engine"]["mtpAvailable"], true);

    let (status, body) = send_json(&app, Method::GET, "/v1/models", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let models: Value = serde_json::from_str(&body).expect("valid models json");
    let ids: Vec<&str> = models["data"]
        .as_array()
        .expect("data array")
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert_eq!(
        ids,
        vec!["qwen4-35b-a3b", "qwen4-instant", "qwen4-reasoner"]
    );

    let (status, metrics_text) = send_json(&app, Method::GET, "/metrics", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(metrics_text.contains("qwen4_requests_total"));
    assert!(metrics_text.contains("qwen4_active_gpu_bytes"));
    assert!(metrics_text.contains("qwen4_mtp_acceptance_ratio"));

    // Verify the sample YAML shipped in config/server.yaml parses cleanly.
    let yaml_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/server.yaml");
    let loaded = ServerConfig::load(Some(&yaml_path)).expect("config/server.yaml must parse");
    assert_eq!(loaded.wired_limit_gib, 48);
    assert_eq!(loaded.mtp_draft_depth, 2);
    assert!(loaded.aliases.contains_key("qwen4-instant"));
    assert!(loaded.aliases.contains_key("qwen4-reasoner"));
}

#[tokio::test]
async fn test_should_serve_openai_json_and_sse_with_thinking_and_tool_calls() {
    let (_, ids) = build_test_tokenizer();
    let tokens = vec![
        ids["Thinking"],
        ids["</think>"],
        ids["Hello"],
        ids["<tool_call>"],
        ids["<function=get_weather>"],
        ids["<parameter=city>"],
        ids["Tokyo"],
        ids["</parameter>"],
        ids["</function>"],
        ids["</tool_call>"],
    ];
    let app = test_app(ServerConfig::default(), tokens);

    // 1. Non-streaming JSON with thinking + tool call + save_state
    let (status, body) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-reasoner",
            "messages": [{"role": "user", "content": "Hello"}],
            "save_state": true,
            "stream": false
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let v: Value = serde_json::from_str(&body).expect("openai json");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .expect("reasoning_content")
            .trim(),
        "Thinking"
    );
    assert_eq!(
        v["choices"][0]["message"]["content"]
            .as_str()
            .expect("content")
            .trim(),
        "Hello"
    );
    assert_eq!(
        v["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    let args: Value = serde_json::from_str(
        v["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .expect("arguments string"),
    )
    .expect("valid json arguments");
    assert_eq!(args["city"].as_str().expect("city").trim(), "Tokyo");
    assert!(v["state_id"].as_str().is_some());

    // 2. Streaming SSE
    let (status, sse_body) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-reasoner",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(sse_body.contains("\"role\":\"assistant\""));
    assert!(sse_body.contains("\"reasoning_content\":\"Thinking"));
    assert!(sse_body.contains("\"content\":") && sse_body.contains("Hello"));
    assert!(sse_body.contains("\"name\":\"get_weather\""));
    assert!(sse_body.contains("data: [DONE]"));
}

#[tokio::test]
async fn test_should_serve_anthropic_json_and_claude_code_sse() {
    let (_, ids) = build_test_tokenizer();
    let tokens = vec![
        ids["Thinking"],
        ids["</think>"],
        ids["Hello"],
        ids["<tool_call>"],
        ids["<function=get_weather>"],
        ids["<parameter=city>"],
        ids["Tokyo"],
        ids["</parameter>"],
        ids["</function>"],
        ids["</tool_call>"],
    ];
    let app = test_app(ServerConfig::default(), tokens);

    // 1. Non-streaming Anthropic JSON
    let (status, body) = send_json(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-reasoner",
            "max_tokens": 256,
            "system": "You are a helpful assistant.",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": false
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let v: Value = serde_json::from_str(&body).expect("anthropic json");
    assert_eq!(v["type"], "message");
    assert_eq!(v["stop_reason"], "tool_use");
    let content = v["content"].as_array().expect("content blocks");
    assert_eq!(content.len(), 3);
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(
        content[0]["thinking"].as_str().expect("thinking").trim(),
        "Thinking"
    );
    assert_eq!(content[1]["type"], "text");
    assert_eq!(content[1]["text"].as_str().expect("text").trim(), "Hello");
    assert_eq!(content[2]["type"], "tool_use");
    assert_eq!(content[2]["name"], "get_weather");
    assert_eq!(
        content[2]["input"]["city"].as_str().expect("city").trim(),
        "Tokyo"
    );

    // 2. Streaming Anthropic SSE (Claude Code protocol)
    let (status, sse_body) = send_json(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-reasoner",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(sse_body.contains("event: message_start"));
    assert!(sse_body.contains("event: content_block_start"));
    assert!(sse_body.contains("\"type\":\"thinking_delta\""));
    assert!(sse_body.contains("\"type\":\"text_delta\""));
    assert!(sse_body.contains("\"type\":\"input_json_delta\""));
    assert!(sse_body.contains("event: content_block_stop"));
    assert!(sse_body.contains("event: message_delta"));
    assert!(sse_body.contains("\"stop_reason\":\"tool_use\""));
    assert!(sse_body.contains("event: message_stop"));
}

#[tokio::test]
async fn test_should_snapshot_fork_list_and_delete_hybrid_states() {
    let app = test_app(ServerConfig::default(), vec![]);

    // Snapshot
    let (status, body) = send_json(
        &app,
        Method::POST,
        "/v1/state/snapshot",
        Some(json!({
            "state_id": "ctx_root",
            "prompt": "Hello Tokyo"
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "body: {body}");
    let snap: Value = serde_json::from_str(&body).expect("snapshot json");
    assert_eq!(snap["stateId"], "ctx_root");
    assert_eq!(snap["tokens"], 2);

    // Fork into 3 independent branches
    let (status, body) = send_json(
        &app,
        Method::POST,
        "/v1/state/fork",
        Some(json!({
            "state_id": "ctx_root",
            "count": 3
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "body: {body}");
    let fork: Value = serde_json::from_str(&body).expect("fork json");
    let forked_ids = fork["forkedStateIds"].as_array().expect("forked array");
    assert_eq!(forked_ids.len(), 3);

    // List all 4 states
    let (status, body) = send_json(&app, Method::GET, "/v1/state", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let listed: Value = serde_json::from_str(&body).expect("list json");
    assert_eq!(listed["states"].as_array().expect("states").len(), 4);

    // Delete root state, then confirm 404 on second delete
    let (status, _) = send_json(&app, Method::DELETE, "/v1/state/ctx_root", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send_json(&app, Method::DELETE, "/v1/state/ctx_root", None, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_should_enforce_auth_and_reject_invalid_inputs() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from("sk-local-secret-999".to_owned()));
    let app = test_app(cfg, vec![]);

    // Operational /health remains accessible without auth
    let (status, _) = send_json(&app, Method::GET, "/health", None, None).await;
    assert_eq!(status, StatusCode::OK);

    // Missing or invalid key rejected with 401
    let (status, _) = send_json(&app, Method::GET, "/v1/models", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _) = send_json(
        &app,
        Method::GET,
        "/v1/models",
        None,
        Some(("authorization", "Bearer wrong-key")),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // Valid Bearer and Anthropic x-api-key both accepted
    let (status, _) = send_json(
        &app,
        Method::GET,
        "/v1/models",
        None,
        Some(("authorization", "Bearer sk-local-secret-999")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = send_json(
        &app,
        Method::GET,
        "/v1/models",
        None,
        Some(("x-api-key", "sk-local-secret-999")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Unknown model -> 404
    let (status, _) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "gpt-99-nonexistent",
            "messages": [{"role": "user", "content": "hi"}]
        })),
        Some(("authorization", "Bearer sk-local-secret-999")),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Invalid max_tokens=0 -> 400
    let (status, _) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 0,
            "messages": [{"role": "user", "content": "hi"}]
        })),
        Some(("authorization", "Bearer sk-local-secret-999")),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Path-traversal / illegal StateId rejected at boundary with 400
    let (status, _) = send_json(
        &app,
        Method::DELETE,
        "/v1/state/bad..id!",
        None,
        Some(("authorization", "Bearer sk-local-secret-999")),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_should_stream_2048_tokens_via_sse_with_minimal_http_overhead() {
    let (_, ids) = build_test_tokenizer();
    let tokens: Vec<u32> = std::iter::repeat_n(ids["Hello"], 2048).collect();
    let app = test_app(ServerConfig::default(), tokens);

    let t0 = Instant::now();
    let (status, sse_body) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
        })),
        None,
    )
    .await;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(status, StatusCode::OK);
    assert!(sse_body.contains("data: [DONE]"));
    assert!(sse_body.matches("Hello").count() >= 2048);
    eprintln!(
        "HTTP+SSE end-to-end 2048-token stream overhead: {:.2} ms total ({:.2} us/tok)",
        elapsed_ms,
        elapsed_ms * 1000.0 / 2048.0
    );
}

#[tokio::test]
async fn test_should_report_anthropic_stop_sequence_and_block_dns_rebinding_and_context_overflow() {
    let (_, ids) = build_test_tokenizer();
    // Emit "Hello Tokyo Hi there" -> stop on "Tokyo" must return "Hello ",
    // stop_reason="stop_sequence", stop_sequence="Tokyo", and NEVER leak "Hi there"!
    let reply = vec![ids["Hello"], ids["Tokyo"], ids["Hi"], ids["there"]];
    let mut cfg = ServerConfig::default();
    cfg.max_context_tokens = 128;
    let app = test_app(cfg, reply);

    // 1. H1: Anthropic stop_sequences exact stop_reason & stop_sequence with zero leak
    let (status, body) = send_json(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 32,
            "stop_sequences": ["Tokyo"],
            "messages": [{"role": "user", "content": "Hello"}]
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let parsed: Value = serde_json::from_str(&body).expect("anthropic stop json");
    assert_eq!(parsed["stop_reason"], "stop_sequence");
    assert_eq!(parsed["stop_sequence"], "Tokyo");
    let text = parsed["content"][0]["text"].as_str().unwrap_or_default();
    assert!(
        !text.contains("Tokyo"),
        "stop sequence leaked into text: {text:?}"
    );
    assert!(
        !text.contains("Hi"),
        "trailing tokens leaked after stop: {text:?}"
    );

    // 2. H5: Loopback DNS-rebinding protection rejects non-loopback Host with 403
    let req_evil = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::HOST, "evil.attacker.com:8080")
        .body(Body::empty())
        .expect("evil host req");
    let resp_evil = app.clone().oneshot(req_evil).await.expect("oneshot");
    assert_eq!(resp_evil.status(), StatusCode::FORBIDDEN);
    assert!(
        resp_evil
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none(),
        "default config must not send wildcard CORS header"
    );

    let req_local = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::HOST, "localhost:8080")
        .body(Body::empty())
        .expect("local host req");
    let resp_local = app.clone().oneshot(req_local).await.expect("oneshot");
    assert_eq!(resp_local.status(), StatusCode::OK);

    // 3. P7: Context-length guard rejects prompt + max_tokens > max_context_tokens with 400
    let (status, _) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 200,
            "messages": [{"role": "user", "content": "Hello"}]
        })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // 4. N4: `/health` returns 503 Service Unavailable once actor channel disconnects
    let (dead_tx, dead_rx) = flume::unbounded::<ActorCommand>();
    drop(dead_rx);
    let dead_actor = ActorHandle::from_parts(
        dead_tx,
        EngineInfo {
            chip_brand: "Apple M5 Pro".to_owned(),
            nax_verified: true,
            mtp_available: true,
            mtp_draft_depth: 2,
            num_layers: 40,
            vocab_size: 248_320,
        },
    );
    let (tok, _) = build_test_tokenizer();
    let dead_app = build_router(AppState {
        config: Arc::new(ArcSwap::from_pointee(ServerConfig::default())),
        actor: dead_actor,
        tokenizer: tok,
        guidance: None,
        metrics: Arc::new(ServerMetrics::new()),
        concurrency: Arc::new(Semaphore::new(4)),
    });
    let (status, body) = send_json(&dead_app, Method::GET, "/health", None, None).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body: {body}");
    assert!(body.contains("unhealthy"));
}
