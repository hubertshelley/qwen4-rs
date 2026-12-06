//! OpenAI-compatible `/v1/models` and `/v1/chat/completions` handlers (SSE + JSON).

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::State,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use qwen4_rs_core::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, FinishReason, MAX_CHAT_MESSAGES,
    ReasoningEffort, ResponseConstraint, SamplingParams, StateId, ToolCall, ToolDefinition,
};
use qwen4_rs_tokenizer::{
    IncrementalDecoder, StreamDelta, StreamEventParser, ToolParamSchemas, extract_tool_param_types,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::{
    AppState,
    actor::{ActorCommand, GenerateCommand, TokenEvent},
    middleware::ApiError,
    routes::{RequestGuard, prepare_prompt_and_guidance},
};

/// `GET /v1/models` returning all virtual model aliases mapped to the resident Qwen4 weights.
pub async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let cfg = state.config.load();
    let created = unix_timestamp();
    let mut names: Vec<&String> = cfg.aliases.keys().collect();
    names.sort();

    let data: Vec<Value> = names
        .into_iter()
        .filter_map(|name| {
            let alias = cfg.aliases.get(name)?;
            Some(json!({
                "id": name,
                "object": "model",
                "created": created,
                "owned_by": "qwen4-rs",
                "description": alias.description,
                "reasoning_effort": alias.reasoning_effort,
            }))
        })
        .collect();

    Json(json!({
        "object": "list",
        "data": data,
    }))
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Deserialize)]
struct OpenAiContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolCall {
    #[serde(default)]
    id: Option<String>,
    function: OpenAiToolFunction,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    role: String,
    #[serde(default)]
    content: Option<OpenAiContent>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiToolCall>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    json_schema: Option<OpenAiJsonSchemaSpec>,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    grammar: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiJsonSchemaSpec {
    #[serde(default)]
    name: String,
    schema: Value,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OpenAiChatRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    tools: Vec<ToolDefinition>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    response_format: Option<OpenAiResponseFormat>,
    /// Private extension: continue directly from a `/v1/state/snapshot` or `/v1/state/fork`
    /// handle.
    #[serde(default)]
    state_id: Option<StateId>,
    /// Private extension: persist the post-generation hybrid state and return its new `state_id`.
    #[serde(default)]
    save_state: bool,
}

/// `POST /v1/chat/completions` handler (OpenAI streaming SSE + non-streaming JSON).
pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<OpenAiChatRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() || req.messages.len() > MAX_CHAT_MESSAGES {
        return Err(ApiError::bad_request(format!(
            "messages length must be 1..={MAX_CHAT_MESSAGES}"
        )));
    }

    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let constraint = parse_response_format(req.response_format)?;
    // H2 / Owner Decision 3 (`clade:REV-57`): requests with `response_format` default to
    // `ReasoningEffort::Off` (constraint active from token 0) unless the caller explicitly
    // enabled thinking, in which case thinking runs freely until `</think>` and the grammar
    // activates on the very next token.
    let explicit_thinking_requested = req.enable_thinking == Some(true)
        || matches!(req.reasoning_effort, Some(e) if e != ReasoningEffort::Off);
    let effort = if constraint.is_some() && !explicit_thinking_requested {
        // Still validate conflicting explicit flags (`enable_thinking=false` + effort, etc.).
        let _ = resolve_effort(alias, req.reasoning_effort, req.enable_thinking)?;
        ReasoningEffort::Off
    } else {
        resolve_effort(alias, req.reasoning_effort, req.enable_thinking)?
    };
    let matcher_activate_after = if constraint.is_some() && effort.thinking_enabled() {
        state.tokenizer.token_id("</think>")
    } else {
        None
    };

    let stop_sequences = match req.stop {
        Some(StopSpec::Single(s)) => vec![s],
        Some(StopSpec::Multiple(v)) => v,
        None => Vec::new(),
    };
    let mut params = SamplingParams::default();
    params.temperature = req.temperature.unwrap_or(alias.default_temperature);
    params.top_p = req.top_p.unwrap_or(alias.default_top_p);
    params.top_k = req.top_k.unwrap_or(0);
    params.min_p = req.min_p.unwrap_or(0.0);
    params.repetition_penalty = req.repetition_penalty.unwrap_or(1.0);
    params.seed = req.seed;
    params.max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(alias.default_max_tokens);
    params.stop_sequences.clone_from(&stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    // N2 (`clade:REV-57`): acquire concurrency permit BEFORE tokenization & grammar compilation so
    // burst traffic cannot exhaust CPU/RAM behind the semaphore gate.
    let permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::overloaded("server concurrency limit reached"))?;
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics), permit);

    let tool_schemas = extract_tool_param_types(&req.tools);
    let chat_messages = convert_messages(req.messages)?;
    let (encoded, matcher) = prepare_prompt_and_guidance(
        &state.tokenizer,
        state.guidance.as_ref(),
        chat_messages,
        req.tools,
        effort,
        true,
        req.state_id.is_some(),
        constraint,
    )
    .await?;

    // P7 (`clade:REV-57`): reject requests whose prompt + max_tokens exceeds max_context_tokens.
    let projected_tokens = encoded.token_ids.len().saturating_add(params.max_tokens);
    if projected_tokens > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({}) + max_tokens ({}) exceeds max_context_tokens ({})",
            encoded.token_ids.len(),
            params.max_tokens,
            cfg.max_context_tokens
        )));
    }

    let (tx, rx) = mpsc::unbounded_channel();
    state
        .actor
        .send(ActorCommand::Generate(Box::new(GenerateCommand {
            prompt_ids: encoded.token_ids,
            checkpoint_offsets: encoded.checkpoint_offsets,
            base_state_id: req.state_id,
            save_state: req.save_state,
            params,
            matcher,
            matcher_activate_after,
            cancel,
            tx,
        })))
        .await
        .map_err(ApiError::internal)?;

    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_timestamp();
    let model_name = req.model;
    let starts_in_thinking = effort.thinking_enabled();

    if req.stream {
        let sse = build_openai_sse(
            rx,
            guard,
            state.tokenizer.clone(),
            completion_id,
            created,
            model_name,
            starts_in_thinking,
            stop_sequences,
            tool_schemas,
        );
        Ok(sse.into_response())
    } else {
        let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
        let resp = tokio::time::timeout(
            timeout_dur,
            collect_openai_json(
                rx,
                guard,
                state.tokenizer.clone(),
                completion_id,
                created,
                model_name,
                starts_in_thinking,
                stop_sequences,
                tool_schemas,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        Ok(Json(resp).into_response())
    }
}

/// Maximum simultaneous MTP-burst tokens coalesced into a single SSE decode+frame pass.
const MAX_SSE_COALESCE_TOKENS: usize = 16;

#[derive(Serialize)]
struct OpenAiContentDelta<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct OpenAiReasoningDelta<'a> {
    reasoning_content: &'a str,
}

#[allow(clippy::too_many_arguments)]
fn build_openai_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: qwen4_rs_tokenizer::Qwen4Tokenizer,
    completion_id: String,
    created: u64,
    model_name: String,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct SseState {
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        guard: RequestGuard,
        decoder: IncrementalDecoder,
        parser: StreamEventParser,
        completion_id: String,
        created: u64,
        model_name: String,
        /// Pre-serialized static chunk prefix up to `"delta":` to avoid per-token `Value` trees.
        chunk_prefix: String,
        /// Reusable JSON serialization scratch buffer (0 intermediate allocs per token).
        json_buf: Vec<u8>,
        /// Reusable token burst buffer for coalescing Lightning MTP multi-token steps.
        token_batch: Vec<u32>,
        /// Terminal event (`Done`/`Error`) observed while draining a token burst.
        deferred_terminal: Option<TokenEvent>,
        sent_role: bool,
        tool_index: usize,
        pending: VecDeque<Event>,
        finished: bool,
    }

    let escaped_id = serde_json::to_string(&completion_id).unwrap_or_else(|_| "\"\"".to_owned());
    let escaped_model = serde_json::to_string(&model_name).unwrap_or_else(|_| "\"\"".to_owned());
    let chunk_prefix = format!(
        r#"{{"id":{escaped_id},"object":"chat.completion.chunk","created":{created},"model":{escaped_model},"choices":[{{"index":0,"delta":"#
    );

    let initial = SseState {
        rx,
        guard,
        decoder: IncrementalDecoder::new(tokenizer),
        parser: StreamEventParser::new(starts_in_thinking, stop_sequences)
            .with_tool_schemas(tool_schemas),
        completion_id,
        created,
        model_name,
        chunk_prefix,
        json_buf: Vec::with_capacity(512),
        token_batch: Vec::with_capacity(MAX_SSE_COALESCE_TOKENS),
        deferred_terminal: None,
        sent_role: false,
        tool_index: 0,
        pending: VecDeque::with_capacity(8),
        finished: false,
    };

    let s = stream::unfold(initial, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok(ev), st));
            }
            if st.finished {
                return None;
            }
            if !st.sent_role {
                st.sent_role = true;
                st.json_buf.clear();
                st.json_buf.extend_from_slice(st.chunk_prefix.as_bytes());
                st.json_buf
                    .extend_from_slice(br#"{"role":"assistant"},"finish_reason":null}]}"#);
                let data = std::str::from_utf8(&st.json_buf).unwrap_or_default();
                return Some((Ok(Event::default().data(data)), st));
            }

            let ev = if let Some(deferred) = st.deferred_terminal.take() {
                deferred
            } else if let Some(ev) = st.rx.recv().await {
                ev
            } else {
                st.finished = true;
                return Some((Ok(Event::default().data("[DONE]")), st));
            };

            match ev {
                TokenEvent::Token(first_id) => {
                    st.token_batch.clear();
                    st.token_batch.push(first_id);
                    while st.token_batch.len() < MAX_SSE_COALESCE_TOKENS {
                        match st.rx.try_recv() {
                            Ok(TokenEvent::Token(id)) => st.token_batch.push(id),
                            Ok(other) => {
                                st.deferred_terminal = Some(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    let chunk_str = st.decoder.push_batch(&st.token_batch).unwrap_or_default();
                    if !chunk_str.is_empty() {
                        let parsed = st.parser.push(&chunk_str);
                        push_openai_deltas(
                            &mut st.pending,
                            &st.chunk_prefix,
                            &mut st.json_buf,
                            &mut st.tool_index,
                            parsed.deltas,
                        );
                        if parsed.hit_stop_sequence {
                            st.guard.cancel_now();
                        }
                    }
                }
                TokenEvent::Done {
                    stats,
                    saved_state_id,
                } => {
                    let tail = st.decoder.finish().unwrap_or_default();
                    let p1 = st.parser.push(&tail);
                    let p2 = st.parser.finish();
                    push_openai_deltas(
                        &mut st.pending,
                        &st.chunk_prefix,
                        &mut st.json_buf,
                        &mut st.tool_index,
                        p1.deltas,
                    );
                    push_openai_deltas(
                        &mut st.pending,
                        &st.chunk_prefix,
                        &mut st.json_buf,
                        &mut st.tool_index,
                        p2.deltas,
                    );

                    let finish = if st.parser.matched_stop_sequence().is_some() {
                        FinishReason::StopSequence
                    } else if st.parser.saw_tool_call() {
                        FinishReason::ToolCalls
                    } else {
                        stats.finish_reason
                    };
                    let mut final_chunk = json!({
                        "id": st.completion_id,
                        "object": "chat.completion.chunk",
                        "created": st.created,
                        "model": st.model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish.as_openai_str(),
                        }],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.generated_tokens,
                            "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": stats.cached_prefix_tokens,
                            }
                        }
                    });
                    if let Some(ref sid) = saved_state_id
                        && let Some(obj) = final_chunk.as_object_mut()
                    {
                        obj.insert("state_id".to_owned(), json!(sid.as_str()));
                    }
                    st.pending
                        .push_back(Event::default().data(final_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    let err_chunk = json!({
                        "error": { "type": "internal_error", "message": err }
                    });
                    st.pending
                        .push_back(Event::default().data(err_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.finished = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn push_openai_deltas(
    pending: &mut VecDeque<Event>,
    chunk_prefix: &str,
    json_buf: &mut Vec<u8>,
    tool_index: &mut usize,
    deltas: Vec<StreamDelta>,
) {
    for d in deltas {
        json_buf.clear();
        json_buf.extend_from_slice(chunk_prefix.as_bytes());
        match d {
            StreamDelta::Thinking(t) => {
                let _ = serde_json::to_writer(
                    &mut *json_buf,
                    &OpenAiReasoningDelta {
                        reasoning_content: &t,
                    },
                );
            }
            StreamDelta::Text(t) => {
                let _ = serde_json::to_writer(&mut *json_buf, &OpenAiContentDelta { content: &t });
            }
            StreamDelta::ToolCall(tc) => {
                let idx = *tool_index;
                *tool_index += 1;
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                let delta_val = json!({
                    "tool_calls": [{
                        "index": idx,
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": args_str,
                        }
                    }]
                });
                let _ = serde_json::to_writer(&mut *json_buf, &delta_val);
            }
        }
        json_buf.extend_from_slice(br#","finish_reason":null}]}"#);
        if let Ok(s) = std::str::from_utf8(json_buf) {
            pending.push_back(Event::default().data(s));
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn collect_openai_json(
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: qwen4_rs_tokenizer::Qwen4Tokenizer,
    completion_id: String,
    created: u64,
    model_name: String,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
) -> Result<Value, ApiError> {
    let has_stops = !stop_sequences.is_empty();
    let mut decoder = has_stops.then(|| IncrementalDecoder::new(tokenizer.clone()));
    let mut bulk_ids: Vec<u32> = if has_stops {
        Vec::new()
    } else {
        Vec::with_capacity(256)
    };
    let mut parser =
        StreamEventParser::new(starts_in_thinking, stop_sequences).with_tool_schemas(tool_schemas);
    let mut thinking = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    let mut apply = |deltas: Vec<StreamDelta>| {
        for d in deltas {
            match d {
                StreamDelta::Thinking(t) => thinking.push_str(&t),
                StreamDelta::Text(t) => content.push_str(&t),
                StreamDelta::ToolCall(tc) => tool_calls.push(tc),
            }
        }
    };

    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token(id) => {
                if let Some(ref mut dec) = decoder {
                    let s = dec
                        .push(id)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    let parsed = parser.push(&s);
                    apply(parsed.deltas);
                    if parsed.hit_stop_sequence {
                        guard.cancel_now();
                    }
                } else {
                    bulk_ids.push(id);
                }
            }
            TokenEvent::Done {
                stats,
                saved_state_id,
            } => {
                if let Some(ref mut dec) = decoder {
                    let tail = dec
                        .finish()
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    apply(parser.push(&tail).deltas);
                } else if !bulk_ids.is_empty() {
                    let full = tokenizer
                        .decode(&bulk_ids, false)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    apply(parser.push(&full).deltas);
                }
                apply(parser.finish().deltas);

                let finish = if parser.matched_stop_sequence().is_some() {
                    FinishReason::StopSequence
                } else if !tool_calls.is_empty() {
                    FinishReason::ToolCalls
                } else {
                    stats.finish_reason
                };
                let mut msg = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
                });
                if !thinking.is_empty()
                    && let Some(obj) = msg.as_object_mut()
                {
                    obj.insert("reasoning_content".to_owned(), Value::String(thinking));
                }
                if !tool_calls.is_empty()
                    && let Some(obj) = msg.as_object_mut()
                {
                    let formatted: Vec<Value> = tool_calls
                        .into_iter()
                        .map(|tc| {
                            let args_str = serde_json::to_string(&tc.arguments)
                                .unwrap_or_else(|_| "{}".to_owned());
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": args_str,
                                }
                            })
                        })
                        .collect();
                    obj.insert("tool_calls".to_owned(), Value::Array(formatted));
                }

                let mut resp = json!({
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish.as_openai_str(),
                    }],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": stats.cached_prefix_tokens,
                        }
                    }
                });
                if let Some(ref sid) = saved_state_id
                    && let Some(obj) = resp.as_object_mut()
                {
                    obj.insert("state_id".to_owned(), json!(sid.as_str()));
                }
                return Ok(resp);
            }
            TokenEvent::Error(err) => return Err(ApiError::internal(err)),
        }
    }

    Err(ApiError::internal(
        "inference stream terminated unexpectedly",
    ))
}

fn resolve_effort(
    alias: &qwen4_rs_core::VirtualModelAlias,
    requested_effort: Option<ReasoningEffort>,
    requested_thinking: Option<bool>,
) -> Result<ReasoningEffort, ApiError> {
    if !alias.allow_effort_override {
        return Ok(alias.reasoning_effort);
    }
    match (requested_thinking, requested_effort) {
        (Some(false), Some(e)) if e != ReasoningEffort::Off => Err(ApiError::bad_request(
            "conflicting enable_thinking=false and non-off reasoning_effort",
        )),
        (Some(false), _) => Ok(ReasoningEffort::Off),
        (Some(true), Some(ReasoningEffort::Off)) => Err(ApiError::bad_request(
            "conflicting enable_thinking=true and reasoning_effort=off",
        )),
        (Some(true), Some(e)) => Ok(e),
        (Some(true), None) => Ok(if alias.reasoning_effort == ReasoningEffort::Off {
            ReasoningEffort::High
        } else {
            alias.reasoning_effort
        }),
        (None, Some(e)) => Ok(e),
        (None, None) => Ok(alias.reasoning_effort),
    }
}

fn parse_response_format(
    fmt: Option<OpenAiResponseFormat>,
) -> Result<Option<ResponseConstraint>, ApiError> {
    let Some(f) = fmt else {
        return Ok(None);
    };
    match f.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(ResponseConstraint::JsonObject)),
        "json_schema" => {
            let spec = f
                .json_schema
                .ok_or_else(|| ApiError::bad_request("response_format.json_schema is required"))?;
            Ok(Some(ResponseConstraint::JsonSchema {
                name: spec.name,
                schema: spec.schema,
            }))
        }
        "regex" => {
            let pattern = f
                .pattern
                .ok_or_else(|| ApiError::bad_request("response_format.pattern is required"))?;
            Ok(Some(ResponseConstraint::Regex { pattern }))
        }
        "lark" => {
            let grammar = f
                .grammar
                .ok_or_else(|| ApiError::bad_request("response_format.grammar is required"))?;
            Ok(Some(ResponseConstraint::Lark { grammar }))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported response_format.type `{other}`"
        ))),
    }
}

fn convert_messages(raw: Vec<OpenAiMessage>) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::with_capacity(raw.len());
    for m in raw {
        let content = match m.content {
            None => String::new(),
            Some(OpenAiContent::Text(s)) => s,
            Some(OpenAiContent::Parts(parts)) => {
                let mut joined = String::new();
                for p in parts {
                    if p.kind == "text"
                        && let Some(t) = p.text
                    {
                        joined.push_str(&t);
                    }
                }
                joined
            }
        };
        let mut tool_calls = Vec::with_capacity(m.tool_calls.len());
        for tc in m.tool_calls {
            let arguments = match tc.function.arguments {
                Value::String(s) => serde_json::from_str(&s).unwrap_or_else(|_| json!({})),
                Value::Object(map) => Value::Object(map),
                _ => json!({}),
            };
            tool_calls.push(ChatToolCallMessage {
                id: tc.id,
                function: ChatToolFunction {
                    name: tc.function.name,
                    arguments,
                },
            });
        }
        out.push(ChatMessage {
            role: m.role,
            content,
            reasoning_content: m.reasoning_content,
            tool_calls,
            tool_call_id: m.tool_call_id,
        });
    }
    Ok(out)
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
