//! Anthropic Messages API (`POST /v1/messages`) compatible with Claude Code and Anthropic SDKs.
//!
//! Supports `thinking` blocks, `tool_use` / `tool_result` multi-turn flows, system prompts, and
//! full Anthropic SSE event framing (`message_start`, `content_block_start`/`delta`/`stop`,
//! `message_delta`, `message_stop`).

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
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
    ReasoningEffort, SamplingParams, StateId, ToolCall, ToolDefinition,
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

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicTextBlock {
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<AnthropicToolResultContent>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: AnthropicContent,
}

#[derive(Debug, Deserialize)]
struct AnthropicTool {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    input_schema: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicMessagesRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicTool>,
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
    /// Private extension: continue directly from a `/v1/state/snapshot` or `/v1/state/fork`
    /// handle.
    #[serde(default)]
    state_id: Option<StateId>,
    /// Private extension: save the post-generation hybrid state and return its handle.
    #[serde(default)]
    save_state: bool,
}

/// `POST /v1/messages` handler (Anthropic SSE + non-streaming JSON).
pub(crate) async fn create_message(
    State(state): State<AppState>,
    Json(req): Json<AnthropicMessagesRequest>,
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

    let effort = if alias.allow_effort_override {
        match req.thinking.as_ref().map(|t| t.kind.as_str()) {
            Some("enabled") => {
                if alias.reasoning_effort == ReasoningEffort::Off {
                    ReasoningEffort::High
                } else {
                    alias.reasoning_effort
                }
            }
            Some("disabled") => ReasoningEffort::Off,
            _ => alias.reasoning_effort,
        }
    } else {
        alias.reasoning_effort
    };

    let mut params = SamplingParams::default();
    params.temperature = req.temperature.unwrap_or(alias.default_temperature);
    params.top_p = req.top_p.unwrap_or(alias.default_top_p);
    params.top_k = req.top_k.unwrap_or(0);
    params.max_tokens = req.max_tokens;
    params.stop_sequences.clone_from(&req.stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    // N2 (`clade:REV-57`): acquire concurrency permit BEFORE tokenization so burst traffic cannot
    // exhaust CPU/RAM behind the semaphore gate.
    let permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::overloaded("server concurrency limit reached"))?;
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics), permit);

    let chat_messages = convert_anthropic_messages(req.system, req.messages);
    let tools: Vec<ToolDefinition> = req
        .tools
        .into_iter()
        .map(|t| ToolDefinition {
            kind: "function".to_owned(),
            function: json!({
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            }),
        })
        .collect();
    let tool_schemas = extract_tool_param_types(&tools);

    let (encoded, _) = prepare_prompt_and_guidance(
        &state.tokenizer,
        None,
        chat_messages,
        tools,
        effort,
        true,
        req.state_id.is_some(),
        None,
    )
    .await?;
    let input_tokens_est = encoded.token_ids.len();

    // P7 (`clade:REV-57`): reject requests whose prompt + max_tokens exceeds max_context_tokens.
    if input_tokens_est.saturating_add(params.max_tokens) > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({input_tokens_est}) + max_tokens ({}) exceeds max_context_tokens ({})",
            params.max_tokens, cfg.max_context_tokens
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
            matcher: None,
            matcher_activate_after: None,
            cancel,
            tx,
        })))
        .await
        .map_err(ApiError::internal)?;

    let msg_id = format!("msg_{}", Uuid::new_v4().simple());
    let model_name = req.model;
    let starts_in_thinking = effort.thinking_enabled();

    if req.stream {
        let sse = build_anthropic_sse(
            rx,
            guard,
            state.tokenizer.clone(),
            msg_id,
            model_name,
            input_tokens_est,
            starts_in_thinking,
            req.stop_sequences,
            tool_schemas,
        );
        Ok(sse.into_response())
    } else {
        let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
        let body = tokio::time::timeout(
            timeout_dur,
            collect_anthropic_json(
                rx,
                guard,
                state.tokenizer.clone(),
                msg_id,
                model_name,
                starts_in_thinking,
                req.stop_sequences,
                tool_schemas,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        Ok(Json(body).into_response())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking(usize),
    Text(usize),
}

/// Maximum simultaneous MTP-burst tokens coalesced into a single Anthropic SSE pass.
const MAX_SSE_COALESCE_TOKENS: usize = 16;

#[derive(Serialize)]
struct AnthropicThinkingDeltaEvent<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    delta: AnthropicThinkingDeltaBody<'a>,
}

#[derive(Serialize)]
struct AnthropicThinkingDeltaBody<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    thinking: &'a str,
}

#[derive(Serialize)]
struct AnthropicTextDeltaEvent<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    delta: AnthropicTextDeltaBody<'a>,
}

#[derive(Serialize)]
struct AnthropicTextDeltaBody<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[allow(clippy::too_many_arguments)]
fn build_anthropic_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: qwen4_rs_tokenizer::Qwen4Tokenizer,
    msg_id: String,
    model_name: String,
    input_tokens_est: usize,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct SseState {
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        guard: RequestGuard,
        decoder: IncrementalDecoder,
        parser: StreamEventParser,
        msg_id: String,
        model_name: String,
        input_tokens_est: usize,
        started: bool,
        active_block: ActiveBlock,
        next_block_index: usize,
        json_buf: Vec<u8>,
        token_batch: Vec<u32>,
        deferred_terminal: Option<TokenEvent>,
        pending: VecDeque<Event>,
        finished: bool,
    }

    let initial = SseState {
        rx,
        guard,
        decoder: IncrementalDecoder::new(tokenizer),
        parser: StreamEventParser::new(starts_in_thinking, stop_sequences)
            .with_tool_schemas(tool_schemas),
        msg_id,
        model_name,
        input_tokens_est,
        started: false,
        active_block: ActiveBlock::None,
        next_block_index: 0,
        json_buf: Vec::with_capacity(512),
        token_batch: Vec::with_capacity(MAX_SSE_COALESCE_TOKENS),
        deferred_terminal: None,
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
            if !st.started {
                st.started = true;
                let payload = json!({
                    "type": "message_start",
                    "message": {
                        "id": st.msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": st.model_name,
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {
                            "input_tokens": st.input_tokens_est,
                            "output_tokens": 0,
                        }
                    }
                });
                return Some((
                    Ok(Event::default()
                        .event("message_start")
                        .data(payload.to_string())),
                    st,
                ));
            }

            let ev = if let Some(deferred) = st.deferred_terminal.take() {
                deferred
            } else if let Some(ev) = st.rx.recv().await {
                ev
            } else {
                close_active_block(&mut st.pending, &mut st.active_block);
                st.pending.push_back(
                    Event::default()
                        .event("message_stop")
                        .data(r#"{"type":"message_stop"}"#),
                );
                st.finished = true;
                continue;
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
                    let s = st.decoder.push_batch(&st.token_batch).unwrap_or_default();
                    if !s.is_empty() {
                        let parsed = st.parser.push(&s);
                        push_anthropic_deltas(
                            &mut st.pending,
                            &mut st.active_block,
                            &mut st.next_block_index,
                            &mut st.json_buf,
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
                    push_anthropic_deltas(
                        &mut st.pending,
                        &mut st.active_block,
                        &mut st.next_block_index,
                        &mut st.json_buf,
                        p1.deltas,
                    );
                    push_anthropic_deltas(
                        &mut st.pending,
                        &mut st.active_block,
                        &mut st.next_block_index,
                        &mut st.json_buf,
                        p2.deltas,
                    );
                    close_active_block(&mut st.pending, &mut st.active_block);

                    let matched_stop = st.parser.matched_stop_sequence();
                    let finish = if matched_stop.is_some() {
                        FinishReason::StopSequence
                    } else if st.parser.saw_tool_call() {
                        FinishReason::ToolCalls
                    } else {
                        stats.finish_reason
                    };
                    let mut delta_payload = json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": finish.as_anthropic_str(),
                            "stop_sequence": matched_stop,
                        },
                        "usage": {
                            "output_tokens": stats.generated_tokens,
                        }
                    });
                    if let Some(ref sid) = saved_state_id
                        && let Some(obj) = delta_payload.as_object_mut()
                    {
                        obj.insert("state_id".to_owned(), json!(sid.as_str()));
                    }
                    st.pending.push_back(
                        Event::default()
                            .event("message_delta")
                            .data(delta_payload.to_string()),
                    );
                    st.pending.push_back(
                        Event::default()
                            .event("message_stop")
                            .data(r#"{"type":"message_stop"}"#),
                    );
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    st.pending.push_back(
                        Event::default().event("error").data(
                            json!({
                                "type": "error",
                                "error": { "type": "api_error", "message": err }
                            })
                            .to_string(),
                        ),
                    );
                    st.finished = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn close_active_block(pending: &mut VecDeque<Event>, active: &mut ActiveBlock) {
    let idx = match *active {
        ActiveBlock::None => return,
        ActiveBlock::Thinking(i) | ActiveBlock::Text(i) => i,
    };
    *active = ActiveBlock::None;
    pending.push_back(
        Event::default()
            .event("content_block_stop")
            .data(format!(r#"{{"type":"content_block_stop","index":{idx}}}"#)),
    );
}

fn push_anthropic_deltas(
    pending: &mut VecDeque<Event>,
    active: &mut ActiveBlock,
    next_index: &mut usize,
    json_buf: &mut Vec<u8>,
    deltas: Vec<StreamDelta>,
) {
    for d in deltas {
        match d {
            StreamDelta::Thinking(t) => {
                let idx = match *active {
                    ActiveBlock::Thinking(i) => i,
                    _ => {
                        close_active_block(pending, active);
                        let i = *next_index;
                        *next_index += 1;
                        *active = ActiveBlock::Thinking(i);
                        pending.push_back(
                            Event::default().event("content_block_start").data(format!(
                                r#"{{"type":"content_block_start","index":{i},"content_block":{{"type":"thinking","thinking":""}}}}"#
                            )),
                        );
                        i
                    }
                };
                json_buf.clear();
                let payload = AnthropicThinkingDeltaEvent {
                    kind: "content_block_delta",
                    index: idx,
                    delta: AnthropicThinkingDeltaBody {
                        kind: "thinking_delta",
                        thinking: &t,
                    },
                };
                if serde_json::to_writer(&mut *json_buf, &payload).is_ok()
                    && let Ok(s) = std::str::from_utf8(json_buf)
                {
                    pending.push_back(Event::default().event("content_block_delta").data(s));
                }
            }
            StreamDelta::Text(t) => {
                let idx = match *active {
                    ActiveBlock::Text(i) => i,
                    _ => {
                        close_active_block(pending, active);
                        let i = *next_index;
                        *next_index += 1;
                        *active = ActiveBlock::Text(i);
                        pending.push_back(
                            Event::default().event("content_block_start").data(format!(
                                r#"{{"type":"content_block_start","index":{i},"content_block":{{"type":"text","text":""}}}}"#
                            )),
                        );
                        i
                    }
                };
                json_buf.clear();
                let payload = AnthropicTextDeltaEvent {
                    kind: "content_block_delta",
                    index: idx,
                    delta: AnthropicTextDeltaBody {
                        kind: "text_delta",
                        text: &t,
                    },
                };
                if serde_json::to_writer(&mut *json_buf, &payload).is_ok()
                    && let Ok(s) = std::str::from_utf8(json_buf)
                {
                    pending.push_back(Event::default().event("content_block_delta").data(s));
                }
            }
            StreamDelta::ToolCall(tc) => {
                close_active_block(pending, active);
                let i = *next_index;
                *next_index += 1;
                let tool_id = tc.id.replace("call_", "toolu_");
                let input_json =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                pending.push_back(
                    Event::default().event("content_block_start").data(
                        json!({
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {
                                "type": "tool_use",
                                "id": tool_id,
                                "name": tc.name,
                                "input": {}
                            }
                        })
                        .to_string(),
                    ),
                );
                pending.push_back(
                    Event::default().event("content_block_delta").data(
                        json!({
                            "type": "content_block_delta",
                            "index": i,
                            "delta": { "type": "input_json_delta", "partial_json": input_json }
                        })
                        .to_string(),
                    ),
                );
                pending.push_back(
                    Event::default()
                        .event("content_block_stop")
                        .data(format!(r#"{{"type":"content_block_stop","index":{i}}}"#)),
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn collect_anthropic_json(
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: qwen4_rs_tokenizer::Qwen4Tokenizer,
    msg_id: String,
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
    let mut text = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    let mut apply = |deltas: Vec<StreamDelta>| {
        for d in deltas {
            match d {
                StreamDelta::Thinking(t) => thinking.push_str(&t),
                StreamDelta::Text(t) => text.push_str(&t),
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

                let mut blocks = Vec::new();
                if !thinking.is_empty() {
                    blocks.push(json!({ "type": "thinking", "thinking": thinking }));
                }
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                for tc in &tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": tc.id.replace("call_", "toolu_"),
                        "name": tc.name,
                        "input": tc.arguments,
                    }));
                }
                let matched_stop = parser.matched_stop_sequence();
                let finish = if matched_stop.is_some() {
                    FinishReason::StopSequence
                } else if !tool_calls.is_empty() {
                    FinishReason::ToolCalls
                } else {
                    stats.finish_reason
                };
                let mut resp = json!({
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": blocks,
                    "stop_reason": finish.as_anthropic_str(),
                    "stop_sequence": matched_stop,
                    "usage": {
                        "input_tokens": stats.prompt_tokens,
                        "output_tokens": stats.generated_tokens,
                        "cache_read_input_tokens": stats.cached_prefix_tokens,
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

fn convert_anthropic_messages(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s,
            AnthropicSystem::Blocks(bs) => bs
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if !sys_text.is_empty() {
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: sys_text,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            });
        }
    }

    for msg in messages {
        match msg.content {
            AnthropicContent::Text(s) => {
                out.push(ChatMessage {
                    role: msg.role,
                    content: s,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
            AnthropicContent::Blocks(blocks) => {
                // H6 (`clade:REV-57`): preserve exact content-block order so `tool_result` blocks
                // stay immediately adjacent to the preceding assistant `tool_calls` instead of
                // being pushed behind interleaved text blocks.
                let mut text = String::new();
                let mut thinking = String::new();
                let mut tool_calls = Vec::new();
                let role = msg.role;

                let flush_segment =
                    |out: &mut Vec<ChatMessage>,
                     role: &str,
                     text: &mut String,
                     thinking: &mut String,
                     tool_calls: &mut Vec<ChatToolCallMessage>| {
                        if !text.is_empty() || !thinking.is_empty() || !tool_calls.is_empty() {
                            out.push(ChatMessage {
                                role: role.to_owned(),
                                content: std::mem::take(text),
                                reasoning_content: (!thinking.is_empty())
                                    .then(|| std::mem::take(thinking)),
                                tool_calls: std::mem::take(tool_calls),
                                tool_call_id: None,
                            });
                        }
                    };

                for b in blocks {
                    match b {
                        AnthropicContentBlock::Text { text: t } => text.push_str(&t),
                        AnthropicContentBlock::Thinking { thinking: th } => thinking.push_str(&th),
                        AnthropicContentBlock::ToolUse { id, name, input } => {
                            let arguments = if input.is_object() { input } else { json!({}) };
                            tool_calls.push(ChatToolCallMessage {
                                id: Some(id),
                                function: ChatToolFunction { name, arguments },
                            });
                        }
                        AnthropicContentBlock::ToolResult {
                            tool_use_id,
                            content,
                        } => {
                            flush_segment(
                                &mut out,
                                &role,
                                &mut text,
                                &mut thinking,
                                &mut tool_calls,
                            );
                            let tr_text = match content {
                                None => String::new(),
                                Some(AnthropicToolResultContent::Text(s)) => s,
                                Some(AnthropicToolResultContent::Blocks(bs)) => bs
                                    .into_iter()
                                    .map(|x| x.text)
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                            };
                            out.push(ChatMessage {
                                role: "tool".to_owned(),
                                content: tr_text,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: Some(tool_use_id),
                            });
                        }
                    }
                }

                flush_segment(&mut out, &role, &mut text, &mut thinking, &mut tool_calls);
            }
        }
    }

    out
}
