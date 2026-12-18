//! `/v1/chat/completions` (the `OpenAI` Chat Completions API the server
//! serves): the request the web Studio sends, and what each streamed chunk
//! means for the reply.

use std::collections::HashMap;

use serde_json::{Value, json};

use super::{
    dto::{ChatMessage, ReasoningEffort, Role, ToolCall},
    sse::{SseEvent, StreamRequest},
    stream::{RequestOptions, StreamEvent, frame, json_schema, number, piece},
};

/// A tool call being streamed: the chunk that named it, then the pieces of
/// its arguments, by `tool_calls[].index`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct PendingCall {
    id: String,
    name: String,
    arguments: String,
}

/// Reads the `/v1/chat/completions` stream, keeping each tool call's
/// arguments as its chunks arrive; the call goes out once, when the choice
/// finishes.
#[derive(Debug, Default)]
pub struct Reducer {
    /// The tool calls being streamed, by their index in `delta.tool_calls`.
    pending: HashMap<usize, PendingCall>,
}

impl Reducer {
    /// Reads one chunk: `[DONE]` ends the reply; a chunk with a
    /// `finish_reason` finishes it; a later chunk may carry the usage on its
    /// own. An event that means nothing here reads as nothing.
    #[must_use]
    pub fn push(&mut self, event: &SseEvent) -> Vec<StreamEvent> {
        if event.data.trim() == "[DONE]" {
            let mut events = self.take_calls();
            events.push(StreamEvent::Done);
            return events;
        }
        let parsed = frame(event);
        let frame: Value = match parsed {
            Ok(frame) => frame,
            Err(event) => return vec![event],
        };
        let mut events = Vec::new();
        if let Some(message) = text_of_error(&frame) {
            return vec![StreamEvent::Failed(message)];
        }
        let state_id = kind_or_state(&frame, event);
        if !frame["usage"].is_null() {
            events.push(StreamEvent::Started {
                input_tokens: number(&frame, &["usage", "prompt_tokens"]),
                cached_tokens: number(&frame, &["usage", "prompt_tokens_details", "cached_tokens"]),
            });
        }
        if let Some(choice) = frame["choices"]
            .as_array()
            .and_then(|choices| choices.first())
        {
            if let Some(delta) = choice.get("delta") {
                events.extend(piece(true, delta["reasoning_content"].as_str()));
                events.extend(piece(false, delta["content"].as_str()));
                self.gather(delta["tool_calls"].as_array());
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                events.extend(self.take_calls());
                events.push(StreamEvent::Finished {
                    output_tokens: number(&frame, &["usage", "completion_tokens"]),
                    stop_reason: Some(reason.to_owned()),
                    state_id,
                    response_id: None,
                });
            }
        } else if !frame["usage"].is_null() {
            // The usage chunk after the last choice: the reply's size.
            events.push(StreamEvent::Finished {
                output_tokens: number(&frame, &["usage", "completion_tokens"]),
                stop_reason: None,
                state_id,
                response_id: None,
            });
        }
        events
    }

    /// Folds a chunk's `tool_calls` into the calls being gathered.
    fn gather(&mut self, calls: Option<&Vec<Value>>) {
        for (position, call) in calls.into_iter().flatten().enumerate() {
            let index = call["index"]
                .as_u64()
                .and_then(|index| usize::try_from(index).ok())
                .unwrap_or(position);
            let function = &call["function"];
            let pending = self.pending.entry(index).or_default();
            if let Some(id) = call["id"].as_str().filter(|id| !id.is_empty()) {
                id.clone_into(&mut pending.id);
            }
            if let Some(name) = function["name"].as_str().filter(|name| !name.is_empty()) {
                name.clone_into(&mut pending.name);
            }
            if let Some(arguments) = function["arguments"].as_str() {
                pending.arguments.push_str(arguments);
            }
        }
    }

    /// The calls gathered so far, in order; none with a name stay out.
    fn take_calls(&mut self) -> Vec<StreamEvent> {
        let mut calls: Vec<(usize, PendingCall)> = self.pending.drain().collect();
        calls.sort_by_key(|(index, _)| *index);
        calls
            .into_iter()
            .filter(|(_, call)| !call.name.is_empty())
            .map(|(_, call)| {
                StreamEvent::ToolCall(ToolCall {
                    id: call.id,
                    name: call.name,
                    arguments: if call.arguments.is_empty() {
                        "{}".to_owned()
                    } else {
                        call.arguments
                    },
                })
            })
            .collect()
    }
}

/// Makes the request for `history`: the system prompt as a `system` message
/// first, an assistant's reasoning as `reasoning_content`, and usage with the
/// stream.
#[must_use]
pub fn build_request(
    url: &str,
    headers: Vec<(String, String)>,
    history: &[ChatMessage],
    options: &RequestOptions,
) -> StreamRequest {
    let mut messages = Vec::new();
    if !options.prefill
        && let Some(system) = options
            .system
            .as_deref()
            .map(str::trim)
            .filter(|system| !system.is_empty())
    {
        messages.push(json!({ "role": "system", "content": system }));
    }
    for message in history {
        let mut entry = json!({ "role": message.role, "content": message.content });
        if message.role == Role::Assistant && !message.reasoning.is_empty() {
            entry["reasoning_content"] = json!(message.reasoning);
        }
        messages.push(entry);
    }
    let mut payload = json!({
        "model": options.model,
        "messages": messages,
        "temperature": options.temperature,
        "top_p": options.top_p,
        "max_tokens": options.max_tokens,
        "presence_penalty": options.presence_penalty,
        "frequency_penalty": options.frequency_penalty,
        "stream": true,
        "stream_options": { "include_usage": true },
        "save_state": options.save_state,
    });
    if options.reasoning_effort != ReasoningEffort::Auto {
        payload["reasoning_effort"] = json!(options.reasoning_effort);
    }
    if let Some(schema) = json_schema(options) {
        payload["response_format"] = json!({
            "type": "json_schema",
            "json_schema": { "name": "custom_output", "schema": schema },
        });
    }
    if let Some(state_id) = options.base_state_id.as_deref() {
        payload["state_id"] = json!(state_id);
    }
    StreamRequest::post(url, headers, payload.to_string())
}

fn text_of_error(frame: &Value) -> Option<String> {
    frame["error"]["message"].as_str().map(str::to_owned)
}

fn kind_or_state(frame: &Value, _event: &SseEvent) -> Option<String> {
    frame["state_id"].as_str().map(str::to_owned)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn data(data: &str) -> SseEvent {
        SseEvent {
            event: None,
            data: data.to_owned(),
            id: None,
        }
    }

    fn read(chunks: &[SseEvent]) -> Vec<StreamEvent> {
        let mut reducer = Reducer::default();
        chunks
            .iter()
            .flat_map(|chunk| reducer.push(chunk))
            .collect()
    }

    #[test]
    fn test_should_read_a_reply_from_its_chunks_and_end_on_done() {
        let chunks = [
            data(r#"{"choices":[{"delta":{"reasoning_content":"hmm"},"finish_reason":null}]}"#),
            data(r#"{"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}"#),
            data(r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"state_id":"s9"}"#),
            data(
                r#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":1}}}"#,
            ),
            data("[DONE]"),
        ];
        let reduced = read(&chunks);
        assert_eq!(
            reduced,
            vec![
                StreamEvent::Thinking("hmm".to_owned()),
                StreamEvent::Text("Hi".to_owned()),
                StreamEvent::Finished {
                    output_tokens: 0,
                    stop_reason: Some("stop".to_owned()),
                    state_id: Some("s9".to_owned()),
                    response_id: None,
                },
                StreamEvent::Started {
                    input_tokens: 3,
                    cached_tokens: 1
                },
                StreamEvent::Finished {
                    output_tokens: 5,
                    stop_reason: None,
                    state_id: None,
                    response_id: None,
                },
                StreamEvent::Done,
            ]
        );
    }

    #[test]
    fn test_should_gather_a_tool_calls_arguments_from_its_chunks_until_the_choice_finishes() {
        let chunks = [
            data(
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"search","arguments":""}}]},"finish_reason":null}]}"#,
            ),
            data(
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"q\":"}}]},"finish_reason":null}]}"#,
            ),
            data(
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \"rust\"}"}}]},"finish_reason":"tool_calls"}],"state_id":"s3"}"#,
            ),
            data("[DONE]"),
        ];
        assert_eq!(
            read(&chunks),
            vec![
                StreamEvent::ToolCall(ToolCall {
                    id: "call_1".to_owned(),
                    name: "search".to_owned(),
                    arguments: r#"{"q": "rust"}"#.to_owned(),
                }),
                StreamEvent::Finished {
                    output_tokens: 0,
                    stop_reason: Some("tool_calls".to_owned()),
                    state_id: Some("s3".to_owned()),
                    response_id: None,
                },
                StreamEvent::Done,
            ]
        );
    }

    #[test]
    fn test_should_build_the_request_with_a_system_message_reasoning_and_usage() {
        let request = build_request(
            "http://127.0.0.1:8420/v1/chat/completions",
            Vec::new(),
            &[
                ChatMessage::new("u".to_owned(), Role::User, "Hi"),
                ChatMessage {
                    reasoning: "thinking".to_owned(),
                    ..ChatMessage::new("a".to_owned(), Role::Assistant, "Hello")
                },
                ChatMessage::new("u2".to_owned(), Role::User, "More"),
            ],
            &RequestOptions {
                model: "qwen4-reasoner".to_owned(),
                max_tokens: 2048,
                temperature: 0.2,
                top_p: 0.9,
                presence_penalty: 0.1,
                frequency_penalty: 0.2,
                system: Some("Be brief.".to_owned()),
                reasoning_effort: ReasoningEffort::High,
                save_state: true,
                json_schema: None,
                base_state_id: None,
                prefill: false,
            },
        );
        let body: Value = serde_json::from_str(request.body.as_deref().unwrap()).unwrap();
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][2]["reasoning_content"], "thinking");
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["reasoning_effort"], "high");
        assert_eq!(body["presence_penalty"], 0.1);
    }

    #[test]
    fn test_should_read_an_error_chunk() {
        assert_eq!(
            read(&[data(r#"{"error":{"message":"nope"}}"#)]),
            vec![StreamEvent::Failed("nope".to_owned())]
        );
    }
}
