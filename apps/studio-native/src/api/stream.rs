//! What the server's three inference protocols share: the options a request
//! is built from, the events every reply is read as, and the dispatch to a
//! protocol. The web Studio's `streamInference` is the reference.

use serde_json::Value;

use super::{
    dto::{ApiMode, ChatMessage, ChatSettings, Conversation, ReasoningEffort, ToolCall},
    sse::{SseEvent, StreamRequest},
};

/// The model aliases the web Studio lists until the server names its own.
pub const FALLBACK_MODELS: [(&str, &str); 3] = [
    ("qwen4-instant", "Fast non-thinking alias"),
    ("qwen4-reasoner", "Extended thinking alias"),
    ("qwen4-35b-a3b", "Balanced Qwen4-35B-A3B alias"),
];

/// The messages a request for `conversation` may take: what [`ChatMessage`]
/// says the API takes of `messages`, and only the part after the pinned
/// state when a fresh turn continues one (the web Studio's
/// `stateEncodedMessageCount` slice). A prefill continuation sends them all.
#[must_use]
pub fn history_for(
    messages: &[ChatMessage],
    conversation: &Conversation,
    continuing: bool,
) -> Vec<ChatMessage> {
    let from = if continuing {
        0
    } else {
        conversation.active_state_id.as_ref().map_or(0, |_| {
            conversation
                .state_encoded_message_count
                .unwrap_or(messages.len().saturating_sub(1))
                .min(messages.len())
        })
    };
    messages[from..]
        .iter()
        .filter(|message| message.is_sendable())
        .cloned()
        .collect()
}

/// Why the settings' JSON Schema cannot be asked for, when it cannot: the
/// web Studio refuses the request before it is made.
#[must_use]
pub fn invalid_schema(settings: &ChatSettings) -> Option<String> {
    if !settings.json_schema_enabled {
        return None;
    }
    serde_json::from_str::<Value>(&settings.json_schema_text)
        .err()
        .map(|error| format!("Invalid JSON Schema: {error}"))
}

/// Reads a reply's stream event by event, as `mode` says to: one per reply,
/// since the Anthropic protocol says a tool call across several events.
#[derive(Debug)]
pub enum Reducer {
    /// `/v1/messages`.
    Anthropic(super::anthropic::Reducer),
    /// `/v1/chat/completions`.
    Chat(super::openai::Reducer),
    /// `/v1/responses`.
    Responses,
}

impl Reducer {
    /// The reducer of `mode`.
    #[must_use]
    pub fn new(mode: ApiMode) -> Self {
        match mode {
            ApiMode::Anthropic => Self::Anthropic(super::anthropic::Reducer::default()),
            ApiMode::Chat => Self::Chat(super::openai::Reducer::default()),
            ApiMode::Responses => Self::Responses,
        }
    }

    /// Reads one event; what it means for the reply.
    #[must_use]
    pub fn push(&mut self, event: &SseEvent) -> Vec<StreamEvent> {
        match self {
            Self::Anthropic(reducer) => reducer.push(event),
            Self::Chat(reducer) => reducer.push(event),
            Self::Responses => super::responses::reduce(event),
        }
    }
}

/// What one streamed event means for the reply.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// The prompt's size, known at the start.
    Started {
        /// The prompt's tokens.
        input_tokens: u64,
        /// The prompt tokens read from the cache.
        cached_tokens: u64,
    },
    /// A piece of the model's reasoning.
    Thinking(String),
    /// A piece of the reply's text.
    Text(String),
    /// A tool the model called.
    ToolCall(ToolCall),
    /// The reply's size and why it ended.
    Finished {
        /// The reply's tokens.
        output_tokens: u64,
        /// Why the model stopped (`end_turn`, `max_tokens`).
        stop_reason: Option<String>,
        /// The state the server saved, when it keeps one.
        state_id: Option<String>,
        /// The Responses API's response id.
        response_id: Option<String>,
    },
    /// The reply is complete.
    Done,
    /// The server reported an error.
    Failed(String),
}

/// What a request asks for beyond the messages.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestOptions {
    /// The model alias.
    pub model: String,
    /// The most tokens the reply may hold.
    pub max_tokens: u32,
    /// The sampling temperature.
    pub temperature: f64,
    /// The nucleus sampling cutoff.
    pub top_p: f64,
    /// The presence penalty.
    pub presence_penalty: f64,
    /// The frequency penalty.
    pub frequency_penalty: f64,
    /// The system prompt, when the conversation starts.
    pub system: Option<String>,
    /// How much to think.
    pub reasoning_effort: ReasoningEffort,
    /// Whether the server saves a state for the reply.
    pub save_state: bool,
    /// The JSON Schema the reply must match, when one is set.
    pub json_schema: Option<Value>,
    /// The state a fresh turn continues from, when the server saved one.
    pub base_state_id: Option<String>,
    /// Whether this is a prefill continuation of a reply that ran out of
    /// tokens: the whole history goes, as the system prompt does not.
    pub prefill: bool,
}

impl RequestOptions {
    /// The options for a reply in `conversation` under `settings`. A fresh
    /// turn continues the conversation's saved state; a prefill continuation
    /// (`continuing`) sends the history instead. `max_tokens` is clamped so
    /// the prompt plus the reply fits the context, as the web Studio does.
    #[must_use]
    pub fn new(conversation: &Conversation, settings: &ChatSettings, continuing: bool) -> Self {
        Self::for_history(
            &history_for(&conversation.messages, conversation, continuing),
            conversation,
            settings,
            continuing,
        )
    }

    /// The options for a reply to `history` (what [`history_for`] kept) in
    /// `conversation` under `settings`; as [`Self::new`], with the prompt's
    /// size read from `history`.
    #[must_use]
    pub fn for_history(
        history: &[ChatMessage],
        conversation: &Conversation,
        settings: &ChatSettings,
        continuing: bool,
    ) -> Self {
        let prompt_chars = settings.system_prompt.len()
            + history
                .iter()
                .map(|message| message.content.len() + message.reasoning.len() + 32)
                .sum::<usize>();
        let prompt_tokens = (prompt_chars / 2 + 512) as u64;
        let max_tokens = u64::from(settings.max_tokens)
            .clamp(1024, 131_072_u64.saturating_sub(prompt_tokens).max(1024));
        let max_tokens = u32::try_from(max_tokens).unwrap_or(1024);
        Self {
            model: conversation.model.clone(),
            max_tokens,
            temperature: settings.temperature,
            top_p: settings.top_p,
            presence_penalty: settings.presence_penalty,
            frequency_penalty: settings.frequency_penalty,
            system: (!settings.system_prompt.trim().is_empty())
                .then(|| settings.system_prompt.trim().to_owned()),
            reasoning_effort: settings.reasoning_effort,
            save_state: settings.save_state,
            json_schema: if settings.json_schema_enabled {
                serde_json::from_str(&settings.json_schema_text).ok()
            } else {
                None
            },
            base_state_id: if continuing {
                None
            } else {
                conversation.active_state_id.clone()
            },
            prefill: continuing,
        }
    }
}

/// Whether a reply that stopped for `reason` ran out of tokens and may be
/// continued (the web Studio's `isTruncatedReason`).
#[must_use]
pub fn is_truncated(reason: Option<&str>) -> bool {
    matches!(reason, Some("length" | "max_tokens" | "incomplete"))
}

/// The path of `mode`'s endpoint on the server.
#[must_use]
pub fn path(mode: ApiMode) -> &'static str {
    match mode {
        ApiMode::Anthropic => "/v1/messages",
        ApiMode::Chat => "/v1/chat/completions",
        ApiMode::Responses => "/v1/responses",
    }
}

/// Builds the request for `history` in `mode`.
#[must_use]
pub fn build_request(
    mode: ApiMode,
    url: &str,
    headers: Vec<(String, String)>,
    history: &[ChatMessage],
    options: &RequestOptions,
) -> StreamRequest {
    match mode {
        ApiMode::Anthropic => super::anthropic::build_request(url, headers, history, options),
        ApiMode::Chat => super::openai::build_request(url, headers, history, options),
        ApiMode::Responses => super::responses::build_request(url, headers, history, options),
    }
}

/// Reads the JSON of an event's `data`; a frame that is not JSON reads as a
/// failure, as the web Studio's `parseSseJson` does.
pub(super) fn frame(event: &SseEvent) -> Result<Value, StreamEvent> {
    serde_json::from_str(&event.data)
        .map_err(|error| StreamEvent::Failed(format!("Malformed SSE JSON frame: {error}")))
}

/// The event's kind: its `type`, else its `event` name.
pub(super) fn kind<'a>(frame: &'a Value, event: &'a SseEvent) -> &'a str {
    frame["type"]
        .as_str()
        .or(event.event.as_deref())
        .unwrap_or_default()
}

/// A number at `path` in `frame`, 0 where there is none.
pub(super) fn number(frame: &Value, path: &[&str]) -> u64 {
    path.iter()
        .fold(frame, |value, key| &value[*key])
        .as_u64()
        .unwrap_or_default()
}

/// A string at `path` in `frame`, when there is one.
pub(super) fn text<'a>(frame: &'a Value, path: &[&str]) -> Option<&'a str> {
    path.iter().fold(frame, |value, key| &value[*key]).as_str()
}

/// A piece of text, as a `Text` or `Thinking` event when it is not empty.
pub(super) fn piece(thinking: bool, value: Option<&str>) -> Vec<StreamEvent> {
    match value.filter(|value| !value.is_empty()) {
        Some(value) if thinking => vec![StreamEvent::Thinking(value.to_owned())],
        Some(value) => vec![StreamEvent::Text(value.to_owned())],
        None => Vec::new(),
    }
}

/// The options as a JSON Schema format, when one is set.
pub(super) fn json_schema(options: &RequestOptions) -> Option<&Value> {
    options.json_schema.as_ref()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{super::dto::Role, *};

    fn conversation(messages: Vec<ChatMessage>) -> Conversation {
        Conversation {
            id: "c".to_owned(),
            user_id: "default".to_owned(),
            title: "T".to_owned(),
            model: "qwen4-instant".to_owned(),
            api_mode: ApiMode::Anthropic,
            messages,
            active_state_id: Some("s1".to_owned()),
            state_encoded_message_count: None,
            updated_at: 0,
        }
    }

    #[test]
    fn test_should_continue_the_saved_state_only_on_a_fresh_turn() {
        let chat = conversation(vec![ChatMessage::new("m".to_owned(), Role::User, "Hi")]);
        let settings = ChatSettings::default();
        let fresh = RequestOptions::new(&chat, &settings, false);
        let continuing = RequestOptions::new(&chat, &settings, true);
        assert_eq!(fresh.base_state_id.as_deref(), Some("s1"));
        assert_eq!(continuing.base_state_id, None);
        assert_eq!(fresh.max_tokens, 32_768);
    }

    #[test]
    fn test_should_clamp_max_tokens_so_prompt_and_reply_fit_the_context() {
        let long = "x".repeat(400_000);
        let chat = conversation(vec![ChatMessage::new("m".to_owned(), Role::User, long)]);
        let options = RequestOptions::new(&chat, &ChatSettings::default(), false);
        assert_eq!(options.max_tokens, 1024);
    }

    #[test]
    fn test_should_know_why_a_reply_stopped() {
        assert!(is_truncated(Some("max_tokens")));
        assert!(is_truncated(Some("length")));
        assert!(!is_truncated(Some("end_turn")));
        assert!(!is_truncated(None));
    }

    #[test]
    fn test_should_name_each_protocols_path() {
        assert_eq!(path(ApiMode::Anthropic), "/v1/messages");
        assert_eq!(path(ApiMode::Chat), "/v1/chat/completions");
        assert_eq!(path(ApiMode::Responses), "/v1/responses");
    }

    #[test]
    fn test_should_send_only_the_history_after_the_pinned_state_on_a_fresh_turn() {
        let mut messages = vec![
            ChatMessage::new("u".to_owned(), Role::User, "One"),
            ChatMessage::new("a".to_owned(), Role::Assistant, "Two"),
            ChatMessage::new("u".to_owned(), Role::User, "Three"),
        ];
        messages[2].id = "last".to_owned();
        let mut chat = conversation(messages.clone());
        chat.state_encoded_message_count = Some(2);
        let fresh = history_for(&messages, &chat, false);
        assert_eq!(fresh.len(), 1);
        assert_eq!(fresh[0].id, "last");
        // A prefill continuation sends it all; so does a conversation with no pin.
        assert_eq!(history_for(&messages, &chat, true).len(), 3);
        chat.active_state_id = None;
        assert_eq!(history_for(&messages, &chat, false).len(), 3);
        // Without the encoded count, the slice is the last message.
        chat.active_state_id = Some("s1".to_owned());
        chat.state_encoded_message_count = None;
        assert_eq!(history_for(&messages, &chat, false).len(), 1);
        // A failed reply and an empty one stay out, wherever they are.
        messages[2].error = Some("boom".to_owned());
        assert_eq!(history_for(&messages, &chat, false), Vec::new());
        messages[2].error = None;
        messages[1].content = String::new();
        chat.state_encoded_message_count = Some(0);
        assert_eq!(history_for(&messages, &chat, false).len(), 2);
    }

    #[test]
    fn test_should_refuse_a_schema_that_is_not_json_only_when_enabled() {
        let mut settings = ChatSettings::default();
        assert_eq!(invalid_schema(&settings), None);
        settings.json_schema_enabled = true;
        assert_eq!(invalid_schema(&settings), None);
        settings.json_schema_text = "{\"type\":".to_owned();
        let message = invalid_schema(&settings).unwrap_or_default();
        assert!(message.starts_with("Invalid JSON Schema:"), "{message}");
    }
}
