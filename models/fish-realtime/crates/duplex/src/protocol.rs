//! OpenAI Realtime GA WebSocket protocol messages (`clade:RFC-134`).

use serde::{Deserialize, Serialize};

use crate::audio::WireAudioFormat;

/// Client-to-server WebSocket event under `WS /v1/realtime`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
pub enum ClientEvent {
    /// Update session instructions, audio format, voice, or tool declarations.
    #[serde(rename = "session.update")]
    SessionUpdate {
        /// Updated session configuration fields.
        session: SessionUpdatePayload,
    },
    /// Append caller microphone audio chunk (base64 encoded).
    #[serde(rename = "input_audio_buffer.append")]
    InputAudioBufferAppend {
        /// Base64-encoded audio payload in the session's configured input format.
        audio: String,
    },
    /// Clear buffered input audio.
    #[serde(rename = "input_audio_buffer.clear")]
    InputAudioBufferClear,
    /// Inject a conversation item (e.g., function call output).
    #[serde(rename = "conversation.item.create")]
    ConversationItemCreate {
        /// Conversation item payload.
        item: serde_json::Value,
    },
    /// Request cancellation of an in-progress assistant response.
    #[serde(rename = "response.cancel")]
    ResponseCancel,
}

/// Configurable fields carried inside `session.update`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionUpdatePayload {
    /// System prompt instructions for Thinker.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Input audio wire format (`pcm16` or `g711_ulaw`).
    #[serde(default)]
    pub input_audio_format: Option<WireAudioFormat>,
    /// Output audio wire format (`pcm16` or `g711_ulaw`).
    #[serde(default)]
    pub output_audio_format: Option<WireAudioFormat>,
    /// Optional voice preset or cloned voice reference name for VoxCPM2.
    #[serde(default)]
    pub voice: Option<String>,
    /// Tool schemas exposed to Thinker.
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
}

/// Server-to-client WebSocket event under `WS /v1/realtime`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum ServerEvent {
    /// Emitted once immediately after WebSocket handshake.
    #[serde(rename = "session.created")]
    SessionCreated {
        /// Unique session identifier.
        session_id: String,
        /// Active model configuration.
        model: String,
    },
    /// Acknowledgement of `session.update`.
    #[serde(rename = "session.updated")]
    SessionUpdated {
        /// Session identifier.
        session_id: String,
    },
    /// Emitted when ATD detects caller speech onset / barge-in (`EV_TAKEN`).
    #[serde(rename = "input_audio_buffer.speech_started")]
    SpeechStarted {
        /// Audio clock offset in milliseconds.
        audio_start_ms: u64,
    },
    /// Emitted when ATD confirms caller turn end (`EV_TURN_END`).
    #[serde(rename = "input_audio_buffer.speech_stopped")]
    SpeechStopped {
        /// Audio clock offset in milliseconds.
        audio_end_ms: u64,
    },
    /// Emitted when ATD classifies caller-side audio as third-party (non-user) speech, i.e.
    /// someone other than the primary caller is speaking nearby (`<|background_third_party|>`).
    #[serde(rename = "input_audio_buffer.third_party_speech_started")]
    ThirdPartySpeechStarted {
        /// Audio clock offset in milliseconds.
        audio_start_ms: u64,
        /// ATD posterior probability for the third-party class on the detecting chunk
        /// (`0.0..=1.0`); omitted when only a decoded turn token was supplied.
        #[serde(skip_serializing_if = "Option::is_none")]
        confidence: Option<f32>,
    },
    /// Emitted when a third-party speech segment ends (ATD leaves the third-party class).
    #[serde(rename = "input_audio_buffer.third_party_speech_stopped")]
    ThirdPartySpeechStopped {
        /// Audio clock offset in milliseconds.
        audio_end_ms: u64,
    },
    /// Emitted when an assistant response starts playing to the caller.
    #[serde(rename = "response.created")]
    ResponseCreated {
        /// Unique response ID.
        response_id: String,
    },
    /// Base64 audio chunk emitted synchronously with transcript updates.
    #[serde(rename = "response.audio.delta")]
    ResponseAudioDelta {
        /// Response ID.
        response_id: String,
        /// Base64-encoded PCM16 (24 kHz) or G.711 μ-law (8 kHz) audio frame.
        delta: String,
    },
    /// Spoken transcript delta corresponding to audio actually played to the caller.
    #[serde(rename = "response.audio_transcript.delta")]
    ResponseAudioTranscriptDelta {
        /// Response ID.
        response_id: String,
        /// Transcript chunk.
        delta: String,
    },
    /// Tool call requested by Thinker.
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallArgumentsDone {
        /// Response ID.
        response_id: String,
        /// Call ID.
        call_id: String,
        /// Tool function name.
        name: String,
        /// JSON arguments string.
        arguments: String,
    },
    /// Emitted when a response completes or is interrupted via barge-in.
    #[serde(rename = "response.done")]
    ResponseDone {
        /// Response ID.
        response_id: String,
        /// `"completed"` or `"cancelled"`.
        status: &'static str,
        /// Exact transcript heard by the caller prior to completion or barge-in.
        heard_transcript: String,
    },
    /// Structured error event (connection remains alive unless fatal).
    #[serde(rename = "error")]
    Error {
        /// Error detail.
        error: ErrorBody,
    },
}

/// Structured OpenAI Realtime error payload.
#[derive(Debug, Clone, Serialize)]
pub struct ErrorBody {
    /// Machine-readable error code.
    pub code: &'static str,
    /// Human-readable description.
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_should_serialize_third_party_speech_events_with_stable_wire_names() {
        let started = ServerEvent::ThirdPartySpeechStarted {
            audio_start_ms: 640,
            confidence: Some(0.75),
        };
        let value = serde_json::to_value(&started).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            value.get("type").and_then(serde_json::Value::as_str),
            Some("input_audio_buffer.third_party_speech_started")
        );
        assert_eq!(
            value
                .get("audio_start_ms")
                .and_then(serde_json::Value::as_u64),
            Some(640)
        );
        let confidence = value
            .get("confidence")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_else(|| panic!("missing confidence: {value}"));
        assert!((confidence - 0.75).abs() < 1e-6);
        // Token-only path: confidence is omitted on the wire when unknown.
        let token_only = ServerEvent::ThirdPartySpeechStarted {
            audio_start_ms: 0,
            confidence: None,
        };
        let value = serde_json::to_value(&token_only).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            value.get("confidence").is_none(),
            "confidence must be omitted when unknown: {value}"
        );
        let stopped = ServerEvent::ThirdPartySpeechStopped { audio_end_ms: 1280 };
        let value = serde_json::to_value(&stopped).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            value.get("type").and_then(serde_json::Value::as_str),
            Some("input_audio_buffer.third_party_speech_stopped")
        );
        assert_eq!(
            value
                .get("audio_end_ms")
                .and_then(serde_json::Value::as_u64),
            Some(1280)
        );
    }
}
