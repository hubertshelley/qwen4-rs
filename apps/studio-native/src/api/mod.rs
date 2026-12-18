//! The server's API as this app uses it: request/response calls through NSH's
//! `fetch`, streams of server-sent events, and the one source streams are
//! opened through.

pub mod anthropic;
pub mod client;
pub mod decide;
pub mod download;
pub mod dto;
pub mod media;
pub mod multipart;
pub mod openai;
pub mod realtime;
pub mod responses;
pub mod sandbox;
pub mod speech;
pub mod sse;
pub mod sse_reqwest;
pub mod stream;

use std::{fmt::Write as _, sync::Arc};

use nsh_core::element::engine_context;

use self::sse::SharedEventSource;

/// The source this engine opens streams through, given by its host
/// (`EngineConfig::context`): a test scripts one. Without one, the app's HTTP
/// stack serves.
#[derive(Clone)]
pub struct Streams(pub SharedEventSource);

impl std::fmt::Debug for Streams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Streams(..)")
    }
}

/// The source to open a stream through: the engine's, else reqwest's.
#[must_use]
pub fn event_source() -> SharedEventSource {
    engine_context::<Streams>().map_or_else(
        || Arc::new(sse_reqwest::ReqwestSource::default()) as SharedEventSource,
        |streams| streams.0.clone(),
    )
}

/// A path segment that keeps its characters, as a URL wants them.
#[must_use]
pub fn encode_path(part: &str) -> String {
    let mut out = String::with_capacity(part.len());
    for byte in part.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(char::from(byte));
            }
            _ => {
                let _ = write!(out, "%{byte:02X}");
            }
        }
    }
    out
}
