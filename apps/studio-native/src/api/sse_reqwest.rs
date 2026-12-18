//! [`EventSource`] on reqwest. The stream is read off the engine thread, on
//! the engine's tokio runtime (`background`), and its events cross back on a
//! bounded channel: a slow reader stops the reads, and the backpressure
//! reaches the socket. Dropping the receiver ends the request.

use std::time::Duration;

use futures_util::StreamExt;
use nsh_core::prelude::background;
use tokio::sync::mpsc;

use super::sse::{EventItem, EventRx, EventSource, SseError, SseParser, StreamRequest};

/// How many events may wait for the engine thread.
const QUEUE: usize = 64;

/// Reads streams with reqwest.
#[derive(Debug, Clone, Copy)]
pub struct ReqwestSource {
    /// How long a stream may send nothing before it counts as broken (the
    /// server keeps its streams alive every 15 s).
    idle_timeout: Duration,
}

impl Default for ReqwestSource {
    fn default() -> Self {
        Self {
            idle_timeout: Duration::from_secs(45),
        }
    }
}

impl EventSource for ReqwestSource {
    fn open(&self, request: StreamRequest) -> EventRx {
        let (tx, rx) = mpsc::channel(QUEUE);
        let idle = self.idle_timeout;
        background(async move {
            if let Err(error) = stream(request, idle, &tx).await {
                let _ = tx.send(Err(error)).await;
            }
        });
        rx
    }
}

async fn stream(
    request: StreamRequest,
    idle: Duration,
    tx: &mpsc::Sender<EventItem>,
) -> Result<(), SseError> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .build()
        .map_err(transport)?;
    let method = reqwest::Method::from_bytes(request.method.as_bytes()).map_err(transport)?;
    let mut builder = client.request(method, &request.url);
    for (name, value) in &request.headers {
        builder = builder.header(name, value);
    }
    if let Some(body) = request.body {
        builder = builder.body(body);
    }
    let response = builder.send().await.map_err(transport)?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        let body: String = body.chars().take(500).collect();
        return Err(SseError::Http {
            status: status.as_u16(),
            body,
        });
    }
    let mut bytes = response.bytes_stream();
    let mut parser = SseParser::default();
    let mut events = Vec::new();
    loop {
        let chunk = match tokio::time::timeout(idle, bytes.next()).await {
            Ok(Some(Ok(chunk))) => chunk,
            Ok(Some(Err(error))) => return Err(transport(error)),
            Ok(None) => return Ok(()),
            Err(_) => {
                return Err(SseError::Transport(format!(
                    "no bytes for {} s",
                    idle.as_secs()
                )));
            }
        };
        parser.feed(&chunk, &mut events);
        for event in events.drain(..) {
            if tx.send(Ok(event)).await.is_err() {
                // The reader is gone: the request ends with it.
                return Ok(());
            }
        }
    }
}

fn transport(error: impl std::fmt::Display) -> SseError {
    SseError::Transport(error.to_string())
}
