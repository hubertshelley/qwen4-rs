//! Server-sent events: the `text/event-stream` framing, read as the bytes
//! arrive, and [`EventSource`], the one thing a stream of them is asked for.
//! The app's HTTP stack implements it off the engine thread
//! ([`super::sse_reqwest`]); a test scripts one.

use std::sync::Arc;

use tokio::sync::mpsc;

/// One event of a stream: the `event:` name, the `data:` lines joined with
/// newlines, and the `id:` when the stream sent one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    /// The `event:` field, when the stream named the event.
    pub event: Option<String>,
    /// The `data:` lines, joined with `\n`.
    pub data: String,
    /// The `id:` field, when the stream set one.
    pub id: Option<String>,
}

/// How a stream ended other than by closing after its last event.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SseError {
    /// The server refused the request.
    #[error("HTTP {status}: {body}")]
    Http {
        /// The status code.
        status: u16,
        /// The body, as text, cut to a sane length.
        body: String,
    },
    /// The connection failed or broke, or no bytes came for too long.
    #[error("{0}")]
    Transport(String),
}

/// Reads `text/event-stream` bytes as they arrive: what a chunk completes
/// becomes events; what it leaves unfinished stays buffered for the next.
///
/// Lines end with `\n`, `\r\n` or `\r`; a blank line dispatches the event
/// being read; `:` starts a comment (a keep-alive); several `data:` lines
/// join with `\n`; `retry:` and unknown fields are ignored. As the WHATWG
/// stream says, an event still being read when the stream ends is dropped.
#[derive(Debug, Default)]
pub struct SseParser {
    /// Bytes not yet split into a line.
    pending: Vec<u8>,
    /// The `event:` of the event being read.
    event: Option<String>,
    /// The `data:` lines of the event being read.
    data: Vec<String>,
    /// The `id:` of the event being read.
    id: Option<String>,
}

impl SseParser {
    /// Feeds `chunk` to the parser, appending the events it completes to
    /// `out`.
    pub fn feed(&mut self, chunk: &[u8], out: &mut Vec<SseEvent>) {
        self.pending.extend_from_slice(chunk);
        let mut line_start = 0;
        let mut index = 0;
        while index < self.pending.len() {
            let byte = self.pending[index];
            if byte != b'\n' && byte != b'\r' {
                index += 1;
                continue;
            }
            // A `\r` that ends the buffer may start a `\r\n`: it waits for the next chunk.
            if byte == b'\r' && index + 1 == self.pending.len() {
                break;
            }
            let line = self.pending[line_start..index].to_vec();
            self.line(&line, out);
            index += 1;
            if byte == b'\r' && self.pending.get(index) == Some(&b'\n') {
                index += 1;
            }
            line_start = index;
        }
        self.pending.drain(..line_start);
    }

    fn line(&mut self, line: &[u8], out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            self.dispatch(out);
            return;
        }
        if line[0] == b':' {
            return;
        }
        let line = String::from_utf8_lossy(line);
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line.as_ref(), ""),
        };
        match field {
            "event" => self.event = Some(value.to_owned()),
            "data" => self.data.push(value.to_owned()),
            "id" => self.id = Some(value.to_owned()),
            _ => {}
        }
    }

    fn dispatch(&mut self, out: &mut Vec<SseEvent>) {
        // An event with no data dispatches nothing (the WHATWG stream's rule).
        if !self.data.is_empty() {
            out.push(SseEvent {
                event: self.event.take(),
                data: self.data.join("\n"),
                id: self.id.take(),
            });
        }
        self.event = None;
        self.data.clear();
    }
}

/// What a stream is asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamRequest {
    /// The method (`GET`, `POST`).
    pub method: String,
    /// The absolute URL.
    pub url: String,
    /// The headers, in order.
    pub headers: Vec<(String, String)>,
    /// The body, when there is one.
    pub body: Option<String>,
}

impl StreamRequest {
    /// A `GET` of `url` with `headers`.
    #[must_use]
    pub fn get(url: impl Into<String>, headers: Vec<(String, String)>) -> Self {
        Self {
            method: "GET".to_owned(),
            url: url.into(),
            headers,
            body: None,
        }
    }

    /// A `POST` of `body` to `url` with `headers`.
    #[must_use]
    pub fn post(
        url: impl Into<String>,
        headers: Vec<(String, String)>,
        body: impl Into<String>,
    ) -> Self {
        Self {
            method: "POST".to_owned(),
            url: url.into(),
            headers,
            body: Some(body.into()),
        }
    }
}

/// One item of a stream: an event, or how the stream ended.
pub type EventItem = Result<SseEvent, SseError>;

/// Where a stream's items arrive; `None` once the stream is over.
pub type EventRx = mpsc::Receiver<EventItem>;

/// Opens a stream of server-sent events for a request. The receiver gets an
/// `Err` as its last item when the stream failed, then `None`; a stream that
/// ran to its end just ends. Dropping the receiver ends the request.
pub trait EventSource: Send + Sync + 'static {
    /// Opens `request`.
    fn open(&self, request: StreamRequest) -> EventRx;
}

/// A source of streams, shared.
pub type SharedEventSource = Arc<dyn EventSource>;

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn parse(chunks: &[&str]) -> Vec<SseEvent> {
        let mut parser = SseParser::default();
        let mut out = Vec::new();
        for chunk in chunks {
            parser.feed(chunk.as_bytes(), &mut out);
        }
        out
    }

    fn event(name: Option<&str>, data: &str) -> SseEvent {
        SseEvent {
            event: name.map(str::to_owned),
            data: data.to_owned(),
            id: None,
        }
    }

    #[test]
    fn test_should_read_named_events_and_data_only_events() {
        let events = parse(&["event: message_start\ndata: {\"a\":1}\n\ndata: x\n\n"]);
        assert_eq!(
            events,
            vec![event(Some("message_start"), "{\"a\":1}"), event(None, "x")]
        );
    }

    #[test]
    fn test_should_keep_a_line_split_across_chunks_until_it_ends() {
        let events = parse(&[
            "event: content_block_del",
            "ta\ndata: {\"te",
            "xt\":\"hi\"}\n\n",
        ]);
        assert_eq!(
            events,
            vec![event(Some("content_block_delta"), "{\"text\":\"hi\"}")]
        );
    }

    #[test]
    fn test_should_split_a_line_cut_inside_a_multibyte_character() {
        let bytes = "data: 你好\n\n".as_bytes();
        let cut = bytes.iter().position(|&b| b == 0xA0).unwrap_or(10);
        let mut parser = SseParser::default();
        let mut out = Vec::new();
        parser.feed(&bytes[..cut], &mut out);
        assert_eq!(out, Vec::new());
        parser.feed(&bytes[cut..], &mut out);
        assert_eq!(out, vec![event(None, "你好")]);
    }

    #[test]
    fn test_should_accept_crlf_and_cr_line_ends() {
        let events = parse(&["data: a\r\ndata: b\r\r", "data: c\r\n\r\n"]);
        assert_eq!(events, vec![event(None, "a\nb"), event(None, "c")]);
    }

    #[test]
    fn test_should_join_data_lines_and_drop_comments_and_unknown_fields() {
        let events =
            parse(&[": keep-alive\nid: 7\nretry: 500\nfoo: bar\ndata: one\ndata: two\n\n"]);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "one\ntwo");
        assert_eq!(events[0].id.as_deref(), Some("7"));
        assert_eq!(events[0].event, None);
    }

    #[test]
    fn test_should_drop_an_event_left_unfinished_at_the_end_of_the_stream() {
        let events = parse(&["data: done\n\ndata: unfinished\n"]);
        assert_eq!(events, vec![event(None, "done")]);
    }

    #[test]
    fn test_should_dispatch_an_event_with_data_but_no_name_after_a_comment_only_block() {
        let events = parse(&["event: ping\n\n", "data: x\n\n"]);
        // `event:` without `data:` dispatches nothing, and its name does not leak.
        assert_eq!(events, vec![event(None, "x")]);
    }
}
