//! Incremental streaming parser for Qwen4 `<think>...</think>`, `<tool_call>...</tool_call>`,
//! and caller-specified stop sequences.

use qwen4_rs_core::ToolCall;
use uuid::Uuid;

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// Structured incremental delta emitted by [`StreamEventParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    /// Reasoning / thinking content inside `<think>...</think>`.
    Thinking(String),
    /// Normal assistant text content.
    Text(String),
    /// A completely parsed Qwen4 tool invocation.
    ToolCall(ToolCall),
}

/// Output of pushing one text chunk into [`StreamEventParser`].
#[derive(Debug, Default)]
pub struct ParseStep {
    /// Incremental structured deltas ready to emit to SSE clients.
    pub deltas: Vec<StreamDelta>,
    /// `true` if a caller-configured stop sequence was matched.
    pub hit_stop_sequence: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Thinking,
    Text,
    ToolCall,
}

/// Stateful incremental parser splitting Qwen4's raw token text stream into `Thinking`, `Text`,
/// and structured `ToolCall` deltas while buffering partial XML tags and stop sequences.
#[derive(Debug)]
pub struct StreamEventParser {
    mode: ParserMode,
    buf: String,
    tool_buf: String,
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    saw_tool_call: bool,
}

impl StreamEventParser {
    /// Creates a parser starting in `Thinking` mode when `starts_in_thinking` is `true`
    /// (because Qwen4's chat template ends with `<|im_start|>assistant\n<think>` when thinking
    /// is enabled, and `<think></think>` when thinking is off).
    #[must_use]
    pub fn new(starts_in_thinking: bool, stop_sequences: Vec<String>) -> Self {
        let max_stop_len = stop_sequences.iter().map(String::len).max().unwrap_or(0);
        Self {
            mode: if starts_in_thinking {
                ParserMode::Thinking
            } else {
                ParserMode::Text
            },
            buf: String::new(),
            tool_buf: String::new(),
            stop_sequences,
            max_stop_len,
            saw_tool_call: false,
        }
    }

    /// Returns `true` if at least one structured tool call was parsed during this stream.
    #[must_use]
    pub const fn saw_tool_call(&self) -> bool {
        self.saw_tool_call
    }

    /// Feeds newly decoded UTF-8 text into the parser and drains all safe deltas.
    pub fn push(&mut self, chunk: &str) -> ParseStep {
        let mut step = ParseStep::default();
        if chunk.is_empty() {
            return step;
        }
        self.buf.push_str(chunk);
        self.drain(&mut step, false);
        step
    }

    /// Flushes any remaining buffered text at end-of-stream.
    pub fn finish(&mut self) -> ParseStep {
        let mut step = ParseStep::default();
        self.drain(&mut step, true);
        step
    }

    fn drain(&mut self, step: &mut ParseStep, eof: bool) {
        loop {
            // Check caller stop sequences first when outside tool call XML.
            if self.mode != ParserMode::ToolCall
                && let Some(stop_pos) = self.find_earliest_stop()
            {
                let before = self.buf[..stop_pos].to_owned();
                self.buf.clear();
                self.emit_plain(&before, step);
                step.hit_stop_sequence = true;
                return;
            }

            match self.mode {
                ParserMode::Thinking => {
                    if let Some(pos) = self.buf.find(THINK_CLOSE) {
                        let thought = self.buf[..pos].to_owned();
                        self.buf.drain(..pos + THINK_CLOSE.len());
                        if !thought.is_empty() {
                            step.deltas.push(StreamDelta::Thinking(thought));
                        }
                        self.mode = ParserMode::Text;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        max_partial_suffix(&self.buf, &[THINK_CLOSE], self.max_stop_len)
                    };
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        let safe_len = floor_char_boundary(&self.buf, emit_len);
                        if safe_len > 0 {
                            let s = self.buf[..safe_len].to_owned();
                            self.buf.drain(..safe_len);
                            step.deltas.push(StreamDelta::Thinking(s));
                        }
                    }
                    return;
                }
                ParserMode::Text => {
                    let next_tool = self.buf.find(TOOL_OPEN);
                    let next_think = self.buf.find(THINK_OPEN);
                    match (next_tool, next_think) {
                        (Some(tp), Some(hp)) if hp < tp => {
                            let before = self.buf[..hp].to_owned();
                            self.buf.drain(..hp + THINK_OPEN.len());
                            if !before.is_empty() {
                                step.deltas.push(StreamDelta::Text(before));
                            }
                            self.mode = ParserMode::Thinking;
                            continue;
                        }
                        (Some(tp), _) => {
                            let before = self.buf[..tp].to_owned();
                            self.buf.drain(..tp + TOOL_OPEN.len());
                            if !before.is_empty() {
                                step.deltas.push(StreamDelta::Text(before));
                            }
                            self.tool_buf.clear();
                            self.mode = ParserMode::ToolCall;
                            continue;
                        }
                        (None, Some(hp)) => {
                            let before = self.buf[..hp].to_owned();
                            self.buf.drain(..hp + THINK_OPEN.len());
                            if !before.is_empty() {
                                step.deltas.push(StreamDelta::Text(before));
                            }
                            self.mode = ParserMode::Thinking;
                            continue;
                        }
                        (None, None) => {
                            let keep = if eof {
                                0
                            } else {
                                max_partial_suffix(
                                    &self.buf,
                                    &[TOOL_OPEN, THINK_OPEN],
                                    self.max_stop_len,
                                )
                            };
                            let emit_len = self.buf.len().saturating_sub(keep);
                            if emit_len > 0 {
                                let safe_len = floor_char_boundary(&self.buf, emit_len);
                                if safe_len > 0 {
                                    let s = self.buf[..safe_len].to_owned();
                                    self.buf.drain(..safe_len);
                                    step.deltas.push(StreamDelta::Text(s));
                                }
                            }
                            return;
                        }
                    }
                }
                ParserMode::ToolCall => {
                    if let Some(pos) = self.buf.find(TOOL_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + TOOL_CLOSE.len());
                        if let Some(tc) = parse_qwen4_tool_call(&self.tool_buf) {
                            self.saw_tool_call = true;
                            step.deltas.push(StreamDelta::ToolCall(tc));
                        } else if !self.tool_buf.is_empty() {
                            // Fall back to emitting raw text if malformed XML.
                            step.deltas.push(StreamDelta::Text(format!(
                                "{TOOL_OPEN}{}{TOOL_CLOSE}",
                                self.tool_buf
                            )));
                        }
                        self.tool_buf.clear();
                        self.mode = ParserMode::Text;
                        continue;
                    }
                    if eof {
                        self.tool_buf.push_str(&self.buf);
                        self.buf.clear();
                        if !self.tool_buf.is_empty() {
                            step.deltas
                                .push(StreamDelta::Text(format!("{TOOL_OPEN}{}", self.tool_buf)));
                            self.tool_buf.clear();
                        }
                        self.mode = ParserMode::Text;
                        return;
                    }
                    let keep = max_partial_suffix(&self.buf, &[TOOL_CLOSE], 0);
                    let move_len = self.buf.len().saturating_sub(keep);
                    if move_len > 0 {
                        let safe_len = floor_char_boundary(&self.buf, move_len);
                        if safe_len > 0 {
                            self.tool_buf.push_str(&self.buf[..safe_len]);
                            self.buf.drain(..safe_len);
                        }
                    }
                    return;
                }
            }
        }
    }

    fn emit_plain(&self, text: &str, step: &mut ParseStep) {
        if text.is_empty() {
            return;
        }
        match self.mode {
            ParserMode::Thinking => step.deltas.push(StreamDelta::Thinking(text.to_owned())),
            ParserMode::Text | ParserMode::ToolCall => {
                step.deltas.push(StreamDelta::Text(text.to_owned()));
            }
        }
    }

    fn find_earliest_stop(&self) -> Option<usize> {
        self.stop_sequences
            .iter()
            .filter_map(|stop| self.buf.find(stop.as_str()))
            .min()
    }
}

/// Parses Qwen4's native XML tool call payload:
/// ```text
/// <function=get_weather>
/// <parameter=city>
/// San Francisco
/// </parameter>
/// </function>
/// ```
/// Also supports JSON fallback `{"name": "...", "arguments": {...}}`.
fn parse_qwen4_tool_call(raw: &str) -> Option<ToolCall> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. JSON fallback (`{"name": ..., "arguments": ...}`).
    if trimmed.starts_with('{')
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(name) = val.get("name").and_then(serde_json::Value::as_str)
    {
        let arguments = val
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        return Some(ToolCall {
            id: format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]),
            name: name.to_owned(),
            arguments,
        });
    }

    // 2. Native Qwen4 XML `<function=NAME>...</function>`.
    let fn_open = trimmed.find("<function=")?;
    let after_eq = &trimmed[fn_open + "<function=".len()..];
    let fn_gt = after_eq.find('>')?;
    let fn_name = after_eq[..fn_gt].trim();
    if fn_name.is_empty() {
        return None;
    }

    let body_start = &after_eq[fn_gt + 1..];
    let body = body_start
        .find("</function>")
        .map_or(body_start, |end| &body_start[..end]);

    let mut args = serde_json::Map::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else {
            break;
        };
        let key = after_p[..p_gt].trim().to_owned();
        let val_rest = &after_p[p_gt + 1..];
        let Some(p_end) = val_rest.find("</parameter>") else {
            break;
        };
        let raw_val = val_rest[..p_end].trim();
        let parsed_val = serde_json::from_str::<serde_json::Value>(raw_val)
            .unwrap_or_else(|_| serde_json::Value::String(raw_val.to_owned()));
        args.insert(key, parsed_val);
        cursor = &val_rest[p_end + "</parameter>".len()..];
    }

    Some(ToolCall {
        id: format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]),
        name: fn_name.to_owned(),
        arguments: serde_json::Value::Object(args),
    })
}

/// Computes the longest suffix of `buf` that could be a prefix of any tag or stop sequence.
fn max_partial_suffix(buf: &str, tags: &[&str], max_stop_len: usize) -> usize {
    let mut keep = max_stop_len.saturating_sub(1);
    for tag in tags {
        let max_check = tag.len().saturating_sub(1).min(buf.len());
        for len in (1..=max_check).rev() {
            if buf.is_char_boundary(buf.len() - len) && tag.starts_with(&buf[buf.len() - len..]) {
                keep = keep.max(len);
                break;
            }
        }
    }
    keep.min(buf.len())
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::{StreamDelta, StreamEventParser};

    #[test]
    fn test_should_split_thinking_text_and_xml_tool_call_across_small_chunks() {
        let mut p = StreamEventParser::new(true, Vec::new());
        let stream = "Let me check.</think>Here is the \
                      result:\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</\
                      parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

        let mut thinking = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();

        for ch in stream.as_bytes().chunks(5) {
            let s = std::str::from_utf8(ch).expect("ascii chunk");
            for d in p.push(s).deltas {
                match d {
                    StreamDelta::Thinking(t) => thinking.push_str(&t),
                    StreamDelta::Text(t) => text.push_str(&t),
                    StreamDelta::ToolCall(tc) => tools.push(tc),
                }
            }
        }
        for d in p.finish().deltas {
            match d {
                StreamDelta::Thinking(t) => thinking.push_str(&t),
                StreamDelta::Text(t) => text.push_str(&t),
                StreamDelta::ToolCall(tc) => tools.push(tc),
            }
        }

        assert_eq!(thinking, "Let me check.");
        assert_eq!(text, "Here is the result:\n");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].arguments["city"], "Tokyo");
        assert_eq!(tools[0].arguments["days"], 3);
        assert!(p.saw_tool_call());
    }

    #[test]
    fn test_should_halt_cleanly_on_stop_sequence() {
        let mut p = StreamEventParser::new(false, vec!["STOP!".to_owned()]);
        let s1 = p.push("hello world ST");
        assert!(!s1.hit_stop_sequence);
        let s2 = p.push("OP! trailing");
        assert!(s2.hit_stop_sequence);

        let mut text = String::new();
        for d in s1.deltas.into_iter().chain(s2.deltas) {
            if let StreamDelta::Text(t) = d {
                text.push_str(&t);
            }
        }
        assert_eq!(text, "hello world ");
    }
}
