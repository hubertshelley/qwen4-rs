//! Zero-Python Qwen4 tokenizer and `minijinja` chat template renderer.
//!
//! Runs once at startup on the synchronous setup path when loading `tokenizer.json` and
//! `chat_template.jinja`.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{fmt, path::Path, sync::Arc};

use minijinja::{Environment, Error as JinjaError, ErrorKind, Value, context, value::Serde};
use qwen4_rs_core::{ChatMessage, ReasoningEffort, ToolDefinition};
use tokenizers::{DecoderWrapper, Tokenizer};

use crate::error::{Result, TokenizerError};

/// Minimal fallback Qwen4 chat template used only when `chat_template.jinja` is absent on disk.
const FALLBACK_QWEN4_TEMPLATE: &str = r#"{%- set effort = reasoning_effort | default('high') -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- set role = 'system' if message.role == 'developer' else message.role -%}
    {{- '<|im_start|>' + role + '\n' + (message.content | default('')) + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}"#;

/// Encoded chat prompt together with exact message-boundary prefix-cache checkpoint offsets.
#[derive(Debug, Clone)]
pub struct EncodedChatPrompt {
    /// Complete prompt token IDs ready for prefill.
    pub token_ids: Vec<u32>,
    /// Strictly ascending token offsets inside `token_ids` where reusable prefix checkpoints
    /// should be forked (e.g., `system+tools` boundary and pre-generation message boundary
    /// right before `<|im_start|>assistant\n<think>`).
    pub checkpoint_offsets: Vec<usize>,
}

/// Thread-safe Qwen4 tokenizer + compiled Jinja chat template engine.
#[derive(Clone)]
pub struct Qwen4Tokenizer {
    inner: Arc<Tokenizer>,
    jinja: Arc<Environment<'static>>,
    vocab_size: usize,
    is_byte_level: bool,
}

impl fmt::Debug for Qwen4Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4Tokenizer")
            .field("vocab_size", &self.vocab_size)
            .finish_non_exhaustive()
    }
}

impl Qwen4Tokenizer {
    /// Loads `tokenizer.json` and an optional `chat_template.jinja` file from disk.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError`] if `tokenizer.json` cannot be loaded or the Jinja template
    /// fails to compile.
    pub fn from_files(tokenizer_path: &Path, chat_template_path: Option<&Path>) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| TokenizerError::Tokenizer(format!("{}: {e}", tokenizer_path.display())))?;

        let raw_template = match chat_template_path {
            Some(path) if path.is_file() => {
                std::fs::read_to_string(path).map_err(|source| TokenizerError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
            }
            _ => FALLBACK_QWEN4_TEMPLATE.to_owned(),
        };

        Self::from_parts(tokenizer, &raw_template)
    }

    /// Constructs a [`Qwen4Tokenizer`] from an already-loaded HF [`Tokenizer`] and Jinja source.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Template`] if the Jinja template fails to compile.
    pub fn from_parts(tokenizer: Tokenizer, raw_template: &str) -> Result<Self> {
        let cleaned = strip_hf_generation_tags(raw_template);
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_template_owned("chat".to_owned(), cleaned)?;

        let vocab_size = tokenizer.get_vocab_size(true);
        let is_byte_level = matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_)));
        Ok(Self {
            inner: Arc::new(tokenizer),
            jinja: Arc::new(env),
            vocab_size,
            is_byte_level,
        })
    }

    /// Returns the total vocabulary size including added/special tokens.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns a reference to the underlying HuggingFace [`Tokenizer`].
    #[must_use]
    pub fn hf_tokenizer(&self) -> &Tokenizer {
        &self.inner
    }

    /// Renders a Qwen4 chat conversation via `chat_template.jinja`.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Template`] on template evaluation failure.
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let tmpl = self.jinja.get_template("chat")?;
        let tools_val = if tools.is_empty() {
            Value::UNDEFINED
        } else {
            Value::from(Serde(tools))
        };
        let rendered = tmpl.render(context! {
            messages => Value::from(Serde(messages)),
            tools => tools_val,
            enable_thinking => effort.thinking_enabled(),
            reasoning_effort => effort.as_template_str(),
            preserve_thinking => true,
            add_generation_prompt => add_generation_prompt,
        })?;
        Ok(rendered)
    }

    /// Renders a chat continuation (`state_id` follow-up) containing ONLY the new messages (and
    /// optional assistant generation prompt), stripping the duplicate leading system/tools header
    /// emitted by `chat_template.jinja` (`clade:REV-57` C3 / Decision 1).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Template`] on template evaluation failure.
    pub fn render_chat_continuation(
        &self,
        new_messages: &[ChatMessage],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let header = self.render_chat(&[], &[], effort, false)?;
        let full = self.render_chat(new_messages, &[], effort, add_generation_prompt)?;
        Ok(full.strip_prefix(&header).unwrap_or(&full).to_owned())
    }

    /// Encodes `text` into token IDs (`add_special_tokens = false` since chat templates emit
    /// explicit `<|im_start|>` / `<|im_end|>` control tokens).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Tokenizer`] if encoding fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Renders a chat prompt and tokenizes it directly into token IDs.
    ///
    /// # Errors
    ///
    /// Propagates template or encoding errors.
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        let rendered = self.render_chat(messages, tools, effort, add_generation_prompt)?;
        self.encode(&rendered)
    }

    /// Renders and encodes a full chat prompt along with exact prefix-cache checkpoint offsets
    /// at the `system+tools` boundary and the pre-generation message boundary (before
    /// `<|im_start|>assistant\n<think>`), enabling high-hit-rate multi-turn prefix caching
    /// even in thinking modes (`clade:REV-57` C2).
    ///
    /// # Errors
    ///
    /// Propagates template or encoding errors.
    pub fn encode_chat_with_checkpoints(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<EncodedChatPrompt> {
        let header_msgs = if messages.first().is_some_and(|m| m.role == "system") {
            &messages[..1]
        } else {
            &[]
        };
        let header_str = self.render_chat(header_msgs, tools, effort, false)?;
        let pre_gen_str = self.render_chat(messages, tools, effort, false)?;
        let full_str = if add_generation_prompt {
            self.render_chat(messages, tools, effort, true)?
        } else {
            pre_gen_str.clone()
        };

        let header_ids = self.encode(&header_str)?;
        let pre_gen_ids = self.encode(&pre_gen_str)?;
        let token_ids = if add_generation_prompt {
            self.encode(&full_str)?
        } else {
            pre_gen_ids.clone()
        };

        let mut checkpoint_offsets = Vec::with_capacity(2);
        if !header_ids.is_empty()
            && header_ids.len() < token_ids.len()
            && token_ids.get(..header_ids.len()) == Some(header_ids.as_slice())
        {
            checkpoint_offsets.push(header_ids.len());
        }
        if !pre_gen_ids.is_empty()
            && pre_gen_ids.len() < token_ids.len()
            && token_ids.get(..pre_gen_ids.len()) == Some(pre_gen_ids.as_slice())
            && checkpoint_offsets.last().copied() != Some(pre_gen_ids.len())
        {
            checkpoint_offsets.push(pre_gen_ids.len());
        }

        Ok(EncodedChatPrompt {
            token_ids,
            checkpoint_offsets,
        })
    }

    /// Renders and encodes ONLY the incremental messages for a `/v1/state/*` continuation
    /// without duplicating the leading system/tools header (`clade:REV-57` C3).
    ///
    /// # Errors
    ///
    /// Propagates template or encoding errors.
    pub fn encode_chat_continuation(
        &self,
        new_messages: &[ChatMessage],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        let rendered =
            self.render_chat_continuation(new_messages, effort, add_generation_prompt)?;
        self.encode(&rendered)
    }

    /// Looks up a single vocabulary / special token ID by exact text (e.g. `</think>` or
    /// `<|im_end|>`).
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Encodes the assistant message-end delimiter (`<|im_end|>\n`) used to finalize saved
    /// `/v1/state/*` snapshots cleanly to a message boundary (`clade:REV-57` Decision 1).
    ///
    /// # Errors
    ///
    /// Propagates tokenizer encoding errors.
    pub fn message_end_tokens(&self) -> Result<Vec<u32>> {
        if self.token_id("<|im_end|>").is_none() {
            return Ok(Vec::new());
        }
        self.encode("<|im_end|>\n")
    }

    /// Decodes a sequence of token IDs into UTF-8 text.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Tokenizer`] on decode failure.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))
    }
}

/// Strictly `O(1)` incremental UTF-8-safe BPE token-to-string decoder.
///
/// Decodes only the active 1..=4 token sliding window instead of re-decoding the full sequence,
/// eliminating `O(N^2)` CPU overhead on long reasoning responses while guaranteeing multi-byte
/// UTF-8 sequences split across tokens never emit spurious `U+FFFD` replacement characters.
#[derive(Debug)]
pub struct IncrementalDecoder {
    tokenizer: Qwen4Tokenizer,
    /// Previous committed token used as a spacing anchor for non-ByteLevel decoders (e.g.
    /// WordLevel / Metaspace). Unused on Qwen4's `ByteLevel` BPE decoder.
    anchor: Option<u32>,
    /// Cached UTF-8 byte length of `decode([anchor])`.
    anchor_bytes: usize,
    /// Unemitted tokens awaiting UTF-8 continuation bytes (typically 0..=3 tokens).
    pending: Vec<u32>,
    /// Reusable scratch buffer `[anchor?, ...pending]` to avoid per-token Vec allocations.
    scratch: Vec<u32>,
}

/// Hard cap on buffered incomplete tokens to prevent unbounded growth on malformed byte streams.
const MAX_PENDING_UTF8_TOKENS: usize = 16;

impl IncrementalDecoder {
    /// Creates a new `O(1)` incremental decoder backed by `tokenizer`.
    #[must_use]
    pub fn new(tokenizer: Qwen4Tokenizer) -> Self {
        Self {
            tokenizer,
            anchor: None,
            anchor_bytes: 0,
            pending: Vec::with_capacity(8),
            scratch: Vec::with_capacity(10),
        }
    }

    /// Pushes one generated token ID and returns the newly completed valid UTF-8 delta (empty if
    /// waiting for continuation bytes of a multi-byte UTF-8 sequence).
    ///
    /// # Errors
    ///
    /// Propagates tokenizer decode errors.
    pub fn push(&mut self, token_id: u32) -> Result<String> {
        self.push_batch(&[token_id])
    }

    /// Pushes a burst of generated token IDs (e.g., 2–3 Lightning MTP accepted tokens) and
    /// decodes the entire burst in a single `O(batch)` call.
    ///
    /// # Errors
    ///
    /// Propagates tokenizer decode errors.
    pub fn push_batch(&mut self, token_ids: &[u32]) -> Result<String> {
        if token_ids.is_empty() {
            return Ok(String::new());
        }
        self.pending.extend_from_slice(token_ids);

        if self.tokenizer.is_byte_level {
            let decoded = self.tokenizer.decode(&self.pending, false)?;
            if decoded.ends_with('\u{FFFD}') && self.pending.len() < MAX_PENDING_UTF8_TOKENS {
                return Ok(String::new());
            }
            self.pending.clear();
            return Ok(decoded);
        }

        self.scratch.clear();
        if let Some(a) = self.anchor {
            self.scratch.push(a);
        }
        self.scratch.extend_from_slice(&self.pending);

        let decoded = self.tokenizer.decode(&self.scratch, false)?;
        if decoded.ends_with('\u{FFFD}') && self.pending.len() < MAX_PENDING_UTF8_TOKENS {
            return Ok(String::new());
        }
        let delta = decoded
            .get(self.anchor_bytes..)
            .unwrap_or_default()
            .to_owned();
        if let Some(&last) = self.pending.last() {
            self.anchor = Some(last);
            self.anchor_bytes = self.tokenizer.decode(&[last], false)?.len();
        }
        self.pending.clear();
        Ok(delta)
    }

    /// Flushes any trailing buffered characters at end-of-stream.
    ///
    /// # Errors
    ///
    /// Propagates tokenizer decode errors.
    pub fn finish(&mut self) -> Result<String> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        if self.tokenizer.is_byte_level {
            let decoded = self.tokenizer.decode(&self.pending, false)?;
            self.pending.clear();
            return Ok(decoded);
        }
        self.scratch.clear();
        if let Some(a) = self.anchor {
            self.scratch.push(a);
        }
        self.scratch.extend_from_slice(&self.pending);
        let decoded = self.tokenizer.decode(&self.scratch, false)?;
        let delta = decoded
            .get(self.anchor_bytes..)
            .unwrap_or_default()
            .to_owned();
        self.pending.clear();
        Ok(delta)
    }
}

/// Strips HuggingFace `{%- generation -%}` / `{%- endgeneration -%}` assistant-mask markers that
/// standard Jinja2 / `minijinja` do not execute during inference rendering.
fn strip_hf_generation_tags(src: &str) -> String {
    let mut out = src.replace("{%- generation -%}", "");
    out = out.replace("{% generation %}", "");
    out = out.replace("{%- endgeneration -%}", "");
    out = out.replace("{% endgeneration %}", "");
    out
}

fn raise_exception(msg: String) -> std::result::Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
}

#[cfg(test)]
mod tests {
    use qwen4_rs_core::{ChatMessage, ReasoningEffort};

    use super::{FALLBACK_QWEN4_TEMPLATE, strip_hf_generation_tags};

    #[test]
    fn test_should_strip_hf_generation_tags_and_render_effort() {
        let raw = "a{%- generation -%}b{%- endgeneration -%}c";
        assert_eq!(strip_hf_generation_tags(raw), "abc");

        let mut env = minijinja::Environment::new();
        env.add_template("chat", FALLBACK_QWEN4_TEMPLATE)
            .expect("template should compile");
        let msgs = vec![ChatMessage {
            role: "user".to_owned(),
            content: "Hello".to_owned(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }];
        let off = env
            .get_template("chat")
            .expect("tmpl")
            .render(minijinja::context! {
                messages => minijinja::Value::from(minijinja::value::Serde(&msgs)),
                reasoning_effort => ReasoningEffort::Off.as_template_str(),
                add_generation_prompt => true,
            })
            .expect("render off");
        assert!(off.contains("Reasoning effort is set to off."));
        assert!(off.ends_with("<|im_start|>assistant\n<think></think>"));

        let high = env
            .get_template("chat")
            .expect("tmpl")
            .render(minijinja::context! {
                messages => minijinja::Value::from(minijinja::value::Serde(&msgs)),
                reasoning_effort => ReasoningEffort::High.as_template_str(),
                add_generation_prompt => true,
            })
            .expect("render high");
        assert!(high.contains("Reasoning effort is set to high."));
        assert!(high.ends_with("<|im_start|>assistant\n<think>"));
    }
}
