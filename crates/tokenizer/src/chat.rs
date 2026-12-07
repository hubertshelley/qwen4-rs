//! Zero-Python Qwen4 tokenizer and `minijinja` chat template renderer.
//!
//! Runs once at startup on the synchronous setup path when loading `tokenizer.json` and
//! `chat_template.jinja`.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{collections::HashMap, fmt, path::Path, sync::Arc};

use minijinja::{Environment, Error as JinjaError, ErrorKind, Value, context, value::Serde};
use qwen4_rs_core::{ChatMessage, ReasoningEffort, ToolDefinition};
use tokenizers::{DecoderWrapper, Tokenizer};
use uuid::Uuid;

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
    /// Optional twin tokenizer with `"added_tokens": []` used to encode untrusted message text
    /// segments strictly as literal BPE subwords so user/tool payloads can never inject control
    /// tokens like `<|im_end|>` or `<tool_call>` (`clade:REV-57` H4).
    literal_inner: Option<Arc<Tokenizer>>,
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

/// Returns `true` when the trailing message is an assistant prefill (Anthropic / OpenAI
/// `continue_final_message` pattern: last message has `role == "assistant"`, no tool calls, and
/// non-empty `content` or `reasoning_content`).
#[must_use]
pub fn is_assistant_prefill(messages: &[ChatMessage]) -> bool {
    let Some(last) = messages.last() else {
        return false;
    };
    last.role == "assistant"
        && last.tool_calls.is_empty()
        && (!last.content.is_empty()
            || last
                .reasoning_content
                .as_deref()
                .is_some_and(|r| !r.is_empty()))
}

/// Returns `true` when the trailing message is an assistant prefill that already includes final
/// response `content` (meaning `<think>...</think>` has already closed and the stream parser
/// should emit subsequent tokens directly as visible text).
#[must_use]
pub fn assistant_prefill_has_content(messages: &[ChatMessage]) -> bool {
    is_assistant_prefill(messages) && messages.last().is_some_and(|last| !last.content.is_empty())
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
        let literal_inner = build_literal_tokenizer(&tokenizer).map(Arc::new);
        Ok(Self {
            inner: Arc::new(tokenizer),
            literal_inner,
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

    /// Encodes `text` strictly as literal subwords without matching added/special control tokens
    /// (`clade:REV-57` H4 anti-injection).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Tokenizer`] if encoding fails.
    pub fn encode_literal(&self, text: &str) -> Result<Vec<u32>> {
        let tok = self.literal_inner.as_deref().unwrap_or(&self.inner);
        let enc = tok
            .encode(text, false)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Renders a chat prompt and tokenizes it directly into token IDs with injection-proof
    /// segmented encoding (template control tags use special tokens; untrusted message text is
    /// encoded strictly literally via `encode_literal`, fixing `clade:REV-57` H4).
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
        if self.literal_inner.is_none() || messages.is_empty() {
            let rendered = self.render_chat(messages, tools, effort, add_generation_prompt)?;
            return self.encode(&rendered);
        }
        let (sanitized, prefix, payloads) = substitute_message_sentinels(messages);
        let rendered = self.render_chat(&sanitized, tools, effort, add_generation_prompt)?;
        self.encode_segmented(&rendered, &prefix, &payloads)
    }

    /// Renders and encodes a full chat prompt along with exact prefix-cache checkpoint offsets
    /// at the `system+tools` boundary and the pre-generation message boundary (before
    /// `<|im_start|>assistant\n<think>`), enabling high-hit-rate multi-turn prefix caching
    /// even in thinking modes (`clade:REV-57` C2) while enforcing `H4` anti-injection.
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
        // Native Assistant Message Prefill: when the trailing message is an assistant turn without
        // tool calls and `add_generation_prompt` is requested, render `messages[..n-1]` with the
        // assistant opening tag and append the partial assistant text literally WITHOUT
        // `<|im_end|>`. This preserves PrefixCache alignment and lets the model continue
        // byte-for-byte.
        if add_generation_prompt && is_assistant_prefill(messages) {
            let split = messages.len().saturating_sub(1);
            let prefix_msgs = messages.get(..split).unwrap_or_default();
            let last = messages.get(split);
            let mut base = self.encode_chat_with_checkpoints(prefix_msgs, tools, effort, true)?;
            if let Some(prefill) = last {
                if effort.thinking_enabled() {
                    if let Some(ref reasoning) = prefill.reasoning_content
                        && !reasoning.is_empty()
                    {
                        base.token_ids.extend(self.encode_literal(reasoning)?);
                    }
                    if !prefill.content.is_empty() {
                        base.token_ids.extend(self.encode("</think>\n\n")?);
                        base.token_ids
                            .extend(self.encode_literal(&prefill.content)?);
                    }
                } else if !prefill.content.is_empty() {
                    base.token_ids
                        .extend(self.encode_literal(&prefill.content)?);
                }
            }
            return Ok(base);
        }

        let (sanitized, prefix, payloads) = if self.literal_inner.is_some() && !messages.is_empty()
        {
            let (s, p, m) = substitute_message_sentinels(messages);
            (Some(s), p, m)
        } else {
            (None, String::new(), HashMap::new())
        };
        let render_msgs: &[ChatMessage] = sanitized.as_deref().unwrap_or(messages);
        let header_msgs = if render_msgs.first().is_some_and(|m| m.role == "system") {
            &render_msgs[..1]
        } else {
            &[]
        };

        let header_str = self.render_chat(header_msgs, tools, effort, false)?;
        let pre_gen_str = self.render_chat(render_msgs, tools, effort, false)?;
        let full_str = if add_generation_prompt {
            self.render_chat(render_msgs, tools, effort, true)?
        } else {
            pre_gen_str.clone()
        };

        let header_ids = self.encode_segmented(&header_str, &prefix, &payloads)?;
        let pre_gen_ids = self.encode_segmented(&pre_gen_str, &prefix, &payloads)?;
        let token_ids = if add_generation_prompt {
            self.encode_segmented(&full_str, &prefix, &payloads)?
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
        // For non-thinking long-context prompts (>= 16K), skip the redundant `pre_gen` checkpoint
        // 6 tokens before generation so we don't trigger a 1.8–3.6 GB CoW copy of the entire KV
        // buffer right before token 0; thinking mode always checkpoints `pre_gen` (C2).
        let keep_pre_gen = effort.thinking_enabled() || pre_gen_ids.len() < 16_384;
        if keep_pre_gen
            && !pre_gen_ids.is_empty()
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
    /// without duplicating the leading system/tools header (`clade:REV-57` C3) while enforcing
    /// `H4` anti-injection.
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
        if self.literal_inner.is_none() || new_messages.is_empty() {
            let rendered =
                self.render_chat_continuation(new_messages, effort, add_generation_prompt)?;
            return self.encode(&rendered);
        }
        let (sanitized, prefix, payloads) = substitute_message_sentinels(new_messages);
        let rendered = self.render_chat_continuation(&sanitized, effort, add_generation_prompt)?;
        self.encode_segmented(&rendered, &prefix, &payloads)
    }

    fn encode_segmented(
        &self,
        rendered: &str,
        prefix: &str,
        payloads: &HashMap<String, String>,
    ) -> Result<Vec<u32>> {
        if prefix.is_empty() || payloads.is_empty() || self.literal_inner.is_none() {
            return self.encode(rendered);
        }
        let mut out = Vec::new();
        let mut rest = rendered;
        while let Some(pos) = rest.find(prefix) {
            let trusted = &rest[..pos];
            if !trusted.is_empty() {
                out.extend(self.encode(trusted)?);
            }
            let after_prefix = &rest[pos..];
            if let Some(end_rel) = after_prefix.find('»') {
                let end = end_rel + '»'.len_utf8();
                let sentinel = &after_prefix[..end];
                if let Some(raw_payload) = payloads.get(sentinel) {
                    if !raw_payload.is_empty() {
                        out.extend(self.encode_literal(raw_payload)?);
                    }
                    rest = &after_prefix[end..];
                    continue;
                }
            }
            // Fallback if sentinel marker was somehow altered: encode literally.
            out.extend(self.encode_literal(&after_prefix[..prefix.len()])?);
            rest = &after_prefix[prefix.len()..];
        }
        if !rest.is_empty() {
            out.extend(self.encode(rest)?);
        }
        Ok(out)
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

/// Builds a twin `Tokenizer` with `"added_tokens": []` so message payloads can be encoded strictly
/// as literal BPE subwords without ever matching special control tokens (`clade:REV-57` H4).
/// Returns `None` if the source tokenizer has no added tokens (nothing to strip).
fn build_literal_tokenizer(tokenizer: &Tokenizer) -> Option<Tokenizer> {
    let raw_json = tokenizer.to_string(false).ok()?;
    let mut parsed: serde_json::Value = serde_json::from_str(&raw_json).ok()?;
    let added = parsed.get_mut("added_tokens")?.as_array_mut()?;
    if added.is_empty() {
        return None;
    }
    added.clear();
    let stripped_bytes = serde_json::to_vec(&parsed).ok()?;
    Tokenizer::from_bytes(&stripped_bytes).ok()
}

/// Substitutes untrusted message text fields with unique per-call sentinel markers so Jinja
/// template control tokens stay trusted while message data is tokenized strictly literally
/// (`clade:REV-57` H4).
fn substitute_message_sentinels(
    messages: &[ChatMessage],
) -> (Vec<ChatMessage>, String, HashMap<String, String>) {
    let nonce = Uuid::new_v4().simple().to_string();
    let prefix = format!("«Q4S:{nonce}:");
    let mut payloads = HashMap::new();
    let mut next_id = 0_usize;
    let mut alloc = |text: String| -> String {
        let key = format!("{prefix}{next_id}»");
        next_id += 1;
        payloads.insert(key.clone(), text);
        key
    };

    let mut sanitized = Vec::with_capacity(messages.len());
    for m in messages {
        let mut cloned = m.clone();
        if m.role == "assistant" {
            // Qwen4's Jinja template applies `| trim` to assistant `content` & `reasoning_content`
            // and checks `if not reasoning`. Mirror that exact logic before substituting sentinels.
            let c_trimmed = m.content.trim();
            cloned.content = if c_trimmed.is_empty() {
                String::new()
            } else {
                alloc(c_trimmed.to_owned())
            };
            cloned.reasoning_content = m.reasoning_content.as_deref().and_then(|r| {
                let r_trimmed = r.trim();
                if r_trimmed.is_empty() {
                    None
                } else {
                    Some(alloc(r_trimmed.to_owned()))
                }
            });
            for tc in &mut cloned.tool_calls {
                if let Some(obj) = tc.function.arguments.as_object_mut() {
                    for val in obj.values_mut() {
                        if let serde_json::Value::String(s) = val
                            && !s.is_empty()
                        {
                            *s = alloc(std::mem::take(s));
                        }
                    }
                }
            }
        } else if !m.content.is_empty() {
            cloned.content = alloc(m.content.clone());
        }
        sanitized.push(cloned);
    }

    (sanitized, prefix, payloads)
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

    #[test]
    fn test_should_detect_assistant_prefill_states() {
        use super::{assistant_prefill_has_content, is_assistant_prefill};

        let mk = |role: &str, content: &str| ChatMessage {
            role: role.to_owned(),
            content: content.to_owned(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        };

        let user_only = vec![mk("user", "Build a page")];
        assert!(!is_assistant_prefill(&user_only));
        assert!(!assistant_prefill_has_content(&user_only));

        let mid_thinking = vec![
            mk("user", "Build a page"),
            ChatMessage {
                role: "assistant".to_owned(),
                content: String::new(),
                reasoning_content: Some("Let me plan the CSS...".to_owned()),
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ];
        assert!(is_assistant_prefill(&mid_thinking));
        assert!(!assistant_prefill_has_content(&mid_thinking));

        let mid_html = vec![
            mk("user", "Build a page"),
            mk("assistant", "<html><body><div>"),
        ];
        assert!(is_assistant_prefill(&mid_html));
        assert!(assistant_prefill_has_content(&mid_html));
    }
}
