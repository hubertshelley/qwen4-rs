//! Interactive and one-shot terminal chat client (`qwen4 chat`) streaming SSE from a running
//! `qwen4 serve` server (OpenAI `/v1/chat/completions`).

use std::{
    io::{self, Write},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::{
    Client,
    header::{AUTHORIZATION, HeaderValue},
};
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};
use url::Url;

/// Maximum error response bytes read on non-2xx API responses.
const MAX_ERROR_BODY_BYTES: usize = 8 * 1024;

/// Options for `qwen4 chat`.
#[derive(Debug)]
pub struct ChatCliOptions {
    /// Base URL of a running `qwen4 serve` instance (default: `http://127.0.0.1:8080`).
    pub url: String,
    /// Virtual model alias (`qwen4-instant`, `qwen4-reasoner`, `qwen4-35b-a3b`).
    pub model: String,
    /// Optional system prompt.
    pub system: Option<String>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum tokens per reply.
    pub max_tokens: usize,
    /// Optional reasoning effort (`off`, `low`, `high`, `xhigh`).
    pub reasoning_effort: Option<String>,
    /// Optional Bearer API key.
    pub api_key: Option<SecretString>,
    /// Optional one-shot prompt; if `None`, enters an interactive multi-turn REPL.
    pub prompt: Option<String>,
}

/// Runs either a one-shot prompt or an interactive terminal REPL against a running `qwen4 serve`
/// server.
///
/// # Errors
///
/// Returns an error if the server URL is invalid, unreachable, or returns an API error.
pub async fn run_chat(opts: ChatCliOptions) -> Result<()> {
    let base = Url::parse(opts.url.trim())
        .with_context(|| format!("invalid server URL `{}`", opts.url))?;
    if !matches!(base.scheme(), "http" | "https") {
        bail!("server URL must use http:// or https://");
    }
    let base_str = base.as_str().trim_end_matches('/').to_owned();

    let client = Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(300))
        .build()
        .context("failed to initialize HTTP client")?;

    // Verify server readiness up front with a helpful hint if not running.
    let health_url = format!("{base_str}/health");
    let health = client.get(&health_url).send().await;
    match health {
        Ok(resp) if resp.status().is_success() => {}
        Ok(resp) => bail!(
            "server at {base_str} is not healthy (HTTP {}). Check `qwen4 serve` logs.",
            resp.status()
        ),
        Err(err) => bail!(
            "cannot connect to qwen4 server at {base_str} ({err}).\nStart it first with:  qwen4 \
             serve"
        ),
    }

    let mut history: Vec<Value> = Vec::new();
    if let Some(ref sys) = opts.system
        && !sys.trim().is_empty()
    {
        history.push(json!({ "role": "system", "content": sys.trim() }));
    }

    if let Some(ref prompt) = opts.prompt {
        history.push(json!({ "role": "user", "content": prompt }));
        send_turn(&client, &base_str, &opts, &mut history, &opts.model).await?;
        return Ok(());
    }

    let mut current_model = opts.model.clone();
    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "qwen4 chat ({base_str}, model={current_model}) — type /model <name>, /clear, or /exit"
        )?;
    }

    let mut stdin_reader = BufReader::new(tokio::io::stdin());
    let mut line_buf = String::new();
    loop {
        {
            let mut out = io::stdout().lock();
            write!(out, "\n> ")?;
            out.flush()?;
        }
        line_buf.clear();
        let n = stdin_reader.read_line(&mut line_buf).await?;
        if n == 0 {
            break;
        }
        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/exit" || trimmed == "/quit" {
            break;
        }
        if trimmed == "/clear" {
            history.retain(|m| m.get("role").and_then(Value::as_str) == Some("system"));
            let mut out = io::stdout().lock();
            writeln!(out, "(conversation cleared)")?;
            continue;
        }
        if let Some(next_model) = trimmed.strip_prefix("/model ") {
            let m = next_model.trim();
            if !m.is_empty() {
                current_model = m.to_owned();
                let mut out = io::stdout().lock();
                writeln!(out, "(switched model to `{current_model}`)")?;
            }
            continue;
        }

        history.push(json!({ "role": "user", "content": trimmed }));
        if let Err(err) = send_turn(&client, &base_str, &opts, &mut history, &current_model).await {
            history.pop();
            let mut err_out = io::stderr().lock();
            writeln!(err_out, "error: {err}")?;
        }
    }
    Ok(())
}

async fn send_turn(
    client: &Client,
    base_url: &str,
    opts: &ChatCliOptions,
    history: &mut Vec<Value>,
    model: &str,
) -> Result<()> {
    let mut payload = json!({
        "model": model,
        "messages": history,
        "max_tokens": opts.max_tokens,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(t) = opts.temperature
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("temperature".to_owned(), json!(t));
    }
    if let Some(ref eff) = opts.reasoning_effort
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("reasoning_effort".to_owned(), json!(eff));
    }

    let mut req = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&payload);
    if let Some(ref key) = opts.api_key {
        let mut val = HeaderValue::from_str(&format!("Bearer {}", key.expose_secret()))
            .context("API key contains invalid HTTP header characters")?;
        val.set_sensitive(true);
        req = req.header(AUTHORIZATION, val);
    }

    let t_start = Instant::now();
    let resp = req.send().await.context("chat request failed")?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = read_bounded_body(resp, MAX_ERROR_BODY_BYTES).await;
        bail!("HTTP {status}: {body}");
    }

    let mut stream = resp.bytes_stream();
    // Accumulate raw bytes so multi-byte UTF-8 characters split across chunks are never corrupted.
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut think_guard = ThinkAnsiGuard { active: false };
    let mut assistant_text = String::new();
    let mut assistant_reasoning = String::new();
    let mut first_token_at: Option<Instant> = None;
    let mut prompt_tokens = 0_u64;
    let mut cached_tokens = 0_u64;
    let mut completion_tokens = 0_u64;
    let mut saw_done = false;

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res?;
        raw_buf.extend_from_slice(&chunk);
        while let Some(nl) = raw_buf.iter().position(|&b| b == b'\n') {
            let line_bytes = raw_buf.get(..nl).unwrap_or_default();
            let line = String::from_utf8_lossy(line_bytes)
                .trim_end_matches('\r')
                .to_owned();
            raw_buf.drain(..=nl);
            process_sse_line(
                &line,
                &mut think_guard,
                &mut assistant_text,
                &mut assistant_reasoning,
                &mut first_token_at,
                &mut prompt_tokens,
                &mut cached_tokens,
                &mut completion_tokens,
                &mut saw_done,
            )?;
        }
    }
    if !raw_buf.is_empty() {
        let line = String::from_utf8_lossy(&raw_buf)
            .trim_end_matches('\r')
            .to_owned();
        process_sse_line(
            &line,
            &mut think_guard,
            &mut assistant_text,
            &mut assistant_reasoning,
            &mut first_token_at,
            &mut prompt_tokens,
            &mut cached_tokens,
            &mut completion_tokens,
            &mut saw_done,
        )?;
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    let ttft_ms = first_token_at.map_or(elapsed, |t| t.duration_since(t_start).as_secs_f64()) * 1e3;
    let gen_secs = first_token_at
        .map_or(elapsed, |t| t.elapsed().as_secs_f64())
        .max(1e-4);
    #[allow(clippy::cast_precision_loss)]
    let tps = if completion_tokens > 1 {
        (completion_tokens - 1) as f64 / gen_secs
    } else {
        completion_tokens as f64 / elapsed.max(1e-4)
    };

    think_guard.close_if_active()?;
    {
        let mut out = io::stdout().lock();
        writeln!(out)?;
        writeln!(
            out,
            "\x1b[2m[TTFT {ttft_ms:.0}ms · {tps:.1} tok/s · {prompt_tokens} in ({cached_tokens} \
             cached) / {completion_tokens} out]\x1b[0m"
        )?;
    }

    if !saw_done && assistant_text.is_empty() && assistant_reasoning.is_empty() {
        bail!("stream ended unexpectedly without producing any output");
    }

    let mut msg = json!({ "role": "assistant", "content": assistant_text });
    if !assistant_reasoning.is_empty()
        && let Some(obj) = msg.as_object_mut()
    {
        obj.insert("reasoning_content".to_owned(), json!(assistant_reasoning));
    }
    history.push(msg);
    Ok(())
}

/// Ensures terminal ANSI dim mode (`\x1b[2m`) is always reset if an error or early exit interrupts
/// streaming inside a `<think>` block.
struct ThinkAnsiGuard {
    active: bool,
}

impl ThinkAnsiGuard {
    fn open_if_needed(&mut self, out: &mut impl Write) -> io::Result<()> {
        if !self.active {
            self.active = true;
            writeln!(out, "\x1b[2m<think>")?;
        }
        Ok(())
    }

    fn close_for_content(&mut self, out: &mut impl Write) -> io::Result<()> {
        if self.active {
            self.active = false;
            write!(out, "\n</think>\x1b[0m\n\n")?;
        }
        Ok(())
    }

    fn close_if_active(&mut self) -> io::Result<()> {
        if self.active {
            self.active = false;
            let mut out = io::stdout().lock();
            write!(out, "\n</think>\x1b[0m")?;
            out.flush()?;
        }
        Ok(())
    }
}

impl Drop for ThinkAnsiGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let mut out = io::stdout().lock();
            let _ = writeln!(out, "\n</think>\x1b[0m");
            let _ = out.flush();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_sse_line(
    line: &str,
    think_guard: &mut ThinkAnsiGuard,
    assistant_text: &mut String,
    assistant_reasoning: &mut String,
    first_token_at: &mut Option<Instant>,
    prompt_tokens: &mut u64,
    cached_tokens: &mut u64,
    completion_tokens: &mut u64,
    saw_done: &mut bool,
) -> Result<()> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(());
    }
    if data == "[DONE]" {
        *saw_done = true;
        return Ok(());
    }
    let Ok(ev) = serde_json::from_str::<Value>(data) else {
        return Ok(());
    };
    if let Some(err_msg) = ev.pointer("/error/message").and_then(Value::as_str) {
        bail!("{err_msg}");
    }
    if let Some(u) = ev.get("usage") {
        *prompt_tokens = u
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(*prompt_tokens);
        *completion_tokens = u
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(*completion_tokens);
        *cached_tokens = u
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(*cached_tokens);
    }
    let Some(delta) = ev.pointer("/choices/0/delta") else {
        return Ok(());
    };
    if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str)
        && !r.is_empty()
    {
        if first_token_at.is_none() {
            *first_token_at = Some(Instant::now());
        }
        let mut out = io::stdout().lock();
        think_guard.open_if_needed(&mut out)?;
        write!(out, "{r}")?;
        out.flush()?;
        assistant_reasoning.push_str(r);
    }
    if let Some(c) = delta.get("content").and_then(Value::as_str)
        && !c.is_empty()
    {
        if first_token_at.is_none() {
            *first_token_at = Some(Instant::now());
        }
        let mut out = io::stdout().lock();
        think_guard.close_for_content(&mut out)?;
        write!(out, "{c}")?;
        out.flush()?;
        assistant_text.push_str(c);
    }
    Ok(())
}

async fn read_bounded_body(resp: reqwest::Response, max_bytes: usize) -> String {
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(Ok(chunk)) = stream.next().await {
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        buf.extend_from_slice(chunk.get(..take).unwrap_or_default());
    }
    String::from_utf8_lossy(&buf).into_owned()
}
