//! M1 end-to-end greedy generation and parity runner for `Qwen4-35B-A3B-4bit-text`.
//!
//! Usage:
//! `cargo run --release -p qwen4-rs-model --example m1_generate -- <model_dir> [max_tokens]
//! [prompt]`

use std::{path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail};
use qwen4_rs_mlx_bridge::{MemorySnapshot, RuntimeConfig, init_runtime};
use qwen4_rs_model::Qwen4Model;
use tokenizers::Tokenizer;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .compact()
        .init();

    let args: Vec<String> = std::env::args().collect();
    let Some(model_dir_str) = args.get(1) else {
        bail!("usage: m1_generate <model_dir> [max_tokens=128] [prompt]");
    };
    let model_dir = PathBuf::from(model_dir_str);
    let max_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(128);
    let prompt = args.get(3).map_or(
        "Write a concise Rust function that computes the nth Fibonacci number iteratively.",
        String::as_str,
    );

    let mut runtime_cfg = RuntimeConfig::default();
    // Wire up to 48 GiB on 64 GiB M5 Pro (matching mlx-lm's wired_limit context manager).
    runtime_cfg.wired_limit_bytes = Some(48_usize << 30);
    let _guard = init_runtime(&runtime_cfg)?;

    let tok_path = model_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;

    let load_start = Instant::now();
    let model = Qwen4Model::from_dir(&model_dir)
        .with_context(|| format!("failed to load Qwen4 model from {}", model_dir.display()))?;
    let load_secs = load_start.elapsed().as_secs_f64();
    tracing::info!(
        load_secs = format_args!("{load_secs:.2}"),
        "loaded Qwen4Model"
    );

    let encoding = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
    let eos_ids = model.config().all_eos_token_ids();

    tracing::info!(
        prompt_tokens = prompt_ids.len(),
        max_tokens,
        ?eos_ids,
        "starting greedy generation"
    );

    let report = model.generate_greedy(&prompt_ids, max_tokens, &eos_ids)?;
    let decoded = tokenizer
        .decode(&report.token_ids, false)
        .map_err(|e| anyhow::anyhow!("detokenization failed: {e}"))?;
    let mem = MemorySnapshot::capture()?;

    tracing::info!(
        prompt_tokens = report.prompt_tokens,
        generated_tokens = report.token_ids.len(),
        ttft_ms = format_args!("{:.1}", report.ttft_secs * 1e3),
        prefill_tok_s = format_args!("{:.1}", report.prefill_tok_per_sec()),
        decode_tok_s = format_args!("{:.1}", report.decode_tok_per_sec()),
        active_gb = format_args!("{:.2}", mem.active_bytes as f64 / 1e9),
        peak_gb = format_args!("{:.2}", mem.peak_bytes as f64 / 1e9),
        "M1 generation complete"
    );
    tracing::info!(token_ids = ?report.token_ids, "generated token IDs");
    tracing::info!(output = %decoded, "decoded text");

    Ok(())
}
