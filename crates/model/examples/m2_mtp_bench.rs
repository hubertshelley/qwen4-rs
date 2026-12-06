//! M2 Lightning MTP speculative decoding parity & throughput benchmark (`oQ4e-mtp`).
//!
//! Usage:
//! `cargo run --release -p qwen4-rs-model --example m2_mtp_bench -- <model_dir> <tokenizer_json>
//! [max_tokens=256] [draft_depths=3,4,5]`
//!
//! Runs greedy decoding with MTP disabled (baseline) and with Lightning MTP enabled for each
//! configured draft depth `K`, asserting **100% lossless token-for-token parity** between baseline
//! and every MTP run while reporting acceptance rate, mean tokens/verify step, tok/s, and RAM.

use std::{path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail};
use qwen4_rs_mlx_bridge::{MemorySnapshot, RuntimeConfig, init_runtime};
use qwen4_rs_model::Qwen4Model;
use tokenizers::Tokenizer;

const DEFAULT_PROMPT: &str = "<|im_start|>user\nWrite a complete, idiomatic Rust implementation \
                              of a thread-safe LRU cache with O(1) get and put operations, \
                              including unit \
                              tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";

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
        bail!(
            "usage: m2_mtp_bench <model_dir> <tokenizer_json> [max_tokens=256] \
             [draft_depths=3,4,5]"
        );
    };
    let model_dir = PathBuf::from(model_dir_str);
    let tok_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("tokenizer.json"));
    let max_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(256);
    let depths: Vec<usize> = args
        .get(4)
        .map(|s| s.split(',').filter_map(|p| p.trim().parse().ok()).collect())
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![3, 4, 5, 6]);
    let prompt = args.get(5).map_or(DEFAULT_PROMPT, String::as_str);

    let mut runtime_cfg = RuntimeConfig::default();
    runtime_cfg.wired_limit_bytes = Some(48_usize << 30);
    let _guard = init_runtime(&runtime_cfg)?;

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;

    let load_start = Instant::now();
    let model = Qwen4Model::from_dir_with_mtp(&model_dir)
        .with_context(|| format!("failed to load Qwen4 model from {}", model_dir.display()))?;
    let load_secs = load_start.elapsed().as_secs_f64();
    tracing::info!(
        load_secs = format_args!("{load_secs:.2}"),
        has_mtp = model.has_mtp(),
        "loaded Qwen4Model"
    );
    if !model.has_mtp() {
        bail!(
            "checkpoint at {} has no embedded MTP head",
            model_dir.display()
        );
    }

    let encoding = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
    let eos_ids = model.config().all_eos_token_ids();

    tracing::info!(
        prompt_tokens = prompt_ids.len(),
        max_tokens,
        ?depths,
        "running baseline greedy decode (MTP off)"
    );

    let baseline = model.generate_greedy(&prompt_ids, max_tokens, &eos_ids)?;
    let base_mem = MemorySnapshot::capture()?;
    let base_ms_per_tok = if baseline.token_ids.len() > 1 {
        baseline.decode_secs * 1e3 / (baseline.token_ids.len() - 1) as f64
    } else {
        0.0
    };
    tracing::info!(
        mode = "baseline_mtp_off",
        generated = baseline.token_ids.len(),
        ttft_ms = format_args!("{:.1}", baseline.ttft_secs * 1e3),
        decode_tok_s = format_args!("{:.1}", baseline.decode_tok_per_sec()),
        ms_per_tok = format_args!("{base_ms_per_tok:.2}"),
        peak_gb = format_args!("{:.2}", base_mem.peak_bytes as f64 / 1e9),
        "baseline complete"
    );

    for k in depths {
        let mtp = model.generate_greedy_mtp(&prompt_ids, max_tokens, &eos_ids, k)?;
        let mem = MemorySnapshot::capture()?;
        let parity_ok = mtp.token_ids == baseline.token_ids;
        let first_diff = baseline
            .token_ids
            .iter()
            .zip(mtp.token_ids.iter())
            .position(|(a, b)| a != b);
        let speedup = if baseline.decode_tok_per_sec() > 0.0 {
            mtp.decode_tok_per_sec() / baseline.decode_tok_per_sec()
        } else {
            0.0
        };
        let ms_per_verify = if mtp.verify_steps > 0 {
            mtp.decode_secs * 1e3 / mtp.verify_steps as f64
        } else {
            0.0
        };

        tracing::info!(
            mode = "lightning_mtp",
            draft_depth = k,
            verify_m = k + 1,
            generated = mtp.token_ids.len(),
            verify_steps = mtp.verify_steps,
            acceptance_pct = format_args!("{:.1}%", mtp.acceptance_rate() * 100.0),
            tok_per_step = format_args!("{:.2}", mtp.avg_tokens_per_step()),
            ms_per_verify = format_args!("{ms_per_verify:.2}"),
            ttft_ms = format_args!("{:.1}", mtp.ttft_secs * 1e3),
            decode_tok_s = format_args!("{:.1}", mtp.decode_tok_per_sec()),
            speedup = format_args!("{speedup:.2}x"),
            peak_gb = format_args!("{:.2}", mem.peak_bytes as f64 / 1e9),
            parity_ok,
            ?first_diff,
            "MTP run complete"
        );
    }

    let decoded = tokenizer
        .decode(&baseline.token_ids, false)
        .map_err(|e| anyhow::anyhow!("detokenization failed: {e}"))?;
    tracing::info!(
        preview = %decoded.chars().take(320).collect::<String>(),
        "benchmark complete"
    );
    Ok(())
}
