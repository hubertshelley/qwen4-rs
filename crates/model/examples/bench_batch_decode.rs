//! Mixed-request batched decode step-latency benchmark (`clade:REV-57` Item 8 / Decision 2).
//!
//! Measures real 40-layer Qwen4-35B-A3B decode step latency for `B = 1, 2, 4, 6, 8`
//! uncorrelated prompts (diverse domains so MoE expert routing reflects true multi-user overlap)
//! to determine the exact adaptive scheduling crossover against single-request Lightning MTP.

use std::{io::Write, path::PathBuf, time::Instant};

use anyhow::{Context, Result, bail};
use mlx_rs::{Array, Dtype, ops::indexing::argmax_axis, transforms};
use qwen4_rs_mlx_bridge::{MemorySnapshot, RuntimeConfig, init_runtime};
use qwen4_rs_model::Qwen4Model;
use tokenizers::Tokenizer;

const PROMPTS: &[&str] = &[
    "<|im_start|>user\nWrite a lock-free ring buffer in Rust with atomic head and tail \
     pointers.<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<|im_start|>user\nExplain the causes and economic consequences of the 17th-century Dutch \
     tulip mania.<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<|im_start|>user\nDerive the Euler-Lagrange equation for a double pendulum in generalized \
     coordinates.<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<|im_start|>user\nDescribe the biochemical steps of the citric acid cycle inside eukaryotic \
     mitochondria.<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<|im_start|>user\nGive a step-by-step recipe for traditional Sichuan mapo tofu with \
     fermented broad bean paste.<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<|im_start|>user\nCompare consideration doctrine in English common law against causa in \
     civil law contracts.<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<|im_start|>user\nCompose a Shakespearean sonnet about an observatory watching a distant \
     supernova.<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<|im_start|>user\nExplain how delta-gamma hedging mitigates convexity risk in an options \
     market-making book.<|im_end|>\n<|im_start|>assistant\n<think></think>",
];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(model_dir_str) = args.get(1) else {
        bail!("usage: bench_batch_decode <model_dir> <tokenizer_json> [steps=48]");
    };
    let model_dir = PathBuf::from(model_dir_str);
    let tok_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("tokenizer.json"));
    let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(48);

    let mut rt_cfg = RuntimeConfig::default();
    rt_cfg.wired_limit_bytes = Some(48_usize << 30);
    rt_cfg.cache_limit_bytes = Some(2_usize << 30);
    let _rt = init_runtime(&rt_cfg)?;

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load tokenizer: {e}"))?;
    let model = Qwen4Model::from_dir(&model_dir).context("load Qwen4Model")?;
    model.warmup().context("warmup Qwen4Model")?;

    // Encode all 8 diverse prompts and pad/truncate to identical length `prompt_len` for clean
    // batched prefill + decode timing.
    let mut encoded: Vec<Vec<i32>> = Vec::with_capacity(PROMPTS.len());
    for p in PROMPTS {
        let enc = tokenizer
            .encode(*p, false)
            .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
        let ids: Vec<i32> = enc
            .get_ids()
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        encoded.push(ids);
    }
    let prompt_len = encoded.iter().map(Vec::len).min().unwrap_or(16);

    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "| Batch B | Step Latency (ms) | Per-Req (tok/s) | Aggregate (tok/s) | Active GB | Peak \
         GB |"
    )?;
    writeln!(out, "| ---: | ---: | ---: | ---: | ---: | ---: |")?;

    for &batch_size in &[1_usize, 2, 4, 6, 8] {
        let mut flat = Vec::with_capacity(batch_size * prompt_len);
        for row in encoded.iter().take(batch_size) {
            flat.extend_from_slice(&row[row.len() - prompt_len..]);
        }
        let b_i32 = i32::try_from(batch_size).unwrap_or(1);
        let p_i32 = i32::try_from(prompt_len).unwrap_or(1);
        let prompt_arr = Array::from_slice(&flat, &[b_i32, p_i32]);

        let mut cache = model.new_cache()?;
        let logits0 = model.forward_last_logits_array(&prompt_arr, &mut cache)?;
        let mut cur_tok = argmax_axis(&logits0, -1, false)?
            .as_dtype(Dtype::Int32)?
            .reshape(&[b_i32, 1])?;
        transforms::eval([&cur_tok])?;

        // 4 warmup decode steps to settle Metal pipelines for this batch size B.
        for _ in 0..4 {
            let lg = model.forward_last_logits_array(&cur_tok, &mut cache)?;
            cur_tok = argmax_axis(&lg, -1, false)?
                .as_dtype(Dtype::Int32)?
                .reshape(&[b_i32, 1])?;
            transforms::eval([&cur_tok])?;
        }

        // Timed steady-state double-buffered async_eval decode loop.
        let t0 = Instant::now();
        let lg0 = model.forward_last_logits_array(&cur_tok, &mut cache)?;
        cur_tok = argmax_axis(&lg0, -1, false)?
            .as_dtype(Dtype::Int32)?
            .reshape(&[b_i32, 1])?;
        transforms::async_eval([&cur_tok])?;

        for step in 1..steps {
            let next = if step + 1 < steps {
                let lg = model.forward_last_logits_array(&cur_tok, &mut cache)?;
                let nt = argmax_axis(&lg, -1, false)?
                    .as_dtype(Dtype::Int32)?
                    .reshape(&[b_i32, 1])?;
                transforms::async_eval([&nt])?;
                Some(nt)
            } else {
                None
            };
            transforms::eval([&cur_tok])?;
            if let Some(nt) = next {
                cur_tok = nt;
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let ms_per_step = (elapsed * 1e3) / (steps as f64);
        let per_req_tps = 1000.0 / ms_per_step;
        let agg_tps = per_req_tps * (batch_size as f64);
        let mem = MemorySnapshot::capture()?;
        writeln!(
            out,
            "| {batch_size} | {ms_per_step:.2} | {per_req_tps:.1} | {agg_tps:.1} | {:.2} | {:.2} |",
            mem.active_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            mem.peak_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        )?;
        drop(cache);
        let _ = mlx_rs::memory::clear_cache();
    }
    Ok(())
}
