//! Real-checkpoint greedy decode regression against a recorded golden token sequence.
//!
//! Replaces the former MLX side-by-side parity run: the golden sequence was recorded from this
//! engine on a known-good build, so any kernel or graph change that alters greedy output on the
//! real `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` checkpoint fails here.
//!
//! Ignored by default (needs the ~20 GB checkpoint and a Metal GPU). Run with
//! `make golden-check MODEL_DIR=…`; re-record after an intentional numerical change with
//! `make golden-record MODEL_DIR=… TOKENIZER_JSON=…`.
#![allow(
    clippy::disallowed_methods,
    reason = "synchronous #[test] without an async runtime; fixture I/O is a one-shot local file"
)]

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use qwen4_rs_core::DenseBits;
use qwen4_rs_engine::Qwen4Model;
use qwen4_rs_metal_runtime::MetalContext;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

const FIXTURE: &str = "tests/fixtures/golden_greedy_oq4e_mtp.json";
const PROMPT: &str = "<|im_start|>user\nWrite a complete, idiomatic Rust implementation of a \
                      thread-safe LRU cache with O(1) get and put \
                      operations.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
const MAX_NEW_TOKENS: usize = 96;

/// Recorded golden decode.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GoldenGreedy {
    checkpoint: String,
    dense_bits: String,
    prompt: String,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
    expected_ids: Vec<u32>,
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)
}

fn model_dir() -> Result<PathBuf> {
    env::var_os("QWEN4_MODEL_DIR")
        .map(PathBuf::from)
        .context("set QWEN4_MODEL_DIR to the Qwen4-35B-A3B-oQ4e-mtp snapshot directory")
}

fn decode(model_dir: &Path, prompt_ids: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
    let model = Qwen4Model::<MetalContext>::from_dir(model_dir, DenseBits::Native)
        .with_context(|| format!("failed to load {}", model_dir.display()))?;
    let eos_ids = model.config().all_eos_token_ids();
    Ok(model
        .generate_greedy(prompt_ids, max_new_tokens, &eos_ids)?
        .token_ids)
}

fn record(model_dir: &Path) -> Result<()> {
    let tok_path = env::var_os("QWEN4_TOKENIZER_JSON")
        .map_or_else(|| model_dir.join("tokenizer.json"), PathBuf::from);
    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;
    let prompt_ids = tokenizer
        .encode(PROMPT, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let first = decode(model_dir, &prompt_ids, MAX_NEW_TOKENS)?;
    let second = decode(model_dir, &prompt_ids, MAX_NEW_TOKENS)?;
    ensure!(
        first == second,
        "greedy decode is not deterministic; refusing to record"
    );
    let golden = GoldenGreedy {
        checkpoint: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp".to_owned(),
        dense_bits: DenseBits::Native.to_string(),
        prompt: PROMPT.to_owned(),
        prompt_ids,
        max_new_tokens: MAX_NEW_TOKENS,
        expected_ids: first,
    };
    let path = fixture_path();
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;
    }
    fs::write(&path, serde_json::to_string_pretty(&golden)? + "\n")
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

#[test]
#[ignore = "requires the real Qwen4-35B-A3B-oQ4e-mtp checkpoint and a Metal GPU"]
fn test_should_reproduce_golden_greedy_decode_on_real_checkpoint() -> Result<()> {
    let model_dir = model_dir()?;
    if env::var_os("QWEN4_GOLDEN_RECORD").is_some() {
        return record(&model_dir);
    }
    let path = fixture_path();
    let golden: GoldenGreedy = serde_json::from_str(
        &fs::read_to_string(&path).with_context(|| format!("missing {}", path.display()))?,
    )?;
    let got = decode(&model_dir, &golden.prompt_ids, golden.max_new_tokens)?;
    if got != golden.expected_ids {
        let first_diff = got
            .iter()
            .zip(&golden.expected_ids)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| got.len().min(golden.expected_ids.len()));
        bail!(
            "greedy decode diverged from golden at token {first_diff} (got {} tokens, expected {})",
            got.len(),
            golden.expected_ids.len()
        );
    }
    Ok(())
}
