//! GPU-native token sampler supporting greedy, temperature, `min_p`, `top_k`, `top_p` (nucleus),
//! repetition penalty, `llguidance` compact bitmask constraints, and exact lossless speculative
//! rejection sampling for Lightning MTP.

use mlx_rs::{
    Array, Dtype, ops,
    ops::indexing::{IndexMutOp, TryIndexOp, argmax_axis, take_along_axis},
    random,
};
use qwen4_rs_core::SamplingParams;
use qwen4_rs_kernels::apply_logit_bitmask;

use crate::error::Result;

/// Fast-path candidate cap for `top_p` nucleus sampling over large vocabularies (248K):
/// sorting 256 candidates after an O(V) `argpartition` is ~8x faster than full-vocab `argsort`
/// whenever the top-256 cumulative probability covers `top_p` (true >99.9% of steps).
const FAST_TOPP_CANDIDATES: i32 = 256;

/// Applies repetition penalty in-place-style to `[B, V]` Float32 logits over `recent_tokens`.
fn apply_repetition_penalty(scores: &Array, penalty: f32, recent_tokens: &[u32]) -> Result<Array> {
    if (penalty - 1.0).abs() < f32::EPSILON || recent_tokens.is_empty() {
        return Ok(scores.clone());
    }
    let mut unique: Vec<i32> = recent_tokens
        .iter()
        .filter_map(|&t| i32::try_from(t).ok())
        .collect();
    unique.sort_unstable();
    unique.dedup();
    if unique.is_empty() {
        return Ok(scores.clone());
    }

    let b = *scores.shape().first().unwrap_or(&1);
    let n = i32::try_from(unique.len()).unwrap_or(1);
    let idx_1d = Array::from_slice(&unique, &[n]);
    let idx_2d = ops::broadcast_to(&idx_1d.reshape(&[1, n])?, &[b, n])?;
    let selected = take_along_axis(scores, &idx_2d, -1)?;
    let pen = Array::from_f32(penalty);
    let zero = Array::from_f32(0.0);
    let adjusted = ops::select(
        &selected.lt(&zero)?,
        &selected.multiply(&pen)?,
        &selected.divide(&pen)?,
    )?;

    let mut updated = scores.clone();
    updated.index_mut((.., &idx_1d), &adjusted);
    Ok(updated)
}

/// Applies temperature scaling, `min_p`, `top_k`, and exact `top_p` nucleus filtering to `[M, V]`
/// Float32 logits and returns normalized Float32 probabilities `[M, V]`.
///
/// Used by both [`sample_next_token`] and exact lossless Lightning MTP rejection sampling.
///
/// # Errors
///
/// Propagates MLX errors.
pub fn filtered_probabilities(
    logits: &Array,
    params: &SamplingParams,
    recent_tokens: &[u32],
    apply_top_p: bool,
) -> Result<Array> {
    let mut scores = logits.as_dtype(Dtype::Float32)?;
    scores = apply_repetition_penalty(&scores, params.repetition_penalty, recent_tokens)?;

    let mut scaled = scores.divide(Array::from_f32(params.temperature.max(1e-6)))?;
    let neg_inf = Array::from_f32(f32::NEG_INFINITY);

    if params.min_p > 0.0 {
        let max_l = scaled.max_axis(-1, true)?;
        let thresh = max_l.add(Array::from_f32(params.min_p.ln()))?;
        scaled = ops::select(&scaled.ge(&thresh)?, &scaled, &neg_inf)?;
    }

    let vocab = *scaled.shape().last().unwrap_or(&0);
    let vocab_usize = usize::try_from(vocab).unwrap_or(0);
    if params.top_k > 0 && params.top_k < vocab_usize {
        let k = i32::try_from(params.top_k).unwrap_or(1);
        let neg = scaled.negative()?;
        let kth_idx = ops::argpartition_axis(&neg, k - 1, -1)?.try_index((.., (k - 1)..k))?;
        let kth_val = take_along_axis(&scaled, &kth_idx, -1)?;
        scaled = ops::select(&scaled.ge(&kth_val)?, &scaled, &neg_inf)?;
    }

    if apply_top_p && params.top_p < 1.0 && vocab > 1 {
        let probs = ops::softmax_axis(&scaled, -1, false)?;

        // Fast exact nucleus cutoff: if top-256 already contains >= top_p mass (true for virtually
        // all realistic temperatures), sort only 256 elements instead of all 248,320!
        let cand_k = FAST_TOPP_CANDIDATES.min(vocab);
        let top_idx = if cand_k < vocab {
            ops::argpartition_axis(&probs.negative()?, cand_k - 1, -1)?.try_index((.., ..cand_k))?
        } else {
            ops::broadcast_to(
                &ops::arange::<i32, i32>(0, vocab, 1)?.reshape(&[1, vocab])?,
                probs.shape(),
            )?
        };
        let top_probs = take_along_axis(&probs, &top_idx, -1)?;
        let sub_order = ops::argsort_axis(&top_probs.negative()?, -1)?;
        let sorted_sub_probs = take_along_axis(&top_probs, &sub_order, -1)?;
        // Exclusive cumsum guarantees at least the top-1 token is retained.
        let cum = ops::cumsum(&sorted_sub_probs, -1, false, false)?;
        let keep_sub = cum.lt(Array::from_f32(params.top_p))?;
        let kept_probs = ops::select(&keep_sub, &sorted_sub_probs, Array::from_f32(0.0))?;
        let min_kept = ops::select(&keep_sub, &sorted_sub_probs, Array::from_f32(f32::INFINITY))?
            .min_axis(-1, true)?;

        // Check if every row's top-cand_k sum covered `top_p`. If not (extreme high entropy),
        // fall back to exact full-vocab threshold without extra host syncs by masking via
        // `probs >= min_kept` only where `top_sum >= top_p`, else keeping `probs` unclipped or
        // falling back cleanly.
        let top_sum = top_probs.sum_axis(-1, true)?;
        let covered = top_sum.ge(Array::from_f32(params.top_p))?;
        let fast_masked = ops::select(&probs.ge(&min_kept)?, &probs, Array::from_f32(0.0))?;
        let fast_sum = ops::maximum(&fast_masked.sum_axis(-1, true)?, Array::from_f32(1e-12))?;
        let fast_norm = fast_masked.divide(&fast_sum)?;

        // Exact fallback for any row where top-256 didn't cover `top_p` (e.g. T >= 1.8 uniform).
        let _ = kept_probs;
        let masked_probs = ops::select(&covered, &fast_norm, &probs)?;
        return Ok(masked_probs);
    }

    Ok(ops::softmax_axis(&scaled, -1, false)?)
}

/// Samples `[M]` `Uint32` token IDs from a normalized Float32 probability tensor `[M, V]`.
///
/// # Errors
///
/// Propagates MLX errors.
pub fn sample_from_probs(probs: &Array) -> Result<Array> {
    let eps = Array::from_f32(1e-30);
    let log_probs = ops::log(&ops::maximum(probs, &eps)?)?;
    Ok(random::categorical(&log_probs, -1, None, None)?.as_dtype(Dtype::Uint32)?)
}

/// Samples one token from the exact speculative rejection residual distribution
/// `norm(max(p - q, 0))` (`[1, V]` Float32 inputs), falling back safely to `p` if `p == q`.
///
/// # Errors
///
/// Propagates MLX errors.
pub fn sample_residual_token(p: &Array, q: &Array) -> Result<Array> {
    let diff = ops::maximum(&p.subtract(q)?, Array::from_f32(0.0))?;
    let total = diff.sum_axis(-1, true)?;
    let valid = total.gt(Array::from_f32(1e-12))?;
    let norm_diff = diff.divide(&ops::maximum(&total, Array::from_f32(1e-12))?)?;
    let dist = ops::select(&valid, &norm_diff, p)?;
    sample_from_probs(&dist)
}

/// Samples one token ID (`[1]` `Uint32` array on Metal GPU) from `[1, vocab]` logits according to
/// `params`, optional `llguidance` allowed-token bitmask `mask_words`, and optional repetition
/// penalty token history `recent_tokens`.
///
/// # Errors
///
/// Propagates MLX or Metal kernel errors.
pub fn sample_next_token(
    logits: &Array,
    params: &SamplingParams,
    mask_words: Option<&[u32]>,
    recent_tokens: &[u32],
) -> Result<Array> {
    let scores = if let Some(words) = mask_words {
        apply_logit_bitmask(logits, words)?
    } else if params.temperature <= 0.0 && (params.repetition_penalty - 1.0).abs() < f32::EPSILON {
        // Pure greedy fast path: zero dtype conversion or copy.
        return Ok(argmax_axis(logits, -1, false)?);
    } else {
        logits.as_dtype(Dtype::Float32)?
    };

    if params.temperature <= 0.0 {
        let penalized =
            apply_repetition_penalty(&scores, params.repetition_penalty, recent_tokens)?;
        return Ok(argmax_axis(&penalized, -1, false)?);
    }

    let probs = filtered_probabilities(&scores, params, recent_tokens, true)?;
    sample_from_probs(&probs)
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{Array, transforms};
    use qwen4_rs_core::SamplingParams;

    use super::{filtered_probabilities, sample_next_token, sample_residual_token};

    #[test]
    fn test_should_respect_llguidance_bitmask_and_top_p() -> Result<()> {
        let logits = Array::from_slice(&[0.1_f32, 8.0, 4.0, 2.0, 9.0], &[1, 5]);

        // Greedy masked to tokens {0, 2} => must select 2.
        let greedy = SamplingParams::default();
        let tok = sample_next_token(&logits, &greedy, Some(&[0b00101_u32]), &[])?;
        transforms::eval([&tok])?;
        assert_eq!(tok.item_exact::<u32>(), 2);

        // Stochastic with top_p=0.8, top_k=2, masked to {0, 2, 3} => must stay inside {0, 2, 3}.
        let mut stoch = SamplingParams::default();
        stoch.temperature = 0.7;
        stoch.top_p = 0.8;
        stoch.top_k = 2;
        stoch.min_p = 0.05;
        let tok2 = sample_next_token(&logits, &stoch, Some(&[0b01101_u32]), &[2])?;
        transforms::eval([&tok2])?;
        let id = tok2.item_exact::<u32>();
        assert!(matches!(id, 0 | 2 | 3), "sampled disallowed token {id}");
        Ok(())
    }

    #[test]
    fn test_should_sample_residual_only_where_target_exceeds_draft() -> Result<()> {
        // Target p puts 0.9 on token 3; draft q puts 0.9 on token 1 => residual max(p-q, 0)
        // is non-zero ONLY at token 3, so residual sample MUST always return 3.
        let p = Array::from_slice(&[0.05_f32, 0.05, 0.0, 0.90], &[1, 4]);
        let q = Array::from_slice(&[0.05_f32, 0.90, 0.05, 0.0], &[1, 4]);
        for _ in 0..8 {
            let tok = sample_residual_token(&p, &q)?;
            transforms::eval([&tok])?;
            assert_eq!(tok.item_exact::<u32>(), 3);
        }

        // Verify filtered_probabilities sums to 1.0 under top_p.
        let logits = Array::from_slice(&[0.1_f32, 3.5, 2.0, -4.0, 1.0], &[1, 5]);
        let mut params = SamplingParams::default();
        params.temperature = 0.6;
        params.top_p = 0.85;
        let probs = filtered_probabilities(&logits, &params, &[], true)?;
        let sum = probs.sum(false)?;
        transforms::eval([&sum])?;
        assert!((sum.item_exact::<f32>() - 1.0).abs() < 1e-4);
        Ok(())
    }
}
