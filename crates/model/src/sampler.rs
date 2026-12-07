//! GPU-native token sampler supporting greedy, temperature, `min_p`, `top_k`, sort-free
//! binary-search `top_p` (nucleus), repetition penalty, `llguidance` compact bitmask constraints,
//! and exact lossless speculative rejection sampling for Lightning MTP.

use mlx_rs::{
    Array, Dtype, ops,
    ops::indexing::{IndexMutOp, TryIndexOp, argmax_axis, take_along_axis},
    random,
};
use qwen4_rs_core::SamplingParams;
use qwen4_rs_kernels::apply_logit_bitmask;

use crate::error::Result;

/// Number of binary-search bisection steps for sort-free GPU `top_p` nucleus thresholding
/// (`clade:REV-57` P3 + C5: avoids MLX's `gpu_merge_sort`-backed `argpartition`/`argsort` on
/// 248K vocab while enforcing exact `top_p` truncation at any entropy, precision `max_p / 2^14`).
const TOPP_BISECT_ITERS: usize = 14;

/// Applies repetition, presence, and frequency penalties to `[B, V]` Float32 logits over
/// `recent_tokens` (zero-cost no-op when all penalties are inactive or `recent_tokens` is empty).
pub(crate) fn apply_token_penalties(
    scores: &Array,
    params: &SamplingParams,
    recent_tokens: &[u32],
) -> Result<Array> {
    if !params.has_penalties() || recent_tokens.is_empty() {
        return Ok(scores.clone());
    }
    let mut sorted: Vec<i32> = recent_tokens
        .iter()
        .filter_map(|&t| i32::try_from(t).ok())
        .collect();
    if sorted.is_empty() {
        return Ok(scores.clone());
    }
    sorted.sort_unstable();

    let mut unique: Vec<i32> = Vec::with_capacity(sorted.len());
    let mut counts: Vec<f32> = Vec::with_capacity(sorted.len());
    for id in sorted {
        if unique.last().copied() == Some(id) {
            if let Some(c) = counts.last_mut() {
                *c += 1.0;
            }
        } else {
            unique.push(id);
            counts.push(1.0);
        }
    }

    let b = *scores.shape().first().unwrap_or(&1);
    let n = i32::try_from(unique.len()).unwrap_or(1);
    let idx_1d = Array::from_slice(&unique, &[n]);
    let idx_2d = ops::broadcast_to(&idx_1d.reshape(&[1, n])?, &[b, n])?;
    let mut adjusted = take_along_axis(scores, &idx_2d, -1)?;

    if (params.repetition_penalty - 1.0).abs() >= f32::EPSILON {
        let pen = Array::from_f32(params.repetition_penalty);
        let zero = Array::from_f32(0.0);
        adjusted = ops::select(
            &adjusted.lt(&zero)?,
            &adjusted.multiply(&pen)?,
            &adjusted.divide(&pen)?,
        )?;
    }

    if params.presence_penalty.abs() >= f32::EPSILON
        || params.frequency_penalty.abs() >= f32::EPSILON
    {
        let offsets: Vec<f32> = counts
            .iter()
            .map(|&c| params.presence_penalty + params.frequency_penalty * c)
            .collect();
        let off_arr = Array::from_slice(&offsets, &[1, n]);
        adjusted = adjusted.subtract(&off_arr)?;
    }

    let mut updated = scores.clone();
    updated.index_mut((.., &idx_1d), &adjusted);
    Ok(updated)
}

/// Applies temperature scaling, `min_p`, `top_k`, and sort-free exact `top_p` nucleus filtering
/// to `[M, V]` Float32 logits and returns normalized Float32 probabilities `[M, V]`.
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
    scores = apply_token_penalties(&scores, params, recent_tokens)?;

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

    let probs = ops::softmax_axis(&scaled, -1, false)?;

    if apply_top_p && params.top_p < 1.0 && vocab > 1 {
        // Sort-free vectorized GPU binary search (`clade:REV-57` P3 + C5):
        // Finds threshold `tau` per row such that `sum(p_i >= tau) >= top_p` across the entire
        // vocabulary without calling `argpartition` or `argsort` (`gpu_merge_sort`), handling
        // arbitrary entropy distributions (including flat tails with >256 tokens) cleanly.
        let m = *probs.shape().first().unwrap_or(&1);
        let max_p = probs.max_axis(-1, true)?;
        let zero = Array::from_f32(0.0);
        let half = Array::from_f32(0.5);
        let target = Array::from_f32(params.top_p);
        let mut lo = Array::zeros::<f32>(&[m, 1])?;
        let mut hi = max_p.clone();

        for _ in 0..TOPP_BISECT_ITERS {
            let mid = lo.add(&hi)?.multiply(&half)?;
            let mass = ops::select(&probs.ge(&mid)?, &probs, &zero)?.sum_axis(-1, true)?;
            let enough = mass.ge(&target)?;
            lo = ops::select(&enough, &mid, &lo)?;
            hi = ops::select(&enough, &hi, &mid)?;
        }

        // Clamp `thresh <= max_p` so the top-1 token is always retained even under FP32 rounding.
        let thresh = ops::minimum(&lo, &max_p)?;
        let masked = ops::select(&probs.ge(&thresh)?, &probs, &zero)?;
        let norm_sum = ops::maximum(&masked.sum_axis(-1, true)?, Array::from_f32(1e-12))?;
        return Ok(masked.divide(&norm_sum)?);
    }

    Ok(probs)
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
    } else if params.is_greedy() {
        // Pure greedy fast path: zero dtype conversion or copy.
        return Ok(argmax_axis(logits, -1, false)?);
    } else {
        logits.as_dtype(Dtype::Float32)?
    };

    if params.temperature <= 0.0 {
        let penalized = apply_token_penalties(&scores, params, recent_tokens)?;
        return Ok(argmax_axis(&penalized, -1, false)?);
    }

    let probs = filtered_probabilities(&scores, params, recent_tokens, true)?;
    sample_from_probs(&probs)
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{Array, ops::indexing::TryIndexOp, transforms};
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

    #[test]
    fn test_should_truncate_high_entropy_tail_beyond_256_tokens_under_top_p() -> Result<()> {
        // C5 regression test: 1,000 tokens with linearly decaying logits so top-256 holds < 0.7
        // of probability mass while top_p = 0.80 must still zero out the low-probability tail.
        let n = 1000_usize;
        let raw: Vec<f32> = (0..n)
            .map(|i| 2.0 - (i as f32) * (2.0 / n as f32))
            .collect();
        let logits = Array::from_slice(&raw, &[1, i32::try_from(n)?]);
        let mut params = SamplingParams::default();
        params.temperature = 1.0;
        params.top_p = 0.80;
        let probs = filtered_probabilities(&logits, &params, &[], true)?;
        let sum = probs.sum(false)?;
        let tail_val = probs.try_index((0, 999))?;
        let head_val = probs.try_index((0, 0))?;
        transforms::eval([&sum, &tail_val, &head_val])?;
        assert!((sum.item_exact::<f32>() - 1.0).abs() < 1e-4);
        assert!(head_val.item_exact::<f32>() > 0.0);
        assert_eq!(
            tail_val.item_exact::<f32>(),
            0.0,
            "lowest-probability tail token must be truncated even when nucleus > 256 tokens"
        );
        Ok(())
    }

    #[test]
    fn test_should_apply_presence_and_frequency_penalties() -> Result<()> {
        let logits = Array::from_slice(&[5.0_f32, 4.5, 4.0], &[1, 3]);
        // Token 0 appeared 3 times, token 1 appeared 1 time, token 2 never appeared.
        let mut params = SamplingParams::default();
        params.presence_penalty = 0.5;
        params.frequency_penalty = 0.5;
        // Effective logits: [5.0 - (0.5 + 1.5) = 3.0, 4.5 - (0.5 + 0.5) = 3.5, 4.0] => token 2!
        let tok = sample_next_token(&logits, &params, None, &[0, 0, 1, 0])?;
        transforms::eval([&tok])?;
        assert_eq!(tok.item_exact::<u32>(), 2);
        Ok(())
    }
}
