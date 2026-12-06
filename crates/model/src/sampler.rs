//! GPU-native token sampler supporting greedy, temperature, `min_p`, `top_k`, `top_p` (nucleus),
//! repetition penalty, and `llguidance` compact bitmask constraints.

use mlx_rs::{
    Array, Dtype, ops,
    ops::indexing::{IndexMutOp, TryIndexOp, argmax_axis, take_along_axis},
    random,
};
use qwen4_rs_core::SamplingParams;
use qwen4_rs_kernels::apply_logit_bitmask;

use crate::error::Result;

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
    let mut scores = if let Some(words) = mask_words {
        apply_logit_bitmask(logits, words)?
    } else if params.temperature <= 0.0 && (params.repetition_penalty - 1.0).abs() < f32::EPSILON {
        // Pure greedy fast path: zero dtype conversion or copy.
        return Ok(argmax_axis(logits, -1, false)?);
    } else {
        logits.as_dtype(Dtype::Float32)?
    };

    // Repetition penalty over recent unique tokens (if enabled).
    if (params.repetition_penalty - 1.0).abs() >= f32::EPSILON && !recent_tokens.is_empty() {
        let mut unique: Vec<i32> = recent_tokens
            .iter()
            .filter_map(|&t| i32::try_from(t).ok())
            .collect();
        unique.sort_unstable();
        unique.dedup();
        if !unique.is_empty() {
            let n = i32::try_from(unique.len()).unwrap_or(1);
            let idx = Array::from_slice(&unique, &[1, n]);
            let selected = take_along_axis(&scores, &idx, -1)?;
            let pen = Array::from_f32(params.repetition_penalty);
            let zero = Array::from_f32(0.0);
            let adjusted = ops::select(
                &selected.lt(&zero)?,
                &selected.multiply(&pen)?,
                &selected.divide(&pen)?,
            )?;
            let mut updated = scores.clone();
            let idx_1d = Array::from_slice(&unique, &[n]);
            updated.index_mut((0, &idx_1d), &adjusted.reshape(&[n])?);
            scores = updated;
        }
    }

    if params.temperature <= 0.0 {
        return Ok(argmax_axis(&scores, -1, false)?);
    }

    let mut scaled = scores.divide(Array::from_f32(params.temperature))?;
    let neg_inf = Array::from_f32(f32::NEG_INFINITY);

    if params.min_p > 0.0 {
        let max_l = scaled.max_axis(-1, true)?;
        let thresh = max_l.add(Array::from_f32(params.min_p.ln()))?;
        scaled = ops::select(&scaled.ge(&thresh)?, &scaled, &neg_inf)?;
    }

    let vocab = usize::try_from(*scaled.shape().last().unwrap_or(&0)).unwrap_or(0);
    if params.top_k > 0 && params.top_k < vocab {
        let k = i32::try_from(params.top_k).unwrap_or(1);
        let neg = scaled.negative()?;
        let kth_idx = ops::argpartition_axis(&neg, k - 1, -1)?.try_index((.., (k - 1)..k))?;
        let kth_val = take_along_axis(&scaled, &kth_idx, -1)?;
        scaled = ops::select(&scaled.ge(&kth_val)?, &scaled, &neg_inf)?;
    }

    if params.top_p < 1.0 {
        let probs = ops::softmax_axis(&scaled, -1, false)?;
        let order = ops::argsort_axis(&probs.negative()?, -1)?;
        let sorted_probs = take_along_axis(&probs, &order, -1)?;
        // Exclusive cumulative sum guarantees at least the top-1 token is always retained.
        let cum = ops::cumsum(&sorted_probs, -1, false, false)?;
        let sorted_logits = take_along_axis(&scaled, &order, -1)?;
        let keep = cum.lt(Array::from_f32(params.top_p))?;
        let masked_sorted = ops::select(&keep, &sorted_logits, &neg_inf)?;
        let picked_pos = random::categorical(&masked_sorted, -1, None, None)?.reshape(&[1, 1])?;
        let tok = take_along_axis(&order, &picked_pos, -1)?
            .reshape(&[1])?
            .as_dtype(Dtype::Uint32)?;
        return Ok(tok);
    }

    let tok = random::categorical(&scaled, -1, None, None)?.as_dtype(Dtype::Uint32)?;
    Ok(tok)
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{Array, transforms};
    use qwen4_rs_core::SamplingParams;

    use super::sample_next_token;

    #[test]
    fn test_should_respect_llguidance_bitmask_and_top_p() -> Result<()> {
        let logits = Array::from_slice(&[0.1_f32, 8.0, 4.0, 2.0, 9.0], &[1, 5]);

        // Greedy masked to tokens {0, 2} => must select 2.
        let greedy = SamplingParams::default();
        let tok = sample_next_token(&logits, &greedy, Some(&[0b00101_u32]), &[])?;
        transforms::eval([&tok])?;
        assert_eq!(tok.item_exact::<u32>(), 2);

        // Stochastic with top_p=0.5, top_k=2, masked to {0, 2, 3} => must stay inside {0, 2, 3}.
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
}
