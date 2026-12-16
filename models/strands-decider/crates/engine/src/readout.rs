//! Exact Strands Decider v2 Token Readout, temperature calibration, and System-One confidence
//! formulas (`clade:RFC-135`).
//!
//! Matches `strands_decider.core.readout` and `strands_decider.confidence` bit-for-bit:
//! ```text
//! z = bf16(W @ bf16(h))               W: readout.safetensors [255, D] BF16
//! s = tanh(z / c) * c / T             f32; c = final_logit_softcapping (30.0), T = temperature
//! p = softmax(s[0..k])                f32 over question's k options
//! ```

use half::bf16;

use crate::{
    codes::MAX_CODES,
    prompt::RenderedQuestion,
    request::{DecisionAnswer, OrderedMap, QuestionKind},
};

/// Computes `z = bf16(W @ bf16(h))` in f64 accumulation (matching `readout.py::readout_logits`).
#[must_use]
pub fn readout_logits_bf16(
    weight_bf16: &[bf16],
    hidden_bf16: &[bf16],
    hidden_dim: usize,
) -> Vec<f32> {
    let mut logits = vec![0.0_f32; MAX_CODES];
    for (row_idx, slot) in logits.iter_mut().enumerate() {
        let w_row = &weight_bf16[row_idx * hidden_dim..(row_idx + 1) * hidden_dim];
        let mut acc = 0.0_f64;
        for (&w, &h) in w_row.iter().zip(hidden_bf16.iter()) {
            acc += f64::from(w.to_f32()) * f64::from(h.to_f32());
        }
        *slot = bf16::from_f32(acc as f32).to_f32();
    }
    logits
}

/// Computes `softmax(tanh(z / softcap) * softcap / temperature)` in `f32` over `z[0..k]`.
#[must_use]
pub fn code_probabilities(logits: &[f32], softcap: f32, temperature: f32) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mut scaled = Vec::with_capacity(logits.len());
    let mut max_s = f32::NEG_INFINITY;
    for &z in logits {
        let s = (z / softcap).tanh() * softcap / temperature;
        max_s = max_s.max(s);
        scaled.push(s);
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f32;
    for s in scaled {
        let e = (s - max_s).exp();
        sum += e;
        exps.push(e);
    }
    exps.into_iter().map(|e| f64::from(e / sum)).collect()
}

/// Normalized max-probability confidence for `choice`: `(N * p_max - 1) / (N - 1)`.
#[must_use]
pub fn derive_confidence(probabilities: &[f64]) -> f64 {
    let n = probabilities.len();
    if n <= 1 {
        return 1.0;
    }
    let p_max = probabilities
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    ((n as f64 * p_max - 1.0) / (n as f64 - 1.0)).clamp(0.0, 1.0)
}

/// Concentration confidence for ordinal `score`: `(sigma_max - sigma) / (sigma_max - sigma_floor)`.
#[must_use]
pub fn derive_score_confidence(probabilities: &[f64], ordinal_smoothing: f64) -> f64 {
    let n = probabilities.len();
    if n <= 1 {
        return 1.0;
    }
    let total: f64 = probabilities.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }
    let norm: Vec<f64> = probabilities.iter().map(|&x| x / total).collect();
    let mean: f64 = norm.iter().enumerate().map(|(i, &p)| i as f64 * p).sum();
    let var: f64 = norm
        .iter()
        .enumerate()
        .map(|(i, &p)| p * (i as f64 - mean).powi(2))
        .sum();
    let sigma = var.sqrt();
    let sigma_max = (n as f64 - 1.0) / 2.0;
    let sigma_floor = if ordinal_smoothing > 0.0 {
        ordinal_smoothing.sqrt()
    } else {
        0.0
    };
    if sigma_max <= sigma_floor {
        return if sigma <= sigma_floor { 1.0 } else { 0.0 };
    }
    ((sigma_max - sigma) / (sigma_max - sigma_floor)).clamp(0.0, 1.0)
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Converts calibrated option probabilities into a System-One [`DecisionAnswer`].
#[must_use]
pub fn format_answer(rq: &RenderedQuestion, probs: &[f64]) -> DecisionAnswer {
    match rq.kind {
        QuestionKind::Noul => {
            // `noul` options are always `["false", "true"]`.
            let p_true = probs.get(1).copied().unwrap_or(0.0);
            DecisionAnswer::Noul {
                noul: round4(p_true),
            }
        }
        QuestionKind::Choice => {
            let mut best_idx = 0_usize;
            let mut best_p = f64::NEG_INFINITY;
            let mut prob_map = OrderedMap::new();
            for (idx, (opt, &p)) in rq.options.iter().zip(probs.iter()).enumerate() {
                if p > best_p {
                    best_p = p;
                    best_idx = idx;
                }
                prob_map.push(opt.clone(), round4(p));
            }
            DecisionAnswer::Choice {
                choice: rq.options.get(best_idx).cloned().unwrap_or_default(),
                probabilities: prob_map,
                confidence: round4(derive_confidence(probs)),
            }
        }
        QuestionKind::Score => {
            let expected: f64 = probs.iter().enumerate().map(|(i, &p)| i as f64 * p).sum();
            let mut legend = OrderedMap::new();
            let mut prob_map = OrderedMap::new();
            for ((lv, desc), &p) in rq.options.iter().zip(&rq.descriptions).zip(probs.iter()) {
                legend.push(lv.clone(), desc.clone());
                prob_map.push(lv.clone(), round4(p));
            }
            DecisionAnswer::Score {
                score: round4(expected),
                legend,
                probabilities: prob_map,
                confidence: round4(derive_score_confidence(probs, 0.0)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_compute_choice_and_score_confidence_identically_to_reference() {
        // Uniform 4-way -> 0.0; one-hot -> 1.0
        assert!((derive_confidence(&[0.25, 0.25, 0.25, 0.25]) - 0.0).abs() < 1e-12);
        assert!((derive_confidence(&[0.0, 1.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);
        // Bimodal extreme score -> sigma = sigma_max -> confidence 0.0
        assert!((derive_score_confidence(&[0.5, 0.0, 0.5], 0.0) - 0.0).abs() < 1e-12);
        // Concentrated score -> confidence 1.0
        assert!((derive_score_confidence(&[0.0, 1.0, 0.0], 0.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_should_apply_softcap_and_temperature_before_softmax() {
        let probs = code_probabilities(&[10.0, 0.0], 30.0, 1.5456);
        assert_eq!(probs.len(), 2);
        assert!((probs[0] + probs[1] - 1.0).abs() < 1e-6);
        assert!(probs[0] > 0.99);
    }
}
