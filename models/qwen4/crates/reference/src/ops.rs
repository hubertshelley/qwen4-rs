//! f32 reference math. Accumulations run in f64 so the oracle is strictly more precise than any
//! GPU kernel it validates.

use crate::{
    AffineQuant,
    error::{ReferenceError, Result, check_len},
};

/// `out[m, n] = a[m, k] · b[n, k]ᵀ` (the "NT" layout every Qwen4 projection uses).
///
/// # Errors
///
/// Returns [`ReferenceError::ShapeMismatch`] when an operand length disagrees with its shape.
///
/// ```
/// let y = qwen4_rs_reference::ops::matmul_nt(&[1.0, 2.0], 1, 2, &[3.0, 4.0], 1)?;
/// assert_eq!(y, vec![11.0]);
/// # Ok::<(), qwen4_rs_reference::ReferenceError>(())
/// ```
#[allow(
    clippy::many_single_char_names,
    reason = "conventional GEMM operand/dimension names"
)]
pub fn matmul_nt(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Result<Vec<f32>> {
    check_len("matmul lhs", m * k, a.len())?;
    check_len("matmul rhs", n * k, b.len())?;
    if k == 0 {
        return Ok(vec![0.0; m * n]);
    }
    let mut out = Vec::with_capacity(m * n);
    for a_row in a.chunks_exact(k) {
        out.extend(b.chunks_exact(k).map(|b_row| dot(a_row, b_row)));
    }
    Ok(out)
}

/// `out[m, n] = x[m, k] · dequant(q)[n, k]ᵀ` (MLX `quantized_matmul(transpose = true)`).
///
/// # Errors
///
/// Returns [`ReferenceError::ShapeMismatch`] when `x.len() != m * q.cols()`.
pub fn quantized_matmul_nt(x: &[f32], m: usize, q: &AffineQuant) -> Result<Vec<f32>> {
    matmul_nt(x, m, q.cols(), &q.dequantize(), q.rows())
}

/// Numerically stable softmax over one row.
#[must_use]
pub fn softmax(row: &[f32]) -> Vec<f32> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = row.iter().map(|&v| f64::from(v - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    #[allow(clippy::cast_possible_truncation)]
    exps.iter().map(|&e| (e / sum) as f32).collect()
}

/// Indices of the `k` largest values, descending; ties keep the lower index first.
///
/// # Errors
///
/// Returns [`ReferenceError::OutOfRange`] when `k > row.len()`.
pub fn top_k(row: &[f32], k: usize) -> Result<Vec<usize>> {
    if k > row.len() {
        return Err(ReferenceError::OutOfRange {
            what: "top_k k",
            value: k,
            limit: row.len() + 1,
        });
    }
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    idx.truncate(k);
    Ok(idx)
}

/// Index of the maximum value; ties resolve to the lowest index.
///
/// # Errors
///
/// Returns [`ReferenceError::OutOfRange`] for an empty row.
pub fn argmax(row: &[f32]) -> Result<usize> {
    top_k(row, 1)?
        .first()
        .copied()
        .ok_or(ReferenceError::OutOfRange {
            what: "argmax row length",
            value: 0,
            limit: 0,
        })
}

/// Row-wise `RMSNorm`: `y = x / sqrt(mean(x²) + eps) * weight` over `[rows, cols]`.
///
/// # Errors
///
/// Returns [`ReferenceError::ShapeMismatch`] when `x` or `weight` disagree with the shape.
pub fn rms_norm(x: &[f32], rows: usize, cols: usize, weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    check_len("rms_norm input", rows * cols, x.len())?;
    check_len("rms_norm weight", cols, weight.len())?;
    if cols == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(cols) {
        #[allow(clippy::cast_precision_loss)]
        let mean_sq = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / cols as f64;
        let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        out.extend(
            row.iter()
                .zip(weight)
                .map(|(&v, &w)| (f64::from(v) * inv) as f32 * w),
        );
    }
    Ok(out)
}

/// Logistic sigmoid.
#[must_use]
#[inline]
pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// `SiLU` / swish: `v * sigmoid(v)`.
#[must_use]
#[inline]
pub fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

#[allow(clippy::cast_possible_truncation)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}

#[cfg(test)]
mod tests {
    use super::{argmax, matmul_nt, quantized_matmul_nt, rms_norm, silu, softmax, top_k};
    use crate::{AffineQuant, ReferenceError, Rng};

    #[test]
    fn test_should_compute_nt_matmul() -> crate::Result<()> {
        // a = [[1, 2], [3, 4]], b = [[1, 0], [0, 1], [1, 1]]
        let y = matmul_nt(
            &[1.0, 2.0, 3.0, 4.0],
            2,
            2,
            &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            3,
        )?;
        assert_eq!(y, vec![1.0, 2.0, 3.0, 3.0, 4.0, 7.0]);
        assert!(matches!(
            matmul_nt(&[1.0], 1, 2, &[1.0, 1.0], 1),
            Err(ReferenceError::ShapeMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    #[allow(
        clippy::many_single_char_names,
        reason = "conventional GEMM dimension names"
    )]
    fn test_should_track_dense_matmul_with_8bit_weights() -> crate::Result<()> {
        let mut rng = Rng::new(21);
        let (m, n, k) = (3, 16, 128);
        let x = rng.normal(m * k, 0.25);
        let w = rng.normal(n * k, 0.1);
        let q = AffineQuant::quantize(&w, n, k, 8, 64)?;
        let dense = matmul_nt(&x, m, k, &w, n)?;
        let quant = quantized_matmul_nt(&x, m, &q)?;
        for (a, b) in dense.iter().zip(&quant) {
            assert!((a - b).abs() < 1e-2, "{a} vs {b}");
        }
        Ok(())
    }

    #[test]
    fn test_should_rank_top_k_and_argmax_with_stable_ties() -> crate::Result<()> {
        let row = [0.5, 2.0, -1.0, 2.0, 1.0];
        assert_eq!(top_k(&row, 3)?, vec![1, 3, 4]);
        assert_eq!(argmax(&row)?, 1);
        assert!(argmax(&[]).is_err());
        assert!(top_k(&row, 6).is_err());
        Ok(())
    }

    #[test]
    fn test_should_normalize_softmax_and_rms_norm() -> crate::Result<()> {
        let p = softmax(&[1.0, 2.0, 3.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[2] > p[1] && p[1] > p[0]);
        let y = rms_norm(&[3.0, 4.0], 1, 2, &[1.0, 2.0], 0.0)?;
        let inv = (12.5_f32).sqrt().recip();
        assert!((y[0] - 3.0 * inv).abs() < 1e-6 && (y[1] - 8.0 * inv).abs() < 1e-6);
        assert!((silu(0.0)).abs() < f32::EPSILON);
        Ok(())
    }
}
