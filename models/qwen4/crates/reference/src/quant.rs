//! MLX-compatible affine quantization (the `mlx-community` safetensors format).
//!
//! Layout, per row of a `[rows, cols]` weight:
//! - codes: a little-endian bitstream, code `j` at bit offset `j * bits`; each row occupies `cols *
//!   bits / 8` bytes (a whole number of `u32` words, as MLX packs into `uint32`).
//! - scales / biases: one bf16 pair per `group_size` consecutive columns; `w ≈ scale * q + bias`.
//!
//! The quantizer follows MLX's affine algorithm: the group edge with the larger magnitude becomes
//! the bias, and the scale is nudged so that `0.0` is exactly representable.

use crate::{
    Rng, bf16,
    error::{ReferenceError, Result, check_len},
};

/// Bit widths MLX affine quantization supports.
pub const SUPPORTED_BITS: [u32; 5] = [2, 3, 4, 6, 8];
/// Group sizes MLX affine quantization supports.
pub const SUPPORTED_GROUP_SIZES: [u32; 3] = [32, 64, 128];

/// Smallest scale magnitude, mirroring MLX's `eps` guard for constant groups.
const SCALE_EPS: f32 = 1e-7;

/// An affine-quantized `[rows, cols]` matrix in MLX packing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineQuant {
    packed: Vec<u8>,
    scales: Vec<u16>,
    biases: Vec<u16>,
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: u32,
}

impl AffineQuant {
    /// Quantizes a row-major `[rows, cols]` f32 matrix.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::UnsupportedQuant`] for bit widths or group sizes MLX does not
    /// support, or when `cols` is not a multiple of `group_size` / does not pack into whole
    /// `u32` words, and [`ReferenceError::ShapeMismatch`] when `w.len() != rows * cols`.
    ///
    /// ```
    /// let q = qwen4_rs_reference::AffineQuant::quantize(&[0.0; 64], 1, 64, 4, 64)?;
    /// assert_eq!(q.packed().len(), 32);
    /// # Ok::<(), qwen4_rs_reference::ReferenceError>(())
    /// ```
    pub fn quantize(
        w: &[f32],
        rows: usize,
        cols: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        validate_params(cols, bits, group_size)?;
        let numel = rows.checked_mul(cols).ok_or(ReferenceError::OutOfRange {
            what: "rows * cols",
            value: rows,
            limit: usize::MAX / cols.max(1),
        })?;
        check_len("weight", numel, w.len())?;

        let gs = group_size as usize;
        let row_bytes = cols * bits as usize / 8;
        let n_groups = numel / gs;
        let mut packed = vec![0_u8; rows * row_bytes];
        let mut scales = Vec::with_capacity(n_groups);
        let mut biases = Vec::with_capacity(n_groups);
        let n_bins = max_code(bits);

        for (row, row_vals) in w.chunks_exact(cols).enumerate() {
            let row_out = &mut packed[row * row_bytes..(row + 1) * row_bytes];
            for (g, group) in row_vals.chunks_exact(gs).enumerate() {
                let (raw_scale, raw_offset) = group_scale_bias(group, n_bins);
                scales.push(half::bf16::from_f32(raw_scale).to_bits());
                biases.push(half::bf16::from_f32(raw_offset).to_bits());
                // Quantize against the stored (bf16-rounded) parameters the GPU will read.
                let (step, offset) = (bf16::round(raw_scale), bf16::round(raw_offset));
                for (j, &v) in group.iter().enumerate() {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let q = ((v - offset) / step).round().clamp(0.0, n_bins) as u32;
                    write_code(row_out, g * gs + j, bits, q);
                }
            }
        }
        Ok(Self {
            packed,
            scales,
            biases,
            rows,
            cols,
            bits,
            group_size,
        })
    }

    /// Builds a valid quantized matrix with uniformly random codes, whose dequantized weights lie
    /// in `[-max_abs, max_abs]`, directly — without materializing or quantizing f32 weights.
    ///
    /// Use it for large tensors (expert stacks, vocab heads) where generating and quantizing
    /// hundreds of millions of f32 values on the CPU would dominate a test or benchmark. The
    /// result is an ordinary [`AffineQuant`], so [`AffineQuant::dequantize_rows`] still gives the
    /// exact reference weights.
    ///
    /// # Errors
    ///
    /// Same parameter validation as [`AffineQuant::quantize`].
    ///
    /// ```
    /// use qwen4_rs_reference::{AffineQuant, Rng};
    /// let q = AffineQuant::random(&mut Rng::new(1), 2, 64, 3, 64, 0.1)?;
    /// assert!(q.dequantize().iter().all(|v| v.abs() <= 0.11));
    /// # Ok::<(), qwen4_rs_reference::ReferenceError>(())
    /// ```
    pub fn random(
        rng: &mut Rng,
        rows: usize,
        cols: usize,
        bits: u32,
        group_size: u32,
        max_abs: f32,
    ) -> Result<Self> {
        validate_params(cols, bits, group_size)?;
        let row_bytes = cols * bits as usize / 8;
        let total_bytes = rows
            .checked_mul(row_bytes)
            .ok_or(ReferenceError::OutOfRange {
                what: "rows * row_bytes",
                value: rows,
                limit: usize::MAX / row_bytes.max(1),
            })?;
        let mut packed = Vec::with_capacity(total_bytes + 8);
        while packed.len() < total_bytes {
            packed.extend_from_slice(&rng.next_u64().to_le_bytes());
        }
        packed.truncate(total_bytes);

        let n_groups = rows * cols / group_size as usize;
        let n_bins = max_code(bits);
        let (mut scales, mut biases) = (Vec::with_capacity(n_groups), Vec::with_capacity(n_groups));
        for _ in 0..n_groups {
            // Group half-range in [0.75, 1.0) * max_abs; bias centres the codes on zero.
            #[allow(clippy::cast_possible_truncation)]
            let half_range = max_abs * 0.25f32.mul_add(rng.uniform() as f32, 0.75);
            let scale = 2.0 * half_range / n_bins;
            scales.push(half::bf16::from_f32(scale).to_bits());
            biases.push(half::bf16::from_f32(-half_range).to_bits());
        }
        Ok(Self {
            packed,
            scales,
            biases,
            rows,
            cols,
            bits,
            group_size,
        })
    }

    /// Number of rows (output features).
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (input features).
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Code bit width.
    #[must_use]
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// Columns sharing one scale/bias pair.
    #[must_use]
    pub fn group_size(&self) -> u32 {
        self.group_size
    }

    /// Packed code bytes (`rows * cols * bits / 8`), ready for GPU upload.
    #[must_use]
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    /// Raw bf16 bits of the per-group scales (`rows * cols / group_size`).
    #[must_use]
    pub fn scales_bits(&self) -> &[u16] {
        &self.scales
    }

    /// Raw bf16 bits of the per-group biases (`rows * cols / group_size`).
    #[must_use]
    pub fn biases_bits(&self) -> &[u16] {
        &self.biases
    }

    /// Dequantizes `count` rows starting at `start` into a row-major f32 buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::OutOfRange`] when `start + count > rows`.
    pub fn dequantize_rows(&self, start: usize, count: usize) -> Result<Vec<f32>> {
        let end = start.checked_add(count).filter(|&e| e <= self.rows).ok_or(
            ReferenceError::OutOfRange {
                what: "dequantize_rows end",
                value: start.saturating_add(count),
                limit: self.rows + 1,
            },
        )?;
        let gs = self.group_size as usize;
        let row_bytes = self.cols * self.bits as usize / 8;
        let mut out = Vec::with_capacity(count * self.cols);
        for row in start..end {
            let row_codes = &self.packed[row * row_bytes..(row + 1) * row_bytes];
            let groups_per_row = self.cols / gs;
            for col in 0..self.cols {
                let g = row * groups_per_row + col / gs;
                let scale = half::bf16::from_bits(self.scales[g]).to_f32();
                let bias = half::bf16::from_bits(self.biases[g]).to_f32();
                #[allow(clippy::cast_precision_loss)]
                let q = read_code(row_codes, col, self.bits) as f32;
                out.push(scale.mul_add(q, bias));
            }
        }
        Ok(out)
    }

    /// Dequantizes the whole matrix into a row-major f32 buffer.
    #[must_use]
    pub fn dequantize(&self) -> Vec<f32> {
        // `0..rows` is always in range.
        self.dequantize_rows(0, self.rows).unwrap_or_default()
    }
}

/// Largest code value `2^bits - 1` as f32 (`bits ≤ 8` after validation, so it fits a `u8`).
fn max_code(bits: u32) -> f32 {
    f32::from(u8::try_from((1_u32 << bits.min(8)) - 1).unwrap_or(u8::MAX))
}

fn validate_params(cols: usize, bits: u32, group_size: u32) -> Result<()> {
    if !SUPPORTED_BITS.contains(&bits) {
        return Err(ReferenceError::UnsupportedQuant {
            reason: format!("bits={bits} not in {SUPPORTED_BITS:?}"),
        });
    }
    if !SUPPORTED_GROUP_SIZES.contains(&group_size) {
        return Err(ReferenceError::UnsupportedQuant {
            reason: format!("group_size={group_size} not in {SUPPORTED_GROUP_SIZES:?}"),
        });
    }
    if cols == 0 || !cols.is_multiple_of(group_size as usize) {
        return Err(ReferenceError::UnsupportedQuant {
            reason: format!("cols={cols} is not a positive multiple of group_size={group_size}"),
        });
    }
    if !(cols * bits as usize).is_multiple_of(32) {
        return Err(ReferenceError::UnsupportedQuant {
            reason: format!("cols={cols} at {bits} bits does not pack into whole u32 words"),
        });
    }
    Ok(())
}

/// MLX affine scale/bias for one group (before bf16 rounding).
fn group_scale_bias(group: &[f32], n_bins: f32) -> (f32, f32) {
    let (w_min, w_max) = group
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let min_is_edge = w_min.abs() > w_max.abs();
    let magnitude = ((w_max - w_min) / n_bins).max(SCALE_EPS);
    let (scale, edge) = if min_is_edge {
        (magnitude, w_min)
    } else {
        (-magnitude, w_max)
    };
    let q0 = (edge / scale).round();
    if q0 == 0.0 {
        (scale, 0.0)
    } else {
        (edge / q0, edge)
    }
}

fn write_code(row: &mut [u8], index: usize, bits: u32, code: u32) {
    let start = index * bits as usize;
    for b in 0..bits {
        if (code >> b) & 1 == 1 {
            let bit = start + b as usize;
            row[bit / 8] |= 1 << (bit % 8);
        }
    }
}

fn read_code(row: &[u8], index: usize, bits: u32) -> u32 {
    let start = index * bits as usize;
    (0..bits).fold(0_u32, |acc, b| {
        let bit = start + b as usize;
        acc | (u32::from((row[bit / 8] >> (bit % 8)) & 1) << b)
    })
}

#[cfg(test)]
mod tests {
    use super::{AffineQuant, SUPPORTED_BITS, max_code, read_code, write_code};
    use crate::{ReferenceError, Rng};

    #[test]
    fn test_should_round_trip_codes_through_bitstream() {
        for bits in SUPPORTED_BITS {
            let mut row = vec![0_u8; 64 * bits as usize / 8];
            let max = (1_u32 << bits) - 1;
            for (i, code) in (0_u32..64).map(|c| (c * 7) & max).enumerate() {
                write_code(&mut row, i, bits, code);
            }
            for (i, code) in (0_u32..64).map(|c| (c * 7) & max).enumerate() {
                assert_eq!(read_code(&row, i, bits), code, "bits={bits} i={i}");
            }
        }
    }

    #[test]
    fn test_should_match_mlx_4bit_nibble_and_3bit_triplet_layout() {
        // 4-bit: code j sits in nibble j of each little-endian u32.
        let mut row4 = vec![0_u8; 4];
        for (j, code) in (0_u32..8).enumerate() {
            write_code(&mut row4, j, 4, code);
        }
        assert_eq!(
            u32::from_le_bytes([row4[0], row4[1], row4[2], row4[3]]),
            0x7654_3210
        );
        // 3-bit: 8 codes per 3-byte little-endian triplet.
        let mut row3 = vec![0_u8; 3];
        for (j, code) in (0_u32..8).rev().enumerate() {
            write_code(&mut row3, j, 3, code);
        }
        let bits24 = u32::from(row3[0]) | (u32::from(row3[1]) << 8) | (u32::from(row3[2]) << 16);
        for j in 0_u32..8 {
            assert_eq!((bits24 >> (3 * j)) & 7, 7 - j);
        }
    }

    #[test]
    fn test_should_bound_dequantization_error_within_mlx_zero_nudge_envelope() {
        // MLX nudges the scale so 0.0 is exact; this can clip the far group edge by up to one
        // step at low bit widths, so the hard bound is 2 steps while the mean stays near the
        // ideal quarter step of uniform rounding.
        let mut rng = Rng::new(5);
        for bits in SUPPORTED_BITS {
            for gs in [32_u32, 64, 128] {
                let (rows, cols) = (8, 256);
                let w = rng.normal(rows * cols, 0.1);
                let q = AffineQuant::quantize(&w, rows, cols, bits, gs)
                    .unwrap_or_else(|e| panic!("quantize bits={bits} gs={gs}: {e}"));
                let deq = q.dequantize();
                let mut rel_sum = 0.0_f64;
                for (i, (&a, &b)) in w.iter().zip(&deq).enumerate() {
                    let g = i / gs as usize;
                    let scale = half::bf16::from_bits(q.scales_bits()[g]).to_f32().abs();
                    let bias = half::bf16::from_bits(q.biases_bits()[g]).to_f32().abs();
                    let n_bins = max_code(bits);
                    let slack = scale.mul_add(n_bins / 256.0, bias / 256.0);
                    let err = (a - b).abs();
                    assert!(
                        err <= scale.mul_add(2.0, slack),
                        "bits={bits} gs={gs} i={i}: {a} vs {b}"
                    );
                    rel_sum += f64::from(err / scale);
                }
                let mean_steps = rel_sum / f64::from(u32::try_from(w.len()).unwrap_or(u32::MAX));
                assert!(
                    mean_steps < 0.35,
                    "bits={bits} gs={gs}: mean error {mean_steps} steps"
                );
            }
        }
    }

    #[test]
    fn test_should_build_random_matrix_with_bounded_values() {
        let q = AffineQuant::random(&mut Rng::new(2), 16, 128, 6, 64, 0.3)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(q.packed().len(), 16 * 128 * 6 / 8);
        assert_eq!(q.scales_bits().len(), 32);
        assert!(q.dequantize().iter().all(|v| v.abs() <= 0.31));
    }

    #[test]
    fn test_should_represent_zero_exactly() {
        let mut w = Rng::new(9).normal(64, 0.3);
        w[17] = 0.0;
        let q = AffineQuant::quantize(&w, 1, 64, 4, 64).unwrap_or_else(|e| panic!("{e}"));
        let deq = q.dequantize();
        assert!(deq[17].abs() < 2e-3, "zero dequantized to {}", deq[17]);
    }

    #[test]
    fn test_should_reject_unsupported_parameters() {
        let w = vec![0.0_f32; 96];
        assert!(matches!(
            AffineQuant::quantize(&w, 1, 96, 5, 32),
            Err(ReferenceError::UnsupportedQuant { .. })
        ));
        assert!(matches!(
            AffineQuant::quantize(&w, 1, 96, 4, 64),
            Err(ReferenceError::UnsupportedQuant { .. })
        ));
        assert!(matches!(
            AffineQuant::quantize(&w, 2, 96, 4, 32),
            Err(ReferenceError::ShapeMismatch { .. })
        ));
        let q = AffineQuant::quantize(&w, 1, 96, 4, 32).unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(
            q.dequantize_rows(1, 1),
            Err(ReferenceError::OutOfRange { .. })
        ));
    }
}
