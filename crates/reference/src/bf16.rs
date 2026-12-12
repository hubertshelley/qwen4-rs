//! bf16 rounding and bit conversions matching GPU bf16 storage (round-to-nearest-even).

use half::bf16;

/// Rounds an f32 to the nearest bf16-representable value.
///
/// ```
/// assert_eq!(qwen4_rs_reference::bf16::round(1.0), 1.0);
/// ```
#[must_use]
#[inline]
pub fn round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

/// Rounds every element in place to bf16 precision.
pub fn round_slice(values: &mut [f32]) {
    for v in values.iter_mut() {
        *v = round(*v);
    }
}

/// Converts f32 values to raw bf16 bit patterns for GPU upload.
///
/// ```
/// let bits = qwen4_rs_reference::bf16::to_bits(&[1.0, -2.0]);
/// assert_eq!(qwen4_rs_reference::bf16::from_bits(&bits), vec![1.0, -2.0]);
/// ```
#[must_use]
pub fn to_bits(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect()
}

/// Converts raw bf16 bit patterns (e.g. a GPU readback) to f32.
#[must_use]
pub fn from_bits(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&u| bf16::from_bits(u).to_f32()).collect()
}

/// Maximum absolute difference between bf16 GPU output bits and an f32 reference.
///
/// Returns `f32::INFINITY` when the lengths differ so a truncated readback never passes.
#[must_use]
pub fn max_abs_diff(got_bits: &[u16], reference: &[f32]) -> f32 {
    if got_bits.len() != reference.len() {
        return f32::INFINITY;
    }
    got_bits
        .iter()
        .zip(reference)
        .map(|(&u, &r)| (bf16::from_bits(u).to_f32() - r).abs())
        .fold(0.0_f32, f32::max)
}

#[cfg(test)]
mod tests {
    use super::{from_bits, max_abs_diff, round, to_bits};

    #[test]
    fn test_should_round_trip_bf16_bits() {
        let v = [0.0_f32, 1.5, -3.25, 1e-3];
        let r: Vec<f32> = v.iter().map(|&x| round(x)).collect();
        assert_eq!(from_bits(&to_bits(&v)), r);
    }

    #[test]
    fn test_should_report_infinite_diff_on_length_mismatch() {
        assert!(max_abs_diff(&to_bits(&[1.0]), &[1.0, 2.0]).is_infinite());
        assert!(max_abs_diff(&to_bits(&[1.0, 2.0]), &[1.0, 2.0]) < f32::EPSILON);
    }
}
