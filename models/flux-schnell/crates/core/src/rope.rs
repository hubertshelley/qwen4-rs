//! 3-axis Rotary Position Embeddings (`axes_dim = [16, 56, 56]`, `theta = 10_000`) for
//! FLUX.1-schnell packed image + text token sequences.

/// Precomputed cos/sin frequency tables for FLUX 3-axis RoPE `[seq_len, head_dim / 2]`.
#[derive(Debug, Clone)]
pub struct FluxRopeTable {
    /// Cosine table `[seq_len * (head_dim / 2)]`.
    pub cos: Vec<f32>,
    /// Sine table `[seq_len * (head_dim / 2)]`.
    pub sin: Vec<f32>,
    /// Total tokens (`text_len + (lat_h * lat_w)`).
    pub seq_len: usize,
    /// Half head dimension (`64` for FLUX.1-schnell).
    pub half_dim: usize,
}

/// Generates 3-axis RoPE tables for `text_len` text tokens (position `(0, 0, 0)`) followed by
/// `lat_h * lat_w` packed 2D image tokens (position `(0, y, x)`).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn precompute_flux_rope(
    text_len: usize,
    lat_h: usize,
    lat_w: usize,
    axes_dim: [usize; 3],
    theta: u32,
) -> FluxRopeTable {
    let half_dim = (axes_dim[0] + axes_dim[1] + axes_dim[2]) / 2;
    let seq_len = text_len + lat_h * lat_w;
    let mut cos = vec![1.0_f32; seq_len * half_dim];
    let mut sin = vec![0.0_f32; seq_len * half_dim];

    let theta_f = f64::from(theta);
    let mut inv_freqs: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (axis, &dim) in axes_dim.iter().enumerate() {
        let half = dim / 2;
        inv_freqs[axis] = (0..half)
            .map(|i| 1.0 / theta_f.powf((2 * i) as f64 / dim as f64))
            .collect();
    }

    let axis_offsets = [0, axes_dim[0] / 2, (axes_dim[0] + axes_dim[1]) / 2];

    // Image tokens start after text tokens; text tokens have pos (0, 0, 0) -> cos=1, sin=0.
    for y in 0..lat_h {
        for x in 0..lat_w {
            let tok = text_len + y * lat_w + x;
            let row = tok * half_dim;
            let coords = [0.0_f64, y as f64, x as f64];
            for axis in 0..3 {
                let off = axis_offsets[axis];
                for (i, &freq) in inv_freqs[axis].iter().enumerate() {
                    let angle = coords[axis] * freq;
                    cos[row + off + i] = angle.cos() as f32;
                    sin[row + off + i] = angle.sin() as f32;
                }
            }
        }
    }

    FluxRopeTable {
        cos,
        sin,
        seq_len,
        half_dim,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flux_rope_has_unit_norm_and_identity_for_text_tokens() {
        let rope = precompute_flux_rope(4, 2, 3, [16, 56, 56], 10_000);
        assert_eq!(rope.seq_len, 10);
        assert_eq!(rope.half_dim, 64);
        // Text token 0 has cos=1, sin=0.
        assert!(rope.cos[..64].iter().all(|&c| (c - 1.0).abs() < 1e-6));
        assert!(rope.sin[..64].iter().all(|&s| s.abs() < 1e-6));
        // All image tokens satisfy cos^2 + sin^2 == 1.
        for i in 0..rope.cos.len() {
            let norm = rope.cos[i] * rope.cos[i] + rope.sin[i] * rope.sin[i];
            assert!((norm - 1.0).abs() < 1e-5);
        }
    }
}
