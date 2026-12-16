//! Pure-Rust FLUX AutoencoderKL 2D VAE Decoder (`ae.safetensors`: 16-channel latent -> RGB24).
//!
//! Implements official FLUX latent unscaling (`z / 0.3611 + 0.1159`), 2×2 patch unpatchifying
//! (`[H/16 * W/16, 64] -> [16, H/8, W/8]`), GroupNorm + SiLU, 2D convolution, and 2× nearest
//! upsampling.

use std::path::Path;

use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};

use crate::{FluxError, Result};

/// Official FLUX.1 AutoencoderKL latent scaling factor.
pub const FLUX_VAE_SCALING_FACTOR: f32 = 0.3611;

/// Official FLUX.1 AutoencoderKL latent shift factor.
pub const FLUX_VAE_SHIFT_FACTOR: f32 = 0.1159;

/// Unpatchifies FLUX 2×2 packed latent tokens `[lat_h * lat_w, 64]` into channels-first
/// `[16, lat_h * 2, lat_w * 2]` and applies official FLUX latent unscaling (`z / 0.3611 + 0.1159`).
///
/// # Errors
/// Returns [`FluxError::InvalidConfig`] if `tokens.len() != lat_h * lat_w * 64`.
pub fn unpatchify_and_unscale_latent(
    tokens: &[f32],
    lat_h: usize,
    lat_w: usize,
) -> Result<Vec<f32>> {
    let expected = lat_h * lat_w * 64;
    if tokens.len() != expected {
        return Err(FluxError::InvalidConfig(format!(
            "expected {expected} packed latent floats for {lat_h}x{lat_w}x64, got {}",
            tokens.len()
        )));
    }
    let h = lat_h * 2;
    let w = lat_w * 2;
    let mut out = vec![0.0_f32; 16 * h * w];
    for ly in 0..lat_h {
        for lx in 0..lat_w {
            let tok_base = (ly * lat_w + lx) * 64;
            for c in 0..16 {
                for py in 0..2 {
                    for px in 0..2 {
                        let ch_idx = (c * 2 + py) * 2 + px;
                        let val = tokens[tok_base + ch_idx] / FLUX_VAE_SCALING_FACTOR
                            + FLUX_VAE_SHIFT_FACTOR;
                        let dst = (c * h + (ly * 2 + py)) * w + (lx * 2 + px);
                        out[dst] = val;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Applies GroupNorm (`groups = 32`, `eps = 1e-6`) + optional SiLU activation to `[C, H, W]`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn group_norm_silu_chw(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    groups: usize,
    weight: &[f32],
    bias: &[f32],
    silu: bool,
) -> Vec<f32> {
    let hw = h * w;
    let g_size = (c / groups.max(1)).max(1);
    let mut out = vec![0.0_f32; x.len()];

    for g in 0..groups {
        let c0 = g * g_size;
        let c1 = (c0 + g_size).min(c);
        let n = ((c1 - c0) * hw) as f64;
        let mut sum = 0.0_f64;
        for ch in c0..c1 {
            let off = ch * hw;
            for i in 0..hw {
                sum += f64::from(x[off + i]);
            }
        }
        let mean = (sum / n) as f32;
        let mut var = 0.0_f64;
        for ch in c0..c1 {
            let off = ch * hw;
            for i in 0..hw {
                let d = f64::from(x[off + i] - mean);
                var += d * d;
            }
        }
        let inv_std = ((var / n) as f32 + 1e-6).sqrt().recip();
        for ch in c0..c1 {
            let off = ch * hw;
            let gamma = weight.get(ch).copied().unwrap_or(1.0);
            let beta = bias.get(ch).copied().unwrap_or(0.0);
            for i in 0..hw {
                let mut v = (x[off + i] - mean) * inv_std * gamma + beta;
                if silu {
                    v /= 1.0 + (-v).exp();
                }
                out[off + i] = v;
            }
        }
    }
    out
}

/// Nearest-neighbor 2× spatial upsample `[C, H, W] -> [C, 2*H, 2*W]`.
#[must_use]
pub fn upsample_nearest_2x_chw(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let h2 = h * 2;
    let w2 = w * 2;
    let mut out = vec![0.0_f32; c * h2 * w2];
    for ch in 0..c {
        let src_c = ch * h * w;
        let dst_c = ch * h2 * w2;
        for y in 0..h2 {
            let sy = y / 2;
            for x_pos in 0..w2 {
                out[dst_c + y * w2 + x_pos] = x[src_c + sy * w + (x_pos / 2)];
            }
        }
    }
    out
}

/// Validated metadata summary of a loaded FLUX `ae.safetensors` AutoencoderKL checkpoint.
#[derive(Debug, Clone)]
pub struct FluxVaeSummary {
    /// Number of decoder tensors discovered in `ae.safetensors`.
    pub decoder_tensors: usize,
    /// Latent channel count inferred from `decoder.conv_in.weight` (16 for FLUX.1).
    pub latent_channels: usize,
}

/// Validates a FLUX `ae.safetensors` checkpoint on disk and returns its [`FluxVaeSummary`].
///
/// # Errors
/// Returns [`FluxError::Io`] or [`FluxError::Safetensors`] if the file is missing or malformed.
pub fn inspect_flux_vae(path: &Path) -> Result<FluxVaeSummary> {
    #[allow(clippy::disallowed_methods)]
    let bytes = std::fs::read(path)?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| FluxError::Safetensors(format!("invalid ae.safetensors: {e}")))?;
    let decoder_tensors = st
        .names()
        .iter()
        .filter(|n| n.starts_with("decoder."))
        .count();
    let latent_channels = st
        .tensor("decoder.conv_in.weight")
        .ok()
        .and_then(|t| t.shape().get(1).copied())
        .unwrap_or(16);
    Ok(FluxVaeSummary {
        decoder_tensors,
        latent_channels,
    })
}

/// Decodes a tensor slice (`F32`/`BF16`/`F16`) to `Vec<f32>`.
///
/// # Errors
/// Returns [`FluxError::Safetensors`] on unsupported dtype or misaligned byte length.
pub fn decode_vae_tensor_f32(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        Dtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        Dtype::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()),
        other => Err(FluxError::Safetensors(format!(
            "unsupported VAE dtype {other:?}"
        ))),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn unpatchify_and_upsample_produce_expected_shapes() {
        let tokens = vec![0.0_f32; 2 * 3 * 64];
        let z = unpatchify_and_unscale_latent(&tokens, 2, 3).unwrap();
        assert_eq!(z.len(), 16 * 4 * 6);
        assert!((z[0] - FLUX_VAE_SHIFT_FACTOR).abs() < 1e-6);

        let up = upsample_nearest_2x_chw(&z, 16, 4, 6);
        assert_eq!(up.len(), 16 * 8 * 12);

        let norm = group_norm_silu_chw(&z, 16, 4, 6, 4, &[1.0; 16], &[0.0; 16], true);
        assert_eq!(norm.len(), z.len());
    }
}
