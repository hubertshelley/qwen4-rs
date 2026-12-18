//! Distilled LoRA safetensors loader and load-time weight merger for Wan 2.2 (LightX2V / CausVid
//! 4–8 step distillation LoRAs, `specs/wan-2.2-fp8-design.md`, §2.2).
//!
//! Supports both ComfyUI (`diffusion_model.{key}.{lora_down.weight, lora_up.weight, alpha}`) and
//! Diffusers (`transformer.{key}.{lora_A.weight, lora_B.weight}`) key layouts, merging
//! `delta = strength * (alpha / rank) * (lora_up @ lora_down)` directly into BF16 or FP8 weights
//! at load time so inference incurs zero runtime LoRA overhead.

use std::{collections::HashMap, path::Path};

use half::bf16;
use tensa_core::{SafetensorsRepo, f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor};

use crate::error::{Result, WanError};

/// One parsed low-rank adapter delta `(lora_up @ lora_down)` for a linear projection.
#[derive(Debug, Clone)]
pub struct WanLoraDelta {
    /// Output rows (`out_features`).
    pub out_features: usize,
    /// Input cols (`in_features`).
    pub in_features: usize,
    /// Adapter rank (`r`).
    pub rank: usize,
    /// Scaling factor `alpha / rank` (defaults to `1.0` when `alpha` tensor is absent).
    pub scale: f32,
    /// `lora_down` `[rank, in_features]` in `f32`.
    pub down: Vec<f32>,
    /// `lora_up` `[out_features, rank]` in `f32`.
    pub up: Vec<f32>,
}

/// Collection of LoRA adapters indexed by canonical Wan DiT weight prefix (e.g.,
/// `"blocks.0.self_attn.q"`).
#[derive(Debug, Default)]
pub struct WanLoraSet {
    adapters: HashMap<String, WanLoraDelta>,
    strength: f32,
}

impl WanLoraSet {
    /// Loads a safetensors LoRA file and normalizes all module keys to canonical Wan DiT prefixes.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] if the file cannot be opened or contains malformed LoRA shapes.
    pub fn load(path: &Path, strength: f32) -> Result<Self> {
        let repo = SafetensorsRepo::open_file(path).map_err(|e| {
            WanError::Weight(format!("failed to open LoRA {}: {e}", path.display()))
        })?;

        // Discover all unique adapter prefixes from `*.lora_down.weight` or `*.lora_A.weight`.
        let mut pairs: HashMap<String, (String, String, Option<String>)> = HashMap::new();
        for name in repo.tensor_names() {
            if let Some(raw_prefix) = name.strip_suffix(".lora_down.weight") {
                let up = format!("{raw_prefix}.lora_up.weight");
                let alpha = format!("{raw_prefix}.alpha");
                let canonical = normalize_lora_prefix(raw_prefix);
                pairs.insert(
                    canonical,
                    (name.to_owned(), up, repo.contains(&alpha).then_some(alpha)),
                );
            } else if let Some(raw_prefix) = name.strip_suffix(".lora_A.weight") {
                let up = format!("{raw_prefix}.lora_B.weight");
                let alpha = format!("{raw_prefix}.alpha");
                let canonical = normalize_lora_prefix(raw_prefix);
                pairs.insert(
                    canonical,
                    (name.to_owned(), up, repo.contains(&alpha).then_some(alpha)),
                );
            }
        }

        let mut adapters = HashMap::with_capacity(pairs.len());
        for (canonical, (down_key, up_key, alpha_key)) in pairs {
            let down_meta = repo.meta(&down_key).ok_or_else(|| {
                WanError::Weight(format!("missing LoRA down tensor '{down_key}'"))
            })?;
            let up_meta = repo
                .meta(&up_key)
                .ok_or_else(|| WanError::Weight(format!("missing LoRA up tensor '{up_key}'")))?;
            if down_meta.shape.len() != 2 || up_meta.shape.len() != 2 {
                continue;
            }
            let rank = down_meta.shape[0];
            let in_features = down_meta.shape[1];
            let out_features = up_meta.shape[0];
            if up_meta.shape[1] != rank || rank == 0 {
                return Err(WanError::Weight(format!(
                    "mismatched LoRA rank for '{canonical}': down={:?}, up={:?}",
                    down_meta.shape, up_meta.shape
                )));
            }
            let down = repo.load_f32_vec(&down_key)?;
            let up = repo.load_f32_vec(&up_key)?;
            let alpha = match alpha_key {
                Some(ref ak) => read_alpha_scalar(&repo, ak)?,
                None => rank as f32,
            };
            adapters.insert(
                canonical,
                WanLoraDelta {
                    out_features,
                    in_features,
                    rank,
                    scale: alpha / (rank as f32),
                    down,
                    up,
                },
            );
        }

        tracing::info!(
            path = %path.display(),
            adapters = adapters.len(),
            strength,
            "loaded Wan 2.2 distilled LoRA"
        );
        Ok(Self { adapters, strength })
    }

    /// Number of loaded linear adapters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    /// Returns `true` if no adapters were loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    /// Looks up the adapter matching canonical module prefix `prefix` (e.g.,
    /// `"blocks.0.self_attn.q"`).
    #[must_use]
    pub fn get(&self, prefix: &str) -> Option<&WanLoraDelta> {
        self.adapters.get(prefix)
    }

    /// Merges the adapter for `prefix` (if present) into a dense BF16 weight matrix `[out, in]`.
    pub fn merge_into_bf16(
        &self,
        prefix: &str,
        weight_bf16: &mut [u16],
        out_dim: usize,
        in_dim: usize,
    ) {
        let Some(delta) = self.adapters.get(prefix) else {
            return;
        };
        if delta.out_features != out_dim
            || delta.in_features != in_dim
            || weight_bf16.len() != out_dim * in_dim
        {
            return;
        }
        let coeff = delta.scale * self.strength;
        if coeff == 0.0 {
            return;
        }
        let r = delta.rank;
        for o in 0..out_dim {
            let up_row = &delta.up[o * r..(o + 1) * r];
            let w_row = &mut weight_bf16[o * in_dim..(o + 1) * in_dim];
            for (i, w_cell) in w_row.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for k in 0..r {
                    acc += up_row[k] * delta.down[k * in_dim + i];
                }
                let merged = bf16::from_bits(*w_cell).to_f32() + coeff * acc;
                *w_cell = bf16::from_f32(merged).to_bits();
            }
        }
    }

    /// Merges the adapter for `prefix` (if present) into a per-tensor scaled `F8E4M3` weight
    /// matrix `[out, in]`, returning the updated `(fp8_bytes, new_scale)`.
    pub fn merge_into_fp8(
        &self,
        prefix: &str,
        weight_fp8: &[u8],
        scale: f32,
        out_dim: usize,
        in_dim: usize,
    ) -> Option<(Vec<u8>, f32)> {
        let delta = self.adapters.get(prefix)?;
        if delta.out_features != out_dim
            || delta.in_features != in_dim
            || weight_fp8.len() != out_dim * in_dim
        {
            return None;
        }
        let coeff = delta.scale * self.strength;
        if coeff == 0.0 {
            return None;
        }
        let r = delta.rank;
        let mut merged = vec![0.0_f32; out_dim * in_dim];
        for o in 0..out_dim {
            let up_row = &delta.up[o * r..(o + 1) * r];
            let src_row = &weight_fp8[o * in_dim..(o + 1) * in_dim];
            let dst_row = &mut merged[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                let mut acc = 0.0_f32;
                for k in 0..r {
                    acc += up_row[k] * delta.down[k * in_dim + i];
                }
                dst_row[i] = f8e4m3_to_f32(src_row[i]) * scale + coeff * acc;
            }
        }
        Some(quantize_f32_to_f8e4m3_per_tensor(&merged))
    }
}

fn normalize_lora_prefix(raw: &str) -> String {
    let stripped = raw
        .strip_prefix("diffusion_model.")
        .or_else(|| raw.strip_prefix("transformer."))
        .or_else(|| raw.strip_prefix("model.diffusion_model."))
        .unwrap_or(raw);
    stripped.to_owned()
}

fn read_alpha_scalar(repo: &SafetensorsRepo, key: &str) -> Result<f32> {
    let (meta, raw) = repo.read_vec(key)?;
    match meta.dtype {
        safetensors::Dtype::F32 if raw.len() == 4 => {
            Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        safetensors::Dtype::F16 if raw.len() == 2 => {
            Ok(half::f16::from_le_bytes([raw[0], raw[1]]).to_f32())
        }
        safetensors::Dtype::BF16 if raw.len() == 2 => {
            Ok(bf16::from_le_bytes([raw[0], raw[1]]).to_f32())
        }
        safetensors::Dtype::I64 if raw.len() == 8 => Ok(i64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]) as f32),
        safetensors::Dtype::I32 if raw.len() == 4 => {
            Ok(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as f32)
        }
        other => Err(WanError::Weight(format!(
            "unsupported LoRA alpha dtype {other:?} for '{key}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_merge_lora_delta_into_fp8_weight_accurately() {
        let mut adapters = HashMap::new();
        adapters.insert(
            "blocks.0.self_attn.q".to_owned(),
            WanLoraDelta {
                out_features: 4,
                in_features: 4,
                rank: 2,
                scale: 1.0,
                down: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                up: vec![0.5, 0.0, 0.0, 0.5, 0.25, 0.25, 0.0, 0.0],
            },
        );
        let set = WanLoraSet {
            adapters,
            strength: 1.0,
        };
        let base_f32 = vec![0.1_f32; 16];
        let (base_fp8, base_scale) = quantize_f32_to_f8e4m3_per_tensor(&base_f32);
        let (merged_fp8, merged_scale) = set
            .merge_into_fp8("blocks.0.self_attn.q", &base_fp8, base_scale, 4, 4)
            .expect("merge");
        // Row 0, col 0 should be ~0.1 + 0.5 = 0.6.
        let v00 = f8e4m3_to_f32(merged_fp8[0]) * merged_scale;
        assert!((v00 - 0.6).abs() < 0.04, "got v00={v00}");
        // Row 2, col 0 should be ~0.1 + 0.25 = 0.35.
        let v20 = f8e4m3_to_f32(merged_fp8[8]) * merged_scale;
        assert!((v20 - 0.35).abs() < 0.04, "got v20={v20}");
    }
}
