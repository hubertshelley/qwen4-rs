//! UMT5-XXL 24-layer encoder (`google/umt5-xxl`, `d_model=4096, d_ff=10240, heads=64, d_kv=64`)
//! for Wan 2.2 text conditioning (`specs/wan-2.2-fp8-design.md`, §2.2).
//!
//! Supports both single-file ComfyUI FP8/FP16 checkpoints
//! (`umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `umt5_xxl_fp16.safetensors`) and sharded Diffusers
//! checkpoints (`text_encoder/`), running natively on Apple Metal and NVIDIA CUDA via
//! [`wan_core::WanGpu`].
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use half::bf16;
use tensa_core::SafetensorsRepo;
use tokenizers::Tokenizer;
use wan_core::{Result, SharedBuffer, WanError, WanGpu, WanLinear, WanUmt5Config};

/// One UMT5 encoder transformer block (RMSNorm + Self-Attention with per-layer relative position
/// bias + RMSNorm + Gated-GELU FFN).
#[derive(Debug)]
struct Umt5Block {
    attn_norm: SharedBuffer,
    q: WanLinear,
    k: WanLinear,
    v: WanLinear,
    o: WanLinear,
    /// `[num_buckets, num_heads]` in `f32` on host so relative bias tables `[H, L, L]` build in
    /// microseconds for each active prompt length `L`.
    rel_bias_weight: Vec<f32>,
    ffn_norm: SharedBuffer,
    wi_0: WanLinear,
    wi_1: WanLinear,
    wo: WanLinear,
}

/// GPU-resident UMT5-XXL encoder + HuggingFace `tokenizer.json`.
pub struct WanUmt5Encoder {
    cfg: WanUmt5Config,
    tokenizer: Tokenizer,
    /// Token embedding table `[vocab_size, d_model]` kept on CPU (`Vec<u16>` BF16) so 256K×4096
    /// (~2.1 GB) does not occupy GPU VRAM on 48 GB L40S, while gathering `<= 512` tokens takes
    /// `< 0.5 ms`!
    embed_bf16_cpu: Vec<u16>,
    blocks: Vec<Umt5Block>,
    final_norm: SharedBuffer,
}

impl std::fmt::Debug for WanUmt5Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WanUmt5Encoder")
            .field("layers", &self.blocks.len())
            .field("d_model", &self.cfg.d_model)
            .finish_non_exhaustive()
    }
}

/// Computes the bidirectional T5/UMT5 relative position bucket index for `relative_position =
/// key_pos - query_pos` (exact match to HuggingFace `UMT5Attention._relative_position_bucket`).
#[must_use]
pub fn umt5_relative_position_bucket(
    relative_position: i32,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    let half_buckets = num_buckets / 2;
    let (base, dist) = if relative_position > 0 {
        (half_buckets, relative_position as usize)
    } else {
        (0, relative_position.unsigned_abs() as usize)
    };
    let max_exact = half_buckets / 2;
    if dist < max_exact {
        return base + dist;
    }
    let log_ratio = ((dist as f64) / (max_exact as f64)).ln()
        / ((max_distance as f64) / (max_exact as f64)).ln();
    let bucket = max_exact + (log_ratio * ((half_buckets - max_exact) as f64)) as usize;
    base + bucket.min(half_buckets - 1)
}

/// Builds the `[num_heads, seq_len, seq_len]` relative position bias tensor from a layer's
/// `[num_buckets, num_heads]` embedding table.
#[must_use]
pub fn build_umt5_rel_pos_bias(
    rel_bias_weight: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_buckets: usize,
    max_distance: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_heads * seq_len * seq_len];
    for qi in 0..seq_len {
        for ki in 0..seq_len {
            let bucket =
                umt5_relative_position_bucket(ki as i32 - qi as i32, num_buckets, max_distance);
            let row_off = bucket * num_heads;
            for h in 0..num_heads {
                out[(h * seq_len + qi) * seq_len + ki] = rel_bias_weight[row_off + h];
            }
        }
    }
    out
}

impl WanUmt5Encoder {
    /// Loads UMT5-XXL from one or more `.safetensors` files plus `tokenizer.json`.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] or [`WanError::Tokenizer`] if files are missing or malformed.
    pub fn load(
        gpu: &WanGpu,
        cfg: WanUmt5Config,
        weight_paths: &[PathBuf],
        tokenizer_path: &Path,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            WanError::Tokenizer(format!(
                "failed to load UMT5 tokenizer {}: {e}",
                tokenizer_path.display()
            ))
        })?;
        let repo = SafetensorsRepo::open_files(weight_paths)?;

        // Load embedding table onto host CPU as BF16 (`shared.weight` or
        // `encoder.embed_tokens.weight`).
        let embed_key = ["shared.weight", "encoder.embed_tokens.weight"]
            .into_iter()
            .find(|k| repo.contains(k))
            .ok_or_else(|| {
                WanError::Weight("missing UMT5 token embedding `shared.weight`".to_owned())
            })?;
        let embed_f32 = repo.load_f32_vec(embed_key)?;
        let embed_bf16_cpu: Vec<u16> = embed_f32
            .into_iter()
            .map(|v| bf16::from_f32(v).to_bits())
            .collect();

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("encoder.block.{i}");
            let attn_norm_f32 = repo.load_f32_vec(&format!("{p}.layer.0.layer_norm.weight"))?;
            let attn_norm = gpu.buffer_from_f32_as_bf16(&attn_norm_f32)?;

            let sa = format!("{p}.layer.0.SelfAttention");
            let q = WanLinear::load(gpu, &repo, &format!("{sa}.q"), None)?;
            let k = WanLinear::load(gpu, &repo, &format!("{sa}.k"), None)?;
            let v = WanLinear::load(gpu, &repo, &format!("{sa}.v"), None)?;
            let o = WanLinear::load(gpu, &repo, &format!("{sa}.o"), None)?;
            let rel_bias_weight =
                repo.load_f32_vec(&format!("{sa}.relative_attention_bias.weight"))?;

            let ffn_norm_f32 = repo.load_f32_vec(&format!("{p}.layer.1.layer_norm.weight"))?;
            let ffn_norm = gpu.buffer_from_f32_as_bf16(&ffn_norm_f32)?;

            let ff = format!("{p}.layer.1.DenseReluDense");
            let wi_0 = WanLinear::load(gpu, &repo, &format!("{ff}.wi_0"), None)?;
            let wi_1 = WanLinear::load(gpu, &repo, &format!("{ff}.wi_1"), None)?;
            let wo = WanLinear::load(gpu, &repo, &format!("{ff}.wo"), None)?;

            blocks.push(Umt5Block {
                attn_norm,
                q,
                k,
                v,
                o,
                rel_bias_weight,
                ffn_norm,
                wi_0,
                wi_1,
                wo,
            });
        }

        let final_norm_f32 = repo.load_f32_vec("encoder.final_layer_norm.weight")?;
        let final_norm = gpu.buffer_from_f32_as_bf16(&final_norm_f32)?;

        tracing::info!(
            layers = blocks.len(),
            d_model = cfg.d_model,
            gpu_mib = blocks.iter().map(Umt5Block::memory_bytes).sum::<usize>() / (1024 * 1024),
            "loaded Wan UMT5-XXL encoder"
        );
        Ok(Self {
            cfg,
            tokenizer,
            embed_bf16_cpu,
            blocks,
            final_norm,
        })
    }

    /// Tokenizes `prompt` and appends EOS (`1`), truncating to `cfg.max_seq_len`.
    ///
    /// # Errors
    /// Returns [`WanError::Tokenizer`] on tokenization failure.
    pub fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        let cleaned = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
        let enc = self
            .tokenizer
            .encode(cleaned, true)
            .map_err(|e| WanError::Tokenizer(format!("UMT5 tokenize failed: {e}")))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if ids.len() > self.cfg.max_seq_len {
            ids.truncate(self.cfg.max_seq_len);
            if let Some(last) = ids.last_mut() {
                *last = self.cfg.eos_token_id;
            }
        } else if ids.last().copied() != Some(self.cfg.eos_token_id) {
            if ids.len() == self.cfg.max_seq_len {
                if let Some(last) = ids.last_mut() {
                    *last = self.cfg.eos_token_id;
                }
            } else {
                ids.push(self.cfg.eos_token_id);
            }
        }
        Ok(ids)
    }

    /// Encodes `prompt` into a GPU BF16 conditioning tensor of shape `[max_seq_len, d_model]`
    /// (`[512, 4096]`), zero-padded past the active prompt tokens (exact Wan 2.2 DiT contract).
    ///
    /// # Errors
    /// Returns [`WanError`] on tokenization or GPU execution failure.
    pub fn encode(&self, gpu: &WanGpu, prompt: &str) -> Result<SharedBuffer> {
        let ids = self.tokenize(prompt)?;
        let active_len = ids.len().max(1);
        let d = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;

        // Gather active token embeddings `[active_len, d_model]` from CPU table.
        let mut h_init = vec![0u16; active_len * d];
        for (pos, &tok) in ids.iter().enumerate() {
            let tid = (tok as usize).min(self.cfg.vocab_size.saturating_sub(1));
            let src = &self.embed_bf16_cpu[tid * d..(tid + 1) * d];
            h_init[pos * d..(pos + 1) * d].copy_from_slice(src);
        }

        let x_buf = gpu.buffer_from_slice(&h_init)?;
        let norm_buf = gpu.alloc_buffer(active_len * d * 2)?;
        let q_buf = gpu.alloc_buffer(active_len * d * 2)?;
        let k_buf = gpu.alloc_buffer(active_len * d * 2)?;
        let v_buf = gpu.alloc_buffer(active_len * d * 2)?;
        let attn_buf = gpu.alloc_buffer(active_len * d * 2)?;
        let proj_buf = gpu.alloc_buffer(active_len * d * 2)?;
        let ff0_buf = gpu.alloc_buffer(active_len * d_ff * 2)?;
        let ff1_buf = gpu.alloc_buffer(active_len * d_ff * 2)?;

        for block in &self.blocks {
            let rel_bias = build_umt5_rel_pos_bias(
                &block.rel_bias_weight,
                active_len,
                self.cfg.num_heads,
                self.cfg.relative_attention_num_buckets,
                self.cfg.relative_attention_max_distance,
            );
            let rel_bias_buf = gpu.buffer_from_slice(&rel_bias)?;

            let batch = gpu.begin_batch()?;
            // 1. Self-Attention sub-layer (T5 RMSNorm -> Q/K/V -> unscaled SDPA + rel_bias -> O +
            //    residual)
            gpu.rmsnorm_bf16(
                &batch,
                x_buf.as_slice(),
                &block.attn_norm,
                norm_buf.as_slice(),
                active_len,
                d,
                self.cfg.layer_norm_epsilon,
            )?;
            block.q.forward(
                gpu,
                &batch,
                norm_buf.as_slice(),
                q_buf.as_slice(),
                active_len,
            )?;
            block.k.forward(
                gpu,
                &batch,
                norm_buf.as_slice(),
                k_buf.as_slice(),
                active_len,
            )?;
            block.v.forward(
                gpu,
                &batch,
                norm_buf.as_slice(),
                v_buf.as_slice(),
                active_len,
            )?;
            gpu.sdpa_bf16(
                &batch,
                q_buf.as_slice(),
                k_buf.as_slice(),
                v_buf.as_slice(),
                None,
                Some(&rel_bias_buf),
                attn_buf.as_slice(),
                active_len,
                active_len,
                self.cfg.num_heads,
                self.cfg.d_kv,
                1.0, // UMT5/T5 attention uses unscaled dot product (`scaling = 1.0`).
            )?;
            block.o.forward(
                gpu,
                &batch,
                attn_buf.as_slice(),
                proj_buf.as_slice(),
                active_len,
            )?;
            gpu.add_bf16(
                &batch,
                x_buf.as_slice(),
                proj_buf.as_slice(),
                x_buf.as_slice(),
                active_len * d,
            )?;

            // 2. Gated-GELU FFN sub-layer (RMSNorm -> wi_0, wi_1 -> GELU(wi_0)*wi_1 -> wo +
            //    residual)
            gpu.rmsnorm_bf16(
                &batch,
                x_buf.as_slice(),
                &block.ffn_norm,
                norm_buf.as_slice(),
                active_len,
                d,
                self.cfg.layer_norm_epsilon,
            )?;
            block.wi_0.forward(
                gpu,
                &batch,
                norm_buf.as_slice(),
                ff0_buf.as_slice(),
                active_len,
            )?;
            block.wi_1.forward(
                gpu,
                &batch,
                norm_buf.as_slice(),
                ff1_buf.as_slice(),
                active_len,
            )?;
            gpu.gated_gelu_bf16(
                &batch,
                ff0_buf.as_slice(),
                ff1_buf.as_slice(),
                ff0_buf.as_slice(),
                active_len * d_ff,
            )?;
            block.wo.forward(
                gpu,
                &batch,
                ff0_buf.as_slice(),
                proj_buf.as_slice(),
                active_len,
            )?;
            gpu.add_bf16(
                &batch,
                x_buf.as_slice(),
                proj_buf.as_slice(),
                x_buf.as_slice(),
                active_len * d,
            )?;
            batch.commit_and_wait()?;
        }

        // Final RMSNorm over active tokens.
        let batch = gpu.begin_batch()?;
        gpu.rmsnorm_bf16(
            &batch,
            x_buf.as_slice(),
            &self.final_norm,
            norm_buf.as_slice(),
            active_len,
            d,
            self.cfg.layer_norm_epsilon,
        )?;
        batch.commit_and_wait()?;

        // Zero-pad `[active_len, d]` -> `[max_seq_len, d]` (exact Wan DiT text conditioning shape).
        let active_bits: Vec<u16> = norm_buf.read_vec(0, active_len * d)?;
        let mut padded = vec![0u16; self.cfg.max_seq_len * d];
        padded[..active_len * d].copy_from_slice(&active_bits);
        gpu.buffer_from_slice(&padded)
    }

    /// Total GPU memory held by UMT5 encoder weights.
    #[must_use]
    pub fn gpu_memory_bytes(&self) -> usize {
        self.final_norm.byte_len()
            + self
                .blocks
                .iter()
                .map(Umt5Block::memory_bytes)
                .sum::<usize>()
    }
}

impl Umt5Block {
    fn memory_bytes(&self) -> usize {
        self.attn_norm.byte_len()
            + self.ffn_norm.byte_len()
            + self.q.memory_bytes()
            + self.k.memory_bytes()
            + self.v.memory_bytes()
            + self.o.memory_bytes()
            + self.wi_0.memory_bytes()
            + self.wi_1.memory_bytes()
            + self.wo.memory_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_compute_bidirectional_umt5_relative_position_buckets() {
        // Zero distance -> bucket 0; small negative -> 1..7; small positive -> 16..23.
        assert_eq!(umt5_relative_position_bucket(0, 32, 128), 0);
        assert_eq!(umt5_relative_position_bucket(-1, 32, 128), 1);
        assert_eq!(umt5_relative_position_bucket(-7, 32, 128), 7);
        assert_eq!(umt5_relative_position_bucket(1, 32, 128), 17);
        assert_eq!(umt5_relative_position_bucket(7, 32, 128), 23);
        // Large distances clamp at bucket 15 (negative) and 31 (positive).
        assert_eq!(umt5_relative_position_bucket(-512, 32, 128), 15);
        assert_eq!(umt5_relative_position_bucket(512, 32, 128), 31);
    }
}
