//! Complete 40-layer `Qwen4Model` and zero-sync double-buffered `async_eval` decode engine.

use std::{path::Path, time::Instant};

use mlx_rs::{Array, ops, ops::indexing::argmax_axis, transforms};
use qwen4_rs_loader::{LoadedCheckpoint, Qwen4Config, SanitizeOptions, load_checkpoint};

use crate::{
    cache::HybridModelCache,
    error::{ModelError, Result},
    layers::{DecoderLayer, GatedResidual},
    linear::{EmbeddingLayer, LinearLayer},
};

/// Telemetry and output produced by [`Qwen4Model::generate_greedy`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GenerationReport {
    /// Generated token IDs (excluding the prompt).
    pub token_ids: Vec<u32>,
    /// Number of prompt tokens processed in prefill.
    pub prompt_tokens: usize,
    /// Prompt prefill latency (time to first token) in seconds.
    pub ttft_secs: f64,
    /// Total decode latency for all generated tokens after the first token, in seconds.
    pub decode_secs: f64,
}

impl GenerationReport {
    /// Prompt prefill throughput in tokens/sec.
    #[must_use]
    pub fn prefill_tok_per_sec(&self) -> f64 {
        if self.ttft_secs <= 0.0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let n = self.prompt_tokens as f64;
        n / self.ttft_secs
    }

    /// Steady-state decode throughput in tokens/sec (excluding first token prefill).
    #[must_use]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let decode_tokens = self.token_ids.len().saturating_sub(1);
        if decode_tokens == 0 || self.decode_secs <= 0.0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let n = decode_tokens as f64;
        n / self.decode_secs
    }
}

/// Complete `Qwen4-35B-A3B` (`qwen4_moe`) text decoder on Apple Metal GPU.
#[derive(Debug)]
pub struct Qwen4Model {
    config: Qwen4Config,
    hc: i32,
    embed_tokens: EmbeddingLayer,
    layers: Vec<DecoderLayer>,
    hyper_connection_mixer: GatedResidual,
    lm_head: Option<LinearLayer>,
}

impl Qwen4Model {
    /// Loads a `Qwen4Model` directly from a local HuggingFace/MLX model directory.
    ///
    /// # Errors
    ///
    /// Propagates [`ModelError::Loader`] or missing weight errors.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let ckpt = load_checkpoint(model_dir, SanitizeOptions::default())?;
        Self::from_checkpoint(ckpt)
    }

    /// Builds a `Qwen4Model` from an already-loaded and sanitized [`LoadedCheckpoint`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required layer tensor is absent.
    pub fn from_checkpoint(mut ckpt: LoadedCheckpoint) -> Result<Self> {
        let cfg = &ckpt.config.text_config;
        let quant_cfg = ckpt.config.quantization();

        let embed_tokens =
            EmbeddingLayer::load(&mut ckpt.weights, "model.embed_tokens", quant_cfg)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(&mut ckpt.weights, i, cfg, quant_cfg)?);
        }

        let hyper_connection_mixer = GatedResidual::load(
            &mut ckpt.weights,
            "model.hyper_connection_mixer",
            cfg,
            quant_cfg,
            false,
        )?;

        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(LinearLayer::load(&mut ckpt.weights, "lm_head", quant_cfg)?)
        };

        if !ckpt.weights.is_empty() {
            tracing::warn!(
                unused_tensors = ckpt.weights.len(),
                sample = ?ckpt.weights.keys().take(5).collect::<Vec<_>>(),
                "some checkpoint tensors were not consumed by Qwen4Model"
            );
        }

        let hc = cfg.hc_count;
        Ok(Self {
            config: ckpt.config,
            hc,
            embed_tokens,
            layers,
            hyper_connection_mixer,
            lm_head,
        })
    }

    /// Returns the parsed [`Qwen4Config`].
    #[must_use]
    pub const fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Allocates a fresh [`HybridModelCache`] sized for this model.
    ///
    /// # Errors
    ///
    /// Propagates configuration errors.
    pub fn new_cache(&self) -> Result<HybridModelCache> {
        HybridModelCache::new(&self.config.text_config)
    }

    /// Runs one forward pass (`ids_arr` of shape `[1, S]`) through all 40 layers with **zero
    /// CPU-GPU syncs**, updating `cache` lazily and returning final-position logits `[1, vocab]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidInput`] on empty input or mismatched cache length, or
    /// propagates MLX/kernel errors.
    pub fn forward_last_logits_array(
        &self,
        ids_arr: &Array,
        cache: &mut HybridModelCache,
    ) -> Result<Array> {
        if cache.layers.len() != self.layers.len() {
            return Err(ModelError::InvalidInput(format!(
                "cache has {} layers, model has {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let s = *ids_arr.shape().get(1).unwrap_or(&0);
        if s <= 0 {
            return Err(ModelError::InvalidInput(
                "ids_arr must have positive sequence length".to_owned(),
            ));
        }

        let h0 = self.embed_tokens.forward(ids_arr)?;
        let mut h = ops::tile(&h0, &[1, 1, self.hc])?;

        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            h = layer.forward(h, ids_arr, layer_cache)?;
        }
        cache.processed_tokens += s;

        // Only project the last sequence position through the final HC mixer and lm_head.
        let h_last = if s > 1 {
            use mlx_rs::ops::indexing::TryIndexOp;
            h.try_index((.., (s - 1)..s, ..))?
        } else {
            h
        };
        let (out, _) = self.hyper_connection_mixer.forward(&h_last)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward(&out)?,
            None => self.embed_tokens.as_linear(&out)?,
        };
        Ok(logits.reshape(&[1, self.config.text_config.vocab_size])?)
    }

    /// Convenience wrapper accepting CPU `&[u32]` token IDs.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on empty `token_ids` or MLX runtime error.
    pub fn forward_last_logits(
        &self,
        token_ids: &[u32],
        cache: &mut HybridModelCache,
    ) -> Result<Array> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "token_ids must be non-empty".to_owned(),
            ));
        }
        let s = i32::try_from(token_ids.len()).unwrap_or(1);
        let ids_i32: Vec<i32> = token_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let ids_arr = Array::from_slice(&ids_i32, &[1, s]);
        self.forward_last_logits_array(&ids_arr, cache)
    }

    /// Runs greedy decoding with chunked prompt prefill and **true overlapped double-buffered
    /// `async_eval`**: step `t+1` is constructed and enqueued on Metal GPU using step `t`'s
    /// GPU-resident token array *before* reading step `t`'s scalar token ID back to CPU.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on empty prompt or MLX runtime error.
    pub fn generate_greedy(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
    ) -> Result<GenerationReport> {
        if prompt_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }

        let mut cache = self.new_cache()?;
        let prefill_start = Instant::now();

        const PREFILL_CHUNK: usize = 512;
        let mut last_logits: Option<Array> = None;
        for chunk in prompt_ids.chunks(PREFILL_CHUNK) {
            let logits = self.forward_last_logits(chunk, &mut cache)?;
            if chunk.len() == PREFILL_CHUNK {
                transforms::eval([&logits])?;
            }
            last_logits = Some(logits);
        }

        let Some(first_logits) = last_logits else {
            return Err(ModelError::InvalidInput("empty prompt".to_owned()));
        };

        let mut cur_tok_arr = argmax_axis(&first_logits, -1, false)?;
        transforms::eval([&cur_tok_arr])?;
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(GenerationReport {
                token_ids: generated,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
            });
        }

        let first_tok = cur_tok_arr.item_exact::<u32>();
        generated.push(first_tok);
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            return Ok(GenerationReport {
                token_ids: generated,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
            });
        }

        let decode_start = Instant::now();
        // Queue step 1 on GPU immediately.
        let mut step_logits =
            self.forward_last_logits_array(&cur_tok_arr.reshape(&[1, 1])?, &mut cache)?;
        cur_tok_arr = argmax_axis(&step_logits, -1, false)?;
        transforms::async_eval([&cur_tok_arr])?;

        for step in 1..max_new_tokens {
            let has_next = step + 1 < max_new_tokens;
            // True double-buffering: build & enqueue step `t+1` on GPU *before* stalling to
            // read step `t`'s scalar token ID back to CPU!
            let next_tok_arr = if has_next {
                step_logits =
                    self.forward_last_logits_array(&cur_tok_arr.reshape(&[1, 1])?, &mut cache)?;
                let next = argmax_axis(&step_logits, -1, false)?;
                transforms::async_eval([&next])?;
                Some(next)
            } else {
                None
            };

            transforms::eval([&cur_tok_arr])?;
            let emitted = cur_tok_arr.item_exact::<u32>();
            generated.push(emitted);

            if eos_ids.contains(&emitted) {
                break;
            }
            if let Some(next) = next_tok_arr {
                cur_tok_arr = next;
            }
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        Ok(GenerationReport {
            token_ids: generated,
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs,
        })
    }
}
