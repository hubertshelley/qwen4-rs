//! Complete 40-layer `Qwen4Model` and zero-sync double-buffered `async_eval` decode engine.

use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use mlx_rs::{
    Array, Dtype, ops,
    ops::indexing::{TryIndexOp, argmax_axis, take_along_axis},
    random, transforms,
};
use qwen4_rs_core::{DenseBits, FinishReason, SamplingParams};
use qwen4_rs_kernels::apply_logit_bitmask;
use qwen4_rs_loader::{LoadedCheckpoint, Qwen4Config, SanitizeOptions, load_checkpoint};

use crate::{
    cache::{HybridModelCache, VerifyTrace},
    error::{ModelError, Result},
    layers::{DecoderLayer, GatedResidual},
    linear::{EmbeddingLayer, LinearLayer},
    mtp::MtpDraftHead,
    sampler::{
        apply_token_penalties, filtered_probabilities, sample_from_probs, sample_next_token,
        sample_residual_token,
    },
};

/// Unified trailing token window for `repetition_penalty` across both MTP and non-MTP decode
/// paths (`clade:REV-57` C6).
const REP_PENALTY_WINDOW: usize = 64;

/// Prefix vocabulary cutoff (`0..151_680`) covering 100% of Qwen4's English, code, and Chinese
/// BPE tokens while excluding ~96K rare non-EN/ZH multilingual tokens (`clade:DES-397` Phase 3).
/// Used as a zero-copy lossless MTP draft shortlist (automatically disabled if any prompt or
/// generated token falls in the rare multilingual range `151_680..SPECIAL_TOKEN_START`).
const DRAFT_SHORTLIST_VOCAB: i32 = 151_680;

/// First added special/control token ID in Qwen4 (`<|endoftext|> = 248044`, `<|im_start|> =
/// 248045`, `<|im_end|> = 248046`, `<think>` / `</think>`). Special tokens do NOT indicate
/// non-EN/ZH scripts and must not disable `draft_lm_head_shortlist`.
const SPECIAL_TOKEN_START: u32 = 248_044;

#[inline]
const fn is_multilingual_outside_shortlist(id: u32) -> bool {
    id >= 151_680 && id < SPECIAL_TOKEN_START
}

/// Maximum lookback window (tokens) searched by the zero-GPU-cost n-gram Prompt Lookup drafter.
const PROMPT_LOOKUP_WINDOW: usize = 4096;

/// Zero-GPU-cost n-gram Prompt Lookup drafter (`clade:DES-397` Phase 3): searches backwards in
/// `history` for a high-confidence 6-gram matching the trailing suffix and returns up to `max_k`
/// continuation tokens immediately following that match.
pub(crate) fn find_ngram_draft(history: &[u32], max_k: usize) -> Option<Vec<u32>> {
    const NGRAM: usize = 6;
    if max_k == 0 || history.len() <= NGRAM + 1 {
        return None;
    }
    let start_bound = history.len().saturating_sub(PROMPT_LOOKUP_WINDOW);
    let win = &history[start_bound..];
    let len = win.len();
    if len <= NGRAM + 1 {
        return None;
    }
    let needle = &win[(len - NGRAM)..];
    let last_start = len - NGRAM - 1;
    for pos in (0..last_start).rev() {
        if &win[pos..(pos + NGRAM)] == needle {
            let avail = (len - NGRAM - pos).min(max_k);
            if avail > 0 {
                return Some(win[(pos + NGRAM)..(pos + NGRAM + avail)].to_vec());
            }
        }
    }
    None
}

/// Options controlling [`Qwen4Model`] weight loading and optional load-time dense-layer
/// compression (`clade:DES-397` Phase 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelLoadOptions {
    /// Load embedded Lightning MTP draft head (`mtp.*`) when present in the checkpoint.
    pub include_mtp: bool,
    /// Optional load-time bit-width compression for 8-bit dense projections (`native` | `6` |
    /// `4`).
    pub dense_bits: DenseBits,
}

impl Default for ModelLoadOptions {
    fn default() -> Self {
        Self {
            include_mtp: true,
            dense_bits: DenseBits::Native,
        }
    }
}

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

/// Telemetry and output produced by [`Qwen4Model::generate_greedy_mtp`] (Lightning MTP
/// speculative decoding).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MtpGenerationReport {
    /// Generated token IDs (excluding the prompt).
    pub token_ids: Vec<u32>,
    /// Number of prompt tokens processed in prefill.
    pub prompt_tokens: usize,
    /// Prompt prefill latency (time to first token, including MTP cache priming) in seconds.
    pub ttft_secs: f64,
    /// Total decode latency for all generated tokens after the first token, in seconds.
    pub decode_secs: f64,
    /// Configured speculative draft depth `K` per verify round.
    pub draft_depth: usize,
    /// Total main-model verify forward passes executed during decode.
    pub verify_steps: usize,
    /// Total speculative draft tokens proposed.
    pub total_drafts: usize,
    /// Total speculative draft tokens accepted verbatim by the main model.
    pub accepted_drafts: usize,
}

impl MtpGenerationReport {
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

    /// Fraction of drafted tokens accepted by the main model (`0.0..=1.0`).
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafts == 0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let acc = self.accepted_drafts as f64;
        #[allow(clippy::cast_precision_loss)]
        let tot = self.total_drafts as f64;
        acc / tot
    }

    /// Average number of decoded tokens emitted per main-model verify pass.
    #[must_use]
    pub fn avg_tokens_per_step(&self) -> f64 {
        let decode_tokens = self.token_ids.len().saturating_sub(1);
        if self.verify_steps == 0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let n = decode_tokens as f64;
        #[allow(clippy::cast_precision_loss)]
        let steps = self.verify_steps as f64;
        n / steps
    }
}

/// Result returned by [`GrammarDriver::next_mask`] on each decode step (`clade:REV-57` H2 + P4).
#[derive(Debug)]
pub enum MaskAction {
    /// Allow all vocabulary tokens unconstrained (e.g., inside `<think>...</think>` before
    /// `</think>` activates structured output per `clade:REV-57` Decision 3).
    Unconstrained,
    /// Restrict logits to tokens whose bit is set in the compact `u32` bitmask.
    Bitmask(Vec<u32>),
    /// Grammar reached a mandatory stop state; terminate generation cleanly.
    Stop,
}

/// Stateful grammar controller driving constrained decoding across both single-token and
/// speculative Lightning MTP decode loops (`clade:REV-57` P4 + H2).
pub trait GrammarDriver {
    /// Returns the allowed-token mask for the next decode position.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if mask computation fails.
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String>;

    /// Commits one accepted or speculatively drafted token into the grammar state.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if `tok` violates the active grammar.
    fn commit_token(&mut self, tok: u32) -> std::result::Result<(), String>;

    /// Rolls back the last `count` speculatively committed draft tokens when MTP rejects them.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if rollback fails.
    fn rollback(&mut self, count: usize) -> std::result::Result<(), String>;
}

/// Zero-sized no-op [`GrammarDriver`] for unconstrained generation calls.
#[derive(Debug, Default)]
pub struct NoopGrammar;

impl GrammarDriver for NoopGrammar {
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String> {
        Ok(MaskAction::Unconstrained)
    }

    fn commit_token(&mut self, _tok: u32) -> std::result::Result<(), String> {
        Ok(())
    }

    fn rollback(&mut self, _count: usize) -> std::result::Result<(), String> {
        Ok(())
    }
}

/// Outcome of prefilling a prompt and sampling the first token (`clade:REV-57` P5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FirstTokenOutcome {
    /// Request was cancelled mid-prefill.
    Cancelled,
    /// First token was EOS or grammar stopped immediately (`0` emitted tokens).
    Stopped {
        /// Prefill latency in seconds.
        ttft_secs: f64,
    },
    /// First non-EOS token ready to emit to the caller.
    Token {
        /// Emitted token ID (not yet fed into `HybridModelCache`).
        token_id: u32,
        /// Prefill + first-token latency in seconds.
        ttft_secs: f64,
    },
}

/// Telemetry returned by [`Qwen4Model::generate_streaming`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StreamGenerationStats {
    /// Total prompt tokens (including cached prefix).
    pub prompt_tokens: usize,
    /// Prompt tokens skipped via `/v1/state/fork` or prefix cache reuse.
    pub cached_prefix_tokens: usize,
    /// Number of newly generated tokens emitted.
    pub generated_tokens: usize,
    /// Generated token IDs emitted to the caller.
    pub generated_ids: Vec<u32>,
    /// Exact generated token IDs actually fed into `HybridModelCache` (guaranteed invariant:
    /// `prompt_tokens + cached_generated_ids.len() == cache.processed_tokens as usize`, fixing
    /// `clade:REV-57` C1 across both MTP and non-MTP double-buffered EOS paths).
    pub cached_generated_ids: Vec<u32>,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Decode duration after the first token in seconds.
    pub decode_secs: f64,
    /// Terminal stop reason.
    pub finish_reason: FinishReason,
    /// Whether Lightning MTP speculative decoding was active.
    pub mtp_used: bool,
    /// Total speculative draft tokens proposed (0 if MTP inactive).
    pub mtp_total_drafts: usize,
    /// Total speculative draft tokens accepted (0 if MTP inactive).
    pub mtp_accepted_drafts: usize,
    /// Total main-model verify steps executed (0 if MTP inactive).
    pub mtp_verify_steps: usize,
    /// `true` when generation yielded cooperatively at a step/verify boundary so the actor
    /// scheduler can admit another concurrent request or service a control command (`clade:REV-57`
    /// P5).
    pub yielded: bool,
}

impl Default for StreamGenerationStats {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            cached_prefix_tokens: 0,
            generated_tokens: 0,
            generated_ids: Vec::new(),
            cached_generated_ids: Vec::new(),
            ttft_secs: 0.0,
            decode_secs: 0.0,
            finish_reason: FinishReason::Stop,
            mtp_used: false,
            mtp_total_drafts: 0,
            mtp_accepted_drafts: 0,
            mtp_verify_steps: 0,
            yielded: false,
        }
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
    draft_lm_head: Option<LinearLayer>,
    draft_lm_head_shortlist: Option<LinearLayer>,
    mtp: Option<MtpDraftHead>,
}

impl Qwen4Model {
    /// Loads a text-only `Qwen4Model` directly from a local HuggingFace/MLX model directory
    /// (skips embedded MTP head tensors if present).
    ///
    /// # Errors
    ///
    /// Propagates [`ModelError::Loader`] or missing weight errors.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        Self::from_dir_with_options(
            model_dir,
            ModelLoadOptions {
                include_mtp: false,
                dense_bits: DenseBits::Native,
            },
        )
    }

    /// Loads a `Qwen4Model` from a local directory including its embedded Lightning MTP draft
    /// head (`mtp.*`) when present in the checkpoint.
    ///
    /// # Errors
    ///
    /// Propagates [`ModelError::Loader`] or missing weight errors.
    pub fn from_dir_with_mtp(model_dir: &Path) -> Result<Self> {
        Self::from_dir_with_options(model_dir, ModelLoadOptions::default())
    }

    /// Loads a `Qwen4Model` from a local directory with explicit [`ModelLoadOptions`] (MTP toggle
    /// and optional load-time dense-layer bit-width compression per `clade:DES-397` Phase 4).
    ///
    /// # Errors
    ///
    /// Propagates [`ModelError::Loader`] or missing weight errors.
    pub fn from_dir_with_options(model_dir: &Path, options: ModelLoadOptions) -> Result<Self> {
        let ckpt = load_checkpoint(
            model_dir,
            SanitizeOptions {
                include_mtp: options.include_mtp,
            },
        )?;
        Self::from_checkpoint_with_options(ckpt, options)
    }

    /// Builds a `Qwen4Model` from an already-loaded and sanitized [`LoadedCheckpoint`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required layer tensor is absent.
    pub fn from_checkpoint(ckpt: LoadedCheckpoint) -> Result<Self> {
        Self::from_checkpoint_with_options(ckpt, ModelLoadOptions::default())
    }

    /// Builds a `Qwen4Model` from a sanitized [`LoadedCheckpoint`] with explicit
    /// [`ModelLoadOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required layer tensor is absent.
    pub fn from_checkpoint_with_options(
        mut ckpt: LoadedCheckpoint,
        options: ModelLoadOptions,
    ) -> Result<Self> {
        let cfg = &ckpt.config.text_config;
        let quant_cfg = ckpt.config.quantization();
        let target_dense_bits = options.dense_bits.target_bits();

        let embed_tokens =
            EmbeddingLayer::load(&mut ckpt.weights, "model.embed_tokens", quant_cfg)?;

        let mut compressed_modules = 0_usize;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let mut layer = DecoderLayer::load(&mut ckpt.weights, i, cfg, quant_cfg)?;
            if let Some(bits) = target_dense_bits {
                compressed_modules += layer.compress_dense_layers(bits)?;
                if (i + 1).is_multiple_of(4) {
                    let _ = mlx_rs::memory::clear_cache();
                }
            }
            layers.push(layer);
        }

        let mut hyper_connection_mixer = GatedResidual::load(
            &mut ckpt.weights,
            "model.hyper_connection_mixer",
            cfg,
            quant_cfg,
            false,
        )?;
        if let Some(bits) = target_dense_bits {
            compressed_modules += hyper_connection_mixer.compress_dense_layers(bits)?;
            tracing::info!(
                dense_bits = %options.dense_bits,
                compressed_modules,
                "compressed 8-bit dense projections in-place during load"
            );
        }

        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(LinearLayer::load(&mut ckpt.weights, "lm_head", quant_cfg)?)
        };

        let mtp = MtpDraftHead::try_load(&mut ckpt.weights, cfg, quant_cfg)?;

        // When an embedded MTP head is loaded alongside a high-bit lm_head (e.g. oQ4e-mtp's
        // 6-bit 0.41 GB lm_head), build a 3-bit g64 coarse draft copy (~0.21 GB) plus a zero-copy
        // 151,680-row EN+Code+ZH shortlist view (0 extra RAM, -39% greedy draft bandwidth) used
        // strictly for draft proposals; main-model verification stays on the exact original
        // lm_head.
        let draft_lm_head = if mtp.is_some()
            && let Some(ref head) = lm_head
        {
            head.to_coarse_draft_copy(3, 64)?
        } else {
            None
        };
        let draft_lm_head_shortlist = if let Some(ref draft_head) = draft_lm_head {
            draft_head.slice_rows(DRAFT_SHORTLIST_VOCAB)?
        } else if mtp.is_some()
            && let Some(ref head) = lm_head
        {
            head.slice_rows(DRAFT_SHORTLIST_VOCAB)?
        } else {
            None
        };

        if !ckpt.weights.is_empty() {
            tracing::warn!(
                unused_tensors = ckpt.weights.len(),
                sample = ?ckpt.weights.keys().take(5).collect::<Vec<_>>(),
                "some checkpoint tensors were not consumed by Qwen4Model"
            );
        }

        let hc = cfg.hc_count;
        // Release any temporary concatenation / requantization buffers before inference.
        let _ = mlx_rs::memory::clear_cache();
        Ok(Self {
            config: ckpt.config,
            hc,
            embed_tokens,
            layers,
            hyper_connection_mixer,
            lm_head,
            draft_lm_head,
            draft_lm_head_shortlist,
            mtp,
        })
    }

    /// Returns the parsed [`Qwen4Config`].
    #[must_use]
    pub const fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Returns `true` if this loaded model includes an embedded Lightning MTP draft head.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Allocates a fresh [`HybridModelCache`] sized for this model.
    ///
    /// # Errors
    ///
    /// Propagates configuration errors.
    pub fn new_cache(&self) -> Result<HybridModelCache> {
        HybridModelCache::new(&self.config.text_config)
    }

    fn project_lm_head(&self, hidden: &Array) -> Result<Array> {
        match &self.lm_head {
            Some(head) => head.forward(hidden),
            None => self.embed_tokens.as_linear(hidden),
        }
    }

    fn project_draft_lm_head(&self, hidden: &Array, use_shortlist: bool) -> Result<Array> {
        if use_shortlist && let Some(ref short_head) = self.draft_lm_head_shortlist {
            return short_head.forward(hidden);
        }
        if let Some(ref draft_head) = self.draft_lm_head {
            draft_head.forward(hidden)
        } else {
            self.project_lm_head(hidden)
        }
    }

    fn forward_hidden_deferred(
        &self,
        ids_arr: &Array,
        cache: &mut HybridModelCache,
        mut trace: Option<&mut VerifyTrace>,
    ) -> Result<(Array, Option<(Array, Array)>)> {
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
        let mut pending: Option<(Array, Array)> = None;

        for (idx, (layer, layer_cache)) in
            self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
        {
            let layer_trace = trace.as_deref_mut().and_then(|t| t.layers.get_mut(idx));
            (h, pending) = layer.forward_deferred(h, pending, ids_arr, layer_cache, layer_trace)?;
            // Pipeline Metal command submission every 8 layers (5 chunks across 40 layers) so
            // MLX commits early layers to the M5 GPU immediately while the CPU builds and encodes
            // subsequent layers (~12.5 ms vs 20.1 ms unpipelined on 4-bit S=1).
            if (idx + 1).is_multiple_of(8) && idx + 1 < self.layers.len() {
                if let Some((ref px, ref pinj)) = pending {
                    transforms::async_eval([&h, px, pinj])?;
                } else {
                    transforms::async_eval([&h])?;
                }
            }
        }
        cache.processed_tokens += s;
        cache.flush_indexer_tails_async()?;
        Ok((h, pending))
    }

    fn forward_hidden_only(
        &self,
        ids_arr: &Array,
        cache: &mut HybridModelCache,
        trace: Option<&mut VerifyTrace>,
    ) -> Result<Array> {
        let (h, pending) = self.forward_hidden_deferred(ids_arr, cache, trace)?;
        if let Some((ref px, ref pinj)) = pending {
            let d = self.config.text_config.hidden_size;
            Ok(qwen4_rs_kernels::hc_inject_add(&h, px, pinj, self.hc, d)?)
        } else {
            Ok(h)
        }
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
        let b = *ids_arr.shape().first().unwrap_or(&1);
        let s = *ids_arr.shape().get(1).unwrap_or(&0);
        let (h, pending) = self.forward_hidden_deferred(ids_arr, cache, None)?;

        // Only project the last sequence position through the final HC mixer and lm_head,
        // fusing the last layer's deferred MLP write directly into `hyper_connection_mixer`.
        let out = if s > 1 {
            let h_last = h.try_index((.., (s - 1)..s, ..))?;
            if let Some((ref px, ref pinj)) = pending {
                let px_last = px.try_index((.., (s - 1)..s, ..))?;
                let pinj_last = pinj.try_index((.., (s - 1)..s, ..))?;
                let (_, mixed, _) = self
                    .hyper_connection_mixer
                    .forward_with_inject(&h_last, &px_last, &pinj_last)?;
                mixed
            } else {
                let (mixed, _) = self.hyper_connection_mixer.forward(&h_last)?;
                mixed
            }
        } else if let Some((ref px, ref pinj)) = pending {
            let (_, mixed, _) = self
                .hyper_connection_mixer
                .forward_with_inject(&h, px, pinj)?;
            mixed
        } else {
            let (mixed, _) = self.hyper_connection_mixer.forward(&h)?;
            mixed
        };
        let logits = self.project_lm_head(&out)?;
        Ok(logits.reshape(&[b, self.config.text_config.vocab_size])?)
    }

    /// Runs a single decode step (`ids_arr` of shape `[B, 1]`) across `B` heterogeneous concurrent
    /// requests whose individual [`HybridModelCache`] instances may sit at completely different
    /// sequence lengths (`clade:REV-57` P5 / Decision 2).
    ///
    /// Shares 100% of MoE, HC, DeltaNet, PLE, QSA projection, embedding, and `lm_head` weight
    /// reads across all `B` requests while keeping each request's KV cache unpadded and
    /// independent.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on invalid shapes/cache counts or MLX/Metal errors.
    pub fn forward_batched_decode_step(
        &self,
        ids_arr: &Array,
        caches: &mut [&mut HybridModelCache],
    ) -> Result<Array> {
        let b_usize = caches.len();
        let b = i32::try_from(b_usize).unwrap_or(0);
        if b <= 0 || ids_arr.shape() != [b, 1] {
            return Err(ModelError::InvalidInput(format!(
                "forward_batched_decode_step expects ids_arr [B, 1] matching \
                 caches.len()={b_usize}, got {:?}",
                ids_arr.shape()
            )));
        }
        if b_usize == 1
            && let Some(single) = caches.first_mut()
        {
            single.clear_mtp_state();
            return self.forward_last_logits_array(ids_arr, single);
        }
        for c in caches.iter() {
            if c.layers.len() != self.layers.len() {
                return Err(ModelError::InvalidInput(format!(
                    "cache has {} layers, model has {}",
                    c.layers.len(),
                    self.layers.len()
                )));
            }
        }

        let h0 = self.embed_tokens.forward(ids_arr)?;
        let mut h = ops::tile(&h0, &[1, 1, self.hc])?;
        let mut pending: Option<(Array, Array)> = None;

        // Borrow one mutable `LayerCache` per request for each layer without cloning caches.
        let mut layer_iters: Vec<_> = caches.iter_mut().map(|c| c.layers.iter_mut()).collect();
        let mut slot_buf: Vec<&mut crate::cache::LayerCache> = Vec::with_capacity(b_usize);

        for (idx, layer) in self.layers.iter().enumerate() {
            slot_buf.clear();
            for it in &mut layer_iters {
                let Some(lc) = it.next() else {
                    return Err(ModelError::InvalidInput(
                        "unexpected short layer cache slice".to_owned(),
                    ));
                };
                slot_buf.push(lc);
            }
            (h, pending) = layer.forward_deferred_batched(h, pending, ids_arr, &mut slot_buf)?;
            if (idx + 1).is_multiple_of(8) && idx + 1 < self.layers.len() {
                if let Some((ref px, ref pinj)) = pending {
                    transforms::async_eval([&h, px, pinj])?;
                } else {
                    transforms::async_eval([&h])?;
                }
            }
        }
        drop(slot_buf);
        drop(layer_iters);

        for c in caches.iter_mut() {
            c.processed_tokens += 1;
            c.clear_mtp_state();
            c.flush_indexer_tails_async()?;
        }

        let out = if let Some((ref px, ref pinj)) = pending {
            let (_, mixed, _) = self
                .hyper_connection_mixer
                .forward_with_inject(&h, px, pinj)?;
            mixed
        } else {
            let (mixed, _) = self.hyper_connection_mixer.forward(&h)?;
            mixed
        };
        let logits = self.project_lm_head(&out)?;
        Ok(logits.reshape(&[b, self.config.text_config.vocab_size])?)
    }

    /// Prefills `new_prompt_ids` into `cache` in bounded 1024-token chunks with optional
    /// mid-prefill prefix-cache checkpoints, returning final-position logits `[1, vocab]` (or
    /// `Ok(None)` if `cancel` fired mid-prefill). Used when admitting a new request into an active
    /// multi-request continuous batch (`clade:REV-57` P5).
    ///
    /// # Errors
    ///
    /// Propagates MLX or invalid-input errors.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_prompt_for_decode<C>(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut HybridModelCache,
        reserve_extra: usize,
        checkpoint_offsets: &[usize],
        mut on_checkpoint: C,
        cancel: &AtomicBool,
    ) -> Result<Option<Array>>
    where
        C: FnMut(&HybridModelCache, usize),
    {
        if new_prompt_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "new_prompt_ids must contain at least 1 uncached token".to_owned(),
            ));
        }
        cache.clear_mtp_state();
        let total_prompt = cached_prefix_tokens + new_prompt_ids.len();
        cache.reserve(
            total_prompt.saturating_add(reserve_extra.min(512)),
            self.config.text_config.indexer_compress_ratio,
        );
        const PREFILL_CHUNK: usize = 1024;
        let p_len = new_prompt_ids.len();
        let rel_checkpoints: Vec<usize> = checkpoint_offsets
            .iter()
            .filter_map(|&abs| abs.checked_sub(cached_prefix_tokens))
            .filter(|&rel| rel > 0 && rel < p_len)
            .collect();
        let mut cp_idx = 0_usize;
        let mut last_logits: Option<Array> = None;
        let mut start = 0_usize;

        while start < p_len {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let mut end = (start + PREFILL_CHUNK).min(p_len);
            let mut hit_cp = false;
            if let Some(&cp_rel) = rel_checkpoints.get(cp_idx)
                && cp_rel <= end
            {
                end = cp_rel;
                hit_cp = true;
            }
            let Some(chunk) = new_prompt_ids.get(start..end) else {
                return Err(ModelError::InvalidInput(
                    "prefill slice out of bounds".to_owned(),
                ));
            };
            let logits = self.forward_last_logits(chunk, cache)?;
            if end < p_len || hit_cp {
                transforms::eval([&logits])?;
            }
            if hit_cp {
                on_checkpoint(cache, cached_prefix_tokens + end);
                cp_idx += 1;
            }
            last_logits = Some(logits);
            start = end;
        }
        Ok(last_logits)
    }

    /// Prefills a prompt into `cache` and samples its first token, committing it to `grammar` if
    /// non-EOS (`clade:REV-57` P5 batch admission helper).
    ///
    /// # Errors
    ///
    /// Propagates MLX or grammar errors.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_sample_first<G, C>(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut HybridModelCache,
        params: &SamplingParams,
        eos_ids: &[u32],
        checkpoint_offsets: &[usize],
        on_checkpoint: C,
        mut grammar: Option<&mut G>,
        cancel: &AtomicBool,
    ) -> Result<FirstTokenOutcome>
    where
        G: GrammarDriver,
        C: FnMut(&HybridModelCache, usize),
    {
        if let Some(seed) = params.seed {
            let _ = mlx_rs::random::seed(seed);
        }
        let prefill_start = Instant::now();
        let Some(first_logits) = self.prefill_prompt_for_decode(
            new_prompt_ids,
            cached_prefix_tokens,
            cache,
            params.max_tokens,
            checkpoint_offsets,
            on_checkpoint,
            cancel,
        )?
        else {
            return Ok(FirstTokenOutcome::Cancelled);
        };

        let first_mask = match grammar.as_deref_mut() {
            Some(drv) => {
                transforms::async_eval([&first_logits])?;
                match drv.next_mask().map_err(ModelError::InvalidInput)? {
                    MaskAction::Unconstrained => None,
                    MaskAction::Bitmask(words) => Some(words),
                    MaskAction::Stop => {
                        transforms::eval([&first_logits])?;
                        return Ok(FirstTokenOutcome::Stopped {
                            ttft_secs: prefill_start.elapsed().as_secs_f64(),
                        });
                    }
                }
            }
            None => None,
        };

        let recent: Vec<u32> = new_prompt_ids
            .iter()
            .rev()
            .take(REP_PENALTY_WINDOW)
            .copied()
            .collect();
        let recent_fwd: Vec<u32> = recent.into_iter().rev().collect();
        let tok_arr = sample_next_token(&first_logits, params, first_mask.as_deref(), &recent_fwd)?;
        transforms::eval([&tok_arr])?;
        if new_prompt_ids.len() >= 8_192 {
            let _ = mlx_rs::memory::clear_cache();
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();
        let tok = tok_arr.item_exact::<u32>();
        if eos_ids.contains(&tok) {
            return Ok(FirstTokenOutcome::Stopped { ttft_secs });
        }
        if let Some(drv) = grammar {
            drv.commit_token(tok).map_err(ModelError::InvalidInput)?;
        }
        Ok(FirstTokenOutcome::Token {
            token_id: tok,
            ttft_secs,
        })
    }

    /// Executes one heterogeneous continuous-batch decode step across `B` active requests
    /// (`clade:REV-57` P5 / Decision 2): runs all 40 layers batched via
    /// [`Self::forward_batched_decode_step`], overlaps CPU `GrammarDriver::next_mask` behind the
    /// GPU forward pass, samples all `B` tokens with each request's own [`SamplingParams`], and
    /// synchronizes once for the whole batch.
    ///
    /// Returns `Vec<Option<u32>>` (`None` if that slot's grammar returned [`MaskAction::Stop`]).
    ///
    /// # Errors
    ///
    /// Propagates MLX or grammar errors.
    pub fn batched_decode_step_sample<G: GrammarDriver>(
        &self,
        cur_tokens: &[u32],
        caches: &mut [&mut HybridModelCache],
        params_list: &[&SamplingParams],
        recent_list: &[&[u32]],
        grammars: &mut [Option<&mut G>],
    ) -> Result<Vec<Option<u32>>> {
        let b = cur_tokens.len();
        if b == 0
            || caches.len() != b
            || params_list.len() != b
            || recent_list.len() != b
            || grammars.len() != b
        {
            return Err(ModelError::InvalidInput(
                "batched_decode_step_sample: mismatched slice lengths".to_owned(),
            ));
        }

        let ids_i32: Vec<i32> = cur_tokens
            .iter()
            .map(|&t| i32::try_from(t).unwrap_or(0))
            .collect();
        let b_i32 = i32::try_from(b).unwrap_or(1);
        let ids_arr = Array::from_slice(&ids_i32, &[b_i32, 1]);

        let logits_2d = self.forward_batched_decode_step(&ids_arr, caches)?;

        // If any slot has a grammar, flush GPU forward asynchronously while CPU computes masks.
        let any_grammar = grammars.iter().any(Option::is_some);
        if any_grammar {
            transforms::async_eval([&logits_2d])?;
        }

        let mut sampled_arrs: Vec<Option<Array>> = Vec::with_capacity(b);
        for i in 0..b {
            let mask_opt = match grammars[i].as_deref_mut() {
                Some(drv) => match drv.next_mask().map_err(ModelError::InvalidInput)? {
                    MaskAction::Unconstrained => None,
                    MaskAction::Bitmask(words) => Some(words),
                    MaskAction::Stop => {
                        sampled_arrs.push(None);
                        continue;
                    }
                },
                None => None,
            };
            let idx = i32::try_from(i).unwrap_or(0);
            let row = logits_2d.try_index((idx..(idx + 1), ..))?;
            let recent_win =
                &recent_list[i][recent_list[i].len().saturating_sub(REP_PENALTY_WINDOW)..];
            let tok_arr = sample_next_token(&row, params_list[i], mask_opt.as_deref(), recent_win)?;
            sampled_arrs.push(Some(tok_arr));
        }

        let eval_refs: Vec<&Array> = sampled_arrs.iter().filter_map(Option::as_ref).collect();
        if !eval_refs.is_empty() {
            transforms::eval(eval_refs)?;
        } else {
            transforms::eval([&logits_2d])?;
        }

        let mut out = Vec::with_capacity(b);
        for slot in sampled_arrs {
            out.push(slot.map(|a| a.item_exact::<u32>()));
        }
        Ok(out)
    }

    /// Runs one forward pass (`ids_arr` of shape `[1, S]`) returning both full-sequence logits
    /// `[1, S, vocab]` and pre-mixer 4-stream hidden states `[1, S, hc * d]` (for Lightning MTP
    /// verification and draft-head conditioning).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidInput`] on empty input or mismatched cache length, or
    /// propagates MLX/kernel errors.
    pub fn forward_all_with_hidden(
        &self,
        ids_arr: &Array,
        cache: &mut HybridModelCache,
        trace: Option<&mut VerifyTrace>,
    ) -> Result<(Array, Array)> {
        let (h, pending) = self.forward_hidden_deferred(ids_arr, cache, trace)?;
        let (h_final, out) = if let Some((ref px, ref pinj)) = pending {
            let (h_new, mixed, _) = self
                .hyper_connection_mixer
                .forward_with_inject(&h, px, pinj)?;
            (h_new, mixed)
        } else {
            let (mixed, _) = self.hyper_connection_mixer.forward(&h)?;
            (h, mixed)
        };
        let logits = self.project_lm_head(&out)?;
        Ok((logits, h_final))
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

    /// Runs greedy decoding accelerated by the embedded 1-layer **Lightning MTP** speculative
    /// draft head (`draft_depth` speculative tokens verified per main-model forward pass).
    ///
    /// Guarantees **100% lossless greedy token parity** with [`Self::generate_greedy`]: every
    /// rejected draft rolls back QSA/PLE/Conv1d states in O(1) and replays only the accepted
    /// steps of the tiny Gated DeltaNet recurrence.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidInput`] if the model has no MTP head, `prompt_ids` is empty,
    /// or `draft_depth == 0`, or propagates MLX/kernel errors.
    pub fn generate_greedy_mtp(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        draft_depth: usize,
    ) -> Result<MtpGenerationReport> {
        let Some(ref mtp) = self.mtp else {
            return Err(ModelError::InvalidInput(
                "model was loaded without an embedded Lightning MTP draft head".to_owned(),
            ));
        };
        if prompt_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }
        if draft_depth == 0 {
            return Err(ModelError::InvalidInput(
                "draft_depth must be >= 1".to_owned(),
            ));
        }

        let mut cache = self.new_cache()?;
        let mut mtp_cache = MtpDraftHead::new_cache();
        let prefill_start = Instant::now();

        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let p_len = prompt_i32.len();

        const PREFILL_CHUNK: usize = 512;
        let mut last_h: Option<Array> = None;
        let mut mtp_prime_tail: Option<Array> = None;
        let mut start = 0_usize;
        while start < p_len {
            let end = (start + PREFILL_CHUNK).min(p_len);
            let c_len = end - start;
            let c_i32 = i32::try_from(c_len).unwrap_or(1);
            let Some(chunk_slice) = prompt_i32.get(start..end) else {
                return Err(ModelError::InvalidInput(
                    "prompt chunk out of bounds".to_owned(),
                ));
            };
            let chunk_arr = Array::from_slice(chunk_slice, &[1, c_i32]);
            let h_chunk = self.forward_hidden_only(&chunk_arr, &mut cache, None)?;

            if end < p_len {
                let Some(next_slice) = prompt_i32.get((start + 1)..(end + 1)) else {
                    return Err(ModelError::InvalidInput(
                        "prompt next slice out of bounds".to_owned(),
                    ));
                };
                let next_arr = Array::from_slice(next_slice, &[1, c_i32]);
                let primed = mtp.prime(&h_chunk, &next_arr, &self.embed_tokens, &mut mtp_cache)?;
                transforms::eval([&primed])?;
            } else {
                if c_len > 1 {
                    let prefix_i32 = c_i32 - 1;
                    let h_prefix = h_chunk.try_index((.., ..prefix_i32, ..))?;
                    let Some(next_slice) = prompt_i32.get((start + 1)..p_len) else {
                        return Err(ModelError::InvalidInput(
                            "prompt final next slice out of bounds".to_owned(),
                        ));
                    };
                    let next_arr = Array::from_slice(next_slice, &[1, prefix_i32]);
                    let primed =
                        mtp.prime(&h_prefix, &next_arr, &self.embed_tokens, &mut mtp_cache)?;
                    mtp_prime_tail = Some(primed);
                }
                last_h = Some(h_chunk.try_index((.., (c_i32 - 1)..c_i32, ..))?);
            }
            start = end;
        }

        let Some(last_h) = last_h else {
            return Err(ModelError::InvalidInput("empty prompt".to_owned()));
        };

        let (mixed_first, _) = self.hyper_connection_mixer.forward(&last_h)?;
        let first_logits = self
            .project_lm_head(&mixed_first)?
            .reshape(&[1, self.config.text_config.vocab_size])?;
        let mut cur_tok_arr = argmax_axis(&first_logits, -1, false)?
            .as_dtype(Dtype::Int32)?
            .reshape(&[1, 1])?;

        if let Some(ref primed) = mtp_prime_tail {
            transforms::eval([&cur_tok_arr, &last_h, primed])?;
        } else {
            transforms::eval([&cur_tok_arr, &last_h])?;
        }
        if p_len >= 8_192 {
            let _ = mlx_rs::memory::clear_cache();
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(MtpGenerationReport {
                token_ids: generated,
                prompt_tokens: p_len,
                ttft_secs,
                decode_secs: 0.0,
                draft_depth,
                verify_steps: 0,
                total_drafts: 0,
                accepted_drafts: 0,
            });
        }

        let first_tok =
            u32::try_from(cur_tok_arr.try_index((0, 0))?.item_exact::<i32>()).unwrap_or(0);
        generated.push(first_tok);
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            return Ok(MtpGenerationReport {
                token_ids: generated,
                prompt_tokens: p_len,
                ttft_secs,
                decode_secs: 0.0,
                draft_depth,
                verify_steps: 0,
                total_drafts: 0,
                accepted_drafts: 0,
            });
        }

        let decode_start = Instant::now();
        let mut mtp_exact_offset = MtpDraftHead::cache_offset(&mtp_cache);
        let mut sync_h = last_h;
        let mut sync_toks = cur_tok_arr.clone();
        let mut verify_steps = 0_usize;
        let mut total_drafts = 0_usize;
        let mut accepted_drafts = 0_usize;

        while generated.len() < max_new_tokens {
            let remaining = max_new_tokens - generated.len();
            let k = draft_depth.min(remaining.saturating_sub(1));
            if k == 0 {
                let logits = self.forward_last_logits_array(&cur_tok_arr, &mut cache)?;
                let tok_arr = argmax_axis(&logits, -1, false)?;
                transforms::eval([&tok_arr])?;
                generated.push(tok_arr.item_exact::<u32>());
                verify_steps += 1;
                break;
            }

            // 1. Fuse exact MTP KV cache sync (from prior round's accepted main-model hidden
            //    states) + draft step 0 into a single batched MTP forward pass.
            MtpDraftHead::trim_cache(&mut mtp_cache, mtp_exact_offset);
            let (mixed_last, mut draft_h) =
                mtp.forward_last(&sync_h, &sync_toks, &self.embed_tokens, &mut mtp_cache)?;
            mtp_exact_offset = MtpDraftHead::cache_offset(&mtp_cache);

            let use_shortlist = !prompt_ids
                .iter()
                .any(|&id| is_multilingual_outside_shortlist(id));
            let d0_logits = self.project_draft_lm_head(&mixed_last, use_shortlist)?;
            let mut draft_tok = argmax_axis(&d0_logits, -1, false)?
                .as_dtype(Dtype::Int32)?
                .reshape(&[1, 1])?;
            // Submit draft 0 to Metal GPU immediately while host encodes subsequent drafts /
            // verify.
            transforms::async_eval([&draft_tok, &draft_h])?;

            let mut draft_toks = Vec::with_capacity(k);
            draft_toks.push(draft_tok.clone());

            for _ in 1..k {
                let (mixed_d, h_d) =
                    mtp.forward_last(&draft_h, &draft_tok, &self.embed_tokens, &mut mtp_cache)?;
                let d_logits = self.project_draft_lm_head(&mixed_d, use_shortlist)?;
                draft_tok = argmax_axis(&d_logits, -1, false)?
                    .as_dtype(Dtype::Int32)?
                    .reshape(&[1, 1])?;
                transforms::async_eval([&draft_tok, &h_d])?;
                draft_toks.push(draft_tok.clone());
                draft_h = h_d;
            }

            // 2. Verify [cur_tok, draft_1..draft_k] in a single NAX-accelerated main forward pass.
            let mut verify_parts: Vec<&Array> = Vec::with_capacity(k + 1);
            verify_parts.push(&cur_tok_arr);
            for dt in &draft_toks {
                verify_parts.push(dt);
            }
            let verify_ids = ops::concatenate(&verify_parts, 1)?;
            let verify_len = i32::try_from(k + 1).unwrap_or(1);
            let mut trace = VerifyTrace::new(self.layers.len(), cache.processed_tokens, verify_len);

            let (verify_logits, verify_h) =
                self.forward_all_with_hidden(&verify_ids, &mut cache, Some(&mut trace))?;
            let verify_targets = argmax_axis(&verify_logits, -1, false)?.as_dtype(Dtype::Int32)?;

            // Single CPU-GPU sync for the entire round (drafts + main verify)!
            transforms::eval([&verify_ids, &verify_targets])?;

            verify_steps += 1;
            total_drafts += k;

            let mut target_host = Vec::with_capacity(k + 1);
            for i in 0..=k {
                let idx = i32::try_from(i).unwrap_or(0);
                let t = verify_targets.try_index((0, idx))?.item_exact::<i32>();
                target_host.push(u32::try_from(t).unwrap_or(0));
            }
            let mut matched = 0_usize;
            for i in 0..k {
                let idx = i32::try_from(i + 1).unwrap_or(1);
                let d = verify_ids.try_index((0, idx))?.item_exact::<i32>();
                if Some(&u32::try_from(d).unwrap_or(0)) == target_host.get(i) {
                    matched += 1;
                } else {
                    break;
                }
            }
            accepted_drafts += matched;

            let emit_count = matched + 1;
            let mut hit_stop = false;
            for &tok in target_host.iter().take(emit_count) {
                generated.push(tok);
                if eos_ids.contains(&tok) || generated.len() >= max_new_tokens {
                    hit_stop = true;
                    break;
                }
            }
            if hit_stop {
                break;
            }

            // 3. Commit exact hybrid state for `accepted = matched + 1` input tokens.
            let accepted_i32 = i32::try_from(emit_count).unwrap_or(1);
            trace.commit_accepted(&mut cache, accepted_i32)?;

            // 4. Advance GPU-resident cur_tok and exact (sync_h, sync_toks) for next round.
            cur_tok_arr = verify_targets.try_index((.., (accepted_i32 - 1)..accepted_i32))?;
            sync_h = verify_h.try_index((.., ..accepted_i32, ..))?;
            sync_toks = verify_targets.try_index((.., ..accepted_i32))?;
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        Ok(MtpGenerationReport {
            token_ids: generated,
            prompt_tokens: p_len,
            ttft_secs,
            decode_secs,
            draft_depth,
            verify_steps,
            total_drafts,
            accepted_drafts,
        })
    }

    /// Eagerly materializes all lazy safetensors `pread` weights and JIT-compiles common Metal
    /// kernels (prefill + MTP/decode) so the very first HTTP request experiences zero cold-load
    /// TTFT spike (`clade:REV-57` P2).
    ///
    /// # Errors
    ///
    /// Propagates MLX evaluation or kernel errors.
    pub fn warmup(&self) -> Result<()> {
        self.embed_tokens.eval_weights()?;
        for layer in &self.layers {
            layer.eval_weights()?;
        }
        if let Some(ref head) = self.lm_head {
            head.eval_weights()?;
        }
        if let Some(ref draft_head) = self.draft_lm_head {
            draft_head.eval_weights()?;
        }
        if let Some(ref mtp) = self.mtp {
            mtp.eval_weights()?;
        }

        // Run a tiny 4-token prefill + 2-step MTP (or greedy) decode on a throwaway cache to
        // compile all Metal kernels ahead of serving traffic.
        let mut scratch = self.new_cache()?;
        let cancel = AtomicBool::new(false);
        let mut params = SamplingParams::default();
        params.max_tokens = 3;
        let _ = self.generate_streaming(
            &[1, 2, 3, 4],
            0,
            &mut scratch,
            &params,
            &[],
            self.has_mtp(),
            2,
            &cancel,
            || false,
            &[],
            |_, _| {},
            None::<&mut NoopGrammar>,
            |_| true,
        )?;
        let _ = mlx_rs::memory::clear_cache();
        Ok(())
    }

    /// Prefills `token_ids` into `cache` in bounded 1024-token chunks without projecting `lm_head`
    /// or generating a token (used by `/v1/state/snapshot` and `save_state` message-boundary
    /// finalization).
    ///
    /// Returns `Ok(true)` if all tokens were prefilled, or `Ok(false)` if cancelled mid-prefill
    /// (`clade:REV-57` C4 — callers MUST NOT store cancelled partial states).
    ///
    /// Also primes the synchronized 1-layer Lightning MTP cache (`cache.mtp_cache` +
    /// `cache.mtp_pending_h`) when an MTP draft head is loaded, so subsequent `/v1/state/fork`
    /// continuations immediately enter Lightning MTP with zero re-prefill.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on empty `token_ids` or MLX errors.
    pub fn prefill_only(
        &self,
        token_ids: &[u32],
        cache: &mut HybridModelCache,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "token_ids must be non-empty".to_owned(),
            ));
        }
        const PREFILL_CHUNK: usize = 1024;
        let reserve_total = usize::try_from(cache.processed_tokens)
            .unwrap_or(0)
            .saturating_add(token_ids.len());
        cache.reserve(
            reserve_total,
            self.config.text_config.indexer_compress_ratio,
        );
        let can_prime_mtp = self.mtp.is_some() && cache.is_mtp_aligned();
        if !can_prime_mtp {
            cache.clear_mtp_state();
        }
        let mut mtp_cache = if can_prime_mtp {
            let mut mc = cache
                .mtp_cache
                .take()
                .unwrap_or_else(MtpDraftHead::new_cache);
            if let crate::cache::LayerCache::Qsa { kv, indexer } = &mut mc {
                let cap = i32::try_from(reserve_total).unwrap_or(i32::MAX);
                kv.reserve(cap);
                indexer.reserve_tokens(cap, self.config.text_config.indexer_compress_ratio);
            }
            Some(mc)
        } else {
            None
        };
        let mut pending_h = if can_prime_mtp {
            cache.mtp_pending_h.take()
        } else {
            None
        };

        for chunk in token_ids.chunks(PREFILL_CHUNK) {
            if cancel.load(Ordering::Relaxed) {
                cache.clear_mtp_state();
                return Ok(false);
            }
            let s = i32::try_from(chunk.len()).unwrap_or(1);
            let ids_i32: Vec<i32> = chunk
                .iter()
                .map(|&id| i32::try_from(id).unwrap_or(0))
                .collect();
            let ids_arr = Array::from_slice(&ids_i32, &[1, s]);
            let h = self.forward_hidden_only(&ids_arr, cache, None)?;

            if let (Some(mtp), Some(mc)) = (self.mtp.as_ref(), mtp_cache.as_mut()) {
                let next_pending = h.try_index((.., (s - 1)..s, ..))?;
                if let Some(prev_h) = pending_h.take() {
                    let h_in = if s > 1 {
                        let h_head = h.try_index((.., ..(s - 1), ..))?;
                        ops::concatenate(&[&prev_h, &h_head], 1)?
                    } else {
                        prev_h
                    };
                    let primed = mtp.prime(&h_in, &ids_arr, &self.embed_tokens, mc)?;
                    transforms::eval([&primed, &next_pending])?;
                } else if s > 1 {
                    let h_head = h.try_index((.., ..(s - 1), ..))?;
                    let tok_tail = ids_arr.try_index((.., 1..s))?;
                    let primed = mtp.prime(&h_head, &tok_tail, &self.embed_tokens, mc)?;
                    transforms::eval([&primed, &next_pending])?;
                } else {
                    transforms::eval([&next_pending])?;
                }
                pending_h = Some(next_pending);
            } else {
                transforms::eval([&h])?;
            }
        }

        if let (Some(mc), Some(ph)) = (mtp_cache, pending_h) {
            cache.mtp_cache = Some(mc);
            cache.mtp_pending_h = Some(ph);
        }
        Ok(true)
    }

    /// Unified streaming generation entry point for the HTTP server actor.
    ///
    /// Supports:
    /// - Resuming from a pre-populated `cache` (`/v1/state/fork` or automatic prefix-cache hit)
    /// - Mid-prefill prefix-cache checkpointing at `checkpoint_offsets` (`system+tools` and
    ///   pre-generation boundaries, enabling high-hit-rate caching in thinking modes per
    ///   `clade:REV-57` C2)
    /// - Universal Lightning MTP acceleration (greedy AND exact lossless stochastic rejection
    ///   sampling across `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, with
    ///   adaptive draft depth `K` and synchronized MTP state across `/v1/state/fork` & multi-turn
    ///   prefix caching)
    /// - GPU-native `llguidance` compact bitmask constrained decoding
    /// - Sub-20ms cooperative cancellation via `cancel` (`AtomicBool`)
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on invalid inputs, grammar mask failures, or MLX errors.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn generate_streaming<F, G, C, Y>(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut HybridModelCache,
        params: &SamplingParams,
        eos_ids: &[u32],
        use_mtp: bool,
        mtp_draft_depth: usize,
        cancel: &AtomicBool,
        mut should_yield: Y,
        checkpoint_offsets: &[usize],
        mut on_checkpoint: C,
        mut grammar: Option<&mut G>,
        mut on_token: F,
    ) -> Result<StreamGenerationStats>
    where
        F: FnMut(u32) -> bool,
        G: GrammarDriver,
        C: FnMut(&HybridModelCache, usize),
        Y: FnMut() -> bool,
    {
        if new_prompt_ids.is_empty() {
            return Err(ModelError::InvalidInput(
                "new_prompt_ids must contain at least 1 uncached token".to_owned(),
            ));
        }

        if let Some(seed) = params.seed {
            let _ = mlx_rs::random::seed(seed);
        }

        // Universal Lightning MTP fast path (`clade:REV-57` P4 + P6): greedy, stochastic rejection
        // sampling, AND grammar-constrained structured output (with speculative rollback). Even if
        // `cache` came from a non-MTP / batched decode turn (`!cache.is_mtp_aligned()`), P6 cold-
        // starts the 1-layer MTP sidecar over `new_prompt_ids` so subsequent single-request turns
        // immediately recover full lossless MTP acceleration!
        if use_mtp && self.has_mtp() && mtp_draft_depth >= 1 {
            return self.generate_streaming_mtp(
                new_prompt_ids,
                cached_prefix_tokens,
                cache,
                params,
                eos_ids,
                mtp_draft_depth,
                cancel,
                should_yield,
                checkpoint_offsets,
                on_checkpoint,
                grammar,
                on_token,
            );
        }

        // Non-MTP path advances the 40-layer cache without priming the 1-layer MTP sidecar.
        cache.clear_mtp_state();

        let total_prompt = cached_prefix_tokens + new_prompt_ids.len();
        cache.reserve(
            total_prompt.saturating_add(params.max_tokens.min(512)),
            self.config.text_config.indexer_compress_ratio,
        );
        let prefill_start = Instant::now();
        const PREFILL_CHUNK: usize = 1024;
        let p_len = new_prompt_ids.len();

        let rel_checkpoints: Vec<usize> = checkpoint_offsets
            .iter()
            .filter_map(|&abs| abs.checked_sub(cached_prefix_tokens))
            .filter(|&rel| rel > 0 && rel < p_len)
            .collect();
        let mut cp_idx = 0_usize;

        let mut last_logits: Option<Array> = None;
        let mut start = 0_usize;
        while start < p_len {
            if cancel.load(Ordering::Relaxed) {
                return Ok(StreamGenerationStats {
                    prompt_tokens: total_prompt,
                    cached_prefix_tokens,
                    generated_tokens: 0,
                    generated_ids: Vec::new(),
                    cached_generated_ids: Vec::new(),
                    ttft_secs: prefill_start.elapsed().as_secs_f64(),
                    decode_secs: 0.0,
                    finish_reason: FinishReason::Cancelled,
                    mtp_used: false,
                    mtp_total_drafts: 0,
                    mtp_accepted_drafts: 0,
                    mtp_verify_steps: 0,
                    yielded: false,
                });
            }
            let mut end = (start + PREFILL_CHUNK).min(p_len);
            let mut hit_cp = false;
            if let Some(&cp_rel) = rel_checkpoints.get(cp_idx)
                && cp_rel <= end
            {
                end = cp_rel;
                hit_cp = true;
            }
            let Some(chunk) = new_prompt_ids.get(start..end) else {
                return Err(ModelError::InvalidInput(
                    "prefill slice out of bounds".to_owned(),
                ));
            };
            let logits = self.forward_last_logits(chunk, cache)?;
            if end < p_len || hit_cp {
                transforms::eval([&logits])?;
            }
            if hit_cp {
                on_checkpoint(cache, cached_prefix_tokens + end);
                cp_idx += 1;
            }
            last_logits = Some(logits);
            start = end;
        }

        let Some(first_logits) = last_logits else {
            return Err(ModelError::InvalidInput("empty prompt".to_owned()));
        };

        let mut generated = Vec::with_capacity(params.max_tokens.min(1024));
        let mut fed_generated = Vec::with_capacity(params.max_tokens.min(1024));
        // C6 (`clade:REV-57`): unified 64-token trailing window (prompt + generated).
        let mut recent: Vec<u32> = new_prompt_ids
            .iter()
            .rev()
            .take(REP_PENALTY_WINDOW)
            .copied()
            .collect();
        recent.reverse();

        let first_mask = match grammar.as_deref_mut() {
            Some(drv) => match drv.next_mask().map_err(ModelError::InvalidInput)? {
                MaskAction::Unconstrained => None,
                MaskAction::Bitmask(words) => Some(words),
                MaskAction::Stop => {
                    return Ok(StreamGenerationStats {
                        prompt_tokens: total_prompt,
                        cached_prefix_tokens,
                        generated_tokens: 0,
                        generated_ids: generated,
                        cached_generated_ids: fed_generated,
                        ttft_secs: prefill_start.elapsed().as_secs_f64(),
                        decode_secs: 0.0,
                        finish_reason: FinishReason::Stop,
                        mtp_used: false,
                        mtp_total_drafts: 0,
                        mtp_accepted_drafts: 0,
                        mtp_verify_steps: 0,
                        yielded: false,
                    });
                }
            },
            None => None,
        };

        let mut cur_tok_arr =
            sample_next_token(&first_logits, params, first_mask.as_deref(), &recent)?;
        transforms::eval([&cur_tok_arr])?;
        if p_len >= 8_192 {
            let _ = mlx_rs::memory::clear_cache();
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        let first_tok = cur_tok_arr.item_exact::<u32>();
        if eos_ids.contains(&first_tok) {
            return Ok(StreamGenerationStats {
                prompt_tokens: total_prompt,
                cached_prefix_tokens,
                generated_tokens: 0,
                generated_ids: generated,
                cached_generated_ids: fed_generated,
                ttft_secs,
                decode_secs: 0.0,
                finish_reason: FinishReason::Stop,
                mtp_used: false,
                mtp_total_drafts: 0,
                mtp_accepted_drafts: 0,
                mtp_verify_steps: 0,
                yielded: false,
            });
        }
        generated.push(first_tok);
        recent.push(first_tok);
        if let Some(drv) = grammar.as_deref_mut() {
            drv.commit_token(first_tok)
                .map_err(ModelError::InvalidInput)?;
        }
        if !on_token(first_tok) {
            return Ok(StreamGenerationStats {
                prompt_tokens: total_prompt,
                cached_prefix_tokens,
                generated_tokens: generated.len(),
                generated_ids: generated,
                cached_generated_ids: fed_generated,
                ttft_secs,
                decode_secs: 0.0,
                finish_reason: if cancel.load(Ordering::Relaxed) {
                    FinishReason::Cancelled
                } else {
                    FinishReason::Stop
                },
                mtp_used: false,
                mtp_total_drafts: 0,
                mtp_accepted_drafts: 0,
                mtp_verify_steps: 0,
                yielded: false,
            });
        }
        if params.max_tokens <= 1 {
            return Ok(StreamGenerationStats {
                prompt_tokens: total_prompt,
                cached_prefix_tokens,
                generated_tokens: generated.len(),
                generated_ids: generated,
                cached_generated_ids: fed_generated,
                ttft_secs,
                decode_secs: 0.0,
                finish_reason: FinishReason::Length,
                mtp_used: false,
                mtp_total_drafts: 0,
                mtp_accepted_drafts: 0,
                mtp_verify_steps: 0,
                yielded: false,
            });
        }

        let decode_start = Instant::now();
        let mut finish_reason = FinishReason::Length;
        let mut yielded = false;

        if let Some(drv) = grammar {
            // Grammar-constrained loop with CPU/GPU overlap (`clade:REV-57` P4):
            // enqueue forward + async_eval logits FIRST so GPU runs the 40 layers while CPU
            // computes the next llguidance mask (~80 us).
            let mut prev_tok = first_tok;
            for _step in 1..params.max_tokens {
                if cancel.load(Ordering::Relaxed) {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                if should_yield() {
                    yielded = true;
                    break;
                }
                let step_logits =
                    self.forward_last_logits_array(&cur_tok_arr.reshape(&[1, 1])?, cache)?;
                transforms::async_eval([&step_logits])?;
                fed_generated.push(prev_tok);

                let step_mask = match drv.next_mask().map_err(ModelError::InvalidInput)? {
                    MaskAction::Unconstrained => None,
                    MaskAction::Bitmask(words) => Some(words),
                    MaskAction::Stop => {
                        transforms::eval([&step_logits])?;
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                };
                let recent_slice = &recent[recent.len().saturating_sub(REP_PENALTY_WINDOW)..];
                cur_tok_arr =
                    sample_next_token(&step_logits, params, step_mask.as_deref(), recent_slice)?;
                transforms::eval([&cur_tok_arr])?;
                let emitted = cur_tok_arr.item_exact::<u32>();
                if eos_ids.contains(&emitted) {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                generated.push(emitted);
                recent.push(emitted);
                drv.commit_token(emitted)
                    .map_err(ModelError::InvalidInput)?;
                prev_tok = emitted;
                if !on_token(emitted) {
                    finish_reason = if cancel.load(Ordering::Relaxed) {
                        FinishReason::Cancelled
                    } else {
                        FinishReason::Stop
                    };
                    break;
                }
            }
        } else {
            // Unconstrained single-stream: true double-buffered async_eval overlap.
            let mut step_logits =
                self.forward_last_logits_array(&cur_tok_arr.reshape(&[1, 1])?, cache)?;
            fed_generated.push(first_tok);
            let recent_slice = &recent[recent.len().saturating_sub(REP_PENALTY_WINDOW)..];
            cur_tok_arr = sample_next_token(&step_logits, params, None, recent_slice)?;
            transforms::async_eval([&cur_tok_arr])?;

            for step in 1..params.max_tokens {
                if cancel.load(Ordering::Relaxed) {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                let has_next = step + 1 < params.max_tokens;
                let use_rep_pen = params.has_penalties();

                if use_rep_pen {
                    transforms::eval([&cur_tok_arr])?;
                    let emitted = cur_tok_arr.item_exact::<u32>();
                    if eos_ids.contains(&emitted) {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                    generated.push(emitted);
                    recent.push(emitted);
                    if !on_token(emitted) {
                        finish_reason = if cancel.load(Ordering::Relaxed) {
                            FinishReason::Cancelled
                        } else {
                            FinishReason::Stop
                        };
                        break;
                    }
                    if has_next {
                        if should_yield() {
                            yielded = true;
                            break;
                        }
                        step_logits =
                            self.forward_last_logits_array(&cur_tok_arr.reshape(&[1, 1])?, cache)?;
                        fed_generated.push(emitted);
                        let recent_slice =
                            &recent[recent.len().saturating_sub(REP_PENALTY_WINDOW)..];
                        cur_tok_arr = sample_next_token(&step_logits, params, None, recent_slice)?;
                        transforms::async_eval([&cur_tok_arr])?;
                    }
                } else {
                    let yielding_now = has_next && should_yield();
                    let next_tok_arr = if has_next && !yielding_now {
                        step_logits =
                            self.forward_last_logits_array(&cur_tok_arr.reshape(&[1, 1])?, cache)?;
                        let next = sample_next_token(&step_logits, params, None, &[])?;
                        transforms::async_eval([&next])?;
                        Some(next)
                    } else {
                        None
                    };

                    transforms::eval([&cur_tok_arr])?;
                    let emitted = cur_tok_arr.item_exact::<u32>();
                    if has_next && !yielding_now {
                        // Exact C1 tracking: `cur_tok_arr` (`emitted`) was already fed into `cache`
                        // above before we inspected whether it was EOS!
                        fed_generated.push(emitted);
                    }
                    if eos_ids.contains(&emitted) {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                    generated.push(emitted);
                    if !on_token(emitted) {
                        finish_reason = if cancel.load(Ordering::Relaxed) {
                            FinishReason::Cancelled
                        } else {
                            FinishReason::Stop
                        };
                        break;
                    }
                    if yielding_now {
                        yielded = true;
                        break;
                    }
                    if let Some(next) = next_tok_arr {
                        cur_tok_arr = next;
                    }
                }
            }
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        Ok(StreamGenerationStats {
            prompt_tokens: total_prompt,
            cached_prefix_tokens,
            generated_tokens: generated.len(),
            generated_ids: generated,
            cached_generated_ids: fed_generated,
            ttft_secs,
            decode_secs,
            finish_reason,
            mtp_used: false,
            mtp_total_drafts: 0,
            mtp_accepted_drafts: 0,
            mtp_verify_steps: 0,
            yielded,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn generate_streaming_mtp<F, G, C, Y>(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut HybridModelCache,
        params: &SamplingParams,
        eos_ids: &[u32],
        base_draft_depth: usize,
        cancel: &AtomicBool,
        mut should_yield: Y,
        checkpoint_offsets: &[usize],
        mut on_checkpoint: C,
        mut grammar: Option<&mut G>,
        mut on_token: F,
    ) -> Result<StreamGenerationStats>
    where
        F: FnMut(u32) -> bool,
        G: GrammarDriver,
        C: FnMut(&HybridModelCache, usize),
        Y: FnMut() -> bool,
    {
        let Some(ref mtp) = self.mtp else {
            return Err(ModelError::InvalidInput(
                "missing MTP draft head".to_owned(),
            ));
        };

        let is_deterministic = params.temperature <= 0.0;
        let use_rep_pen = params.has_penalties();
        let is_pure_greedy = params.is_greedy() && grammar.is_none();
        let max_new_tokens = params.max_tokens;
        let total_prompt = cached_prefix_tokens + new_prompt_ids.len();
        let reserve_total = total_prompt.saturating_add(max_new_tokens.min(512));
        cache.reserve(
            reserve_total,
            self.config.text_config.indexer_compress_ratio,
        );

        // P6 (`clade:REV-57`): if `cache` came from a non-MTP / batched turn, discard any stale
        // MTP sidecar and cold-start a fresh 1-layer MTP cache primed over `new_prompt_ids` so
        // this single-request turn immediately recovers full lossless Lightning MTP!
        let mtp_fully_aligned = cache.is_mtp_aligned();
        if !mtp_fully_aligned {
            cache.clear_mtp_state();
        }
        let mut mtp_cache = cache
            .mtp_cache
            .take()
            .unwrap_or_else(MtpDraftHead::new_cache);
        if let crate::cache::LayerCache::Qsa { kv, indexer } = &mut mtp_cache {
            let mtp_reserve = if mtp_fully_aligned {
                reserve_total
            } else {
                new_prompt_ids.len().saturating_add(max_new_tokens.min(512))
            };
            let cap = i32::try_from(mtp_reserve).unwrap_or(i32::MAX);
            kv.reserve(cap);
            indexer.reserve_tokens(cap, self.config.text_config.indexer_compress_ratio);
        }
        let mut pending_h = cache.mtp_pending_h.take();
        let prefill_start = Instant::now();

        let prompt_i32: Vec<i32> = new_prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let p_len = prompt_i32.len();

        // Use 1024-token chunks across all context lengths for peak M5 NAX GEMM throughput.
        let prefill_chunk: usize = 1024;
        let rel_checkpoints: Vec<usize> = checkpoint_offsets
            .iter()
            .filter_map(|&abs| abs.checked_sub(cached_prefix_tokens))
            .filter(|&rel| rel > 0 && rel < p_len)
            .collect();
        let mut cp_idx = 0_usize;

        let mut mtp_prime_tail: Option<Array> = None;
        let mut start = 0_usize;
        while start < p_len {
            if cancel.load(Ordering::Relaxed) {
                cache.clear_mtp_state();
                return Ok(StreamGenerationStats {
                    prompt_tokens: total_prompt,
                    cached_prefix_tokens,
                    generated_tokens: 0,
                    generated_ids: Vec::new(),
                    cached_generated_ids: Vec::new(),
                    ttft_secs: prefill_start.elapsed().as_secs_f64(),
                    decode_secs: 0.0,
                    finish_reason: FinishReason::Cancelled,
                    mtp_used: true,
                    mtp_total_drafts: 0,
                    mtp_accepted_drafts: 0,
                    mtp_verify_steps: 0,
                    yielded: false,
                });
            }
            let mut end = (start + prefill_chunk).min(p_len);
            let mut hit_cp = false;
            if let Some(&cp_rel) = rel_checkpoints.get(cp_idx)
                && cp_rel <= end
            {
                end = cp_rel;
                hit_cp = true;
            }
            let c_len = end - start;
            let c_i32 = i32::try_from(c_len).unwrap_or(1);
            let Some(chunk_slice) = prompt_i32.get(start..end) else {
                return Err(ModelError::InvalidInput(
                    "prompt chunk out of bounds".to_owned(),
                ));
            };
            let chunk_arr = Array::from_slice(chunk_slice, &[1, c_i32]);
            let h_chunk = self.forward_hidden_only(&chunk_arr, cache, None)?;
            let next_pending = h_chunk.try_index((.., (c_i32 - 1)..c_i32, ..))?;

            let primed_opt = if let Some(prev_h) = pending_h.take() {
                let h_in = if c_i32 > 1 {
                    let h_head = h_chunk.try_index((.., ..(c_i32 - 1), ..))?;
                    ops::concatenate(&[&prev_h, &h_head], 1)?
                } else {
                    prev_h
                };
                Some(mtp.prime(&h_in, &chunk_arr, &self.embed_tokens, &mut mtp_cache)?)
            } else if c_i32 > 1 {
                let h_head = h_chunk.try_index((.., ..(c_i32 - 1), ..))?;
                let tok_tail = chunk_arr.try_index((.., 1..c_i32))?;
                Some(mtp.prime(&h_head, &tok_tail, &self.embed_tokens, &mut mtp_cache)?)
            } else {
                None
            };

            if end < p_len || hit_cp {
                if let Some(ref primed) = primed_opt {
                    transforms::eval([primed, &next_pending])?;
                } else {
                    transforms::eval([&next_pending])?;
                }
            } else {
                mtp_prime_tail = primed_opt;
            }
            if hit_cp {
                cache.mtp_cache = Some(mtp_cache);
                cache.mtp_pending_h = Some(next_pending.clone());
                on_checkpoint(cache, cached_prefix_tokens + end);
                mtp_cache = cache
                    .mtp_cache
                    .take()
                    .unwrap_or_else(MtpDraftHead::new_cache);
                let _ = cache.mtp_pending_h.take();
                cp_idx += 1;
            }
            pending_h = Some(next_pending);
            start = end;
        }

        let Some(last_h) = pending_h else {
            return Err(ModelError::InvalidInput("empty prompt".to_owned()));
        };

        let (mixed_first, _) = self.hyper_connection_mixer.forward(&last_h)?;
        let first_logits = self
            .project_lm_head(&mixed_first)?
            .reshape(&[1, self.config.text_config.vocab_size])?;

        // C6 (`clade:REV-57`): unified 64-token trailing window (prompt + generated).
        let mut recent: Vec<u32> = new_prompt_ids
            .iter()
            .rev()
            .take(REP_PENALTY_WINDOW)
            .copied()
            .collect();
        recent.reverse();

        let first_mask = match grammar.as_deref_mut() {
            Some(drv) => {
                // Overlap CPU mask computation with GPU prefill tail (`clade:REV-57` P4).
                transforms::async_eval([&first_logits, &last_h])?;
                match drv.next_mask().map_err(ModelError::InvalidInput)? {
                    MaskAction::Unconstrained => None,
                    MaskAction::Bitmask(words) => Some(words),
                    MaskAction::Stop => {
                        if let Some(ref primed) = mtp_prime_tail {
                            transforms::eval([&last_h, primed])?;
                        } else {
                            transforms::eval([&last_h])?;
                        }
                        cache.mtp_cache = Some(mtp_cache);
                        cache.mtp_pending_h = Some(last_h);
                        return Ok(StreamGenerationStats {
                            prompt_tokens: total_prompt,
                            cached_prefix_tokens,
                            generated_tokens: 0,
                            generated_ids: Vec::new(),
                            cached_generated_ids: Vec::new(),
                            ttft_secs: prefill_start.elapsed().as_secs_f64(),
                            decode_secs: 0.0,
                            finish_reason: FinishReason::Stop,
                            mtp_used: true,
                            mtp_total_drafts: 0,
                            mtp_accepted_drafts: 0,
                            mtp_verify_steps: 0,
                            yielded: false,
                        });
                    }
                }
            }
            None => None,
        };

        let first_tok_u32 = if is_pure_greedy {
            argmax_axis(&first_logits, -1, false)?
        } else {
            sample_next_token(&first_logits, params, first_mask.as_deref(), &recent)?
        };
        let mut cur_tok_arr = first_tok_u32.as_dtype(Dtype::Int32)?.reshape(&[1, 1])?;

        if let Some(ref primed) = mtp_prime_tail {
            transforms::eval([&cur_tok_arr, &last_h, primed])?;
        } else {
            transforms::eval([&cur_tok_arr, &last_h])?;
        }
        if p_len >= 8_192 {
            let _ = mlx_rs::memory::clear_cache();
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens.min(1024));
        let first_tok =
            u32::try_from(cur_tok_arr.try_index((0, 0))?.item_exact::<i32>()).unwrap_or(0);
        if eos_ids.contains(&first_tok) {
            cache.mtp_cache = Some(mtp_cache);
            cache.mtp_pending_h = Some(last_h);
            return Ok(StreamGenerationStats {
                prompt_tokens: total_prompt,
                cached_prefix_tokens,
                generated_tokens: 0,
                generated_ids: generated,
                cached_generated_ids: Vec::new(),
                ttft_secs,
                decode_secs: 0.0,
                finish_reason: FinishReason::Stop,
                mtp_used: true,
                mtp_total_drafts: 0,
                mtp_accepted_drafts: 0,
                mtp_verify_steps: 0,
                yielded: false,
            });
        }
        generated.push(first_tok);
        recent.push(first_tok);
        if let Some(drv) = grammar.as_deref_mut() {
            drv.commit_token(first_tok)
                .map_err(ModelError::InvalidInput)?;
        }
        if !on_token(first_tok) || max_new_tokens <= 1 {
            cache.mtp_cache = Some(mtp_cache);
            cache.mtp_pending_h = Some(last_h);
            return Ok(StreamGenerationStats {
                prompt_tokens: total_prompt,
                cached_prefix_tokens,
                generated_tokens: generated.len(),
                generated_ids: generated,
                cached_generated_ids: Vec::new(),
                ttft_secs,
                decode_secs: 0.0,
                finish_reason: if cancel.load(Ordering::Relaxed) {
                    FinishReason::Cancelled
                } else if max_new_tokens <= 1 {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                },
                mtp_used: true,
                mtp_total_drafts: 0,
                mtp_accepted_drafts: 0,
                mtp_verify_steps: 0,
                yielded: false,
            });
        }

        let decode_start = Instant::now();
        let mut mtp_exact_offset = MtpDraftHead::cache_offset(&mtp_cache);
        let mut sync_h = last_h;
        let mut sync_toks = cur_tok_arr.clone();
        let mut verify_steps = 0_usize;
        let mut total_drafts = 0_usize;
        let mut accepted_drafts = 0_usize;
        let mut finish_reason = FinishReason::Length;
        let mut yielded = false;

        // Adaptive draft depth controller centered on `base_draft_depth`:
        // - Expands up to `(base_draft_depth + 2).min(4)` when code/JSON/templates hit >=90% acc
        //   (now profitable thanks to Phase 3 4-bit MTP + 151K shortlist draft head)
        // - Shrinks down to 1 when high-entropy prose drops below 40% acc
        let max_adaptive_k = (base_draft_depth + 2).min(4);
        let mut adaptive_k = base_draft_depth;
        let mut ema_acc = 0.75_f64;
        let mut full_accept_streak = 0_usize;
        let vocab_size = self.config.text_config.vocab_size;
        // Automatically enable zero-copy 151,680 EN+Code+ZH shortlist (lossless in both greedy and
        // stochastic Leviathan rejection sampling) unless grammar bitmasks are active or any
        // prompt/generated token falls in the rare non-EN/ZH multilingual range `151_680..248_044`.
        let mut shortlist_eligible = grammar.is_none()
            && !new_prompt_ids
                .iter()
                .any(|&id| is_multilingual_outside_shortlist(id));
        // Rolling token history for zero-GPU-cost Prompt Lookup n-gram drafting in greedy mode.
        let mut lookup_history: Vec<u32> = if is_pure_greedy {
            let take_n = new_prompt_ids.len().min(PROMPT_LOOKUP_WINDOW);
            let mut v = Vec::with_capacity(take_n + max_new_tokens.min(1024));
            v.extend_from_slice(&new_prompt_ids[(new_prompt_ids.len() - take_n)..]);
            v.push(first_tok);
            v
        } else {
            Vec::new()
        };
        let mut exit_pending_h: Option<Array> = None;

        while generated.len() < max_new_tokens {
            if cancel.load(Ordering::Relaxed) {
                finish_reason = FinishReason::Cancelled;
                break;
            }
            if should_yield() {
                yielded = true;
                break;
            }
            let remaining = max_new_tokens - generated.len();
            let target_k = adaptive_k.min(remaining.saturating_sub(1));
            if target_k == 0 {
                // Final single token: prime pending sync pairs and advance main cache by 1 so
                // the saved HybridModelCache remains 100% MTP-aligned.
                MtpDraftHead::trim_cache(&mut mtp_cache, mtp_exact_offset);
                let primed = mtp.prime(&sync_h, &sync_toks, &self.embed_tokens, &mut mtp_cache)?;
                let h_final = self.forward_hidden_only(&cur_tok_arr, cache, None)?;
                let (mixed_final, _) = self.hyper_connection_mixer.forward(&h_final)?;
                let logits = self
                    .project_lm_head(&mixed_final)?
                    .reshape(&[1, vocab_size])?;
                let final_mask = match grammar.as_deref_mut() {
                    Some(drv) => {
                        transforms::async_eval([&logits, &primed, &h_final])?;
                        match drv.next_mask().map_err(ModelError::InvalidInput)? {
                            MaskAction::Unconstrained => None,
                            MaskAction::Bitmask(words) => Some(words),
                            MaskAction::Stop => {
                                transforms::eval([&primed, &h_final])?;
                                exit_pending_h = Some(h_final);
                                finish_reason = FinishReason::Stop;
                                break;
                            }
                        }
                    }
                    None => None,
                };
                let recent_slice = &recent[recent.len().saturating_sub(REP_PENALTY_WINDOW)..];
                let tok_arr = if is_pure_greedy {
                    argmax_axis(&logits, -1, false)?
                } else {
                    sample_next_token(&logits, params, final_mask.as_deref(), recent_slice)?
                };
                transforms::eval([&tok_arr, &primed, &h_final])?;
                exit_pending_h = Some(h_final);

                let tok = tok_arr.item_exact::<u32>();
                verify_steps += 1;
                if eos_ids.contains(&tok) {
                    finish_reason = FinishReason::Stop;
                } else {
                    generated.push(tok);
                    if let Some(drv) = grammar.as_deref_mut() {
                        drv.commit_token(tok).map_err(ModelError::InvalidInput)?;
                    }
                    if !on_token(tok) {
                        finish_reason = if cancel.load(Ordering::Relaxed) {
                            FinishReason::Cancelled
                        } else {
                            FinishReason::Stop
                        };
                    }
                }
                break;
            }

            let recent_base = &recent[recent.len().saturating_sub(REP_PENALTY_WINDOW)..];
            let mut draft_recent = if use_rep_pen {
                recent_base.to_vec()
            } else {
                Vec::new()
            };

            let mut draft_toks = Vec::with_capacity(target_k.max(4));
            let mut draft_host_ids = Vec::with_capacity(target_k.max(4));
            let mut draft_probs_full: Vec<Array> = if is_deterministic {
                Vec::new()
            } else {
                Vec::with_capacity(target_k)
            };
            let mut draft_probs_scalar: Vec<Array> = if is_deterministic {
                Vec::new()
            } else {
                Vec::with_capacity(target_k)
            };
            let mut verify_masks: Vec<MaskAction> = if grammar.is_some() {
                Vec::with_capacity(target_k + 1)
            } else {
                Vec::new()
            };
            let mut spec_committed = 0_usize;
            let mut early_grammar_stop_before_draft = false;
            let mut draft_hit_eos = false;

            // Phase 3 (`clade:DES-397`): zero-GPU-cost Prompt Lookup 4-gram drafting in pure
            // greedy mode. Cap deferred `sync_h` at 32 tokens so `mtp_cache` stays bounded.
            let sync_len = *sync_h.shape().get(1).unwrap_or(&0);
            let used_prompt_lookup = if is_pure_greedy
                && sync_len < 32
                && let Some(ngram_ids) =
                    find_ngram_draft(&lookup_history, remaining.saturating_sub(1).min(4))
            {
                for tid in ngram_ids {
                    let tid_i32 = i32::try_from(tid).unwrap_or(0);
                    draft_toks.push(Array::from_slice(&[tid_i32], &[1, 1]));
                    draft_host_ids.push(tid);
                }
                true
            } else {
                false
            };

            if !used_prompt_lookup {
                MtpDraftHead::trim_cache(&mut mtp_cache, mtp_exact_offset);
                let (mixed_last, mut draft_h) =
                    mtp.forward_last(&sync_h, &sync_toks, &self.embed_tokens, &mut mtp_cache)?;
                mtp_exact_offset = MtpDraftHead::cache_offset(&mtp_cache);

                let use_shortlist = shortlist_eligible
                    && grammar.is_none()
                    && self.draft_lm_head_shortlist.is_some();
                let draft_vocab = if use_shortlist {
                    DRAFT_SHORTLIST_VOCAB
                } else {
                    vocab_size
                };

                let mut cur_mixed = mixed_last;
                for step_i in 0..target_k {
                    let d_logits = self
                        .project_draft_lm_head(&cur_mixed, use_shortlist)?
                        .reshape(&[1, draft_vocab])?;

                    // P4 (`clade:REV-57`): overlap CPU `llguidance::compute_mask()` behind the GPU
                    // 1-layer MTP forward + draft_lm_head!
                    let mask_words_opt = if let Some(drv) = grammar.as_deref_mut() {
                        transforms::async_eval([&d_logits, &draft_h])?;
                        let action = drv.next_mask().map_err(ModelError::InvalidInput)?;
                        if matches!(action, MaskAction::Stop) {
                            if step_i == 0 {
                                early_grammar_stop_before_draft = true;
                            } else {
                                verify_masks.push(MaskAction::Stop);
                            }
                            break;
                        }
                        verify_masks.push(action);
                        match verify_masks.last() {
                            Some(MaskAction::Bitmask(w)) => Some(w.as_slice()),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    let masked_d = if let Some(words) = mask_words_opt {
                        apply_logit_bitmask(&d_logits, words)?
                    } else {
                        d_logits
                    };

                    let step_recent: &[u32] = if use_rep_pen {
                        &draft_recent[draft_recent.len().saturating_sub(REP_PENALTY_WINDOW)..]
                    } else {
                        &[]
                    };

                    let dt = if is_deterministic {
                        let scored = if use_rep_pen {
                            apply_token_penalties(
                                &masked_d.as_dtype(Dtype::Float32)?,
                                params,
                                step_recent,
                            )?
                        } else {
                            masked_d
                        };
                        let dt = argmax_axis(&scored, -1, false)?
                            .as_dtype(Dtype::Int32)?
                            .reshape(&[1, 1])?;
                        if grammar.is_none() && !use_rep_pen {
                            transforms::async_eval([&dt, &draft_h])?;
                        }
                        dt
                    } else {
                        // Fast O(V) draft distribution (no top_p on draft head; target verify
                        // applies exact top_p so Speculative Rejection Sampling remains 100%
                        // mathematically lossless).
                        let qi = filtered_probabilities(&masked_d, params, step_recent, false)?;
                        let dt_u32 = sample_from_probs(&qi)?;
                        let dt = dt_u32.as_dtype(Dtype::Int32)?.reshape(&[1, 1])?;
                        let qi_s = take_along_axis(&qi, &dt, -1)?.reshape(&[1])?;
                        if grammar.is_none() && !use_rep_pen {
                            transforms::async_eval([&dt, &draft_h, &qi_s])?;
                        }
                        draft_probs_full.push(qi);
                        draft_probs_scalar.push(qi_s);
                        dt
                    };

                    draft_toks.push(dt.clone());
                    if grammar.is_some() || use_rep_pen {
                        transforms::eval([&dt])?;
                        let d_u32 =
                            u32::try_from(dt.try_index((0, 0))?.item_exact::<i32>()).unwrap_or(0);
                        draft_host_ids.push(d_u32);
                        if use_rep_pen {
                            draft_recent.push(d_u32);
                        }
                        if eos_ids.contains(&d_u32) {
                            draft_hit_eos = true;
                            break;
                        }
                        if let Some(drv) = grammar.as_deref_mut() {
                            drv.commit_token(d_u32).map_err(ModelError::InvalidInput)?;
                            spec_committed += 1;
                        }
                    }

                    if step_i + 1 < target_k {
                        let (mixed_next, h_next) =
                            mtp.forward_last(&draft_h, &dt, &self.embed_tokens, &mut mtp_cache)?;
                        cur_mixed = mixed_next;
                        draft_h = h_next;
                    }
                }
            }

            if early_grammar_stop_before_draft || draft_toks.is_empty() {
                finish_reason = FinishReason::Stop;
                break;
            }

            let k = draft_toks.len();
            let mut verify_parts: Vec<&Array> = Vec::with_capacity(k + 1);
            verify_parts.push(&cur_tok_arr);
            for dt in &draft_toks {
                verify_parts.push(dt);
            }
            let verify_ids = ops::concatenate(&verify_parts, 1)?;
            let verify_len = i32::try_from(k + 1).unwrap_or(1);
            let mut trace = VerifyTrace::new(self.layers.len(), cache.processed_tokens, verify_len);

            let (verify_logits, verify_h) =
                self.forward_all_with_hidden(&verify_ids, cache, Some(&mut trace))?;

            // Compute final bonus-position grammar mask (`row k`) overlapped behind the 40-layer
            // GPU verify pass (`clade:REV-57` P4)!
            if let Some(drv) = grammar.as_deref_mut()
                && verify_masks.len() == k
            {
                if draft_hit_eos {
                    verify_masks.push(MaskAction::Unconstrained);
                } else {
                    transforms::async_eval([&verify_logits, &verify_h])?;
                    let bonus_action = drv.next_mask().map_err(ModelError::InvalidInput)?;
                    verify_masks.push(bonus_action);
                }
            }

            // Apply per-row grammar bitmasks (`P4`) and per-row 64-token repetition penalty (`C6`)
            // only when active; keep the zero-copy fast path untouched otherwise.
            let prepared_verify_2d = if grammar.is_some() || use_rep_pen {
                let v_logits_2d = verify_logits.reshape(&[verify_len, vocab_size])?;
                let mut rows = Vec::with_capacity(k + 1);
                let mut row_recent = if use_rep_pen {
                    recent_base.to_vec()
                } else {
                    Vec::new()
                };
                for i in 0..=k {
                    if use_rep_pen
                        && i > 0
                        && let Some(&prev_d) = draft_host_ids.get(i - 1)
                    {
                        row_recent.push(prev_d);
                    }
                    let idx = i32::try_from(i).unwrap_or(0);
                    let row = v_logits_2d.try_index((idx..(idx + 1), ..))?;
                    let mut masked = match verify_masks.get(i) {
                        Some(MaskAction::Bitmask(words)) => apply_logit_bitmask(&row, words)?,
                        _ => row.as_dtype(Dtype::Float32)?,
                    };
                    if use_rep_pen {
                        let win =
                            &row_recent[row_recent.len().saturating_sub(REP_PENALTY_WINDOW)..];
                        masked = apply_token_penalties(&masked, params, win)?;
                    }
                    rows.push(masked);
                }
                let row_refs: Vec<&Array> = rows.iter().collect();
                Some(ops::concatenate(&row_refs, 0)?)
            } else {
                None
            };

            let (matched, emitted_candidates): (usize, Vec<u32>) = if is_deterministic {
                let verify_targets = if let Some(ref v2d) = prepared_verify_2d {
                    argmax_axis(v2d, -1, false)?
                        .as_dtype(Dtype::Int32)?
                        .reshape(&[1, verify_len])?
                } else {
                    argmax_axis(&verify_logits, -1, false)?.as_dtype(Dtype::Int32)?
                };
                transforms::eval([&verify_ids, &verify_targets])?;

                let mut target_host = Vec::with_capacity(k + 1);
                for i in 0..=k {
                    let idx = i32::try_from(i).unwrap_or(0);
                    let t = verify_targets.try_index((0, idx))?.item_exact::<i32>();
                    target_host.push(u32::try_from(t).unwrap_or(0));
                }
                let mut m = 0_usize;
                for i in 0..k {
                    let idx = i32::try_from(i + 1).unwrap_or(1);
                    let d = verify_ids.try_index((0, idx))?.item_exact::<i32>();
                    if Some(&u32::try_from(d).unwrap_or(0)) == target_host.get(i) {
                        m += 1;
                    } else {
                        break;
                    }
                }
                (m, target_host)
            } else {
                // Exact lossless Speculative Rejection Sampling (Leviathan et al. 2023):
                // Accept draft `x_i ~ q_i` with probability `min(1, p_i(x_i) / q_i(x_i))`;
                // on first reject at `m`, sample exact residual `norm(max(p_m - q_m, 0))`;
                // on full accept (`m == k`), emit pre-sampled `bonus ~ p_k`.
                let k_i32 = i32::try_from(k).unwrap_or(1);
                let v_logits_2d = match prepared_verify_2d {
                    Some(v2d) => v2d,
                    None => verify_logits.reshape(&[verify_len, vocab_size])?,
                };
                // Repetition penalty was already applied per-row above when `use_rep_pen` is true.
                let p_all = filtered_probabilities(&v_logits_2d, params, &[], true)?;
                let draft_col = verify_ids
                    .try_index((0, 1..verify_len))?
                    .reshape(&[k_i32, 1])?;
                let p_head = p_all.try_index((..k_i32, ..))?;
                let p_draft = take_along_axis(&p_head, &draft_col, -1)?.reshape(&[k_i32])?;
                let q_refs: Vec<&Array> = draft_probs_scalar.iter().collect();
                let q_draft = ops::concatenate(&q_refs, 0)?;
                let u_rand = random::uniform::<_, f32>(0.0_f32, 1.0_f32, &[k_i32], None)?;
                let p_bonus = p_all.try_index((k_i32..verify_len, ..))?;
                let bonus_tok = sample_from_probs(&p_bonus)?;

                // Phase 1 (`clade:DES-397`): pre-sample all `k` residual correction tokens on GPU
                // in the same `eval` batch to eliminate the secondary CPU-GPU sync stall on ~50%
                // of stochastic MTP rounds. When the draft used the 151K shortlist, zero-pad `q`
                // to `vocab_size` so `(p - q)_+` remains 100% mathematically lossless across all
                // 248K tokens (Leviathan et al. 2023 Theorem 1).
                let corr_all_opt = if draft_probs_full.len() == k {
                    let q_full_refs: Vec<&Array> = draft_probs_full.iter().collect();
                    let q_cat = ops::concatenate(&q_full_refs, 0)?;
                    let q_cols = *q_cat.shape().get(1).unwrap_or(&vocab_size);
                    let q_all = if q_cols < vocab_size {
                        let pad = ops::zeros_dtype(&[k_i32, vocab_size - q_cols], q_cat.dtype())?;
                        ops::concatenate(&[&q_cat, &pad], 1)?
                    } else {
                        q_cat
                    };
                    Some(sample_residual_token(&p_head, &q_all)?)
                } else {
                    None
                };

                if let Some(ref corr_all) = corr_all_opt {
                    transforms::eval([
                        &verify_ids,
                        &p_draft,
                        &q_draft,
                        &u_rand,
                        &bonus_tok,
                        corr_all,
                    ])?;
                } else {
                    transforms::eval([&verify_ids, &p_draft, &q_draft, &u_rand, &bonus_tok])?;
                }

                let mut m = 0_usize;
                let mut accepted_ids = Vec::with_capacity(k + 1);
                for i in 0..k {
                    let idx = i32::try_from(i).unwrap_or(0);
                    let pv = p_draft.try_index(idx)?.item_exact::<f32>();
                    let qv = q_draft.try_index(idx)?.item_exact::<f32>();
                    let uv = u_rand.try_index(idx)?.item_exact::<f32>();
                    if uv * qv <= pv {
                        let d_i32 = verify_ids.try_index((0, idx + 1))?.item_exact::<i32>();
                        accepted_ids.push(u32::try_from(d_i32).unwrap_or(0));
                        m += 1;
                    } else {
                        break;
                    }
                }
                if m == k {
                    accepted_ids.push(bonus_tok.item_exact::<u32>());
                } else if let Some(ref corr_all) = corr_all_opt {
                    let m_i32 = i32::try_from(m).unwrap_or(0);
                    accepted_ids.push(corr_all.try_index(m_i32)?.item_exact::<u32>());
                } else {
                    let m_i32 = i32::try_from(m).unwrap_or(0);
                    let p_m = p_all.try_index((m_i32..(m_i32 + 1), ..))?;
                    let corr_tok = sample_from_probs(&p_m)?;
                    transforms::eval([&corr_tok])?;
                    accepted_ids.push(corr_tok.item_exact::<u32>());
                }
                (m, accepted_ids)
            };

            // Roll back any speculatively committed draft tokens beyond `matched` (`clade:REV-57`
            // P4).
            let rollback_count = spec_committed.saturating_sub(matched);
            if rollback_count > 0
                && let Some(drv) = grammar.as_deref_mut()
            {
                drv.rollback(rollback_count)
                    .map_err(ModelError::InvalidInput)?;
            }
            let bonus_is_grammar_stop = matches!(verify_masks.get(matched), Some(MaskAction::Stop));

            verify_steps += 1;
            total_drafts += k;
            accepted_drafts += matched;

            // Update adaptive draft depth K: hold at M5 Pro Pareto optimum (`base_draft_depth`,
            // typically K=2), expand to K+1 only during sustained >=92% boilerplate streaks, and
            // shrink to K-1 if acceptance drops below 40% on high-entropy creative text.
            #[allow(clippy::cast_precision_loss)]
            let step_acc = matched as f64 / k as f64;
            ema_acc = 0.7 * ema_acc + 0.3 * step_acc;
            if matched == k {
                full_accept_streak += 1;
                if full_accept_streak >= 4 && ema_acc >= 0.92 && adaptive_k < max_adaptive_k {
                    adaptive_k += 1;
                    full_accept_streak = 0;
                }
            } else {
                full_accept_streak = 0;
                if ema_acc < 0.40 && adaptive_k > 1 {
                    adaptive_k -= 1;
                } else if ema_acc < 0.75 && adaptive_k > base_draft_depth {
                    adaptive_k = base_draft_depth;
                }
            }

            let emit_count = matched + 1;
            let mut emitted_this_round = 0_usize;
            let mut hit_stop = false;
            for (pos, &tok) in emitted_candidates.iter().take(emit_count).enumerate() {
                if pos == matched && bonus_is_grammar_stop {
                    finish_reason = FinishReason::Stop;
                    hit_stop = true;
                    break;
                }
                if eos_ids.contains(&tok) {
                    finish_reason = FinishReason::Stop;
                    hit_stop = true;
                    break;
                }
                generated.push(tok);
                recent.push(tok);
                if is_pure_greedy {
                    lookup_history.push(tok);
                }
                if is_multilingual_outside_shortlist(tok) {
                    shortlist_eligible = false;
                }
                emitted_this_round += 1;
                // Accepted drafts (`pos < matched`) were already committed to `grammar`; only
                // commit the final correction/bonus token (`pos == matched`)!
                if pos == matched
                    && let Some(drv) = grammar.as_deref_mut()
                {
                    drv.commit_token(tok).map_err(ModelError::InvalidInput)?;
                }
                if !on_token(tok) {
                    finish_reason = if cancel.load(Ordering::Relaxed) {
                        FinishReason::Cancelled
                    } else {
                        FinishReason::Stop
                    };
                    hit_stop = true;
                    break;
                }
                if generated.len() >= max_new_tokens {
                    finish_reason = FinishReason::Length;
                    hit_stop = true;
                    break;
                }
            }

            // Always commit exact hybrid state for accepted tokens so post-generation cache
            // snapshots / prefix caching stay 100% exact.
            let accepted_i32 = i32::try_from(emitted_this_round.max(1)).unwrap_or(1);
            trace.commit_accepted(cache, accepted_i32)?;

            if hit_stop {
                // Synchronize 1-layer MTP cache to exact `cache.processed_tokens - 1` before exit
                // so PrefixCache / save_state preserves seamless MTP continuation.
                MtpDraftHead::trim_cache(&mut mtp_cache, mtp_exact_offset);
                let tail_h = verify_h.try_index((.., (accepted_i32 - 1)..accepted_i32, ..))?;
                if used_prompt_lookup {
                    // Flush deferred `sync_h`/`sync_toks` plus `verify_h[..accepted-1]`.
                    let (h_all, tok_all) = if accepted_i32 > 1 {
                        let h_rem = verify_h.try_index((.., ..(accepted_i32 - 1), ..))?;
                        let tok_rem = verify_ids.try_index((.., 1..accepted_i32))?;
                        (
                            ops::concatenate(&[&sync_h, &h_rem], 1)?,
                            ops::concatenate(&[&sync_toks, &tok_rem], 1)?,
                        )
                    } else {
                        (sync_h.clone(), sync_toks.clone())
                    };
                    let primed = mtp.prime(&h_all, &tok_all, &self.embed_tokens, &mut mtp_cache)?;
                    transforms::eval([&primed, &tail_h])?;
                } else if accepted_i32 > 1 {
                    let h_rem = verify_h.try_index((.., ..(accepted_i32 - 1), ..))?;
                    let tok_rem = verify_ids.try_index((.., 1..accepted_i32))?;
                    let primed = mtp.prime(&h_rem, &tok_rem, &self.embed_tokens, &mut mtp_cache)?;
                    transforms::eval([&primed, &tail_h])?;
                } else {
                    transforms::eval([&tail_h])?;
                }
                exit_pending_h = Some(tail_h);
                break;
            }

            let accepted_slice: Vec<i32> = emitted_candidates
                .iter()
                .take(emitted_this_round.max(1))
                .map(|&t| i32::try_from(t).unwrap_or(0))
                .collect();
            let accepted_arr = Array::from_slice(&accepted_slice, &[1, accepted_i32]);
            cur_tok_arr = accepted_arr.try_index((.., (accepted_i32 - 1)..accepted_i32))?;
            let round_h = verify_h.try_index((.., ..accepted_i32, ..))?;
            if used_prompt_lookup {
                // Accumulate deferred MTP sync pairs across consecutive Prompt Lookup rounds.
                sync_h = ops::concatenate(&[&sync_h, &round_h], 1)?;
                sync_toks = ops::concatenate(&[&sync_toks, &accepted_arr], 1)?;
            } else {
                sync_h = round_h;
                sync_toks = accepted_arr;
            }
        }

        if mtp_fully_aligned
            && let Some(ph) = exit_pending_h
            && MtpDraftHead::cache_offset(&mtp_cache) == cache.processed_tokens - 1
        {
            cache.mtp_cache = Some(mtp_cache);
            cache.mtp_pending_h = Some(ph);
        } else {
            cache.clear_mtp_state();
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        let fed_count = usize::try_from(cache.processed_tokens)
            .unwrap_or(total_prompt)
            .saturating_sub(total_prompt)
            .min(generated.len());
        let cached_generated_ids = generated.get(..fed_count).unwrap_or_default().to_vec();
        Ok(StreamGenerationStats {
            prompt_tokens: total_prompt,
            cached_prefix_tokens,
            generated_tokens: generated.len(),
            generated_ids: generated,
            cached_generated_ids,
            ttft_secs,
            decode_secs,
            finish_reason,
            mtp_used: true,
            mtp_total_drafts: total_drafts,
            mtp_accepted_drafts: accepted_drafts,
            mtp_verify_steps: verify_steps,
            yielded,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::find_ngram_draft;

    #[test]
    fn test_should_find_most_recent_6gram_continuation() {
        let hist = vec![
            10, 20, 30, 40, 50, 60, 99, 100, 101, 5, 10, 20, 30, 40, 50, 60, 77, 88, 10, 20, 30,
            40, 50, 60,
        ];
        let draft = find_ngram_draft(&hist, 4).expect("must match most recent 6-gram");
        assert_eq!(draft, vec![77, 88, 10, 20]);

        let no_match = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert!(find_ngram_draft(&no_match, 4).is_none());
    }
}
