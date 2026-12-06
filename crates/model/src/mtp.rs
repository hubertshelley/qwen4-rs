//! Embedded 1-layer Lightning MTP (Multi-Token Prediction) draft head for `Qwen4-35B-A3B`.
//!
//! Architecture (verified against `oQ4e-mtp` weights and `oMLX` `Qwen4ExpMTPModule`):
//! 1. `pre_fc_norm_embedding(embed(tok))` (`RmsNorm(2048)`) -> `fc_embedding` (`2048 -> 2048`)
//! 2. `pre_fc_norm_hidden(hidden_4stream)` (`RmsNorm(8192)`) -> reshape `[B, S, 4, 2048]` ->
//!    `fc_hidden` (`2048 -> 2048`)
//! 3. `fused = (proj_emb[..., None, :] + proj_hid).reshape([B, S, 8192])`
//! 4. Single QSA + SparseMoE + 4-stream Hyper-Connections decoder layer (`mtp.layers.0`)
//! 5. `mtp.hyper_connection_mixer` -> `[B, S, 2048]` (projected via shared `lm_head`) + 4-stream
//!    `next_hidden` (`[B, S, 8192]`) chained into subsequent draft steps `1..K`.

use std::collections::HashMap;

use mlx_rs::Array;
use qwen4_rs_loader::{QuantizationConfig, TextConfig};

use crate::{
    cache::{ChunkedKvCache, IndexerCache, LayerCache},
    error::Result,
    layers::{DecoderLayer, GatedResidual},
    linear::{EmbeddingLayer, LinearLayer, RmsNorm},
};

/// Embedded one-layer Lightning MTP draft head.
#[derive(Debug)]
pub struct MtpDraftHead {
    hc: i32,
    d: i32,
    pre_fc_norm_embedding: RmsNorm,
    pre_fc_norm_hidden: RmsNorm,
    fc_embedding: LinearLayer,
    fc_hidden: LinearLayer,
    layer: DecoderLayer,
    hyper_connection_mixer: GatedResidual,
}

impl MtpDraftHead {
    /// Detects whether `weights` contains an embedded `mtp.*` draft head and loads it.
    ///
    /// Returns `Ok(None)` when the checkpoint is text-only without an MTP head.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError`] if MTP weights are partially present or malformed.
    pub fn try_load(
        weights: &mut HashMap<String, Array>,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Option<Self>> {
        if !weights.contains_key("mtp.fc_embedding.weight") {
            return Ok(None);
        }

        let pre_fc_norm_embedding =
            RmsNorm::load(weights, "mtp.pre_fc_norm_embedding", None, cfg.rms_norm_eps)?;
        let pre_fc_norm_hidden =
            RmsNorm::load(weights, "mtp.pre_fc_norm_hidden", None, cfg.rms_norm_eps)?;
        let fc_embedding = LinearLayer::load(weights, "mtp.fc_embedding", quant_cfg)?;
        let fc_hidden = LinearLayer::load(weights, "mtp.fc_hidden", quant_cfg)?;

        let mut mtp_cfg = cfg.clone();
        mtp_cfg.num_hidden_layers = 1;
        mtp_cfg.layer_types = vec!["full_attention".to_owned()];
        mtp_cfg.full_attention_interval = 1;
        mtp_cfg.ple_layer_ids.clear();

        let layer = DecoderLayer::load_at_prefix(weights, "mtp.layers.0", 0, &mtp_cfg, quant_cfg)?;
        let hyper_connection_mixer = GatedResidual::load(
            weights,
            "mtp.hyper_connection_mixer",
            &mtp_cfg,
            quant_cfg,
            false,
        )?;

        Ok(Some(Self {
            hc: cfg.hc_count,
            d: cfg.hidden_size,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layer,
            hyper_connection_mixer,
        }))
    }

    /// Eagerly materializes this MTP head's routed MoE weights (`clade:REV-57` P2).
    ///
    /// # Errors
    ///
    /// Propagates MLX evaluation errors.
    pub fn eval_weights(&self) -> Result<()> {
        self.layer.eval_weights()
    }

    /// Allocates a fresh QSA cache slot for this 1-layer MTP draft head.
    #[must_use]
    pub fn new_cache() -> LayerCache {
        LayerCache::Qsa {
            kv: ChunkedKvCache::new(),
            indexer: IndexerCache::new(),
        }
    }

    /// Returns the active sequence offset stored in an MTP QSA cache slot.
    #[must_use]
    pub const fn cache_offset(cache: &LayerCache) -> i32 {
        match cache {
            LayerCache::Qsa { kv, .. } => kv.offset(),
            LayerCache::DeltaNet(_) => 0,
        }
    }

    /// Rewinds an MTP QSA cache slot to `new_offset` in O(1).
    pub fn trim_cache(cache: &mut LayerCache, new_offset: i32) {
        if let LayerCache::Qsa { kv, indexer } = cache {
            kv.trim_to(new_offset);
            indexer.trim_to(new_offset);
        }
    }

    /// Runs one MTP step over `(hidden_4stream [1, S, hc*d], next_token_ids [1, S])`,
    /// returning `(mixed_last [1, 1, d], h_last [1, 1, hc*d])` for the final sequence position only
    /// (avoiding wasted `hyper_connection_mixer` work on prefix positions during fused sync+draft).
    ///
    /// # Errors
    ///
    /// Propagates MLX or layer execution errors.
    pub fn forward_last(
        &self,
        hidden_4stream: &Array,
        next_token_ids: &Array,
        embed_tokens: &EmbeddingLayer,
        cache: &mut LayerCache,
    ) -> Result<(Array, Array)> {
        use mlx_rs::ops::indexing::TryIndexOp;

        let (h_out, pending) =
            self.forward_hidden_deferred(hidden_4stream, next_token_ids, embed_tokens, cache)?;
        let s = *h_out.shape().get(1).unwrap_or(&1);
        let (h_last, mixed) = if s > 1 {
            let h_tail = h_out.try_index((.., (s - 1)..s, ..))?;
            if let Some((ref px, ref pinj)) = pending {
                let px_tail = px.try_index((.., (s - 1)..s, ..))?;
                let pinj_tail = pinj.try_index((.., (s - 1)..s, ..))?;
                let (h_new, m, _) = self
                    .hyper_connection_mixer
                    .forward_with_inject(&h_tail, &px_tail, &pinj_tail)?;
                (h_new, m)
            } else {
                let (m, _) = self.hyper_connection_mixer.forward(&h_tail)?;
                (h_tail, m)
            }
        } else if let Some((ref px, ref pinj)) = pending {
            let (h_new, m, _) = self
                .hyper_connection_mixer
                .forward_with_inject(&h_out, px, pinj)?;
            (h_new, m)
        } else {
            let (m, _) = self.hyper_connection_mixer.forward(&h_out)?;
            (h_out, m)
        };
        Ok((mixed, h_last))
    }

    /// Primes the 1-layer MTP QSA cache over `(hidden_4stream, next_token_ids)` without running
    /// the final `hyper_connection_mixer` (used during prompt prefill).
    ///
    /// # Errors
    ///
    /// Propagates MLX or layer execution errors.
    pub fn prime(
        &self,
        hidden_4stream: &Array,
        next_token_ids: &Array,
        embed_tokens: &EmbeddingLayer,
        cache: &mut LayerCache,
    ) -> Result<Array> {
        let (h_out, _) =
            self.forward_hidden_deferred(hidden_4stream, next_token_ids, embed_tokens, cache)?;
        Ok(h_out)
    }

    /// Runs one MTP step returning full-sequence `(mixed [1, S, d], next_hidden [1, S, hc*d])`.
    ///
    /// # Errors
    ///
    /// Propagates MLX or layer execution errors.
    pub fn forward(
        &self,
        hidden_4stream: &Array,
        next_token_ids: &Array,
        embed_tokens: &EmbeddingLayer,
        cache: &mut LayerCache,
    ) -> Result<(Array, Array)> {
        let (h_out, pending) =
            self.forward_hidden_deferred(hidden_4stream, next_token_ids, embed_tokens, cache)?;
        if let Some((ref px, ref pinj)) = pending {
            let (h_new, mixed, _) = self
                .hyper_connection_mixer
                .forward_with_inject(&h_out, px, pinj)?;
            Ok((mixed, h_new))
        } else {
            let (mixed, _) = self.hyper_connection_mixer.forward(&h_out)?;
            Ok((mixed, h_out))
        }
    }

    fn forward_hidden_deferred(
        &self,
        hidden_4stream: &Array,
        next_token_ids: &Array,
        embed_tokens: &EmbeddingLayer,
        cache: &mut LayerCache,
    ) -> Result<(Array, Option<(Array, Array)>)> {
        let shape = hidden_4stream.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));

        let tok_emb = embed_tokens.forward(next_token_ids)?;
        let proj_emb = self
            .fc_embedding
            .forward(&self.pre_fc_norm_embedding.forward(&tok_emb)?)?
            .reshape(&[b, s, 1, self.d])?;
        let hid_streams = self
            .pre_fc_norm_hidden
            .forward(hidden_4stream)?
            .reshape(&[b, s, self.hc, self.d])?;
        let proj_hid = self.fc_hidden.forward(&hid_streams)?;
        let fused = proj_emb
            .add(&proj_hid)?
            .reshape(&[b, s, self.hc * self.d])?;

        self.layer
            .forward_deferred(fused, None, next_token_ids, cache, None)
    }
}
