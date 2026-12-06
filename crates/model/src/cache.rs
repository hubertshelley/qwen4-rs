//! First-class hybrid state representation (`HybridModelCache`) for Qwen4-35B-A3B.
//!
//! Unifies:
//! - 30 Gated DeltaNet layers: fixed-size `(conv_state, recurrent_state)` (independent of context
//!   length) + Layer 2 PLE `(conv_state, ngram_tail)`.
//! - 10 QSA layers: chunk-allocated `(KVCache, IndexerCache)` growing in `STEP = 256`-token blocks
//!   (preventing `O(N^2)` repeated concatenations).
//!
//! Supports zero-copy / CoW state forking via [`HybridModelCache::fork`] for multi-branch
//! exploration and `/v1/state/fork`.

use mlx_rs::{
    Array, ops,
    ops::indexing::{IndexMutOp, TryIndexOp},
};
use qwen4_rs_loader::{LayerKind, TextConfig};

use crate::error::Result;

/// Pre-allocation block step for chunked KV buffers (matches `clade:DES-364` & `mlx-lm`).
const KV_CHUNK_STEP: i32 = 256;

/// Chunk-allocated KV cache (`[B, H, capacity, D]`) with active length `offset`.
#[derive(Debug, Clone)]
pub struct ChunkedKvCache {
    keys: Option<Array>,
    values: Option<Array>,
    offset: i32,
}

impl Default for ChunkedKvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkedKvCache {
    /// Creates an empty KV cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
        }
    }

    /// Number of cached tokens currently stored.
    #[must_use]
    pub const fn offset(&self) -> i32 {
        self.offset
    }

    /// Appends `new_keys` and `new_values` (`[B, H, S, D]`) and returns active views
    /// `([B, H, offset, D], [B, H, offset, D])`.
    ///
    /// # Errors
    ///
    /// Propagates MLX allocation or slice update errors.
    pub fn update_and_fetch(
        &mut self,
        new_keys: &Array,
        new_values: &Array,
    ) -> Result<(Array, Array)> {
        let prev = self.offset;
        let shape = new_keys.shape();
        let (b, h, s, dk) = (
            *shape.first().unwrap_or(&0),
            *shape.get(1).unwrap_or(&0),
            *shape.get(2).unwrap_or(&0),
            *shape.get(3).unwrap_or(&0),
        );
        let dv = *new_values.shape().get(3).unwrap_or(&dk);

        let needs_grow = match &self.keys {
            None => true,
            Some(k_buf) => prev + s > *k_buf.shape().get(2).unwrap_or(&0),
        };

        if needs_grow {
            let n_steps = (KV_CHUNK_STEP + s - 1) / KV_CHUNK_STEP;
            let grow = n_steps * KV_CHUNK_STEP;
            let k_pad = ops::zeros_dtype(&[b, h, grow, dk], new_keys.dtype())?;
            let v_pad = ops::zeros_dtype(&[b, h, grow, dv], new_values.dtype())?;

            if let (Some(old_k), Some(old_v)) = (&self.keys, &self.values) {
                let (k_base, v_base) = if prev % KV_CHUNK_STEP != 0 {
                    (
                        old_k.try_index((.., .., ..prev, ..))?,
                        old_v.try_index((.., .., ..prev, ..))?,
                    )
                } else {
                    (old_k.clone(), old_v.clone())
                };
                self.keys = Some(ops::concatenate(&[&k_base, &k_pad], 2)?);
                self.values = Some(ops::concatenate(&[&v_base, &v_pad], 2)?);
            } else {
                self.keys = Some(k_pad);
                self.values = Some(v_pad);
            }
        }

        self.offset += s;
        if let (Some(k_buf), Some(v_buf)) = (&mut self.keys, &mut self.values) {
            k_buf.index_mut((.., .., prev..self.offset, ..), new_keys);
            v_buf.index_mut((.., .., prev..self.offset, ..), new_values);
            let k_view = k_buf.try_index((.., .., ..self.offset, ..))?;
            let v_view = v_buf.try_index((.., .., ..self.offset, ..))?;
            Ok((k_view, v_view))
        } else {
            Ok((new_keys.clone(), new_values.clone()))
        }
    }

    /// Overwrites the `values` buffer slice `start..end` along the sequence axis (used by
    /// `QsaIndexer` to store pooled block keys in `idx_cache.values`).
    pub fn write_values_range(&mut self, start: i32, end: i32, data: &Array) {
        if let Some(ref mut v_buf) = self.values {
            v_buf.index_mut((.., .., start..end, ..), data);
        }
    }

    /// Returns a reference to the backing `keys` buffer (capacity >= offset), for contiguous
    /// indexed gathers in QSA sparse attention.
    #[must_use]
    pub fn keys_buffer(&self) -> Option<&Array> {
        self.keys.as_ref()
    }

    /// Returns a reference to the backing `values` buffer (capacity >= offset).
    #[must_use]
    pub fn values_buffer(&self) -> Option<&Array> {
        self.values.as_ref()
    }

    /// Forks this KV cache into an independent handle sharing immutable backing buffers via
    /// MLX's reference-counted copy-on-write arrays until mutated.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            offset: self.offset,
        }
    }
}

/// Recurrent and convolutional state for a Gated DeltaNet layer (plus optional PLE state).
#[derive(Debug, Clone)]
pub struct DeltaNetLayerCache {
    /// Causal Conv1d state `[B, conv_kernel_size - 1, conv_dim]`.
    pub conv_state: Option<Array>,
    /// Linear attention recurrent matrix `[B, Hv, Dv, Dk]`.
    pub recurrent_state: Option<Array>,
    /// PLE dilated short-conv state `[B, (ple_k - 1) * ngram_size, hc * d]` (Layer 2 only).
    pub ple_conv_state: Option<Array>,
    /// GPU-resident last `ngram_size - 1` token IDs `[1, ngram_size - 1]` (`Int32`) for PLE.
    pub ple_ngram_tail: Option<Array>,
}

impl DeltaNetLayerCache {
    /// Creates an empty DeltaNet cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            conv_state: None,
            recurrent_state: None,
            ple_conv_state: None,
            ple_ngram_tail: None,
        }
    }
}

impl Default for DeltaNetLayerCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-layer state slot inside [`HybridModelCache`].
#[derive(Debug, Clone)]
pub enum LayerCache {
    /// Gated DeltaNet layer (30 of 40 layers).
    DeltaNet(DeltaNetLayerCache),
    /// QSA sparse full-attention layer (10 of 40 layers).
    Qsa {
        /// Attention K/V cache.
        kv: ChunkedKvCache,
        /// Indexer raw keys (`keys`) and pooled block keys (`values`).
        indexer: ChunkedKvCache,
    },
}

/// Complete 40-layer hybrid inference state for one Qwen4 generation session.
#[derive(Debug, Clone)]
pub struct HybridModelCache {
    /// One cache slot per decoder layer (`len == num_hidden_layers`).
    pub layers: Vec<LayerCache>,
    /// Total tokens processed so far.
    pub processed_tokens: i32,
}

impl HybridModelCache {
    /// Allocates a fresh empty cache matching `config`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Loader`] if `config` has an invalid layer type.
    pub fn new(config: &TextConfig) -> Result<Self> {
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            match config.layer_kind(i)? {
                LayerKind::LinearAttention => {
                    layers.push(LayerCache::DeltaNet(DeltaNetLayerCache::new()));
                }
                LayerKind::FullAttention => {
                    layers.push(LayerCache::Qsa {
                        kv: ChunkedKvCache::new(),
                        indexer: ChunkedKvCache::new(),
                    });
                }
            }
        }
        Ok(Self {
            layers,
            processed_tokens: 0,
        })
    }

    /// Forks the entire 40-layer hybrid state (30 DeltaNet + PLE + 10 QSA) into an independent
    /// branch with zero re-prefill.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            processed_tokens: self.processed_tokens,
        }
    }
}
