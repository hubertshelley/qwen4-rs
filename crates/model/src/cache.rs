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

    /// Rewinds the active cache length to `new_offset` in O(1) without copying buffers
    /// (used for Lightning MTP speculative rejection rollback).
    pub fn trim_to(&mut self, new_offset: i32) {
        self.offset = new_offset.clamp(0, self.offset);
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

/// Per-layer lightweight rollback trace captured only during speculative verify passes.
///
/// Zero full recurrent-state copies are stored for every verify step: on full acceptance
/// (`accepted == verify_len`) rollback is a no-op; on partial rejection (`accepted < verify_len`),
/// QSA caches rewind in O(1) and DeltaNet replays only the `accepted` steps from `prev_state`
/// over the already-computed tiny `(q, k, v, g, beta)` tensors.
#[derive(Debug)]
pub struct DeltaNetVerifyTrace {
    /// Pre-verify recurrent state `[1, Hv, Dv, Dk]`.
    pub prev_state: Array,
    /// Full conv input `[1, keep + verify_len, conv_dim]` so `conv_state` slices in O(1).
    pub conv_input: Array,
    /// Causal conv state length (`conv_kernel_size - 1`).
    pub conv_keep: i32,
    /// Normalized `q` `[1, verify_len, Hk, Dk]`.
    pub q: Array,
    /// Normalized `k` `[1, verify_len, Hk, Dk]`.
    pub k: Array,
    /// Value tensor `v` `[1, verify_len, Hv, Dv]`.
    pub v: Array,
    /// Float32 decay `g` `[1, verify_len, Hv]`.
    pub g: Array,
    /// Float32 step size `beta` `[1, verify_len, Hv]`.
    pub beta: Array,
    /// Optional PLE rollback buffers (Layer 2 only).
    pub ple: Option<PleVerifyTrace>,
}

/// O(1) slice rollback buffers for the Layer 2 PLE block during speculative verify.
#[derive(Debug)]
pub struct PleVerifyTrace {
    /// Full PLE dilated short-conv input `[1, keep + verify_len, hc * d]`.
    pub conv_full: Array,
    /// Short-conv state length (`(k - 1) * dilation`).
    pub conv_keep: i32,
    /// Full PLE n-gram token history `[1, prev_len + verify_len]`.
    pub ngram_history: Array,
    /// N-gram tail length (`ngram_size - 1`).
    pub ngram_keep: i32,
}

/// Layer-indexed rollback trace captured during a single speculative verify pass.
#[derive(Debug)]
pub enum LayerVerifyTrace {
    /// Gated DeltaNet (+ optional PLE) trace.
    DeltaNet(Box<DeltaNetVerifyTrace>),
    /// QSA pre-verify KV/indexer offset (O(1) rewind).
    Qsa {
        /// KV/indexer offset immediately before verify.
        prev_offset: i32,
    },
}

/// Rollback handle for one Lightning MTP speculative verify pass across all 40 layers.
#[derive(Debug)]
pub struct VerifyTrace {
    /// Pre-verify total processed token count.
    pub prev_processed: i32,
    /// Number of verify tokens fed into the main model (`K + 1`).
    pub verify_len: i32,
    /// Per-layer rollback metadata (`len == num_hidden_layers`).
    pub layers: Vec<Option<LayerVerifyTrace>>,
}

impl VerifyTrace {
    /// Creates an empty trace container sized for `num_layers`.
    #[must_use]
    pub fn new(num_layers: usize, prev_processed: i32, verify_len: i32) -> Self {
        Self {
            prev_processed,
            verify_len,
            layers: (0..num_layers).map(|_| None).collect(),
        }
    }

    /// Commits exact state for `accepted` tokens (`1 <= accepted <= verify_len`) into `cache`.
    ///
    /// When `accepted == verify_len`, returns immediately with zero extra GPU work.
    ///
    /// # Errors
    ///
    /// Propagates MLX or `gated_delta_step` kernel errors during partial rollback replay.
    pub fn commit_accepted(self, cache: &mut HybridModelCache, accepted: i32) -> Result<()> {
        if accepted >= self.verify_len {
            return Ok(());
        }
        cache.processed_tokens = self.prev_processed + accepted;

        for (layer_cache, maybe_trace) in cache.layers.iter_mut().zip(self.layers) {
            let Some(trace) = maybe_trace else {
                continue;
            };
            match (layer_cache, trace) {
                (LayerCache::Qsa { kv, indexer }, LayerVerifyTrace::Qsa { prev_offset }) => {
                    let target = prev_offset + accepted;
                    kv.trim_to(target);
                    indexer.trim_to(target);
                }
                (LayerCache::DeltaNet(dn), LayerVerifyTrace::DeltaNet(t)) => {
                    // Exact O(1) Conv1d state slice for `accepted` tokens.
                    dn.conv_state = Some(
                        t.conv_input
                            .try_index((.., accepted..(accepted + t.conv_keep), ..))?
                            .contiguous()?,
                    );
                    // Replay only the `accepted` steps from `prev_state` using packed Metal kernel.
                    let q_acc = t.q.try_index((.., ..accepted, .., ..))?;
                    let k_acc = t.k.try_index((.., ..accepted, .., ..))?;
                    let v_acc = t.v.try_index((.., ..accepted, .., ..))?;
                    let g_acc = t.g.try_index((.., ..accepted, ..))?;
                    let beta_acc = t.beta.try_index((.., ..accepted, ..))?;
                    let (_, state_exact) = qwen4_rs_kernels::gated_delta_step(
                        &q_acc,
                        &k_acc,
                        &v_acc,
                        &g_acc,
                        &beta_acc,
                        &t.prev_state,
                        None,
                    )?;
                    dn.recurrent_state = Some(state_exact);

                    // Exact O(1) PLE rollback slice (Layer 2 only).
                    if let Some(ple) = t.ple {
                        dn.ple_conv_state = Some(
                            ple.conv_full
                                .try_index((.., accepted..(accepted + ple.conv_keep), ..))?
                                .contiguous()?,
                        );
                        dn.ple_ngram_tail = Some(
                            ple.ngram_history
                                .try_index((.., accepted..(accepted + ple.ngram_keep)))?
                                .contiguous()?,
                        );
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Complete 40-layer hybrid inference state (plus optional synchronized 1-layer Lightning MTP
/// state) for one Qwen4 generation session.
#[derive(Debug, Clone)]
pub struct HybridModelCache {
    /// One cache slot per decoder layer (`len == num_hidden_layers`).
    pub layers: Vec<LayerCache>,
    /// Total tokens processed so far by the 40-layer main decoder.
    pub processed_tokens: i32,
    /// Optional synchronized 1-layer Lightning MTP QSA cache (`offset == processed_tokens - 1`
    /// whenever `mtp_pending_h` is `Some`), enabling zero-prefill MTP across `/v1/state/fork`
    /// and multi-turn automatic prefix caching.
    pub mtp_cache: Option<LayerCache>,
    /// Pending final 4-stream hidden state `[1, 1, hc*d]` (~16 KB) from token `processed_tokens -
    /// 1`, awaiting the next token ID (`tok_{processed_tokens}`) to prime `mtp_cache`.
    pub mtp_pending_h: Option<Array>,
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
            mtp_cache: None,
            mtp_pending_h: None,
        })
    }

    /// Returns `true` when this cache can seamlessly enter or resume Lightning MTP without
    /// re-prefilling (either brand-new or its embedded `mtp_cache` is aligned with
    /// `processed_tokens - 1`).
    #[must_use]
    pub fn is_mtp_aligned(&self) -> bool {
        if self.processed_tokens == 0 {
            return true;
        }
        if self.mtp_pending_h.is_none() {
            return false;
        }
        matches!(
            &self.mtp_cache,
            Some(LayerCache::Qsa { kv, .. }) if kv.offset() == self.processed_tokens - 1
        )
    }

    /// Invalidates the synchronized MTP sidecar (called when a non-MTP path advances the main
    /// cache without priming `mtp_cache`).
    pub fn clear_mtp_state(&mut self) {
        self.mtp_cache = None;
        self.mtp_pending_h = None;
    }

    /// Forks the entire 40-layer hybrid state (30 DeltaNet + PLE + 10 QSA + synchronized 1-layer
    /// MTP state) into an independent branch with zero re-prefill.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            processed_tokens: self.processed_tokens,
            mtp_cache: self.mtp_cache.clone(),
            mtp_pending_h: self.mtp_pending_h.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{Array, Dtype, ops, random, transforms};

    use super::{
        ChunkedKvCache, DeltaNetLayerCache, DeltaNetVerifyTrace, HybridModelCache, LayerCache,
        LayerVerifyTrace, PleVerifyTrace, VerifyTrace,
    };

    #[test]
    fn test_should_rollback_hybrid_state_exact_on_partial_accept() -> Result<()> {
        // 2-layer synthetic hybrid cache: Layer 0 = DeltaNet + PLE, Layer 1 = QSA.
        let mut cache = HybridModelCache {
            layers: vec![
                LayerCache::DeltaNet(DeltaNetLayerCache::new()),
                LayerCache::Qsa {
                    kv: ChunkedKvCache::new(),
                    indexer: ChunkedKvCache::new(),
                },
            ],
            processed_tokens: 4,
            mtp_cache: None,
            mtp_pending_h: None,
        };

        // Populate pre-verify QSA offset = 4, then advance by verify_len = 5 -> offset 9.
        let k_pre = ops::zeros_dtype(&[1, 2, 4, 8], Dtype::Float32)?;
        let k_ver = ops::ones::<f32>(&[1, 2, 5, 8])?;
        if let Some(LayerCache::Qsa { kv, indexer }) = cache.layers.get_mut(1) {
            kv.update_and_fetch(&k_pre, &k_pre)?;
            indexer.update_and_fetch(&k_pre, &k_pre)?;
            kv.update_and_fetch(&k_ver, &k_ver)?;
            indexer.update_and_fetch(&k_ver, &k_ver)?;
        }

        // Synthetic DeltaNet inputs for verify_len = 5 (`Dk=128, Dv=128, Hk=2, Hv=4`).
        let (b, s, hk, hv, dk, dv) = (1, 5, 2, 4, 128, 128);
        let prev_state = random::normal::<f32>(&[b, hv, dv, dk], None, None, None)?
            .multiply(Array::from_f32(0.05))?;
        let q = random::normal::<f32>(&[b, s, hk, dk], None, None, None)?
            .multiply(Array::from_f32(0.05))?
            .as_dtype(Dtype::Bfloat16)?;
        let k = random::normal::<f32>(&[b, s, hk, dk], None, None, None)?
            .multiply(Array::from_f32(0.05))?
            .as_dtype(Dtype::Bfloat16)?;
        let v = random::normal::<f32>(&[b, s, hv, dv], None, None, None)?
            .multiply(Array::from_f32(0.05))?
            .as_dtype(Dtype::Bfloat16)?;
        let g = ops::full::<f32>(&[b, s, hv], Array::from_f32(-0.1))?;
        let beta = ops::full::<f32>(&[b, s, hv], Array::from_f32(0.25))?;

        let (_, state_full) =
            qwen4_rs_kernels::gated_delta_step(&q, &k, &v, &g, &beta, &prev_state, None)?;

        let conv_keep = 3_i32;
        let conv_input = ops::arange::<i32, i32>(0, conv_keep + s, 1)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, conv_keep + s, 1])?;
        let ple_conv_keep = 9_i32;
        let ple_conv_full = ops::arange::<i32, i32>(0, ple_conv_keep + s, 1)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, ple_conv_keep + s, 1])?;
        let ngram_keep = 2_i32;
        let ngram_history =
            ops::arange::<i32, i32>(10, 10 + ngram_keep + s, 1)?.reshape(&[1, ngram_keep + s])?;

        if let Some(LayerCache::DeltaNet(dn)) = cache.layers.get_mut(0) {
            dn.recurrent_state = Some(state_full);
        }
        cache.processed_tokens = 9;

        let mut trace = VerifyTrace::new(2, 4, s);
        if let Some(slot) = trace.layers.get_mut(0) {
            *slot = Some(LayerVerifyTrace::DeltaNet(Box::new(DeltaNetVerifyTrace {
                prev_state: prev_state.clone(),
                conv_input,
                conv_keep,
                q: q.clone(),
                k: k.clone(),
                v: v.clone(),
                g: g.clone(),
                beta: beta.clone(),
                ple: Some(PleVerifyTrace {
                    conv_full: ple_conv_full,
                    conv_keep: ple_conv_keep,
                    ngram_history,
                    ngram_keep,
                }),
            })));
        }
        if let Some(slot) = trace.layers.get_mut(1) {
            *slot = Some(LayerVerifyTrace::Qsa { prev_offset: 4 });
        }

        // Partial accept: 3 of 5 tokens accepted.
        let accepted = 3_i32;
        trace.commit_accepted(&mut cache, accepted)?;

        assert_eq!(cache.processed_tokens, 7);
        if let Some(LayerCache::Qsa { kv, indexer }) = cache.layers.get(1) {
            assert_eq!(kv.offset(), 7);
            assert_eq!(indexer.offset(), 7);
        } else {
            anyhow::bail!("expected Qsa layer at index 1");
        }

        // Ground-truth DeltaNet state after exactly 3 steps.
        use mlx_rs::ops::indexing::TryIndexOp;
        let (_, expected_state) = qwen4_rs_kernels::gated_delta_step(
            &q.try_index((.., ..accepted, .., ..))?,
            &k.try_index((.., ..accepted, .., ..))?,
            &v.try_index((.., ..accepted, .., ..))?,
            &g.try_index((.., ..accepted, ..))?,
            &beta.try_index((.., ..accepted, ..))?,
            &prev_state,
            None,
        )?;

        if let Some(LayerCache::DeltaNet(dn)) = cache.layers.first() {
            let actual_state = dn
                .recurrent_state
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rolled-back recurrent_state"))?;
            let max_err = ops::abs(&actual_state.subtract(&expected_state)?)?.max(false)?;
            let conv_first = dn
                .conv_state
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing conv_state"))?
                .try_index((0, 0, 0))?;
            let ple_conv_first = dn
                .ple_conv_state
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing ple_conv_state"))?
                .try_index((0, 0, 0))?;
            let ngram_first = dn
                .ple_ngram_tail
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing ple_ngram_tail"))?
                .try_index((0, 0))?;
            transforms::eval([&max_err, &conv_first, &ple_conv_first, &ngram_first])?;

            assert_eq!(max_err.item_exact::<f32>(), 0.0);
            assert_eq!(conv_first.item_exact::<f32>(), 3.0);
            assert_eq!(ple_conv_first.item_exact::<f32>(), 3.0);
            assert_eq!(ngram_first.item_exact::<i32>(), 13);
        } else {
            anyhow::bail!("expected DeltaNet layer at index 0");
        }
        Ok(())
    }
}
