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

/// Pre-allocation block step for compact [`IndexerCache`] pooled block keys (`256 / 4 = 64`
/// blocks).
const INDEXER_BLOCK_STEP: i32 = 64;

/// Maximum trailing `raw_k` tokens retained by [`IndexerCache`] to support both incomplete
/// `compress_ratio`-token blocks (`< 4` tokens) and O(1) Lightning MTP speculative rollback
/// (`<= 16` tokens) without storing full 128K `raw_k` history.
const INDEXER_RECENT_RAW_KEEP: i32 = 32;

/// Computes `ceil(value.max(0) / divisor.max(1))` in `i32` without overflow or division by zero.
#[inline]
const fn ceil_div_i32_nonneg(value: i32, divisor: i32) -> i32 {
    if value <= 0 {
        return 0;
    }
    let d = if divisor <= 0 { 1 } else { divisor };
    (value - 1) / d + 1
}

/// Rounds `value.max(0)` up to the next multiple of `step.max(1)`, saturating at the largest
/// multiple of `step.max(1)` representable in `i32` so arithmetic never overflows.
#[inline]
const fn align_up_i32_saturating(value: i32, step: i32) -> i32 {
    if value <= 0 {
        return 0;
    }
    let s = if step <= 0 { 1 } else { step };
    let max_aligned = i32::MAX - (i32::MAX % s);
    let chunks = ceil_div_i32_nonneg(value, s);
    match chunks.checked_mul(s) {
        Some(aligned) => aligned,
        None => max_aligned,
    }
}

/// Chunk-allocated KV cache (`[B, H, capacity, D]`) with active length `offset` and optional
/// one-shot pre-allocation via [`ChunkedKvCache::reserve`] to eliminate O(S^2) reallocations
/// during 128K prefill.
#[derive(Debug, Clone)]
pub struct ChunkedKvCache {
    keys: Option<Array>,
    values: Option<Array>,
    offset: i32,
    reserved_capacity: i32,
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
            reserved_capacity: 0,
        }
    }

    /// Hints the minimum token capacity to allocate on the next grow, avoiding repeated
    /// `concatenate` reallocations during long-context (32K–128K) chunked prefill.
    pub fn reserve(&mut self, min_capacity: i32) {
        let aligned = align_up_i32_saturating(min_capacity, KV_CHUNK_STEP);
        if aligned > self.reserved_capacity {
            self.reserved_capacity = aligned;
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
        self.offset = new_offset.clamp(0, self.offset.max(0));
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

        let cur_cap = self
            .keys
            .as_ref()
            .map_or(0, |k_buf| *k_buf.shape().get(2).unwrap_or(&0));
        let required = prev + s;

        if required > cur_cap {
            // Grow either to the pre-reserved prefill capacity in ONE allocation, or double
            // smoothly (capped at +4096 step) during long decoding to keep O(S) total copy cost.
            let min_needed = required.max(self.reserved_capacity);
            let aligned_needed = align_up_i32_saturating(min_needed, KV_CHUNK_STEP);
            let target_cap = if cur_cap == 0 || aligned_needed > cur_cap {
                let exp_cap = if cur_cap > 0 {
                    cur_cap.saturating_add(cur_cap.clamp(KV_CHUNK_STEP, 4096))
                } else {
                    0
                };
                aligned_needed.max(exp_cap)
            } else {
                aligned_needed
            };

            if let (Some(old_k), Some(old_v)) = (&self.keys, &self.values) {
                let base_len = prev.min(cur_cap);
                let pad_len = (target_cap - base_len).max(KV_CHUNK_STEP);
                let k_pad = ops::zeros_dtype(&[b, h, pad_len, dk], new_keys.dtype())?;
                let v_pad = ops::zeros_dtype(&[b, h, pad_len, dv], new_values.dtype())?;
                let (k_base, v_base) = if base_len < cur_cap {
                    (
                        old_k.try_index((.., .., ..base_len, ..))?,
                        old_v.try_index((.., .., ..base_len, ..))?,
                    )
                } else {
                    (old_k.clone(), old_v.clone())
                };
                self.keys = Some(ops::concatenate(&[&k_base, &k_pad], 2)?);
                self.values = Some(ops::concatenate(&[&v_base, &v_pad], 2)?);
            } else {
                let k_pad = ops::zeros_dtype(&[b, h, target_cap, dk], new_keys.dtype())?;
                let v_pad = ops::zeros_dtype(&[b, h, target_cap, dv], new_values.dtype())?;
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
            reserved_capacity: self.reserved_capacity,
        }
    }
}

/// Compact QSA block-key indexer cache storing ONLY packed completed block keys
/// (`[B, block_cap, D]`, `n_blocks = offset / r`) plus a tiny `<= 32`-token raw-key tail buffer.
///
/// Compared to storing full-resolution raw + pooled keys per token:
/// - Cuts 128K indexer memory by **87.5%** (`738 MB -> 92 MB` across 10+1 QSA/MTP layers)
/// - Eliminates per-step CPU `block_idx` creation and GPU `take_axis` 8.4 MB/layer copies
/// - Supports exact O(1) rollback via [`IndexerCache::trim_to`] for Lightning MTP rejection.
#[derive(Debug, Clone)]
pub struct IndexerCache {
    /// Packed pooled+normed+RoPE'd block keys `[B, block_cap, D]` (`bf16`).
    block_keys: Option<Array>,
    /// Sliding ring tail of up to `INDEXER_RECENT_RAW_KEEP` recent raw keys `[B, len, D]`.
    recent_raw_k: Option<Array>,
    /// Token index corresponding to row 0 of `recent_raw_k`.
    recent_start: i32,
    /// Total token offset seen by this indexer (`== kv.offset()`).
    offset: i32,
    /// Number of completed `compress_ratio`-token blocks stored in `block_keys`.
    n_blocks: i32,
    /// Compression ratio `r` (4 for Qwen4-35B-A3B).
    compress_ratio: i32,
    /// Pre-reserved block capacity for zero-reallocation long prefill.
    reserved_blocks: i32,
    /// Set when `recent_raw_k` compacted during decode (`s < 32`) and awaits a single end-of-step
    /// batched `async_eval` so we never fragment Metal command buffers mid-forward.
    pending_tail_flush: bool,
}

impl Default for IndexerCache {
    fn default() -> Self {
        Self::new()
    }
}

impl IndexerCache {
    /// Creates an empty compact indexer cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            block_keys: None,
            recent_raw_k: None,
            recent_start: 0,
            offset: 0,
            n_blocks: 0,
            compress_ratio: 4,
            reserved_blocks: 0,
            pending_tail_flush: false,
        }
    }

    /// Hints the minimum token capacity to pre-reserve (`min_tokens / compress_ratio` blocks).
    pub fn reserve_tokens(&mut self, min_tokens: i32, compress_ratio: i32) {
        let r = compress_ratio.max(1);
        self.compress_ratio = r;
        let blocks = ceil_div_i32_nonneg(min_tokens, r);
        let aligned = align_up_i32_saturating(blocks, INDEXER_BLOCK_STEP);
        if aligned > self.reserved_blocks {
            self.reserved_blocks = aligned;
        }
    }

    /// Number of tokens processed so far.
    #[must_use]
    pub const fn offset(&self) -> i32 {
        self.offset
    }

    /// Number of completed compressed key blocks stored in `block_keys`.
    #[must_use]
    pub const fn n_blocks(&self) -> i32 {
        self.n_blocks
    }

    /// Rewinds the indexer cache to `new_offset` in O(1) (for Lightning MTP rollback).
    pub fn trim_to(&mut self, new_offset: i32) {
        let target = new_offset.clamp(0, self.offset.max(0));
        self.offset = target;
        self.n_blocks = target / self.compress_ratio.max(1);
        if let Some(ref raw) = self.recent_raw_k {
            let keep = target.saturating_sub(self.recent_start).max(0);
            let cur_len = *raw.shape().get(1).unwrap_or(&0);
            if keep == 0 {
                self.recent_raw_k = None;
                self.recent_start = target;
            } else if keep < cur_len
                && let Ok(sliced) = raw.try_index((.., ..keep, ..))
            {
                self.recent_raw_k = Some(sliced);
            }
        }
    }

    /// Appends `raw_k` (`[B, S, D]`), computes pooled block keys ONLY for newly completed
    /// `r`-token blocks via `build_blocks(pooled_raw: [B, new_blocks, D], prev_n_blocks)`,
    /// stores them contiguously in `block_keys`, and returns the contiguous active view
    /// `Some([B, n_blocks, D])` (or `None` if `n_blocks == 0`).
    ///
    /// # Errors
    ///
    /// Propagates MLX allocation, indexing, or `build_blocks` errors.
    pub fn update_and_fetch_blocks<F>(
        &mut self,
        raw_k: &Array,
        compress_ratio: i32,
        build_blocks: F,
    ) -> Result<Option<Array>>
    where
        F: FnOnce(&Array, i32) -> Result<Array>,
    {
        let r = compress_ratio.max(1);
        self.compress_ratio = r;
        let shape = raw_k.shape();
        let (b, s, d) = (
            *shape.first().unwrap_or(&1),
            *shape.get(1).unwrap_or(&1),
            *shape.get(2).unwrap_or(&1),
        );

        let prev_offset = self.offset;
        let prev_n_blocks = prev_offset / r;
        let rem_start = prev_n_blocks * r;
        let rem_len = prev_offset - rem_start;

        // Gather the 0..(r-1) incomplete raw keys from `recent_raw_k` and prepend to `raw_k`.
        let combined = if rem_len > 0
            && let Some(ref recent) = self.recent_raw_k
        {
            let slice_start = (rem_start - self.recent_start).max(0);
            let slice_end = slice_start + rem_len;
            let tail = recent.try_index((.., slice_start..slice_end, ..))?;
            ops::concatenate(&[&tail, raw_k], 1)?
        } else {
            raw_k.clone()
        };

        let comb_len = rem_len + s;
        let new_blocks = comb_len / r;

        if new_blocks > 0 {
            let complete_tokens = new_blocks * r;
            let complete_raw = if complete_tokens < comb_len {
                combined.try_index((.., ..complete_tokens, ..))?
            } else {
                combined.clone()
            };
            let pooled = complete_raw
                .reshape(&[b, new_blocks, r, d])?
                .as_dtype(mlx_rs::Dtype::Float32)?
                .mean_axis(2, false)?
                .as_dtype(raw_k.dtype())?;
            let block_out = build_blocks(&pooled, prev_n_blocks)?;

            let required_blocks = prev_n_blocks + new_blocks;
            let cur_cap = self
                .block_keys
                .as_ref()
                .map_or(0, |bk| *bk.shape().get(1).unwrap_or(&0));

            if required_blocks > cur_cap {
                let min_needed = required_blocks.max(self.reserved_blocks);
                let aligned_needed = align_up_i32_saturating(min_needed, INDEXER_BLOCK_STEP);
                let target_cap = if cur_cap > 0 {
                    let exp_cap = cur_cap.saturating_add(cur_cap.clamp(INDEXER_BLOCK_STEP, 1024));
                    aligned_needed.max(exp_cap)
                } else {
                    aligned_needed
                };

                if let Some(ref old_bk) = self.block_keys {
                    let base_len = prev_n_blocks.min(cur_cap);
                    let pad_len = (target_cap - base_len).max(INDEXER_BLOCK_STEP);
                    let pad = ops::zeros_dtype(&[b, pad_len, d], block_out.dtype())?;
                    let base = if base_len < cur_cap {
                        old_bk.try_index((.., ..base_len, ..))?
                    } else {
                        old_bk.clone()
                    };
                    self.block_keys = Some(ops::concatenate(&[&base, &pad], 1)?);
                } else {
                    self.block_keys =
                        Some(ops::zeros_dtype(&[b, target_cap, d], block_out.dtype())?);
                }
            }

            if let Some(ref mut bk) = self.block_keys {
                bk.index_mut((.., prev_n_blocks..required_blocks, ..), &block_out);
            }
            self.n_blocks = required_blocks;
        }

        // Maintain tiny recent raw-key ring buffer (32..63 tokens) for next incomplete tail & MTP
        // rollback.
        // - During prefill (`s >= INDEXER_RECENT_RAW_KEEP`), slice directly from `raw_k` and detach
        //   with `async_eval` so 128K multi-chunk prefill never pins full chunk tensors.
        // - During decode (`s < INDEXER_RECENT_RAW_KEEP`), NEVER call `async_eval` mid-forward
        //   (which previously shattered every 40-layer step into 10 tiny Metal command buffers and
        //   stalled `Graph` for ~12 ms!). Instead compact once every 32 tokens (`full_len >= 64`)
        //   and defer a single batched end-of-pass flush via `pending_tail_flush`.
        let new_offset = prev_offset + s;
        if s >= INDEXER_RECENT_RAW_KEEP {
            let tail_slice = raw_k
                .try_index((.., (s - INDEXER_RECENT_RAW_KEEP)..s, ..))?
                .contiguous()?;
            mlx_rs::transforms::async_eval([&tail_slice])?;
            self.recent_raw_k = Some(tail_slice);
            self.recent_start = new_offset - INDEXER_RECENT_RAW_KEEP;
            self.pending_tail_flush = false;
        } else {
            let full_recent = match &self.recent_raw_k {
                Some(prev_r) => ops::concatenate(&[prev_r, raw_k], 1)?,
                None => raw_k.clone(),
            };
            let full_len = *full_recent.shape().get(1).unwrap_or(&s);
            if full_len >= INDEXER_RECENT_RAW_KEEP * 2 {
                let drop_n = full_len - INDEXER_RECENT_RAW_KEEP;
                let tail_slice = full_recent
                    .try_index((.., drop_n..full_len, ..))?
                    .contiguous()?;
                self.recent_raw_k = Some(tail_slice);
                self.recent_start = new_offset - INDEXER_RECENT_RAW_KEEP;
                self.pending_tail_flush = true;
            } else {
                self.recent_raw_k = Some(full_recent);
                self.recent_start = new_offset - full_len;
            }
        }
        self.offset = new_offset;

        if self.n_blocks > 0
            && let Some(ref bk) = self.block_keys
        {
            Ok(Some(bk.try_index((.., ..self.n_blocks, ..))?))
        } else {
            Ok(None)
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
        /// Compact packed block-key indexer cache (87.5% smaller than raw token cache).
        indexer: IndexerCache,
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
    /// Pre-verify causal conv state `[1, conv_keep, conv_dim]`.
    pub prev_conv_state: Array,
    /// Raw fused projection (or `mixed_qkv`) `[1, verify_len, stride]` where cols `0..conv_dim`
    /// hold the verify round's `mixed_qkv`, avoiding eager `concat` on full acceptance.
    pub conv_qkv_src: Array,
    /// Width of `mixed_qkv` (`conv_dim`).
    pub conv_dim: i32,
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
        cache.processed_tokens = self.prev_processed.saturating_add(accepted);

        for (layer_cache, maybe_trace) in cache.layers.iter_mut().zip(self.layers) {
            let Some(trace) = maybe_trace else {
                continue;
            };
            match (layer_cache, trace) {
                (LayerCache::Qsa { kv, indexer }, LayerVerifyTrace::Qsa { prev_offset }) => {
                    let target = prev_offset.saturating_add(accepted);
                    kv.trim_to(target);
                    indexer.trim_to(target);
                }
                (LayerCache::DeltaNet(dn), LayerVerifyTrace::DeltaNet(t)) => {
                    // Exact Conv1d state reconstruction for `accepted` tokens (only runs on
                    // partial reject; zero concat cost on full accept).
                    let acc_qkv = t.conv_qkv_src.try_index((.., ..accepted, ..t.conv_dim))?;
                    let conv_cat = ops::concatenate(&[&t.prev_conv_state, &acc_qkv], 1)?;
                    let total_c = t.conv_keep.saturating_add(accepted);
                    dn.conv_state = Some(
                        conv_cat
                            .try_index((.., total_c.saturating_sub(t.conv_keep)..total_c, ..))?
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
                                .try_index((
                                    ..,
                                    accepted..accepted.saturating_add(ple.conv_keep),
                                    ..,
                                ))?
                                .contiguous()?,
                        );
                        dn.ple_ngram_tail = Some(
                            ple.ngram_history
                                .try_index((.., accepted..accepted.saturating_add(ple.ngram_keep)))?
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
                        indexer: IndexerCache::new(),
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

    /// Pre-reserves QSA KV and compact indexer capacities across all full-attention layers (and
    /// the synchronized MTP cache if present) so long-context (32K–128K) chunked prefill performs
    /// a single allocation instead of O(S^2) repeated `concatenate` copies.
    pub fn reserve(&mut self, total_tokens: usize, compress_ratio: i32) {
        let cap = i32::try_from(total_tokens).unwrap_or(i32::MAX);
        for layer in &mut self.layers {
            if let LayerCache::Qsa { kv, indexer } = layer {
                kv.reserve(cap);
                indexer.reserve_tokens(cap, compress_ratio);
            }
        }
        if let Some(LayerCache::Qsa { kv, indexer }) = self.mtp_cache.as_mut() {
            kv.reserve(cap);
            indexer.reserve_tokens(cap, compress_ratio);
        }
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

    /// Submits a single batched `async_eval` for any QSA indexer `recent_raw_k` tails that were
    /// compacted during this decode pass (fires at most once every 32 tokens, never mid-forward).
    ///
    /// # Errors
    ///
    /// Propagates MLX evaluation errors.
    pub fn flush_indexer_tails_async(&mut self) -> Result<()> {
        let mut to_flush: Vec<&Array> = Vec::new();
        for layer in &mut self.layers {
            if let LayerCache::Qsa { indexer, .. } = layer
                && indexer.pending_tail_flush
            {
                indexer.pending_tail_flush = false;
                if let Some(ref tail) = indexer.recent_raw_k {
                    to_flush.push(tail);
                }
                if let Some(ref bk) = indexer.block_keys {
                    to_flush.push(bk);
                }
            }
        }
        if !to_flush.is_empty() {
            mlx_rs::transforms::async_eval(to_flush)?;
        }
        Ok(())
    }

    /// Detaches any axis-0 zero-copy slice views stored in DeltaNet / PLE layer states into
    /// standalone `[1, ...]` allocations so persisting a batched request's cache into
    /// `PrefixCache` or `StatePool` never pins a `[B, ...]` batch backing buffer.
    pub fn detach_delta_views(&mut self) {
        let mut to_eval: Vec<&Array> = Vec::new();
        for layer in &self.layers {
            if let LayerCache::DeltaNet(dn) = layer {
                if let Some(ref a) = dn.conv_state {
                    to_eval.push(a);
                }
                if let Some(ref a) = dn.recurrent_state {
                    to_eval.push(a);
                }
                if let Some(ref a) = dn.ple_conv_state {
                    to_eval.push(a);
                }
                if let Some(ref a) = dn.ple_ngram_tail {
                    to_eval.push(a);
                }
            }
        }
        if !to_eval.is_empty() {
            let _ = mlx_rs::transforms::eval(to_eval);
        }
        for layer in &mut self.layers {
            if let LayerCache::DeltaNet(dn) = layer {
                if let Some(ref a) = dn.conv_state {
                    dn.conv_state = Some(a.deep_clone());
                }
                if let Some(ref a) = dn.recurrent_state {
                    dn.recurrent_state = Some(a.deep_clone());
                }
                if let Some(ref a) = dn.ple_conv_state {
                    dn.ple_conv_state = Some(a.deep_clone());
                }
                if let Some(ref a) = dn.ple_ngram_tail {
                    dn.ple_ngram_tail = Some(a.deep_clone());
                }
            }
        }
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
        ChunkedKvCache, DeltaNetLayerCache, DeltaNetVerifyTrace, HybridModelCache,
        INDEXER_BLOCK_STEP, IndexerCache, KV_CHUNK_STEP, LayerCache, LayerVerifyTrace,
        PleVerifyTrace, VerifyTrace,
    };

    #[test]
    fn test_should_saturate_without_overflow_in_chunked_kv_cache_reserve() {
        let max_kv_aligned = i32::MAX - (i32::MAX % KV_CHUNK_STEP);
        assert_eq!(max_kv_aligned, 2_147_483_392);

        let mut kv = ChunkedKvCache::new();
        kv.reserve(i32::MIN);
        assert_eq!(kv.reserved_capacity, 0);
        kv.reserve(-1);
        assert_eq!(kv.reserved_capacity, 0);
        kv.reserve(0);
        assert_eq!(kv.reserved_capacity, 0);

        kv.reserve(1);
        assert_eq!(kv.reserved_capacity, 256);
        kv.reserve(256);
        assert_eq!(kv.reserved_capacity, 256);
        kv.reserve(257);
        assert_eq!(kv.reserved_capacity, 512);

        kv.reserve(max_kv_aligned);
        assert_eq!(kv.reserved_capacity, max_kv_aligned);
        kv.reserve(2_147_483_646);
        assert_eq!(kv.reserved_capacity, max_kv_aligned);
        kv.reserve(i32::MAX);
        assert_eq!(kv.reserved_capacity, max_kv_aligned);
    }

    #[test]
    fn test_should_handle_zero_ratio_and_i32_max_in_indexer_cache_reserve_tokens() {
        let max_block_aligned = i32::MAX - (i32::MAX % INDEXER_BLOCK_STEP);
        assert_eq!(max_block_aligned, 2_147_483_584);

        let mut idx = IndexerCache::new();
        idx.reserve_tokens(i32::MIN, i32::MIN);
        assert_eq!(idx.reserved_blocks, 0);
        assert_eq!(idx.compress_ratio, 1);

        idx.reserve_tokens(-10, 0);
        assert_eq!(idx.reserved_blocks, 0);
        assert_eq!(idx.compress_ratio, 1);

        idx.reserve_tokens(1, i32::MAX);
        assert_eq!(idx.reserved_blocks, 64);
        assert_eq!(idx.compress_ratio, i32::MAX);

        let mut idx_normal = IndexerCache::new();
        idx_normal.reserve_tokens(30, 4);
        assert_eq!(idx_normal.reserved_blocks, 64);
        idx_normal.reserve_tokens(257, 4);
        assert_eq!(idx_normal.reserved_blocks, 128);
        idx_normal.reserve_tokens(i32::MAX, 4);
        assert_eq!(idx_normal.reserved_blocks, 536_870_912);

        let mut idx_one = IndexerCache::new();
        idx_one.reserve_tokens(i32::MAX, 1);
        assert_eq!(idx_one.reserved_blocks, max_block_aligned);

        let mut idx_zero_ratio = IndexerCache::new();
        idx_zero_ratio.reserve_tokens(i32::MAX, 0);
        assert_eq!(idx_zero_ratio.reserved_blocks, max_block_aligned);
        assert_eq!(idx_zero_ratio.compress_ratio, 1);

        let mut idx_neg_ratio = IndexerCache::new();
        idx_neg_ratio.reserve_tokens(i32::MAX, -4);
        assert_eq!(idx_neg_ratio.reserved_blocks, max_block_aligned);
        assert_eq!(idx_neg_ratio.compress_ratio, 1);
    }

    #[test]
    fn test_should_not_panic_on_negative_offset_or_zero_ratio_in_trim_to() {
        let mut kv = ChunkedKvCache::new();
        kv.offset = -5;
        kv.trim_to(10);
        assert_eq!(kv.offset(), 0);
        kv.offset = -5;
        kv.trim_to(-10);
        assert_eq!(kv.offset(), 0);

        let mut idx = IndexerCache::new();
        idx.offset = -8;
        idx.compress_ratio = 0;
        idx.trim_to(4);
        assert_eq!(idx.offset(), 0);
        assert_eq!(idx.n_blocks(), 0);

        idx.offset = 12;
        idx.compress_ratio = 0;
        idx.trim_to(8);
        assert_eq!(idx.offset(), 8);
        assert_eq!(idx.n_blocks(), 8);

        idx.offset = 12;
        idx.compress_ratio = -4;
        idx.trim_to(8);
        assert_eq!(idx.offset(), 8);
        assert_eq!(idx.n_blocks(), 8);
    }

    #[test]
    fn test_should_rollback_hybrid_state_exact_on_partial_accept() -> Result<()> {
        // 2-layer synthetic hybrid cache: Layer 0 = DeltaNet + PLE, Layer 1 = QSA.
        let mut cache = HybridModelCache {
            layers: vec![
                LayerCache::DeltaNet(DeltaNetLayerCache::new()),
                LayerCache::Qsa {
                    kv: ChunkedKvCache::new(),
                    indexer: IndexerCache::new(),
                },
            ],
            processed_tokens: 4,
            mtp_cache: None,
            mtp_pending_h: None,
        };

        // Populate pre-verify QSA offset = 4, then advance by verify_len = 5 -> offset 9.
        let k_pre = ops::zeros_dtype(&[1, 2, 4, 8], Dtype::Float32)?;
        let k_ver = ops::ones::<f32>(&[1, 2, 5, 8])?;
        let raw_pre = ops::zeros_dtype(&[1, 4, 8], Dtype::Float32)?;
        let raw_ver = ops::ones::<f32>(&[1, 5, 8])?;
        if let Some(LayerCache::Qsa { kv, indexer }) = cache.layers.get_mut(1) {
            kv.update_and_fetch(&k_pre, &k_pre)?;
            indexer.update_and_fetch_blocks(&raw_pre, 4, |p, _| Ok(p.clone()))?;
            kv.update_and_fetch(&k_ver, &k_ver)?;
            indexer.update_and_fetch_blocks(&raw_ver, 4, |p, _| Ok(p.clone()))?;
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
        let prev_conv_state = ops::arange::<i32, i32>(0, conv_keep, 1)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, conv_keep, 1])?;
        let conv_qkv_src = ops::arange::<i32, i32>(conv_keep, conv_keep + s, 1)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1, s, 1])?;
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
                prev_conv_state,
                conv_qkv_src,
                conv_dim: 1,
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

    #[test]
    fn test_should_match_reference_sliding_window_rope_in_compact_indexer_cache() -> Result<()> {
        use mlx_rs::{fast, ops::indexing::TryIndexOp};

        let r = 4_i32;
        let total = 30_i32;
        let d = 64_i32;
        let rotary_dim = 32_i32;
        let rope_theta = 10_000_000.0_f32;

        let raw_full =
            random::normal::<f32>(&[1, total, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;

        // Ground truth: sliding window of size 4 over `raw_full`, evaluated at positions
        // 3, 7, 11, ..., 4*b + 3 with RoPE offset `4*b`.
        let n_blocks = total / r;
        let ref_pooled = raw_full
            .try_index((.., ..(n_blocks * r), ..))?
            .reshape(&[1, n_blocks, r, d])?
            .as_dtype(Dtype::Float32)?
            .mean_axis(2, false)?
            .as_dtype(Dtype::Bfloat16)?;
        let mut ref_rows = Vec::with_capacity(usize::try_from(n_blocks).unwrap_or(0));
        for b in 0..n_blocks {
            let row = ref_pooled.try_index((.., b..(b + 1), ..))?;
            let roped = fast::rope(&row, rotary_dim, false, rope_theta, 1.0, b * r, None)?;
            ref_rows.push(roped);
        }
        let ref_refs: Vec<&Array> = ref_rows.iter().collect();
        let ref_blocks = ops::concatenate(&ref_refs, 1)?;

        // Compact IndexerCache fed via irregular chunks [7, 13, 5, 1, 1, 3] + MTP rollback test!
        let mut idx_cache = IndexerCache::new();
        idx_cache.reserve_tokens(total, r);
        let chunks = [7_i32, 13, 5, 1, 1, 3];
        let mut pos = 0_i32;
        let mut out_blocks = None;
        for c in chunks {
            let slice = raw_full.try_index((.., pos..(pos + c), ..))?;
            out_blocks = idx_cache.update_and_fetch_blocks(&slice, r, |pooled, prev_b| {
                Ok(fast::rope(
                    pooled, rotary_dim, false, rope_theta, r as f32, prev_b, None,
                )?)
            })?;
            pos += c;
        }
        let actual_blocks = out_blocks.ok_or_else(|| anyhow::anyhow!("missing block keys"))?;
        assert_eq!(idx_cache.offset(), total);
        assert_eq!(idx_cache.n_blocks(), n_blocks);

        let max_err = ops::abs(
            &actual_blocks
                .as_dtype(Dtype::Float32)?
                .subtract(&ref_blocks.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&max_err])?;
        assert!(
            max_err.item_exact::<f32>() < 1e-3,
            "compact IndexerCache RoPE mismatch: {}",
            max_err.item_exact::<f32>()
        );

        // Verify MTP rollback + replay from offset 26 back to 30 stays identical!
        idx_cache.trim_to(26);
        assert_eq!(idx_cache.offset(), 26);
        assert_eq!(idx_cache.n_blocks(), 6);
        let replay = raw_full.try_index((.., 26..30, ..))?;
        let replayed = idx_cache
            .update_and_fetch_blocks(&replay, r, |pooled, prev_b| {
                Ok(fast::rope(
                    pooled, rotary_dim, false, rope_theta, r as f32, prev_b, None,
                )?)
            })?
            .ok_or_else(|| anyhow::anyhow!("missing replayed block keys"))?;
        let replay_err = ops::abs(
            &replayed
                .as_dtype(Dtype::Float32)?
                .subtract(&ref_blocks.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&replay_err])?;
        assert!(
            replay_err.item_exact::<f32>() < 1e-3,
            "replayed IndexerCache RoPE mismatch: {}",
            replay_err.item_exact::<f32>()
        );
        Ok(())
    }

    #[test]
    fn test_should_keep_chunked_kv_prefill_memory_bounded() -> Result<()> {
        use mlx_rs::ops::indexing::TryIndexOp;

        let _ = mlx_rs::memory::set_cache_limit(256 << 20);
        let _ = mlx_rs::memory::clear_cache();
        let _ = mlx_rs::memory::reset_peak_memory();

        let total = 32_768_i32;
        let chunk = 512_i32;
        let n_layers = 10_usize;
        let mut caches: Vec<ChunkedKvCache> = (0..n_layers)
            .map(|_| {
                let mut c = ChunkedKvCache::new();
                c.reserve(total);
                c
            })
            .collect();

        let k_new = ops::zeros_dtype(&[1, 2, chunk, 256], Dtype::Bfloat16)?;
        let v_new = ops::zeros_dtype(&[1, 2, chunk, 256], Dtype::Bfloat16)?;
        transforms::eval([&k_new, &v_new])?;

        for step in 0..(total / chunk) {
            let mut outs = Vec::with_capacity(n_layers);
            for c in &mut caches {
                let (kv_k, kv_v) = c.update_and_fetch(&k_new, &v_new)?;
                outs.push(kv_k.try_index((0, 0, step * chunk, 0))?);
                outs.push(kv_v.try_index((0, 0, step * chunk, 0))?);
            }
            let refs: Vec<&Array> = outs.iter().collect();
            transforms::eval(refs)?;
        }

        let active_mb = mlx_rs::memory::active_memory()? as f64 / (1024.0 * 1024.0);
        let peak_mb = mlx_rs::memory::peak_memory()? as f64 / (1024.0 * 1024.0);
        eprintln!(
            "10-layer 32K ChunkedKvCache prefill: active={active_mb:.1} MB, peak={peak_mb:.1} MB \
             (expected ~640 MB)"
        );
        // 10 layers * 2 (K+V) * 2 heads * 32768 * 256 * 2 B = 640 MB exact!
        assert!(
            peak_mb < 1600.0,
            "unexpected KV memory blowup: active={active_mb:.1} MB peak={peak_mb:.1} MB"
        );
        Ok(())
    }
}
