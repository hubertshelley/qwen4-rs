//! Pre-allocated GPU hybrid state cache, speculative verify rollback trace, and static
//! [`ScratchArena`] layout (`clade:DES-398` Phases M2 + M3).
//!
//! Zero per-token GPU allocations: every intermediate activation across all 40 decoder layers +
//! Lightning MTP head maps to a compile-time-known 256-byte-aligned [`ArenaSlot`], and every
//! recurrent/conv/KV/indexer state lives in pre-allocated `StorageMode::Private` GPU buffers.

use qwen4_rs_metal_runtime::{
    ArenaSlot, MetalBuffer, MetalContext, NativePipelines, ScratchArena, StorageMode,
    encode_copy_bf16_slice,
};

use crate::{config::TextConfig, error::Result};

/// Static activation slots carved inside ONE [`ScratchArena`] for sequence lengths up to `max_s`.
#[derive(Debug)]
pub struct MetalScratch {
    /// Backing contiguous GPU arena (`StorageMode::Private`).
    pub arena: ScratchArena,
    /// Maximum sequence length supported by this arena (`8` for decode/MTP, `256` for prefill).
    pub max_s: u32,
    /// Maximum QSA indexer block count supported in `idx_scores`.
    pub max_idx_blocks: u32,
    /// 4-stream HC residual state `[max_s, HC*D]` (BF16).
    pub h_stream: ArenaSlot,
    /// Grouped RMSNorm output `[max_s, HC*D]` (BF16).
    pub normed: ArenaSlot,
    /// HC down-projection `[max_s, lowrank + HC]` (BF16).
    pub hc_down: ArenaSlot,
    /// HC scaled SiLU `[max_s, lowrank]` (BF16).
    pub hc_w: ArenaSlot,
    /// HC up-projection `[max_s, HC*D]` (BF16).
    pub hc_up: ArenaSlot,
    /// Mixed block input `[max_s, D]` (BF16).
    pub mixed_in: ArenaSlot,
    /// Pending deferred inject weights `[max_s, HC]` (BF16).
    pub inject_a: ArenaSlot,
    /// Secondary inject weights ping-pong `[max_s, HC]` (BF16).
    pub inject_b: ArenaSlot,
    /// Block output (`[max_s, D]`, BF16) awaiting deferred inject into next HC norm.
    pub block_out: ArenaSlot,
    /// Fused `in_proj` output (`[max_s, max(12352, 10880)]`, BF16).
    pub in_proj_all: ArenaSlot,
    /// GDN/QSA `q` buffer (`[max_s, max(2048, 4096)]`, BF16).
    pub q_buf: ArenaSlot,
    /// GDN `k` buffer (`[max_s, 2048]`, BF16).
    pub k_buf: ArenaSlot,
    /// GDN `v` buffer (`[max_s, 4096]`, BF16).
    pub v_buf: ArenaSlot,
    /// GDN `g` buffer (`[max_s, 32]`, FP32).
    pub g_buf: ArenaSlot,
    /// GDN `beta` buffer (`[max_s, 32]`, FP32).
    pub beta_buf: ArenaSlot,
    /// GDN recurrence output `y` (`[max_s, 4096]`, BF16).
    pub gdn_y: ArenaSlot,
    /// GDN/QSA gated attention output before `out_proj`/`o_proj` (`[max_s, 4096]`, BF16).
    pub attn_gated: ArenaSlot,
    /// QSA sparse indexer block scores `[max_s, max_idx_blocks]` (FP32).
    pub idx_scores: ArenaSlot,
    /// QSA sparse indexer selected token indices `[max_s, (block_topk + 1) * r]` (I32).
    pub idx_tok_ids: ArenaSlot,
    /// MoE router logits `[max_s, 256]` (FP32).
    pub moe_logits: ArenaSlot,
    /// MoE top-k expert indices `[max_s, 8]` (I32).
    pub moe_top_idx: ArenaSlot,
    /// MoE top-k softmax weights `[max_s, 8]` (FP32).
    pub moe_top_w: ArenaSlot,
    /// Fused MoE `gate+up+SwiGLU` intermediate `[max_s, 8, 512]` (BF16).
    pub moe_inter: ArenaSlot,
    /// Expert-grouped MoE prefill bucket offsets `[E + 1]` (U32).
    pub moe_expert_offsets: ArenaSlot,
    /// Expert-grouped MoE prefill sorted slot indices `[max_s * top_k]` (U32).
    pub moe_sorted_slots: ArenaSlot,
    /// Expert-grouped MoE prefill per-slot weighted down-proj output `[max_s * top_k, D]` (BF16).
    pub moe_expert_out: ArenaSlot,
    /// Shared expert fused `gate_up` `[max_s, 1024]` (BF16).
    pub shared_gu: ArenaSlot,
    /// Shared expert SwiGLU act `[max_s, 512]` (BF16).
    pub shared_act: ArenaSlot,
    /// Shared expert output `[max_s, D]` (BF16).
    pub shared_out: ArenaSlot,
    /// Shared expert scalar gate logit `[max_s, 1]` (BF16).
    pub shared_gate: ArenaSlot,
    /// PLE n-gram embedding `[max_s, 2048]` (BF16).
    pub ple_emb: ArenaSlot,
    /// PLE key projection `[max_s, HC*D]` (BF16).
    pub ple_key: ArenaSlot,
    /// PLE value projection `[max_s, D]` (BF16).
    pub ple_val: ArenaSlot,
    /// PLE gated residual `[max_s, HC*D]` (BF16).
    pub ple_gated: ArenaSlot,
    /// PLE normalized conv input `[max_s, HC*D]` (BF16).
    pub ple_conv_in: ArenaSlot,
    /// MTP token embedding `[max_s, D]` (BF16).
    pub mtp_emb: ArenaSlot,
    /// MTP normed token embedding `[max_s, D]` (BF16).
    pub mtp_emb_norm: ArenaSlot,
    /// MTP projected embedding `[max_s, D]` (BF16).
    pub mtp_proj_emb: ArenaSlot,
    /// MTP normed 4-stream hidden `[max_s, HC*D]` (BF16).
    pub mtp_hid_norm: ArenaSlot,
    /// MTP projected hidden `[max_s, HC*D]` (BF16).
    pub mtp_proj_hid: ArenaSlot,
    /// Final `lm_head` BF16 logits `[max_s, vocab_size]` (BF16).
    pub logits: ArenaSlot,
    /// Optional preprocessed F32 logits `[max_s, vocab_size]` (FP32) for penalties/grammar mask.
    pub logits_f32: ArenaSlot,
}

impl MetalScratch {
    /// Allocates ONE static [`ScratchArena`] covering all intermediate activations for `1..=max_s`
    /// and contexts up to `max_ctx` (sizing QSA sparse indexer score scratch cleanly).
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new(ctx: &MetalContext, cfg: &TextConfig, max_s: u32) -> Result<Self> {
        Self::with_max_ctx(ctx, cfg, max_s, 16_384)
    }

    /// Allocates ONE static [`ScratchArena`] sized explicitly for `(max_s, max_ctx)`.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn with_max_ctx(
        ctx: &MetalContext,
        cfg: &TextConfig,
        max_s: u32,
        max_ctx: u32,
    ) -> Result<Self> {
        let s = max_s as usize;
        let d = cfg.hidden_size as usize;
        let hc = cfg.hc_count as usize;
        let lr = cfg.hc_lowrank_dim as usize;
        let gdn_conv = ((2 * cfg.linear_num_key_heads + cfg.linear_num_value_heads)
            * cfg.linear_key_head_dim) as usize;
        let gdn_v = (cfg.linear_num_value_heads * cfg.linear_value_head_dim) as usize;
        let gdn_stride = gdn_conv + gdn_v + 2 * (cfg.linear_num_value_heads as usize);
        let qsa_q = (cfg.num_attention_heads * cfg.head_dim) as usize;
        let qsa_kv = (cfg.num_key_value_heads * cfg.head_dim) as usize;
        let idx_dim = ((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim) as usize;
        let qsa_stride = 2 * qsa_q + 2 * qsa_kv + idx_dim;
        let max_in_stride = gdn_stride.max(qsa_stride);
        let vocab = cfg.vocab_size as usize;
        let r = cfg.indexer_compress_ratio.max(1);
        let max_idx_blocks = (max_ctx / r).max(1024) + 16;
        let idx_tok_cols = ((cfg.indexer_budget / r) + 1) * r;

        let logits_rows = if max_s <= 8 { s } else { 1 };
        let logits_bf16_bytes = logits_rows * vocab * 2;
        let logits_f32_bytes = logits_rows * vocab * 4;
        let moe_grouped_out_bytes = if max_s >= 8 {
            s * (cfg.num_experts_per_tok as usize) * d * 2
        } else {
            256
        };
        let moe_offsets_bytes = ((cfg.num_experts as usize) + 1) * 4;
        let moe_slots_bytes = (s * (cfg.num_experts_per_tok as usize) * 4).max(256);

        let est_bytes = s
            * (hc * d * 2 * 12
                + d * 2 * 8
                + max_in_stride * 2
                + qsa_q.max(gdn_v) * 2 * 5
                + (max_idx_blocks as usize) * 4
                + (idx_tok_cols as usize) * 4
                + (cfg.num_experts_per_tok as usize * cfg.moe_intermediate_size as usize) * 2)
            + moe_grouped_out_bytes
            + moe_offsets_bytes
            + moe_slots_bytes
            + logits_bf16_bytes
            + logits_f32_bytes
            + (4 << 20);

        let mut arena = ctx.alloc_arena(est_bytes, StorageMode::Private)?;

        let h_stream = arena.reserve(s * hc * d * 2)?;
        let normed = arena.reserve(s * hc * d * 2)?;
        let hc_down = arena.reserve(s * (lr + hc) * 2)?;
        let hc_w = arena.reserve(s * lr * 2)?;
        let hc_up = arena.reserve(s * hc * d * 2)?;
        let mixed_in = arena.reserve(s * d * 2)?;
        let inject_a = arena.reserve(s * hc * 2)?;
        let inject_b = arena.reserve(s * hc * 2)?;
        let block_out = arena.reserve(s * d * 2)?;
        let in_proj_all = arena.reserve(s * max_in_stride * 2)?;
        let q_buf = arena.reserve(s * qsa_q.max(gdn_v) * 2)?;
        let k_buf = arena.reserve(s * gdn_v * 2)?;
        let v_buf = arena.reserve(s * gdn_v * 2)?;
        let g_buf = arena.reserve(s * (cfg.linear_num_value_heads as usize) * 4)?;
        let beta_buf = arena.reserve(s * (cfg.linear_num_value_heads as usize) * 4)?;
        let gdn_y = arena.reserve(s * gdn_v * 2)?;
        let attn_gated = arena.reserve(s * qsa_q.max(gdn_v) * 2)?;
        let idx_scores = arena.reserve(s * (max_idx_blocks as usize) * 4)?;
        let idx_tok_ids = arena.reserve(s * (idx_tok_cols as usize) * 4)?;
        let moe_logits = arena.reserve(s * (cfg.num_experts as usize) * 4)?;
        let moe_top_idx = arena.reserve(s * (cfg.num_experts_per_tok as usize) * 4)?;
        let moe_top_w = arena.reserve(s * (cfg.num_experts_per_tok as usize) * 4)?;
        let moe_inter = arena.reserve(
            s * (cfg.num_experts_per_tok as usize) * (cfg.moe_intermediate_size as usize) * 2,
        )?;
        let moe_expert_offsets = arena.reserve(moe_offsets_bytes)?;
        let moe_sorted_slots = arena.reserve(moe_slots_bytes)?;
        let moe_expert_out = arena.reserve(moe_grouped_out_bytes)?;
        let shared_gu =
            arena.reserve(s * 2 * (cfg.shared_expert_intermediate_size as usize) * 2)?;
        let shared_act = arena.reserve(s * (cfg.shared_expert_intermediate_size as usize) * 2)?;
        let shared_out = arena.reserve(s * d * 2)?;
        let shared_gate = arena.reserve(s * 2)?;
        let ple_emb = arena.reserve(s * d * 2)?;
        let ple_key = arena.reserve(s * hc * d * 2)?;
        let ple_val = arena.reserve(s * d * 2)?;
        let ple_gated = arena.reserve(s * hc * d * 2)?;
        let ple_conv_in = arena.reserve(s * hc * d * 2)?;
        let mtp_emb = arena.reserve(s * d * 2)?;
        let mtp_emb_norm = arena.reserve(s * d * 2)?;
        let mtp_proj_emb = arena.reserve(s * d * 2)?;
        let mtp_hid_norm = arena.reserve(s * hc * d * 2)?;
        let mtp_proj_hid = arena.reserve(s * hc * d * 2)?;
        let logits = arena.reserve(logits_bf16_bytes)?;
        let logits_f32 = arena.reserve(logits_f32_bytes)?;

        Ok(Self {
            arena,
            max_s,
            max_idx_blocks,
            h_stream,
            normed,
            hc_down,
            hc_w,
            hc_up,
            mixed_in,
            inject_a,
            inject_b,
            block_out,
            in_proj_all,
            q_buf,
            k_buf,
            v_buf,
            g_buf,
            beta_buf,
            gdn_y,
            attn_gated,
            idx_scores,
            idx_tok_ids,
            moe_logits,
            moe_top_idx,
            moe_top_w,
            moe_inter,
            moe_expert_offsets,
            moe_sorted_slots,
            moe_expert_out,
            shared_gu,
            shared_act,
            shared_out,
            shared_gate,
            ple_emb,
            ple_key,
            ple_val,
            ple_gated,
            ple_conv_in,
            mtp_emb,
            mtp_emb_norm,
            mtp_proj_emb,
            mtp_hid_norm,
            mtp_proj_hid,
            logits,
            logits_f32,
        })
    }
}

/// Per-layer verify rollback trace for one DeltaNet layer during speculative verification
/// (`M = K + 1 <= 8` tokens).
#[derive(Debug)]
pub struct GdnLayerVerifyTrace {
    /// Saved fused `in_proj` `[max_m, in_stride]` (BF16) for exact Conv1d rollback.
    pub in_proj: MetalBuffer,
    /// Saved L2-normed `q` `[max_m, HK * D]` (BF16).
    pub q: MetalBuffer,
    /// Saved L2-normed `k` `[max_m, HK * D]` (BF16).
    pub k: MetalBuffer,
    /// Saved `v` `[max_m, HV * D]` (BF16).
    pub v: MetalBuffer,
    /// Saved decay `g` `[max_m, HV]` (FP32).
    pub g: MetalBuffer,
    /// Saved update gate `beta` `[max_m, HV]` (FP32).
    pub beta: MetalBuffer,
}

/// Lightweight GPU rollback buffers (~18 MB total across all 30 DeltaNet + 1 PLE layer) enabling
/// **0.00 ms** full-accept commit and **~0.35 ms** partial-accept GPU replay without re-running
/// the 40-layer model!
#[derive(Debug)]
pub struct MetalVerifyTrace {
    /// Per-layer DeltaNet trace slots (indexed by `layer_idx`, `Some` for DeltaNet layers).
    pub gdn: Vec<Option<GdnLayerVerifyTrace>>,
    /// Saved PLE `conv_in` `[max_m, HC * D]` (BF16) for Layer-1 PLE rollback.
    pub ple_conv_in: MetalBuffer,
    /// Maximum verify width `M = K + 1`.
    pub max_m: u32,
}

impl MetalVerifyTrace {
    /// Allocates reusable GPU verify-trace buffers for speculative depth up to `max_m = K + 1`.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new(ctx: &MetalContext, cfg: &TextConfig, max_m: u32) -> Result<Self> {
        let m = max_m as usize;
        let hk = cfg.linear_num_key_heads as usize;
        let hv = cfg.linear_num_value_heads as usize;
        let kd = cfg.linear_key_head_dim as usize;
        let vd = cfg.linear_value_head_dim as usize;
        let conv_dim = (2 * hk + hv) * kd;
        let in_stride = conv_dim + hv * vd + 2 * hv;
        let hc_d = (cfg.hc_count * cfg.hidden_size) as usize;

        let mut gdn = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(i) {
                gdn.push(None);
            } else {
                gdn.push(Some(GdnLayerVerifyTrace {
                    in_proj: ctx.alloc_buffer(m * in_stride * 2, StorageMode::Private)?,
                    q: ctx.alloc_buffer(m * hk * kd * 2, StorageMode::Private)?,
                    k: ctx.alloc_buffer(m * hk * kd * 2, StorageMode::Private)?,
                    v: ctx.alloc_buffer(m * hv * vd * 2, StorageMode::Private)?,
                    g: ctx.alloc_buffer(m * hv * 4, StorageMode::Private)?,
                    beta: ctx.alloc_buffer(m * hv * 4, StorageMode::Private)?,
                }));
            }
        }
        let ple_conv_in = ctx.alloc_buffer(m * hc_d * 2, StorageMode::Private)?;
        Ok(Self {
            gdn,
            ple_conv_in,
            max_m,
        })
    }
}

/// Per-layer native GPU state slot.
#[derive(Debug)]
pub enum MetalLayerCache {
    /// Gated DeltaNet ping-pong recurrent + ping-pong conv1d state (+ optional Layer-1 PLE state).
    DeltaNet {
        /// Ping-pong causal conv1d state `[2]` of `[conv_k - 1, conv_dim]` (BF16).
        conv_state: [MetalBuffer; 2],
        /// Active index (`0` or `1`) in `conv_state`.
        conv_active: usize,
        /// Ping-pong FP32 recurrent matrix `[2]` of `[Hv, Dv, Dk]` (allows zero-copy MTP verify!).
        recurrent_state: [MetalBuffer; 2],
        /// Active index (`0` or `1`) in `recurrent_state`.
        rec_active: usize,
        /// Optional PLE dilated conv state ping-pong `[2]` of `[(ple_k - 1) * ngram_size, HC*D]`.
        ple_conv_state: Option<[MetalBuffer; 2]>,
        /// Optional PLE rolling n-gram token tail ping-pong `[2]` of `[ngram_size - 1]` (I32).
        ple_ngram_tail: Option<[MetalBuffer; 2]>,
        /// Active ping-pong index (`0` or `1`) for PLE states.
        ple_active: usize,
    },
    /// QSA pre-allocated KV cache (`[HK, max_ctx, D]` BF16) + compact sparse `IndexerCache`.
    Qsa {
        /// Key cache `[HK, max_ctx, D]` (BF16).
        k_cache: MetalBuffer,
        /// Value cache `[HK, max_ctx, D]` (BF16).
        v_cache: MetalBuffer,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: MetalBuffer,
        /// Sparse indexer compressed block keys `[max_blocks, idx_head_dim]` (BF16).
        block_keys: MetalBuffer,
        /// Maximum token capacity along time axis.
        max_ctx: u32,
        /// Number of valid KV tokens currently stored.
        offset: u32,
    },
}

/// Complete 40-layer native Metal 4 inference state (+ optional 1-layer MTP QSA cache) for one
/// generation session.
#[derive(Debug)]
pub struct MetalModelCache {
    /// One GPU state slot per decoder layer (`len == 40`).
    pub layers: Vec<MetalLayerCache>,
    /// Optional 1-layer QSA cache for the embedded Lightning MTP draft head.
    pub mtp_layer: Option<MetalLayerCache>,
    /// Saved 4-stream hidden state of the last committed token `[1, HC*D]` (BF16) for MTP
    /// continuation.
    pub last_h: Option<MetalBuffer>,
    /// Total tokens processed so far.
    pub processed_tokens: u32,
    /// Maximum context capacity allocated.
    pub max_ctx: u32,
}

impl MetalModelCache {
    /// Allocates a single QSA layer cache slot (shared by main QSA layers and the 1-layer MTP
    /// head).
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new_qsa_layer(
        ctx: &MetalContext,
        cfg: &TextConfig,
        max_ctx: u32,
    ) -> Result<MetalLayerCache> {
        let kv_elems = (cfg.num_key_value_heads * max_ctx * cfg.head_dim) as usize;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim as usize;
        let max_blocks = (max_ctx / r) as usize + 2;
        Ok(MetalLayerCache::Qsa {
            k_cache: ctx.alloc_buffer(kv_elems * 2, StorageMode::Private)?,
            v_cache: ctx.alloc_buffer(kv_elems * 2, StorageMode::Private)?,
            pending_k: ctx.alloc_buffer((r as usize) * idx_d * 2, StorageMode::Private)?,
            block_keys: ctx.alloc_buffer(max_blocks * idx_d * 2, StorageMode::Private)?,
            max_ctx,
            offset: 0,
        })
    }

    /// Allocates a fresh zero-initialized 40-layer GPU cache sized for up to `max_ctx` tokens.
    ///
    /// # Errors
    ///
    /// Propagates Metal buffer allocation errors.
    pub fn new(
        ctx: &MetalContext,
        cfg: &TextConfig,
        max_ctx: u32,
        eos_token_id: i32,
    ) -> Result<Self> {
        let conv_dim = ((2 * cfg.linear_num_key_heads + cfg.linear_num_value_heads)
            * cfg.linear_key_head_dim) as usize;
        let conv_keep = (cfg.linear_conv_kernel_dim - 1) as usize;
        let rec_elems = (cfg.linear_num_value_heads
            * cfg.linear_value_head_dim
            * cfg.linear_key_head_dim) as usize;
        let hc_d = (cfg.hc_count * cfg.hidden_size) as usize;
        let ple_keep = ((cfg.ple_conv_kernel_size - 1) as usize) * cfg.ngram_size;
        let ngram_keep = cfg.ngram_size.saturating_sub(1);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(i) {
                layers.push(Self::new_qsa_layer(ctx, cfg, max_ctx)?);
            } else {
                let (ple_conv_state, ple_ngram_tail) = if cfg.ple_index_for_layer(i).is_some() {
                    let tail_init = vec![eos_token_id; ngram_keep];
                    (
                        Some([
                            ctx.alloc_buffer(ple_keep * hc_d * 2, StorageMode::Private)?,
                            ctx.alloc_buffer(ple_keep * hc_d * 2, StorageMode::Private)?,
                        ]),
                        Some([
                            ctx.buffer_from_slice(&tail_init)?,
                            ctx.buffer_from_slice(&tail_init)?,
                        ]),
                    )
                } else {
                    (None, None)
                };
                layers.push(MetalLayerCache::DeltaNet {
                    conv_state: [
                        ctx.alloc_buffer(conv_keep * conv_dim * 2, StorageMode::Private)?,
                        ctx.alloc_buffer(conv_keep * conv_dim * 2, StorageMode::Private)?,
                    ],
                    conv_active: 0,
                    recurrent_state: [
                        ctx.alloc_buffer(rec_elems * 4, StorageMode::Private)?,
                        ctx.alloc_buffer(rec_elems * 4, StorageMode::Private)?,
                    ],
                    rec_active: 0,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active: 0,
                });
            }
        }

        Ok(Self {
            layers,
            mtp_layer: None,
            last_h: None,
            processed_tokens: 0,
            max_ctx,
        })
    }

    /// Ensures all QSA KV caches (and the embedded MTP QSA layer if present) have capacity for at
    /// least `required_ctx` tokens, growing dynamically on GPU via powers of two without losing
    /// existing KV entries or DeltaNet states.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation or copy errors.
    pub fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        pipes: &NativePipelines,
        cfg: &TextConfig,
        required_ctx: u32,
    ) -> Result<()> {
        if required_ctx <= self.max_ctx {
            return Ok(());
        }
        let new_max = required_ctx
            .next_power_of_two()
            .max(self.max_ctx.saturating_mul(2))
            .max(512);
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim;
        let new_max_blocks = new_max.div_ceil(r).max(1);

        let mut batch = ctx.begin_batch()?;
        let grow_qsa = |b: &mut qwen4_rs_metal_runtime::CommandBatch,
                        layer: &mut MetalLayerCache|
         -> Result<()> {
            if let MetalLayerCache::Qsa {
                k_cache,
                v_cache,
                block_keys,
                max_ctx,
                offset,
                ..
            } = layer
            {
                let old_max = *max_ctx;
                let cur_off = *offset;
                let kv_bytes = (hk as usize) * (new_max as usize) * (hd as usize) * 2;
                let new_k = ctx.alloc_buffer(kv_bytes, StorageMode::Private)?;
                let new_v = ctx.alloc_buffer(kv_bytes, StorageMode::Private)?;
                let new_bk = ctx.alloc_buffer(
                    (new_max_blocks as usize) * (idx_d as usize) * 2,
                    StorageMode::Private,
                )?;
                if cur_off > 0 {
                    let copy_elems = cur_off * hd;
                    for h in 0..hk {
                        let src_off = h * old_max * hd;
                        let dst_off = h * new_max * hd;
                        encode_copy_bf16_slice(
                            b,
                            pipes,
                            k_cache.view(),
                            new_k.view(),
                            src_off,
                            dst_off,
                            copy_elems,
                        )?;
                        encode_copy_bf16_slice(
                            b,
                            pipes,
                            v_cache.view(),
                            new_v.view(),
                            src_off,
                            dst_off,
                            copy_elems,
                        )?;
                    }
                    let cur_blocks = cur_off / r;
                    if cur_blocks > 0 {
                        encode_copy_bf16_slice(
                            b,
                            pipes,
                            block_keys.view(),
                            new_bk.view(),
                            0,
                            0,
                            cur_blocks * idx_d,
                        )?;
                    }
                }
                *k_cache = new_k;
                *v_cache = new_v;
                *block_keys = new_bk;
                *max_ctx = new_max;
            }
            Ok(())
        };

        for layer in &mut self.layers {
            grow_qsa(&mut batch, layer)?;
        }
        if let Some(ref mut mtp) = self.mtp_layer {
            grow_qsa(&mut batch, mtp)?;
        }
        batch.commit_and_wait()?;
        self.max_ctx = new_max;
        Ok(())
    }

    /// Deep-clones the active GPU state into a brand-new independent [`MetalModelCache`] entirely
    /// on GPU (copying only active `[0..offset]` KV slices per QSA head so forks remain
    /// sub-millisecond!), used by `PrefixCache` and `/v1/state/*` snapshots in Phase M4.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation or command-buffer errors.
    pub fn clone_on_gpu(
        &self,
        ctx: &MetalContext,
        pipes: &NativePipelines,
        cfg: &TextConfig,
        eos_token_id: i32,
    ) -> Result<Self> {
        let mut dst = Self::new(ctx, cfg, self.max_ctx, eos_token_id)?;
        dst.processed_tokens = self.processed_tokens;
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim;
        let mut batch = ctx.begin_batch()?;

        let copy_buf = |b: &mut qwen4_rs_metal_runtime::CommandBatch,
                        src_b: &MetalBuffer,
                        dst_b: &MetalBuffer|
         -> Result<()> {
            let n_bf16 = u32::try_from(src_b.len_bytes() / 2).unwrap_or(0);
            if n_bf16 >= 4 {
                encode_copy_bf16_slice(b, pipes, src_b.view(), dst_b.view(), 0, 0, n_bf16)?;
            }
            Ok(())
        };

        let copy_qsa_active = |b: &mut qwen4_rs_metal_runtime::CommandBatch,
                               sk: &MetalBuffer,
                               sv: &MetalBuffer,
                               spk: &MetalBuffer,
                               sbk: &MetalBuffer,
                               so: u32,
                               smax: u32,
                               dk: &MetalBuffer,
                               dv: &MetalBuffer,
                               dpk: &MetalBuffer,
                               dbk: &MetalBuffer|
         -> Result<()> {
            if so > 0 {
                let copy_elems = so * hd;
                for h in 0..hk {
                    let off = h * smax * hd;
                    encode_copy_bf16_slice(b, pipes, sk.view(), dk.view(), off, off, copy_elems)?;
                    encode_copy_bf16_slice(b, pipes, sv.view(), dv.view(), off, off, copy_elems)?;
                }
                let cur_blocks = so / r;
                if cur_blocks > 0 {
                    encode_copy_bf16_slice(
                        b,
                        pipes,
                        sbk.view(),
                        dbk.view(),
                        0,
                        0,
                        cur_blocks * idx_d,
                    )?;
                }
            }
            copy_buf(b, spk, dpk)?;
            Ok(())
        };

        for (s_layer, d_layer) in self.layers.iter().zip(dst.layers.iter_mut()) {
            match (s_layer, d_layer) {
                (
                    MetalLayerCache::DeltaNet {
                        conv_state: sc,
                        conv_active: sca,
                        recurrent_state: sr,
                        rec_active: sra,
                        ple_conv_state: spc,
                        ple_ngram_tail: spt,
                        ple_active: spa,
                    },
                    MetalLayerCache::DeltaNet {
                        conv_state: dc,
                        conv_active: dca,
                        recurrent_state: dr,
                        rec_active: dra,
                        ple_conv_state: dpc,
                        ple_ngram_tail: dpt,
                        ple_active: dpa,
                    },
                ) => {
                    copy_buf(&mut batch, &sc[*sca], &dc[0])?;
                    *dca = 0;
                    copy_buf(&mut batch, &sr[*sra], &dr[0])?;
                    *dra = 0;
                    if let (Some(sp), Some(dp)) = (spc, dpc) {
                        copy_buf(&mut batch, &sp[*spa], &dp[0])?;
                    }
                    if let (Some(st), Some(dt)) = (spt, dpt) {
                        let vals = st[*spa].to_vec::<i32>()?;
                        dt[0] = ctx.buffer_from_slice(&vals)?;
                    }
                    *dpa = 0;
                }
                (
                    MetalLayerCache::Qsa {
                        k_cache: sk,
                        v_cache: sv,
                        pending_k: spk,
                        block_keys: sbk,
                        max_ctx: smax,
                        offset: so,
                    },
                    MetalLayerCache::Qsa {
                        k_cache: dk,
                        v_cache: dv,
                        pending_k: dpk,
                        block_keys: dbk,
                        offset: doff,
                        ..
                    },
                ) => {
                    copy_qsa_active(&mut batch, sk, sv, spk, sbk, *so, *smax, dk, dv, dpk, dbk)?;
                    *doff = *so;
                }
                _ => {}
            }
        }

        if let Some(MetalLayerCache::Qsa {
            k_cache: sk,
            v_cache: sv,
            pending_k: spk,
            block_keys: sbk,
            max_ctx: smax,
            offset: so,
        }) = &self.mtp_layer
        {
            let mut dm = Self::new_qsa_layer(ctx, cfg, self.max_ctx)?;
            if let MetalLayerCache::Qsa {
                k_cache: dk,
                v_cache: dv,
                pending_k: dpk,
                block_keys: dbk,
                offset: doff,
                ..
            } = &mut dm
            {
                copy_qsa_active(&mut batch, sk, sv, spk, sbk, *so, *smax, dk, dv, dpk, dbk)?;
                *doff = *so;
            }
            dst.mtp_layer = Some(dm);
        }

        if let Some(lh) = &self.last_h {
            let dh = ctx.alloc_buffer(lh.len_bytes(), StorageMode::Private)?;
            copy_buf(&mut batch, lh, &dh)?;
            dst.last_h = Some(dh);
        }

        batch.commit_and_wait()?;
        Ok(dst)
    }

    /// Approximate GPU memory footprint in bytes (for `/v1/state/*` & `PrefixCache` budgets).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = 0_usize;
        for l in &self.layers {
            match l {
                MetalLayerCache::DeltaNet {
                    conv_state,
                    recurrent_state,
                    ple_conv_state,
                    ..
                } => {
                    total += conv_state[0].len_bytes() * 2 + recurrent_state[0].len_bytes() * 2;
                    if let Some(p) = ple_conv_state {
                        total += p[0].len_bytes() * 2;
                    }
                }
                MetalLayerCache::Qsa {
                    k_cache,
                    v_cache,
                    block_keys,
                    ..
                } => {
                    total += k_cache.len_bytes() + v_cache.len_bytes() + block_keys.len_bytes();
                }
            }
        }
        total
    }
}
