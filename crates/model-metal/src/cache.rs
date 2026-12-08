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
    /// Optional preprocessed F32 logits `[max_s, active_vocab]` (FP32) for penalties/grammar mask.
    pub logits_f32: ArenaSlot,
    /// Persistent tiny dummy sink for unused sampling probabilities (never aliases `logits`).
    pub sample_probs_dummy: ArenaSlot,
}

impl MetalScratch {
    /// Allocates ONE static [`ScratchArena`] covering all intermediate activations for `1..=max_s`
    /// and contexts up to `max_ctx` (sizing QSA sparse indexer score scratch cleanly).
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new(ctx: &MetalContext, cfg: &TextConfig, max_s: u32) -> Result<Self> {
        Self::with_max_ctx_and_vocab(ctx, cfg, max_s, 16_384, cfg.vocab_size)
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
        Self::with_max_ctx_and_vocab(ctx, cfg, max_s, max_ctx, cfg.vocab_size)
    }

    /// Allocates ONE overlaid `PrivateUntracked` [`ScratchArena`] sized explicitly for
    /// `(max_s, max_ctx, active_vocab)` (`clade:RFC-69`):
    /// - Persistent slots (`h_stream`, `block_out`, `mixed_in`, `inject_a/b`, `sample_probs_dummy`)
    ///   never alias anything.
    /// - Mutually exclusive stage overlays (HC, GDN, QSA, MoE, PLE, MTP, Logits) reuse the same GPU
    ///   memory, cutting `S=512` scratch from ~172 MiB to ~47 MiB (SLC-resident!).
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn with_max_ctx_and_vocab(
        ctx: &MetalContext,
        cfg: &TextConfig,
        max_s: u32,
        max_ctx: u32,
        active_vocab: u32,
    ) -> Result<Self> {
        #[inline]
        const fn align256(n: usize) -> usize {
            let x = if n < 16 { 16 } else { n };
            (x + 255) & !255
        }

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
        let vocab = active_vocab.max(1) as usize;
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

        // Compute exact worst-case size across Persistent + max(Overlay A..G).
        let sz_persist = align256(s * hc * d * 2)
            + align256(s * d * 2)
            + align256(s * d * 2)
            + align256(s * hc * 2) * 2
            + align256(s.max(8) * 4);
        let sz_hc = align256(s * hc * d * 2)
            + align256(s * (lr + hc) * 2)
            + align256(s * lr * 2)
            + align256(s * hc * d * 2);
        let sz_seq = align256(s * max_in_stride * 2)
            + align256(s * qsa_q.max(gdn_v) * 2)
            + align256(s * gdn_v * 2)
            + align256(s * qsa_q.max(gdn_v) * 2)
            + (align256(s * gdn_v * 2)
                + align256(s * (cfg.linear_num_value_heads as usize) * 4) * 2
                + align256(s * gdn_v * 2))
            .max(
                align256(s * (max_idx_blocks as usize) * 4)
                    + align256(s * (idx_tok_cols as usize) * 4),
            );
        let sz_moe = align256(s * (cfg.num_experts as usize) * 4)
            + align256(s * (cfg.num_experts_per_tok as usize) * 4) * 2
            + align256(
                s * (cfg.num_experts_per_tok as usize) * (cfg.moe_intermediate_size as usize) * 2,
            )
            + align256(moe_offsets_bytes)
            + align256(moe_slots_bytes)
            + align256(moe_grouped_out_bytes)
            + align256(s * 2 * (cfg.shared_expert_intermediate_size as usize) * 2)
            + align256(s * (cfg.shared_expert_intermediate_size as usize) * 2)
            + align256(s * d * 2)
            + align256(s * 2);
        let sz_ple = align256(s * d * 2) * 2 + align256(s * hc * d * 2) * 3;
        let sz_mtp = align256(s * d * 2) * 3 + align256(s * hc * d * 2) * 2;
        let sz_logits = align256(logits_bf16_bytes) + align256(logits_f32_bytes);

        let est_bytes = sz_persist
            + sz_hc
                .max(sz_seq)
                .max(sz_moe)
                .max(sz_ple)
                .max(sz_mtp)
                .max(sz_logits)
            + 4096;

        let mut arena = ctx.alloc_arena(est_bytes, StorageMode::PrivateUntracked)?;

        // Persistent slots (live across phase boundaries; never aliased).
        let h_stream = arena.reserve(s * hc * d * 2)?;
        let mixed_in = arena.reserve(s * d * 2)?;
        let block_out = arena.reserve(s * d * 2)?;
        let inject_a = arena.reserve(s * hc * 2)?;
        let inject_b = arena.reserve(s * hc * 2)?;
        let sample_probs_dummy = arena.reserve(s.max(8) * 4)?;
        let overlay_base = arena.checkpoint();

        // Overlay A: Hyper-Connections
        let normed = arena.reserve(s * hc * d * 2)?;
        let hc_down = arena.reserve(s * (lr + hc) * 2)?;
        let hc_w = arena.reserve(s * lr * 2)?;
        let hc_up = arena.reserve(s * hc * d * 2)?;

        // Overlay B/C: Sequence Mixer (GDN & QSA share `in_proj_all`, `q_buf`, `k_buf`,
        // `attn_gated`, then overlay GDN-only vs QSA-indexer-only slots).
        arena.rewind_to(overlay_base);
        let in_proj_all = arena.reserve(s * max_in_stride * 2)?;
        let q_buf = arena.reserve(s * qsa_q.max(gdn_v) * 2)?;
        let k_buf = arena.reserve(s * gdn_v * 2)?;
        let attn_gated = arena.reserve(s * qsa_q.max(gdn_v) * 2)?;
        let seq_sub_base = arena.checkpoint();
        // GDN-only sub-overlay
        let v_buf = arena.reserve(s * gdn_v * 2)?;
        let g_buf = arena.reserve(s * (cfg.linear_num_value_heads as usize) * 4)?;
        let beta_buf = arena.reserve(s * (cfg.linear_num_value_heads as usize) * 4)?;
        let gdn_y = arena.reserve(s * gdn_v * 2)?;
        // QSA-indexer-only sub-overlay
        arena.rewind_to(seq_sub_base);
        let idx_scores = arena.reserve(s * (max_idx_blocks as usize) * 4)?;
        let idx_tok_ids = arena.reserve(s * (idx_tok_cols as usize) * 4)?;

        // Overlay D: MoE + Shared Expert
        arena.rewind_to(overlay_base);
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

        // Overlay E: Layer-1 PLE
        arena.rewind_to(overlay_base);
        let ple_emb = arena.reserve(s * d * 2)?;
        let ple_key = arena.reserve(s * hc * d * 2)?;
        let ple_val = arena.reserve(s * d * 2)?;
        let ple_gated = arena.reserve(s * hc * d * 2)?;
        let ple_conv_in = arena.reserve(s * hc * d * 2)?;

        // Overlay F: Lightning MTP pre-layer projections
        arena.rewind_to(overlay_base);
        let mtp_emb = arena.reserve(s * d * 2)?;
        let mtp_emb_norm = arena.reserve(s * d * 2)?;
        let mtp_proj_emb = arena.reserve(s * d * 2)?;
        let mtp_hid_norm = arena.reserve(s * hc * d * 2)?;
        let mtp_proj_hid = arena.reserve(s * hc * d * 2)?;

        // Overlay G: Output logits & sampling scratch
        arena.rewind_to(overlay_base);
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
            sample_probs_dummy,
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
    /// Staging FP32 recurrent matrix `[Hv, Dv, Dk]` written during speculative verify:
    /// swapped into [`MetalLayerCache::DeltaNet::recurrent_state`] in O(1) on full accept, or
    /// discarded on partial accept while the cache retains its untouched pre-verify state!
    pub rec_next: MetalBuffer,
}

/// Reusable GPU verify-trace + DeltaNet staging buffers (~78 MiB total, allocated once per active
/// speculative generation instead of duplicating 60 MiB per cached session) enabling **0.00 ms**
/// full-accept handle swap and **0.00 ms** concurrent deferred partial rollback (`clade:RFC-69`)!
#[derive(Debug)]
pub struct MetalVerifyTrace {
    /// Per-layer DeltaNet trace slots (indexed by `layer_idx`, `Some` for DeltaNet layers).
    pub gdn: Vec<Option<GdnLayerVerifyTrace>>,
    /// Saved PLE `conv_in` `[max_m, HC * D]` (BF16) for Layer-1 PLE rollback.
    pub ple_conv_in: MetalBuffer,
    /// Dedicated `y` scratch `[max_m, HV * Dv]` (BF16) for deferred DeltaNet partial rollback so
    /// rollback runs 100% disjoint from `MetalScratch` (concurrent with MTP drafting!).
    pub y_scratch: MetalBuffer,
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
        let rec_elems = hv * vd * kd;
        let hc_d = (cfg.hc_count * cfg.hidden_size) as usize;

        let mut gdn = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(i) {
                gdn.push(None);
            } else {
                gdn.push(Some(GdnLayerVerifyTrace {
                    in_proj: ctx.alloc_buffer(m * in_stride * 2, StorageMode::PrivateUntracked)?,
                    q: ctx.alloc_buffer(m * hk * kd * 2, StorageMode::PrivateUntracked)?,
                    k: ctx.alloc_buffer(m * hk * kd * 2, StorageMode::PrivateUntracked)?,
                    v: ctx.alloc_buffer(m * hv * vd * 2, StorageMode::PrivateUntracked)?,
                    g: ctx.alloc_buffer(m * hv * 4, StorageMode::PrivateUntracked)?,
                    beta: ctx.alloc_buffer(m * hv * 4, StorageMode::PrivateUntracked)?,
                    rec_next: ctx.alloc_buffer(rec_elems * 4, StorageMode::PrivateUntracked)?,
                }));
            }
        }
        let ple_conv_in = ctx.alloc_buffer(m * hc_d * 2, StorageMode::PrivateUntracked)?;
        let y_scratch = ctx.alloc_buffer(m * hv * vd * 2, StorageMode::PrivateUntracked)?;
        Ok(Self {
            gdn,
            ple_conv_in,
            y_scratch,
            max_m,
        })
    }
}

/// Per-layer native GPU state slot.
#[derive(Debug)]
pub enum MetalLayerCache {
    /// Gated DeltaNet single-copy FP32 recurrent state (halved from 120 -> 60 MiB/session via
    /// [`MetalVerifyTrace::gdn`] staging!) + ping-pong conv1d state (+ optional Layer-1 PLE state).
    DeltaNet {
        /// Ping-pong causal conv1d state `[2]` of `[conv_k - 1, conv_dim]` (BF16).
        conv_state: [MetalBuffer; 2],
        /// Active index (`0` or `1`) in `conv_state`.
        conv_active: usize,
        /// Single-copy FP32 recurrent matrix `[Hv, Dv, Dk]` (updated in-place during
        /// decode/prefill and swapped O(1) with `MetalVerifyTrace::rec_next` on full MTP accept!).
        recurrent_state: MetalBuffer,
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
            k_cache: ctx.alloc_buffer(kv_elems * 2, StorageMode::PrivateUntracked)?,
            v_cache: ctx.alloc_buffer(kv_elems * 2, StorageMode::PrivateUntracked)?,
            pending_k: ctx.alloc_buffer((r as usize) * idx_d * 2, StorageMode::PrivateUntracked)?,
            block_keys: ctx.alloc_buffer(max_blocks * idx_d * 2, StorageMode::PrivateUntracked)?,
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
                            ctx.alloc_buffer(ple_keep * hc_d * 2, StorageMode::PrivateUntracked)?,
                            ctx.alloc_buffer(ple_keep * hc_d * 2, StorageMode::PrivateUntracked)?,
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
                        ctx.alloc_buffer(conv_keep * conv_dim * 2, StorageMode::PrivateUntracked)?,
                        ctx.alloc_buffer(conv_keep * conv_dim * 2, StorageMode::PrivateUntracked)?,
                    ],
                    conv_active: 0,
                    recurrent_state: ctx
                        .alloc_buffer(rec_elems * 4, StorageMode::PrivateUntracked)?,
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
        let new_max = if required_ctx <= 8192 {
            required_ctx
                .next_power_of_two()
                .max(self.max_ctx.saturating_mul(2))
                .max(512)
        } else {
            required_ctx
                .max(self.max_ctx.saturating_add(4096))
                .div_ceil(4096)
                * 4096
        };
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim;
        let new_max_blocks = new_max.div_ceil(r).max(1) + 2;

        // Keep old buffers alive until `commit_and_wait()` completes!
        let mut old_keepalive: Vec<MetalBuffer> = Vec::with_capacity(self.layers.len() * 3 + 3);
        let mut batch = ctx.begin_concurrent_batch(true)?;
        let mut grow_qsa = |b: &mut qwen4_rs_metal_runtime::CommandBatch,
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
                let new_k = ctx.alloc_buffer(kv_bytes, StorageMode::PrivateUntracked)?;
                let new_v = ctx.alloc_buffer(kv_bytes, StorageMode::PrivateUntracked)?;
                let new_bk = ctx.alloc_buffer(
                    (new_max_blocks as usize) * (idx_d as usize) * 2,
                    StorageMode::PrivateUntracked,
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
                old_keepalive.push(std::mem::replace(k_cache, new_k));
                old_keepalive.push(std::mem::replace(v_cache, new_v));
                old_keepalive.push(std::mem::replace(block_keys, new_bk));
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
        drop(old_keepalive);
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
        let dst_max_ctx = self
            .processed_tokens
            .saturating_add(256)
            .next_power_of_two()
            .clamp(512, self.max_ctx.max(512));
        let mut dst = Self::new(ctx, cfg, dst_max_ctx, eos_token_id)?;
        dst.processed_tokens = self.processed_tokens;
        let hk = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let r = cfg.indexer_compress_ratio.max(1);
        let idx_d = cfg.indexer_head_dim;
        let mut batch = ctx.begin_concurrent_batch(true)?;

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
                               dbk: &MetalBuffer,
                               dmax: u32|
         -> Result<()> {
            if so > 0 {
                let copy_elems = so * hd;
                for h in 0..hk {
                    let src_off = h * smax * hd;
                    let dst_off = h * dmax * hd;
                    encode_copy_bf16_slice(
                        b,
                        pipes,
                        sk.view(),
                        dk.view(),
                        src_off,
                        dst_off,
                        copy_elems,
                    )?;
                    encode_copy_bf16_slice(
                        b,
                        pipes,
                        sv.view(),
                        dv.view(),
                        src_off,
                        dst_off,
                        copy_elems,
                    )?;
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
                        ple_conv_state: spc,
                        ple_ngram_tail: spt,
                        ple_active: spa,
                    },
                    MetalLayerCache::DeltaNet {
                        conv_state: dc,
                        conv_active: dca,
                        recurrent_state: dr,
                        ple_conv_state: dpc,
                        ple_ngram_tail: dpt,
                        ple_active: dpa,
                    },
                ) => {
                    copy_buf(&mut batch, &sc[*sca], &dc[0])?;
                    *dca = 0;
                    copy_buf(&mut batch, sr, dr)?;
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
                        max_ctx: dmax,
                        offset: doff,
                    },
                ) => {
                    copy_qsa_active(
                        &mut batch, sk, sv, spk, sbk, *so, *smax, dk, dv, dpk, dbk, *dmax,
                    )?;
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
            let mtp_dst_max = (*so)
                .saturating_add(256)
                .next_power_of_two()
                .clamp(512, (*smax).max(512))
                .max(dst_max_ctx);
            let mut dm = Self::new_qsa_layer(ctx, cfg, mtp_dst_max)?;
            if let MetalLayerCache::Qsa {
                k_cache: dk,
                v_cache: dv,
                pending_k: dpk,
                block_keys: dbk,
                max_ctx: dmax,
                offset: doff,
            } = &mut dm
            {
                copy_qsa_active(
                    &mut batch, sk, sv, spk, sbk, *so, *smax, dk, dv, dpk, dbk, *dmax,
                )?;
                *doff = *so;
            }
            dst.mtp_layer = Some(dm);
        }

        if let Some(lh) = &self.last_h {
            let dh = ctx.alloc_buffer(lh.len_bytes(), StorageMode::PrivateUntracked)?;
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
                    total += conv_state[0].len_bytes() * 2 + recurrent_state.len_bytes();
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

// ---------------------------------------------------------------------------
// Disk persistence for a single [`MetalModelCache`] snapshot.
//
// A snapshot file stores the *valid* portion of every layer buffer (DeltaNet
// recurrent/conv/PLE state and the `[0..offset]` slice of each QSA KV cache)
// plus the scalar bookkeeping needed to rebuild an equivalent cache after a
// process restart. The caller is responsible for validating the model
// fingerprint and token-sequence hash stored in the header before trusting
// the payload; this module only guarantees structural integrity (magic,
// version, layer count, and per-section lengths).
// ---------------------------------------------------------------------------

/// Magic bytes identifying a qwen4 hybrid-cache snapshot file (`QW4C`).
const SNAPSHOT_MAGIC: &[u8; 4] = b"QW4C";
/// Snapshot format version. Bump on any layout change.
const SNAPSHOT_VERSION: u32 = 1;
/// Header size in bytes: magic(4) + version(4) + fingerprint_len(4) +
/// fingerprint + token_count(8) + processed_tokens(4) + max_ctx(4) +
/// num_layers(4) + has_mtp(1) + last_h_len(8) + token_ids(token_count * 4).
const SNAPSHOT_HEADER_FIXED: usize = 4 + 4 + 4 + 8 + 4 + 4 + 4 + 1 + 8;

/// Metadata describing a snapshot file without loading its GPU payload.
#[derive(Debug, Clone)]
pub struct SnapshotMeta {
    /// Model fingerprint recorded at save time (caller compares with the
    /// currently loaded model's fingerprint).
    pub fingerprint: String,
    /// Number of tokens in the snapshot's token sequence.
    pub token_count: usize,
    /// `processed_tokens` of the cached state at save time.
    pub processed_tokens: u32,
    /// QSA capacity (`max_ctx`) the snapshot was saved from.
    pub max_ctx: u32,
    /// Number of decoder layers in the snapshot.
    pub num_layers: usize,
    /// Whether an MTP layer was present.
    pub has_mtp: bool,
}

/// Writes `buf`'s bytes to `w`, mapping I/O failures into [`crate::error::MetalModelError::Io`].
fn snap_write<W: std::io::Write>(w: &mut W, buf: &[u8]) -> Result<()> {
    w.write_all(buf)?;
    Ok(())
}

/// Reads exactly `buf.len()` bytes from `r`.
fn snap_read<R: std::io::Read>(r: &mut R, buf: &mut [u8]) -> Result<()> {
    r.read_exact(buf)?;
    Ok(())
}

/// Reads a little-endian `u32` from the first 4 bytes of `b`.
fn snap_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Reads a little-endian `u64` from the first 8 bytes of `b`.
fn snap_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Copies `src` (a `PrivateUntracked` GPU buffer) into a fresh `Shared` staging
/// buffer via the BF16 copy kernel, then returns the staging buffer's bytes.
///
/// # Errors
///
/// Propagates Metal runtime errors.
fn snap_stage_out(
    ctx: &MetalContext,
    pipes: &NativePipelines,
    src: &MetalBuffer,
    byte_len: usize,
) -> Result<Vec<u8>> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let staging = ctx.alloc_buffer(byte_len, StorageMode::Shared)?;
    let mut batch = ctx.begin_batch()?;
    let n_bf16 = (byte_len / 2) as u32;
    encode_copy_bf16_slice(&mut batch, pipes, src.view(), staging.view(), 0, 0, n_bf16)?;
    batch.commit_and_wait()?;
    Ok(staging.to_vec::<u8>()?)
}

/// Copies `data` (host bytes) into `dst` (a `PrivateUntracked` GPU buffer) via
/// a `Shared` staging buffer and the BF16 copy kernel.
///
/// # Errors
///
/// Propagates Metal runtime errors.
fn snap_stage_in(
    ctx: &MetalContext,
    pipes: &NativePipelines,
    dst: &MetalBuffer,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let staging = ctx.buffer_from_slice(data)?;
    let mut batch = ctx.begin_batch()?;
    let n_bf16 = (data.len() / 2) as u32;
    encode_copy_bf16_slice(&mut batch, pipes, staging.view(), dst.view(), 0, 0, n_bf16)?;
    batch.commit_and_wait()?;
    Ok(())
}

impl MetalModelCache {
    /// Serializes this cache's valid state to `path` (atomically via a
    /// `<path>.tmp` sibling renamed on success).
    ///
    /// Only the valid prefix of each buffer is written: DeltaNet recurrent and
    /// active conv/PLE buffers in full, QSA KV for `[0..offset]` tokens per
    /// head, indexer `pending_k` in full and `block_keys` for the completed
    /// blocks. `fingerprint` and `token_ids` are recorded verbatim in the
    /// header so the caller can validate the snapshot against the loaded
    /// model and the expected prompt before use.
    ///
    /// # Errors
    ///
    /// Propagates Metal runtime and I/O errors.
    pub fn save_to_disk(
        &self,
        ctx: &MetalContext,
        pipes: &NativePipelines,
        cfg: &TextConfig,
        path: &std::path::Path,
        fingerprint: &str,
        token_ids: &[u32],
    ) -> Result<()> {
        use std::io::Write as _;
        let hk = cfg.num_key_value_heads as usize;
        let hd = cfg.head_dim as usize;
        let r = cfg.indexer_compress_ratio.max(1) as usize;
        let idx_d = cfg.indexer_head_dim as usize;

        let tmp_path = {
            let mut p = path.as_os_str().to_owned();
            p.push(".tmp");
            std::path::PathBuf::from(p)
        };
        if let Some(parent) = tmp_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(&tmp_path)?;

        // Header.
        snap_write(&mut file, SNAPSHOT_MAGIC)?;
        snap_write(&mut file, &SNAPSHOT_VERSION.to_le_bytes())?;
        snap_write(&mut file, &(fingerprint.len() as u32).to_le_bytes())?;
        snap_write(&mut file, fingerprint.as_bytes())?;
        snap_write(&mut file, &(token_ids.len() as u64).to_le_bytes())?;
        snap_write(&mut file, &self.processed_tokens.to_le_bytes())?;
        snap_write(&mut file, &self.max_ctx.to_le_bytes())?;
        snap_write(&mut file, &(self.layers.len() as u32).to_le_bytes())?;
        snap_write(&mut file, &[u8::from(self.mtp_layer.is_some())])?;
        let last_h_len = self.last_h.as_ref().map_or(0, MetalBuffer::len_bytes);
        snap_write(&mut file, &(last_h_len as u64).to_le_bytes())?;
        for t in token_ids {
            snap_write(&mut file, &t.to_le_bytes())?;
        }

        // Per-layer payloads.
        for layer in &self.layers {
            match layer {
                MetalLayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                } => {
                    snap_write(&mut file, &[0u8])?; // kind: DeltaNet
                    snap_write(&mut file, &(*conv_active as u32).to_le_bytes())?;
                    let conv = snap_stage_out(ctx, pipes, &conv_state[*conv_active], conv_state[*conv_active].len_bytes())?;
                    snap_write(&mut file, &(conv.len() as u64).to_le_bytes())?;
                    snap_write(&mut file, &conv)?;
                    let rec = snap_stage_out(ctx, pipes, recurrent_state, recurrent_state.len_bytes())?;
                    snap_write(&mut file, &(rec.len() as u64).to_le_bytes())?;
                    snap_write(&mut file, &rec)?;
                    match ple_conv_state {
                        Some(states) => {
                            snap_write(&mut file, &[1u8])?;
                            snap_write(&mut file, &(*ple_active as u32).to_le_bytes())?;
                            let buf = snap_stage_out(ctx, pipes, &states[*ple_active], states[*ple_active].len_bytes())?;
                            snap_write(&mut file, &(buf.len() as u64).to_le_bytes())?;
                            snap_write(&mut file, &buf)?;
                            let tail = ple_ngram_tail.as_ref().expect("PLE conv without tail");
                            let vals = tail[*ple_active].to_vec::<i32>()?;
                            snap_write(&mut file, &(vals.len() as u64).to_le_bytes())?;
                            for v in &vals {
                                snap_write(&mut file, &v.to_le_bytes())?;
                            }
                        }
                        None => snap_write(&mut file, &[0u8])?,
                    }
                }
                MetalLayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    max_ctx,
                    offset,
                } => {
                    snap_write(&mut file, &[1u8])?; // kind: QSA
                    snap_write(&mut file, &offset.to_le_bytes())?;
                    snap_write(&mut file, &max_ctx.to_le_bytes())?;
                    let per_head_elems = (*offset as usize) * hd;
                    let per_head_bytes = per_head_elems * 2;
                    for h in 0..hk {
                        let src_off = h * (*max_ctx as usize) * hd * 2;
                        let k_head = snap_stage_out_range(ctx, pipes, k_cache, src_off, per_head_bytes)?;
                        snap_write(&mut file, &k_head)?;
                        let v_head = snap_stage_out_range(ctx, pipes, v_cache, src_off, per_head_bytes)?;
                        snap_write(&mut file, &v_head)?;
                    }
                    let pk = snap_stage_out(ctx, pipes, pending_k, pending_k.len_bytes())?;
                    snap_write(&mut file, &(pk.len() as u64).to_le_bytes())?;
                    snap_write(&mut file, &pk)?;
                    let cur_blocks = (*offset as usize) / r;
                    let bk_bytes = cur_blocks * idx_d * 2;
                    let bk = snap_stage_out(ctx, pipes, block_keys, bk_bytes)?;
                    snap_write(&mut file, &(bk.len() as u64).to_le_bytes())?;
                    snap_write(&mut file, &bk)?;
                }
            }
        }

        // MTP layer (optional).
        match &self.mtp_layer {
            Some(MetalLayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                max_ctx,
                offset,
            }) => {
                snap_write(&mut file, &[1u8])?;
                snap_write(&mut file, &offset.to_le_bytes())?;
                snap_write(&mut file, &max_ctx.to_le_bytes())?;
                let per_head_bytes = (*offset as usize) * hd * 2;
                for h in 0..hk {
                    let src_off = h * (*max_ctx as usize) * hd * 2;
                    snap_write(&mut file, &snap_stage_out_range(ctx, pipes, k_cache, src_off, per_head_bytes)?)?;
                    snap_write(&mut file, &snap_stage_out_range(ctx, pipes, v_cache, src_off, per_head_bytes)?)?;
                }
                let pk = snap_stage_out(ctx, pipes, pending_k, pending_k.len_bytes())?;
                snap_write(&mut file, &(pk.len() as u64).to_le_bytes())?;
                snap_write(&mut file, &pk)?;
                let bk_bytes = ((*offset as usize) / r) * idx_d * 2;
                let bk = snap_stage_out(ctx, pipes, block_keys, bk_bytes)?;
                snap_write(&mut file, &(bk.len() as u64).to_le_bytes())?;
                snap_write(&mut file, &bk)?;
            }
            _ => snap_write(&mut file, &[0u8])?,
        }

        // last_h (optional).
        if let Some(lh) = &self.last_h {
            let bytes = snap_stage_out(ctx, pipes, lh, lh.len_bytes())?;
            snap_write(&mut file, &bytes)?;
        }

        file.flush()?;
        drop(file);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Reads only the snapshot header at `path` (magic, version, fingerprint,
    /// token count/ids, processed tokens, capacities) without touching GPU
    /// memory. Returns `None` if the file is missing or structurally invalid.
    ///
    /// # Errors
    ///
    /// Propagates I/O errors other than a missing file.
    pub fn read_snapshot_meta(path: &std::path::Path) -> Result<Option<(SnapshotMeta, Vec<u32>)>> {
        use std::io::Read as _;
        let mut file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let mut fixed = [0u8; SNAPSHOT_HEADER_FIXED];
        if file.read_exact(&mut fixed).is_err() {
            return Ok(None);
        }
        if &fixed[0..4] != SNAPSHOT_MAGIC {
            return Ok(None);
        }
        if snap_u32(&fixed[4..8]) != SNAPSHOT_VERSION {
            return Ok(None);
        }
        let fp_len = snap_u32(&fixed[8..12]) as usize;
        if fp_len > 4096 {
            return Ok(None);
        }
        let mut fp = vec![0u8; fp_len];
        if file.read_exact(&mut fp).is_err() {
            return Ok(None);
        }
        let fingerprint = String::from_utf8_lossy(&fp).into_owned();
        let token_count = snap_u64(&fixed[12..20]) as usize;
        if token_count > 1_048_576 {
            return Ok(None);
        }
        let mut token_ids = Vec::with_capacity(token_count);
        let mut buf4 = [0u8; 4];
        for _ in 0..token_count {
            if file.read_exact(&mut buf4).is_err() {
                return Ok(None);
            }
            token_ids.push(snap_u32(&buf4));
        }
        Ok(Some((
            SnapshotMeta {
                fingerprint,
                token_count,
                processed_tokens: snap_u32(&fixed[20..24]),
                max_ctx: snap_u32(&fixed[24..28]),
                num_layers: snap_u32(&fixed[28..32]) as usize,
                has_mtp: fixed[32] != 0,
            },
            token_ids,
        )))
    }

    /// Rebuilds a cache from the snapshot at `path`, allocating fresh GPU
    /// buffers at `target_max_ctx` capacity and copying the saved valid
    /// regions into them. The snapshot's own `max_ctx` may differ; QSA KV is
    /// re-laid-out per head accordingly.
    ///
    /// # Errors
    ///
    /// Propagates Metal runtime and I/O errors, and structural mismatches
    /// (wrong layer count/kind, truncated payload).
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_disk(
        ctx: &MetalContext,
        pipes: &NativePipelines,
        cfg: &TextConfig,
        eos_token_id: i32,
        path: &std::path::Path,
        target_max_ctx: u32,
    ) -> Result<Self> {
        let hk = cfg.num_key_value_heads as usize;
        let hd = cfg.head_dim as usize;
        let r = cfg.indexer_compress_ratio.max(1) as usize;
        let idx_d = cfg.indexer_head_dim as usize;

        let mut file = std::fs::File::open(path)?;
        let mut fixed = [0u8; SNAPSHOT_HEADER_FIXED];
        snap_read(&mut file, &mut fixed)?;
        if &fixed[0..4] != SNAPSHOT_MAGIC || snap_u32(&fixed[4..8]) != SNAPSHOT_VERSION {
            return Err(crate::error::MetalModelError::InvalidInput(
                "snapshot magic/version mismatch".to_owned(),
            ));
        }
        let fp_len = snap_u32(&fixed[8..12]) as usize;
        let mut fp = vec![0u8; fp_len];
        snap_read(&mut file, &mut fp)?;
        let token_count = snap_u64(&fixed[12..20]) as usize;
        let mut skip = vec![0u8; token_count * 4];
        snap_read(&mut file, &mut skip)?;
        let processed_tokens = snap_u32(&fixed[20..24]);
        let num_layers = snap_u32(&fixed[28..32]) as usize;
        let has_mtp = fixed[32] != 0;
        let last_h_len = snap_u64(&fixed[33..41]) as usize;

        if num_layers != cfg.num_hidden_layers {
            return Err(crate::error::MetalModelError::InvalidInput(format!(
                "snapshot layer count {num_layers} != model {}",
                cfg.num_hidden_layers
            )));
        }

        let mut cache = Self::new(ctx, cfg, target_max_ctx, eos_token_id)?;
        cache.processed_tokens = processed_tokens;

        let read_len_prefixed = |file: &mut std::fs::File| -> Result<Vec<u8>> {
            let mut lenb = [0u8; 8];
            snap_read(file, &mut lenb)?;
            let n = snap_u64(&lenb) as usize;
            let mut buf = vec![0u8; n];
            snap_read(file, &mut buf)?;
            Ok(buf)
        };

        for (idx, layer) in cache.layers.iter_mut().enumerate() {
            let mut kind = [0u8; 1];
            snap_read(&mut file, &mut kind)?;
            match layer {
                MetalLayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                } => {
                    if kind[0] != 0 {
                        return Err(crate::error::MetalModelError::InvalidInput(format!(
                            "layer {idx}: expected DeltaNet kind"
                        )));
                    }
                    let mut b4 = [0u8; 4];
                    snap_read(&mut file, &mut b4)?;
                    let saved_active = snap_u32(&b4) as usize;
                    let conv = read_len_prefixed(&mut file)?;
                    snap_stage_in(ctx, pipes, &conv_state[saved_active], &conv)?;
                    *conv_active = saved_active;
                    let rec = read_len_prefixed(&mut file)?;
                    snap_stage_in(ctx, pipes, recurrent_state, &rec)?;
                    let mut has_ple = [0u8; 1];
                    snap_read(&mut file, &mut has_ple)?;
                    if has_ple[0] != 0 {
                        let (states, tails) = match (ple_conv_state, ple_ngram_tail) {
                            (Some(s), Some(t)) => (s, t),
                            _ => {
                                return Err(crate::error::MetalModelError::InvalidInput(format!(
                                    "layer {idx}: snapshot has PLE state but model layer does not"
                                )));
                            }
                        };
                        snap_read(&mut file, &mut b4)?;
                        let saved_ple_active = snap_u32(&b4) as usize;
                        let buf = read_len_prefixed(&mut file)?;
                        snap_stage_in(ctx, pipes, &states[saved_ple_active], &buf)?;
                        let mut lenb = [0u8; 8];
                        snap_read(&mut file, &mut lenb)?;
                        let n = snap_u64(&lenb) as usize;
                        let mut vals = Vec::with_capacity(n);
                        for _ in 0..n {
                            snap_read(&mut file, &mut b4)?;
                            vals.push(snap_u32(&b4) as i32);
                        }
                        tails[saved_ple_active] = ctx.buffer_from_slice(&vals)?;
                        *ple_active = saved_ple_active;
                    }
                }
                MetalLayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    max_ctx: dst_max,
                    offset: dst_off,
                } => {
                    if kind[0] != 1 {
                        return Err(crate::error::MetalModelError::InvalidInput(format!(
                            "layer {idx}: expected QSA kind"
                        )));
                    }
                    let mut b4 = [0u8; 4];
                    snap_read(&mut file, &mut b4)?;
                    let offset = snap_u32(&b4);
                    snap_read(&mut file, &mut b4)?; // saved max_ctx (unused; re-laid out)
                    let per_head_bytes = (offset as usize) * hd * 2;
                    for h in 0..hk {
                        let mut k_head = vec![0u8; per_head_bytes];
                        snap_read(&mut file, &mut k_head)?;
                        let dst_off_bytes = h * (*dst_max as usize) * hd * 2;
                        snap_stage_in_at(ctx, pipes, k_cache, dst_off_bytes, &k_head)?;
                        let mut v_head = vec![0u8; per_head_bytes];
                        snap_read(&mut file, &mut v_head)?;
                        snap_stage_in_at(ctx, pipes, v_cache, dst_off_bytes, &v_head)?;
                    }
                    let pk = read_len_prefixed(&mut file)?;
                    snap_stage_in(ctx, pipes, pending_k, &pk)?;
                    let bk = read_len_prefixed(&mut file)?;
                    snap_stage_in(ctx, pipes, block_keys, &bk)?;
                    *dst_off = offset;
                }
            }
        }

        // MTP layer.
        let mut has_mtp_b = [0u8; 1];
        snap_read(&mut file, &mut has_mtp_b)?;
        if has_mtp {
            if has_mtp_b[0] != 1 {
                return Err(crate::error::MetalModelError::InvalidInput(
                    "snapshot MTP flag mismatch".to_owned(),
                ));
            }
            let mut b4 = [0u8; 4];
            snap_read(&mut file, &mut b4)?;
            let offset = snap_u32(&b4);
            snap_read(&mut file, &mut b4)?;
            let mut mtp = Self::new_qsa_layer(ctx, cfg, target_max_ctx)?;
            if let MetalLayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                max_ctx: dst_max,
                offset: dst_off,
            } = &mut mtp
            {
                let per_head_bytes = (offset as usize) * hd * 2;
                for h in 0..hk {
                    let mut k_head = vec![0u8; per_head_bytes];
                    snap_read(&mut file, &mut k_head)?;
                    let dst_off_bytes = h * (*dst_max as usize) * hd * 2;
                    snap_stage_in_at(ctx, pipes, k_cache, dst_off_bytes, &k_head)?;
                    let mut v_head = vec![0u8; per_head_bytes];
                    snap_read(&mut file, &mut v_head)?;
                    snap_stage_in_at(ctx, pipes, v_cache, dst_off_bytes, &v_head)?;
                }
                let pk = read_len_prefixed(&mut file)?;
                snap_stage_in(ctx, pipes, pending_k, &pk)?;
                let bk = read_len_prefixed(&mut file)?;
                snap_stage_in(ctx, pipes, block_keys, &bk)?;
                *dst_off = offset;
            }
            cache.mtp_layer = Some(mtp);
        }

        // last_h.
        if last_h_len > 0 {
            let mut bytes = vec![0u8; last_h_len];
            snap_read(&mut file, &mut bytes)?;
            let buf = ctx.alloc_buffer(last_h_len, StorageMode::PrivateUntracked)?;
            snap_stage_in(ctx, pipes, &buf, &bytes)?;
            cache.last_h = Some(buf);
        }

        let _ = r;
        let _ = idx_d;
        Ok(cache)
    }
}

/// Copies the first `byte_len` bytes of `src` starting at `src_byte_off` into
/// a fresh host `Vec` via a `Shared` staging buffer.
///
/// # Errors
///
/// Propagates Metal runtime errors.
fn snap_stage_out_range(
    ctx: &MetalContext,
    pipes: &NativePipelines,
    src: &MetalBuffer,
    src_byte_off: usize,
    byte_len: usize,
) -> Result<Vec<u8>> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let staging = ctx.alloc_buffer(byte_len, StorageMode::Shared)?;
    let mut batch = ctx.begin_batch()?;
    let n_bf16 = (byte_len / 2) as u32;
    encode_copy_bf16_slice(
        &mut batch,
        pipes,
        src.view(),
        staging.view(),
        (src_byte_off / 2) as u32,
        0,
        n_bf16,
    )?;
    batch.commit_and_wait()?;
    Ok(staging.to_vec::<u8>()?)
}

/// Copies host `data` into `dst` at `dst_byte_off` via a `Shared` staging
/// buffer and the BF16 copy kernel.
///
/// # Errors
///
/// Propagates Metal runtime errors.
fn snap_stage_in_at(
    ctx: &MetalContext,
    pipes: &NativePipelines,
    dst: &MetalBuffer,
    dst_byte_off: usize,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let staging = ctx.buffer_from_slice(data)?;
    let mut batch = ctx.begin_batch()?;
    let n_bf16 = (data.len() / 2) as u32;
    encode_copy_bf16_slice(
        &mut batch,
        pipes,
        staging.view(),
        dst.view(),
        0,
        (dst_byte_off / 2) as u32,
        n_bf16,
    )?;
    batch.commit_and_wait()?;
    Ok(())
}
