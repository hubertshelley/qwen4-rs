//! The Qwen4 kernel contract (`clade:DES-439` §4.3): every kernel of the forward pass, MTP
//! speculative decoding, sampling, and load-time weight re-quantization, recorded into a backend
//! [`crate::CommandList`].
//!
//! Each method validates its arguments, binds the views, and records one or more kernel launches;
//! launches inside one method are ordered by the backend, launches across methods are ordered by
//! the caller's [`crate::CommandList::barrier`] calls.

use std::fmt;

use crate::{
    device::Backend,
    error::Result,
    params::{
        EmbedParams, GdnParams, HcMixParams, HcNormParams, IndexerParams, MoeParams, PleGateParams,
        PleHashParams, QsaParams, RequantParams, SampleParams,
    },
    quant::QuantView,
};

/// Every Qwen4 kernel a backend implements.
pub trait Qwen4Kernels<B: Backend>: fmt::Debug {
    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` for an MLX-packed affine weight, picking the
    /// fastest kernel for `m` (matrix-vector at `m == 1`, small-M tiles, matrix-unit GEMM).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] on mismatched buffer sizes or an unsupported
    /// `bits`/`group_size`.
    fn qmv_or_qmm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()>;

    /// Encodes affine re-quantization of `params.n` rows from `(src_bits, src_g)` into
    /// `(dst_bits, 64)`, reading `src_*` and writing `dst_*`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn requantize_affine_g64(
        &self,
        batch: &mut B::Batch,
        src_w: B::View<'_>,
        src_s: B::View<'_>,
        src_b: B::View<'_>,
        dst_w: B::View<'_>,
        dst_s: B::View<'_>,
        dst_b: B::View<'_>,
        params: RequantParams,
    ) -> Result<()>;

    /// Encodes quantized embedding lookup + 4-stream HC tiling `[S] -> [S, HC * D]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn embedding_tile(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        h_out: B::View<'_>,
        params: EmbedParams,
    ) -> Result<()>;

    /// Encodes grouped RMSNorm `[S, HC*D] -> [S, HC*D]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn hc_norm(
        &self,
        batch: &mut B::Batch,
        h: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        params: HcNormParams,
    ) -> Result<()>;

    /// Encodes fused in-place residual inject + next grouped RMSNorm.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn hc_inject_and_norm(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w: B::View<'_>,
        normed_out: B::View<'_>,
        params: HcNormParams,
    ) -> Result<()>;

    /// Encodes `w_out[S, lowrank] = silu(down[..lowrank] / HC)`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn hc_scale_silu(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        w_out: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()>;

    /// Encodes Hyper-Connections post-mix (`mixed[S, D]` + optional `inject[S, HC]`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn hc_post_mix(
        &self,
        batch: &mut B::Batch,
        up: B::View<'_>,
        normed: B::View<'_>,
        down: B::View<'_>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()>;

    /// Encodes standalone in-place `h += inject * x`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn hc_inject_add(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        x: B::View<'_>,
        inject: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()>;

    /// Encodes fused SwiGLU over concatenated `gate_up[S, 2*I] -> out[S, I]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn swiglu_split_last(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        inter_dim: u32,
    ) -> Result<()>;

    /// Encodes mega-fused `S = 1` Hyper-Connections `scale_silu + up_proj + post_mix + inject`
    /// in ONE single dispatch (eliminating 162 dispatches/token + `[S, 8192]` DRAM traffic!).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `up.bits` is not in `{8, 6, 4}`.
    #[allow(clippy::too_many_arguments)]
    fn hc_up_post_mix_fused(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()>;

    /// Encodes mega-fused `S = 1..4` Hyper-Connections `scale_silu + up_proj + post_mix + inject`
    /// in ONE single dispatch (`clade:RFC-69`), eliminating 162 dispatches/cycle and `[S, 8192]`
    /// DRAM writes during both `S=1` decode and `S=2..4` MTP verify.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `s` is not in `1..=4` or `up.bits` is not in
    /// `{8, 6, 4}`.
    #[allow(clippy::too_many_arguments)]
    fn hc_up_post_mix_fused_m(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()>;

    /// Encodes mega-fused `S = 1` MoE shared expert `gate_proj + up_proj + SwiGLU +
    /// shared_expert_gate` in ONE single dispatch (eliminating 80 dispatches/token!).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `gate_up.bits != shared_gate.bits` or
    /// unsupported bits.
    #[allow(clippy::too_many_arguments)]
    fn moe_shared_fused(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_up: QuantView<'_, B>,
        shared_gate: QuantView<'_, B>,
        act_out: B::View<'_>,
        gate_out: B::View<'_>,
        d: u32,
        inter_dim: u32,
    ) -> Result<()>;

    /// Encodes mega-fused `S = 1..4` MoE shared expert `gate_proj + up_proj + SwiGLU +
    /// shared_expert_gate` in ONE single dispatch (`clade:RFC-69`), eliminating 80 dispatches AND
    /// 40 catastrophic `N=1` single-simdgroup stalls per MTP verify cycle.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `s` is not in `1..=4`, bits mismatch, or
    /// unsupported.
    #[allow(clippy::too_many_arguments)]
    fn moe_shared_fused_m(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_up: QuantView<'_, B>,
        shared_gate: QuantView<'_, B>,
        act_out: B::View<'_>,
        gate_out: B::View<'_>,
        s: u32,
        d: u32,
        inter_dim: u32,
    ) -> Result<()>;

    /// Encodes all 3 fused Gated DeltaNet kernels (post `in_proj`, pre `out_proj`), fusing
    /// `gdn_compute_g_beta` into `gdn_conv_silu_qknorm_gbeta` and inserting explicit buffer
    /// barriers for concurrent command encoders (`clade:RFC-69`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn gdn_core(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        prev_conv_state: B::View<'_>,
        new_conv_state: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        state_in: B::View<'_>,
        state_out: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        y_buf: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()>;

    /// Encodes ONLY the parallel BF16 MoE router matvec (`logits[S, E] = x @ gate_w^T`), so callers
    /// inside a concurrent encoder can overlap it with `moe_shared_fused`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn moe_router_mv(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_w_bf16: B::View<'_>,
        logits_scratch: B::View<'_>,
        params: MoeParams,
    ) -> Result<()>;

    /// Encodes ONLY Top-K + Softmax over `logits[S, E]` so callers inside a concurrent encoder can
    /// overlap it with `shared_down`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn moe_topk8(
        &self,
        batch: &mut B::Batch,
        logits_scratch: B::View<'_>,
        top_idx_out: B::View<'_>,
        top_weights_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()>;

    /// Encodes full-GPU parallel BF16 MoE router matvec + Top-K selection + Softmax.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_router_topk(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        gate_w_bf16: B::View<'_>,
        logits_scratch: B::View<'_>,
        top_idx_out: B::View<'_>,
        top_weights_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()>;

    /// Encodes fused 4-bit g64 MoE `gate_proj + up_proj + SwiGLU` reading `x` once.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_gate_up_swiglu_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()>;

    /// Encodes fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + sigmoid(shared_gate) *
    /// shared_out` in one dispatch (zero `[S, 8, D]` intermediate DRAM buffer!).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_down_combine_4b(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()>;

    /// Encodes Expert-Grouped Sorted 4-bit MoE Prefill (`S >= 8`, up to `S = 512`):
    /// 1. `moe_bucket_sort_native` -> groups all `S * top_k` token-expert pairs by expert (`< 5
    ///    us`)
    /// 2. `moe_grouped_gate_up_swiglu_4b` -> reads each expert's 4-bit `gate/up` ONCE per 16 tokens
    /// 3. `moe_grouped_down_4b` -> reads each expert's 4-bit `down` ONCE per 16 tokens
    /// 4. `moe_combine_shared_native` -> reduces `top_k` weighted outputs + `sigmoid(shared_gate) *
    ///    shared_out`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_prefill_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        down_b: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()>;

    /// Encodes zero-copy QSA Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append, followed by
    /// causal GQA dense SDPA + fused output `mul_sigmoid` gate (only 2 launches total!).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn qsa_dense_gated(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()>;

    /// Encodes fused PLE n-gram hash + 16-head quantized embedding lookup + rolling tail update.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn ple_hash_lookup(
        &self,
        batch: &mut B::Batch,
        prev_tail: B::View<'_>,
        token_ids: B::View<'_>,
        mults: B::View<'_>,
        head_sizes: B::View<'_>,
        head_row_offs: B::View<'_>,
        table_w: B::View<'_>,
        table_s: B::View<'_>,
        table_b: B::View<'_>,
        emb_out: B::View<'_>,
        new_tail: B::View<'_>,
        params: PleHashParams,
    ) -> Result<()>;

    /// Encodes PLE gate/norm + dilated short-conv1d + residual add straight into `hidden_inout`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn ple_gate_and_conv(
        &self,
        batch: &mut B::Batch,
        key_raw: B::View<'_>,
        val_raw: B::View<'_>,
        hidden_inout: B::View<'_>,
        w_key: B::View<'_>,
        w_query: B::View<'_>,
        w_conv: B::View<'_>,
        conv_w: B::View<'_>,
        prev_conv_state: B::View<'_>,
        new_conv_state: B::View<'_>,
        gated_buf: B::View<'_>,
        conv_in_buf: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()>;

    /// Encodes vectorized single-pass GPU argmax over BF16 `logits[S, V] -> out_ids[S]` (`u32`),
    /// optionally remapping compact vocabulary indices to original token IDs via `vocab_map`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn argmax_bf16(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        out_ids: B::View<'_>,
        s: u32,
        vocab: u32,
    ) -> Result<()>;

    /// Encodes GPU argmax with optional compact-to-original vocabulary index remapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn argmax_bf16_mapped(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        out_ids: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
    ) -> Result<()>;

    /// Encodes full-vector BF16 RMSNorm `[S, D]` (used by MTP `pre_fc_norm_embedding` &
    /// `pre_fc_norm_hidden`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_full(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
    ) -> Result<()>;

    /// Encodes MTP broadcast fusion `out[s, c, d] = proj_emb[s, d] + proj_hid[s, c, d]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn mtp_add_broadcast(
        &self,
        batch: &mut B::Batch,
        proj_emb: B::View<'_>,
        proj_hid: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
    ) -> Result<()>;

    /// Encodes GPU-side token ID slot copy `dst[dst_idx] = src[src_idx]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn mtp_pack_token(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        src_idx: u32,
        dst_idx: u32,
    ) -> Result<()>;

    /// Encodes fast vectorized BF16 slice copy (`count_elems` must be a multiple of 4).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn copy_bf16_slice(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        src_elem_off: u32,
        dst_elem_off: u32,
        count_elems: u32,
    ) -> Result<()>;

    /// Encodes standalone Gated DeltaNet recurrence replay (`state_in -> state_out`) over
    /// `params.s` accepted tokens during partial speculative rollback.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn gdn_step_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()>;

    /// Encodes Gated DeltaNet Conv1d state rollback after partial speculative accept.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn gdn_conv_rollback(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_proj: B::View<'_>,
        out_conv: B::View<'_>,
        conv_dim: u32,
        in_stride: u32,
        keep: u32,
        accepted: u32,
    ) -> Result<()>;

    /// Encodes Layer-2 PLE Conv1d + n-gram tail rollback after partial speculative accept.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn ple_rollback(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_conv_in: B::View<'_>,
        out_conv: B::View<'_>,
        prev_tail: B::View<'_>,
        verify_ids: B::View<'_>,
        out_tail: B::View<'_>,
        dim: u32,
        conv_keep: u32,
        tail_len: u32,
        accepted: u32,
    ) -> Result<()>;

    /// Encodes BF16 -> F32 logits conversion with optional `llguidance` u32 grammar bitmask.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn logits_bf16_to_f32_mask(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        grammar_mask: B::View<'_>,
        logits_f32: B::View<'_>,
        s: u32,
        vocab: u32,
        has_mask: bool,
        mask_words: u32,
    ) -> Result<()>;

    /// Encodes BF16 -> F32 logits conversion + `llguidance` u32 bitmask with optional
    /// compact-to-orig vocabulary remapping (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn logits_bf16_to_f32_mask_mapped(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        grammar_mask: B::View<'_>,
        logits_f32: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        s: u32,
        vocab: u32,
        has_mask: bool,
        mask_words: u32,
    ) -> Result<()>;

    /// Encodes in-place repetition, presence, and frequency penalties on F32 logits.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn logits_apply_penalties(
        &self,
        batch: &mut B::Batch,
        logits_f32: B::View<'_>,
        tok_ids: B::View<'_>,
        tok_counts: B::View<'_>,
        s: u32,
        vocab: u32,
        unique_count: u32,
        rep_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
    ) -> Result<()>;

    /// Encodes single-kernel GPU Top-P / Top-K / Min-P / Temperature categorical sampling.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn sample_top_p(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        out_ids: B::View<'_>,
        out_probs: B::View<'_>,
        params: SampleParams,
    ) -> Result<()>;

    /// Encodes GPU Top-P sampling with optional compact-to-original vocabulary remapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn sample_top_p_mapped(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        out_ids: B::View<'_>,
        out_probs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        params: SampleParams,
    ) -> Result<()>;

    /// Encodes exact target-distribution probability lookup for drafted tokens (Leviathan
    /// verification).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn target_prob_of_token(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        draft_ids: B::View<'_>,
        out_target_probs: B::View<'_>,
        params: SampleParams,
    ) -> Result<()>;

    /// Encodes exact target-distribution probability lookup with optional `orig_to_compact` mapping
    /// (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn target_prob_of_token_mapped(
        &self,
        batch: &mut B::Batch,
        logits_raw: B::View<'_>,
        draft_ids: B::View<'_>,
        out_target_probs: B::View<'_>,
        orig_to_compact: Option<B::View<'_>>,
        params: SampleParams,
    ) -> Result<()>;

    /// Encodes QSA sparse indexer block-key update (`r=4` mean-pool + RMSNorm + RoPE).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    fn qsa_indexer_update(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerParams,
    ) -> Result<()>;

    /// Encodes QSA sparse indexer block scoring + Top-512 selection + zero-copy Flash-Decoding
    /// sparse attention + fused `mul_sigmoid` gate (for long contexts `kv_len > 2048`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    fn qsa_indexed_gated(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        idx_q_norm_w: B::View<'_>,
        q_buf: B::View<'_>,
        q_idx_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        block_keys: B::View<'_>,
        block_scores: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        idx_params: IndexerParams,
    ) -> Result<()>;
}
