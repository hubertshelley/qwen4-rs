//! Safe Rust dispatch wrappers for all Phase M1 native Metal 4 Qwen4 operators
//! (`clade:DES-398`): Hyper-Connections, Gated DeltaNet, End-to-End Fused MoE, QSA Zero-Copy
//! Attention, Layer-2 PLE, Quantized Embedding, and GPU Argmax.

use crate::{
    buffer::{BufferView, MetalBuffer},
    context::{ComputePipeline, MetalContext},
    encoder::CommandBatch,
    error::{MetalError, Result},
    quant::QuantPipelines,
};

/// Pre-loaded collection of ALL native Metal 4 compute pipelines required to execute a complete
/// 40-layer Qwen4-35B-A3B forward pass + Lightning MTP without MLX.
#[derive(Debug)]
pub struct NativePipelines {
    /// Affine quantized linear projection pipelines (`3/4/6/8-bit`, `S=1`, `S=2..8`, NAX `S>=9`).
    pub quant: QuantPipelines,
    /// Quantized embedding lookup + HC 4-stream tiling.
    pub embed_tile: ComputePipeline,
    /// Hyper-Connections grouped RMSNorm.
    pub hc_norm: ComputePipeline,
    /// Fused deferred residual inject + next grouped RMSNorm.
    pub hc_inject_norm: ComputePipeline,
    /// Hyper-Connections `(1/HC)` scale + SiLU.
    pub hc_scale_silu: ComputePipeline,
    /// Hyper-Connections sigmoid post-mix + optional `inject` emission.
    pub hc_post_mix: ComputePipeline,
    /// Mega-fused `S=1..4` HC `scale_silu + up_proj + post_mix + inject` (`[s-1][8b/6b/4b]`).
    pub hc_up_post_mix_fused: [[ComputePipeline; 3]; 4],
    /// Standalone in-place Hyper-Connections inject add.
    pub hc_inject_add: ComputePipeline,
    /// Fused `silu(gate) * up` splitting a concatenated `gate_up` projection.
    pub swiglu_split: ComputePipeline,
    /// Mega-fused `S=1..4` MoE shared expert `gate_up + SwiGLU + shared_expert_gate`
    /// (`[s-1][8b/6b/4b]`).
    pub moe_shared_fused: [[ComputePipeline; 3]; 4],
    /// Gated DeltaNet fused `conv1d(K=4) + SiLU + Q/K L2-norm + conv_state` update.
    pub gdn_pre: ComputePipeline,
    /// Gated DeltaNet mega-fused `conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta)`.
    pub gdn_pre_gbeta: ComputePipeline,
    /// Gated DeltaNet strided `(g, beta)` computation.
    pub gdn_g_beta: ComputePipeline,
    /// Gated DeltaNet packed FP32 recurrent step (supports in-place state update).
    pub gdn_step: ComputePipeline,
    /// Gated DeltaNet strided gated RMSNorm.
    pub gdn_norm_gated: ComputePipeline,
    /// Full-GPU parallel BF16 router matvec `[S, E]`.
    pub moe_router_mv: ComputePipeline,
    /// Hardware Apple M5 NAX BF16 router GEMM `[S, E]` (`S >= 16`).
    pub moe_router_gemm_nax: ComputePipeline,
    /// Exact Top-K + Softmax over `[S, E]` logits.
    pub moe_topk8: ComputePipeline,
    /// Fused 4-bit g64 MoE `gate_proj + up_proj + SwiGLU`.
    pub moe_gate_up_swiglu_4b: ComputePipeline,
    /// Fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + shared_gate * shared_out`.
    pub moe_down_combine_4b: ComputePipeline,
    /// Expert-grouped MoE prefill 256-bucket counting sort (`S >= 8`).
    pub moe_bucket_sort: ComputePipeline,
    /// Expert-grouped MoE prefill fused `gate + up + SwiGLU` (`TM=16` SRAM tiling).
    pub moe_grouped_gate_up_4b: ComputePipeline,
    /// Expert-grouped MoE prefill `down_proj` (`TM=16` SRAM tiling, `NR=2`).
    pub moe_grouped_down_4b: ComputePipeline,
    /// Expert-grouped MoE prefill vectorized `top_k` + `shared_out` reduction.
    pub moe_combine_shared: ComputePipeline,
    /// Zero-copy QSA Q/K RMSNorm + partial NeoX RoPE + direct KV-cache write.
    pub qsa_qk_rope_kv: ComputePipeline,
    /// Causal GQA dense SDPA + fused output `mul_sigmoid` gate.
    pub qsa_dense_sdpa_gated: ComputePipeline,
    /// Prefill GQA-8 shared-KV dense SDPA + fused output `mul_sigmoid` gate (`S >= 8`).
    pub qsa_dense_sdpa_prefill_gqa8: ComputePipeline,
    /// Zero-copy sparse indexed GQA SDPA + fused output `mul_sigmoid` gate.
    pub qsa_indexed_sdpa_gated: ComputePipeline,
    /// Prefill GQA-8 shared-KV sparse indexed SDPA + fused output `mul_sigmoid` gate (`S >= 8`).
    pub qsa_indexed_sdpa_prefill_gqa8: ComputePipeline,
    /// Fused PLE 64-bit n-gram hash + 16-head 4-bit lookup + rolling tail update.
    pub ple_hash_lookup: ComputePipeline,
    /// Fused PLE key/query RMSNorm + signed-sqrt gate + conv RMSNorm.
    pub ple_gate_norm: ComputePipeline,
    /// Fused PLE dilated short-conv1d + SiLU + residual add into hidden state.
    pub ple_short_conv_add: ComputePipeline,
    /// Single-pass vectorized BF16 argmax over `[S, V]`.
    pub argmax_bf16: ComputePipeline,
    /// Full-vector vectorized BF16 RMSNorm (MTP `pre_fc_norm_embedding` / `pre_fc_norm_hidden`).
    pub rms_norm_full: ComputePipeline,
    /// MTP broadcast residual fusion `proj_emb + proj_hid`.
    pub mtp_add_broadcast: ComputePipeline,
    /// GPU-side token ID pack `dst[dst_idx] = src[src_idx]`.
    pub mtp_pack_token: ComputePipeline,
    /// Fast vectorized BF16 slice copy.
    pub mtp_copy_bf16_slice: ComputePipeline,
    /// Gated DeltaNet Conv1d state rollback after partial speculative accept.
    pub gdn_conv_rollback: ComputePipeline,
    /// Layer-2 PLE Conv1d + n-gram tail rollback after partial speculative accept.
    pub ple_rollback: ComputePipeline,
    /// BF16 -> F32 logits conversion + `llguidance` grammar bitmask.
    pub logits_bf16_to_f32_mask: ComputePipeline,
    /// Repetition / presence / frequency penalty application on F32 logits.
    pub logits_apply_penalties: ComputePipeline,
    /// GPU Top-P / Top-K / Min-P / Temperature categorical sampler.
    pub sample_top_p: ComputePipeline,
    /// GPU exact target probability extractor for Leviathan speculative verification.
    pub target_prob_of_token: ComputePipeline,
    /// QSA sparse indexer block-key update (`r=4` mean-pool + RMSNorm + RoPE).
    pub qsa_indexer_update: ComputePipeline,
    /// QSA sparse indexer query preparation (`q_norm` + NeoX RoPE + scale).
    pub qsa_indexer_prep_q: ComputePipeline,
    /// QSA sparse indexer block scoring (`sum_h relu(dot(q, block_keys))`).
    pub qsa_indexer_score: ComputePipeline,
    /// QSA sparse indexer 256-bin Top-512 block selection + token index expansion.
    pub qsa_indexer_topk: ComputePipeline,
    /// 4-byte dummy buffer bound when `vocab_map` is unused (`use_vocab_map == 0`).
    pub dummy_vocab_map: MetalBuffer,
}

impl NativePipelines {
    /// Loads and caches all native Metal 4 pipelines from the embedded AOT library.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Pipeline`] if any shader function fails to load.
    pub fn load(ctx: &MetalContext) -> Result<Self> {
        Ok(Self {
            quant: QuantPipelines::load(ctx)?,
            embed_tile: ctx.pipeline("embedding_affine_tile")?,
            hc_norm: ctx.pipeline("hc_grouped_rms_norm_native")?,
            hc_inject_norm: ctx.pipeline("hc_inject_and_norm_native")?,
            hc_scale_silu: ctx.pipeline("hc_scale_silu_native")?,
            hc_post_mix: ctx.pipeline("hc_post_mix_native")?,
            hc_up_post_mix_fused: [
                [
                    ctx.pipeline("hc_up_post_mix_qmv_8b")?,
                    ctx.pipeline("hc_up_post_mix_qmv_6b")?,
                    ctx.pipeline("hc_up_post_mix_qmv_4b")?,
                ],
                [
                    ctx.pipeline("hc_up_post_mix_m2_8b")?,
                    ctx.pipeline("hc_up_post_mix_m2_6b")?,
                    ctx.pipeline("hc_up_post_mix_m2_4b")?,
                ],
                [
                    ctx.pipeline("hc_up_post_mix_m3_8b")?,
                    ctx.pipeline("hc_up_post_mix_m3_6b")?,
                    ctx.pipeline("hc_up_post_mix_m3_4b")?,
                ],
                [
                    ctx.pipeline("hc_up_post_mix_m4_8b")?,
                    ctx.pipeline("hc_up_post_mix_m4_6b")?,
                    ctx.pipeline("hc_up_post_mix_m4_4b")?,
                ],
            ],
            hc_inject_add: ctx.pipeline("hc_inject_add_native")?,
            swiglu_split: ctx.pipeline("swiglu_split_last_native")?,
            moe_shared_fused: [
                [
                    ctx.pipeline("moe_shared_gate_up_swiglu_qmv_8b")?,
                    ctx.pipeline("moe_shared_gate_up_swiglu_qmv_6b")?,
                    ctx.pipeline("moe_shared_gate_up_swiglu_qmv_4b")?,
                ],
                [
                    ctx.pipeline("moe_shared_gate_up_swiglu_m2_8b")?,
                    ctx.pipeline("moe_shared_gate_up_swiglu_m2_6b")?,
                    ctx.pipeline("moe_shared_gate_up_swiglu_m2_4b")?,
                ],
                [
                    ctx.pipeline("moe_shared_gate_up_swiglu_m3_8b")?,
                    ctx.pipeline("moe_shared_gate_up_swiglu_m3_6b")?,
                    ctx.pipeline("moe_shared_gate_up_swiglu_m3_4b")?,
                ],
                [
                    ctx.pipeline("moe_shared_gate_up_swiglu_m4_8b")?,
                    ctx.pipeline("moe_shared_gate_up_swiglu_m4_6b")?,
                    ctx.pipeline("moe_shared_gate_up_swiglu_m4_4b")?,
                ],
            ],
            gdn_pre: ctx.pipeline("gdn_conv_silu_qknorm_native")?,
            gdn_pre_gbeta: ctx.pipeline("gdn_conv_silu_qknorm_gbeta_native")?,
            gdn_g_beta: ctx.pipeline("gdn_compute_g_beta_native")?,
            gdn_step: ctx.pipeline("gdn_gated_delta_step_native")?,
            gdn_norm_gated: ctx.pipeline("gdn_rms_norm_gated_native")?,
            moe_router_mv: ctx.pipeline("moe_router_matvec_bf16_native")?,
            moe_router_gemm_nax: ctx.pipeline("moe_router_gemm_bf16_nax")?,
            moe_topk8: ctx.pipeline("moe_topk8_softmax_native")?,
            moe_gate_up_swiglu_4b: ctx.pipeline("moe_gate_up_swiglu_qmv_4b")?,
            moe_down_combine_4b: ctx.pipeline("moe_down_combine_qmv_4b")?,
            moe_bucket_sort: ctx.pipeline("moe_bucket_sort_native")?,
            moe_grouped_gate_up_4b: ctx.pipeline("moe_grouped_gate_up_swiglu_4b")?,
            moe_grouped_down_4b: ctx.pipeline("moe_grouped_down_4b")?,
            moe_combine_shared: ctx.pipeline("moe_combine_shared_native")?,
            qsa_qk_rope_kv: ctx.pipeline("qsa_qk_norm_rope_kv_write_native")?,
            qsa_dense_sdpa_gated: ctx.pipeline("qsa_dense_sdpa_gated_native")?,
            qsa_dense_sdpa_prefill_gqa8: ctx.pipeline("qsa_dense_sdpa_prefill_gqa8_native")?,
            qsa_indexed_sdpa_gated: ctx.pipeline("qsa_indexed_sdpa_gated_native")?,
            qsa_indexed_sdpa_prefill_gqa8: ctx.pipeline("qsa_indexed_sdpa_prefill_gqa8_native")?,
            ple_hash_lookup: ctx.pipeline("ple_ngram_hash_lookup_native")?,
            ple_gate_norm: ctx.pipeline("ple_gate_norm_native")?,
            ple_short_conv_add: ctx.pipeline("ple_short_conv_add_native")?,
            argmax_bf16: ctx.pipeline("gpu_argmax_bf16_native")?,
            rms_norm_full: ctx.pipeline("rms_norm_full_native")?,
            mtp_add_broadcast: ctx.pipeline("mtp_add_broadcast_native")?,
            mtp_pack_token: ctx.pipeline("mtp_pack_token_native")?,
            mtp_copy_bf16_slice: ctx.pipeline("mtp_copy_bf16_slice_native")?,
            gdn_conv_rollback: ctx.pipeline("gdn_conv_state_rollback_native")?,
            ple_rollback: ctx.pipeline("ple_state_rollback_native")?,
            logits_bf16_to_f32_mask: ctx.pipeline("logits_bf16_to_f32_mask_native")?,
            logits_apply_penalties: ctx.pipeline("logits_apply_penalties_native")?,
            sample_top_p: ctx.pipeline("gpu_sample_top_p_native")?,
            target_prob_of_token: ctx.pipeline("gpu_target_prob_of_token_native")?,
            qsa_indexer_update: ctx.pipeline("qsa_indexer_update_blocks_native")?,
            qsa_indexer_prep_q: ctx.pipeline("qsa_indexer_prep_q_native")?,
            qsa_indexer_score: ctx.pipeline("qsa_indexer_score_blocks_native")?,
            qsa_indexer_topk: ctx.pipeline("qsa_indexer_select_topk_native")?,
            dummy_vocab_map: ctx.buffer_from_slice(&[0_u32])?,
        })
    }
}

/// Uniform parameters for [`encode_embedding_tile`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Hidden dimension `D` (`2048`).
    pub d: u32,
    /// Hyper-Connections stream count `HC` (`4`).
    pub hc: u32,
    /// Quantization bit width (`0` = BF16, `4`/`6`/`8` = affine quantized).
    pub bits: u32,
    /// Quantization group size (`64` or `128`).
    pub g: u32,
}

/// Encodes quantized embedding lookup + 4-stream HC tiling `[S] -> [S, HC * D]`.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_embedding_tile(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    token_ids: BufferView<'_>,
    w_q: BufferView<'_>,
    scales: BufferView<'_>,
    biases: BufferView<'_>,
    h_out: BufferView<'_>,
    params: EmbedParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.embed_tile)?;
    batch.set_buffer(0, token_ids)?;
    batch.set_buffer(1, w_q)?;
    batch.set_buffer(2, scales)?;
    batch.set_buffer(3, biases)?;
    batch.set_buffer(4, h_out)?;
    batch.set_bytes(5, &params)?;
    let tg_x = (params.d as usize).min(256);
    batch.dispatch_threads((params.d as usize, params.s as usize, 1), (tg_x, 1, 1))
}

/// Uniform parameters for Hyper-Connections grouped RMSNorm kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcNormParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Hyper-Connections stream count `HC` (`4`).
    pub hc: u32,
    /// Per-stream hidden dimension `D` (`2048`).
    pub d: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Encodes grouped RMSNorm `[S, HC*D] -> [S, HC*D]`.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_hc_norm(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    h: BufferView<'_>,
    w: BufferView<'_>,
    out: BufferView<'_>,
    params: HcNormParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.hc_norm)?;
    batch.set_buffer(0, h)?;
    batch.set_buffer(1, w)?;
    batch.set_buffer(2, out)?;
    batch.set_bytes(3, &params)?;
    batch.dispatch_threadgroups((1, params.hc as usize, params.s as usize), (256, 1, 1))
}

/// Encodes fused in-place residual inject + next grouped RMSNorm.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_and_norm(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    h_inout: BufferView<'_>,
    prev_x: BufferView<'_>,
    inject: BufferView<'_>,
    w: BufferView<'_>,
    normed_out: BufferView<'_>,
    params: HcNormParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.hc_inject_norm)?;
    batch.set_buffer(0, h_inout)?;
    batch.set_buffer(1, prev_x)?;
    batch.set_buffer(2, inject)?;
    batch.set_buffer(3, w)?;
    batch.set_buffer(4, normed_out)?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threadgroups((1, params.hc as usize, params.s as usize), (256, 1, 1))
}

/// Uniform parameters for Hyper-Connections scale/SiLU/post-mix/inject kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcMixParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Stream count `HC` (`4`).
    pub hc: u32,
    /// Per-stream hidden dimension `D` (`2048`).
    pub d: u32,
    /// Low-rank dimension (`256`).
    pub lowrank: u32,
    /// Down-projection total width (`260` when combining inject, `256` otherwise).
    pub down_dim: u32,
    /// Non-zero to emit `inject[S, HC] = 2 * sigmoid(down[lowrank..] / HC)`.
    pub emit_inject: u32,
}

/// Encodes `w_out[S, lowrank] = silu(down[..lowrank] / HC)`.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_hc_scale_silu(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    down: BufferView<'_>,
    w_out: BufferView<'_>,
    params: HcMixParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.hc_scale_silu)?;
    batch.set_buffer(0, down)?;
    batch.set_buffer(1, w_out)?;
    batch.set_bytes(2, &params)?;
    let tg_x = (params.lowrank as usize).min(256);
    batch.dispatch_threads(
        (params.lowrank as usize, params.s as usize, 1),
        (tg_x, 1, 1),
    )
}

/// Encodes Hyper-Connections post-mix (`mixed[S, D]` + optional `inject[S, HC]`).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_post_mix(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    up: BufferView<'_>,
    normed: BufferView<'_>,
    down: BufferView<'_>,
    mixed_out: BufferView<'_>,
    inject_out: BufferView<'_>,
    params: HcMixParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.hc_post_mix)?;
    batch.set_buffer(0, up)?;
    batch.set_buffer(1, normed)?;
    batch.set_buffer(2, down)?;
    batch.set_buffer(3, mixed_out)?;
    batch.set_buffer(4, inject_out)?;
    batch.set_bytes(5, &params)?;
    let tg_x = (params.d as usize).min(256);
    batch.dispatch_threads((params.d as usize, params.s as usize, 1), (tg_x, 1, 1))
}

/// Encodes standalone in-place `h += inject * x`.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_hc_inject_add(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    h_inout: BufferView<'_>,
    x: BufferView<'_>,
    inject: BufferView<'_>,
    params: HcMixParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.hc_inject_add)?;
    batch.set_buffer(0, h_inout)?;
    batch.set_buffer(1, x)?;
    batch.set_buffer(2, inject)?;
    batch.set_bytes(3, &params)?;
    let tg_x = (params.d as usize).min(256);
    batch.dispatch_threads(
        (params.d as usize, params.hc as usize, params.s as usize),
        (tg_x, 1, 1),
    )
}

/// Encodes fused SwiGLU over concatenated `gate_up[S, 2*I] -> out[S, I]`.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_swiglu_split_last(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    gate_up: BufferView<'_>,
    out: BufferView<'_>,
    s: u32,
    inter_dim: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SwigluParams {
        s: u32,
        i: u32,
    }
    batch.set_pipeline(&pipes.swiglu_split)?;
    batch.set_buffer(0, gate_up)?;
    batch.set_buffer(1, out)?;
    batch.set_bytes(2, &SwigluParams { s, i: inter_dim })?;
    let tg_x = (inter_dim as usize).min(256);
    batch.dispatch_threads((inter_dim as usize, s as usize, 1), (tg_x, 1, 1))
}

/// Encodes mega-fused `S = 1` Hyper-Connections `scale_silu + up_proj + post_mix + inject`
/// in ONE single dispatch (eliminating 162 dispatches/token + `[S, 8192]` DRAM traffic!).
///
/// # Errors
///
/// Returns [`MetalError::InvalidArgs`] if `up.bits` is not in `{8, 6, 4}`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_post_mix_fused(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    down: BufferView<'_>,
    normed: BufferView<'_>,
    up: crate::quant::QuantWeightView<'_>,
    mixed_out: BufferView<'_>,
    inject_out: BufferView<'_>,
    hc: u32,
    d: u32,
    lowrank: u32,
    down_dim: u32,
    emit_inject: bool,
) -> Result<()> {
    encode_hc_up_post_mix_fused_m(
        batch,
        pipes,
        down,
        normed,
        up,
        mixed_out,
        inject_out,
        1,
        hc,
        d,
        lowrank,
        down_dim,
        emit_inject,
    )
}

/// Encodes mega-fused `S = 1..4` Hyper-Connections `scale_silu + up_proj + post_mix + inject`
/// in ONE single dispatch (`clade:RFC-69`), eliminating 162 dispatches/cycle and `[S, 8192]` DRAM
/// writes during both `S=1` decode and `S=2..4` MTP verify.
///
/// # Errors
///
/// Returns [`MetalError::InvalidArgs`] if `s` is not in `1..=4` or `up.bits` is not in `{8, 6, 4}`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_post_mix_fused_m(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    down: BufferView<'_>,
    normed: BufferView<'_>,
    up: crate::quant::QuantWeightView<'_>,
    mixed_out: BufferView<'_>,
    inject_out: BufferView<'_>,
    s: u32,
    hc: u32,
    d: u32,
    lowrank: u32,
    down_dim: u32,
    emit_inject: bool,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HcUpFusedParams {
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        g: u32,
        emit_inject: u32,
    }
    if !(1..=4).contains(&s) {
        return Err(MetalError::InvalidArgs {
            kernel: "hc_up_post_mix_fused",
            reason: format!("unsupported s={s} (expected 1..=4)"),
        });
    }
    let slot = match up.bits {
        8 => 0,
        6 => 1,
        4 => 2,
        other => {
            return Err(MetalError::InvalidArgs {
                kernel: "hc_up_post_mix_fused",
                reason: format!("unsupported bits={other}"),
            });
        }
    };
    batch.set_pipeline(&pipes.hc_up_post_mix_fused[(s - 1) as usize][slot])?;
    batch.set_buffer(0, down)?;
    batch.set_buffer(1, normed)?;
    batch.set_buffer(2, up.w_q)?;
    batch.set_buffer(3, up.scales)?;
    batch.set_buffer(4, up.biases)?;
    batch.set_buffer(5, mixed_out)?;
    batch.set_buffer(6, inject_out)?;
    batch.set_bytes(
        7,
        &HcUpFusedParams {
            hc,
            d,
            lowrank,
            down_dim,
            g: up.group_size,
            emit_inject: u32::from(emit_inject),
        },
    )?;
    // M=1..3 use NR=4 cols/simdgroup; M=4 uses NR=2 to stay spill-free.
    let nr = if s == 4 { 2 } else { 4 };
    let num_sgs = (d as usize).div_ceil(nr);
    let grid_y = num_sgs.div_ceil(4) * 4;
    batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))
}

/// Encodes mega-fused `S = 1` MoE shared expert `gate_proj + up_proj + SwiGLU +
/// shared_expert_gate` in ONE single dispatch (eliminating 80 dispatches/token!).
///
/// # Errors
///
/// Returns [`MetalError::InvalidArgs`] if `gate_up.bits != shared_gate.bits` or unsupported bits.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_shared_fused(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    x: BufferView<'_>,
    gate_up: crate::quant::QuantWeightView<'_>,
    shared_gate: crate::quant::QuantWeightView<'_>,
    act_out: BufferView<'_>,
    gate_out: BufferView<'_>,
    d: u32,
    inter_dim: u32,
) -> Result<()> {
    encode_moe_shared_fused_m(
        batch,
        pipes,
        x,
        gate_up,
        shared_gate,
        act_out,
        gate_out,
        1,
        d,
        inter_dim,
    )
}

/// Encodes mega-fused `S = 1..4` MoE shared expert `gate_proj + up_proj + SwiGLU +
/// shared_expert_gate` in ONE single dispatch (`clade:RFC-69`), eliminating 80 dispatches AND 40
/// catastrophic `N=1` single-simdgroup stalls per MTP verify cycle.
///
/// # Errors
///
/// Returns [`MetalError::InvalidArgs`] if `s` is not in `1..=4`, bits mismatch, or unsupported.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_shared_fused_m(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    x: BufferView<'_>,
    gate_up: crate::quant::QuantWeightView<'_>,
    shared_gate: crate::quant::QuantWeightView<'_>,
    act_out: BufferView<'_>,
    gate_out: BufferView<'_>,
    s: u32,
    d: u32,
    inter_dim: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SharedFusedParams {
        d: u32,
        i: u32,
        g_gu: u32,
        g_sg: u32,
    }
    if !(1..=4).contains(&s) {
        return Err(MetalError::InvalidArgs {
            kernel: "moe_shared_fused",
            reason: format!("unsupported s={s} (expected 1..=4)"),
        });
    }
    if gate_up.bits != shared_gate.bits {
        return Err(MetalError::InvalidArgs {
            kernel: "moe_shared_fused",
            reason: format!(
                "mismatched bits: gate_up={} vs shared_gate={}",
                gate_up.bits, shared_gate.bits
            ),
        });
    }
    let slot = match gate_up.bits {
        8 => 0,
        6 => 1,
        4 => 2,
        other => {
            return Err(MetalError::InvalidArgs {
                kernel: "moe_shared_fused",
                reason: format!("unsupported bits={other}"),
            });
        }
    };
    batch.set_pipeline(&pipes.moe_shared_fused[(s - 1) as usize][slot])?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, gate_up.w_q)?;
    batch.set_buffer(2, gate_up.scales)?;
    batch.set_buffer(3, gate_up.biases)?;
    batch.set_buffer(4, shared_gate.w_q)?;
    batch.set_buffer(5, shared_gate.scales)?;
    batch.set_buffer(6, shared_gate.biases)?;
    batch.set_buffer(7, act_out)?;
    batch.set_buffer(8, gate_out)?;
    batch.set_bytes(
        9,
        &SharedFusedParams {
            d,
            i: inter_dim,
            g_gu: gate_up.group_size,
            g_sg: shared_gate.group_size,
        },
    )?;
    let num_sgs = (inter_dim as usize).div_ceil(2) + 1;
    let grid_y = num_sgs.div_ceil(4) * 4;
    batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))
}

/// Uniform parameters for Gated DeltaNet native Metal 4 kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdnParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Key head count (`16`).
    pub hk: u32,
    /// Value head count (`32`).
    pub hv: u32,
    /// Head dimension (`128`).
    pub d: u32,
    /// Causal conv kernel size (`4`).
    pub conv_k: u32,
    /// Stride of fused `in_proj` output (`12352`).
    pub in_stride: u32,
    /// Offset of gate `z` inside `in_proj` (`8192`).
    pub z_off: u32,
    /// Offset of `b` inside `in_proj` (`12288`).
    pub b_off: u32,
    /// Offset of `a` inside `in_proj` (`12320`).
    pub a_off: u32,
    /// `0` = SiLU output gate (Qwen4), `1` = sigmoid output gate.
    pub use_sigmoid: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Encodes all 3 fused Gated DeltaNet kernels (post `in_proj`, pre `out_proj`), fusing
/// `gdn_compute_g_beta` into `gdn_conv_silu_qknorm_gbeta` and inserting explicit buffer barriers
/// for concurrent command encoders (`clade:RFC-69`).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_core(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    proj_all: BufferView<'_>,
    prev_conv_state: BufferView<'_>,
    new_conv_state: BufferView<'_>,
    conv_w: BufferView<'_>,
    a_log: BufferView<'_>,
    dt_bias: BufferView<'_>,
    norm_w: BufferView<'_>,
    state_in: BufferView<'_>,
    state_out: BufferView<'_>,
    q_buf: BufferView<'_>,
    k_buf: BufferView<'_>,
    v_buf: BufferView<'_>,
    g_buf: BufferView<'_>,
    beta_buf: BufferView<'_>,
    y_buf: BufferView<'_>,
    gated_out: BufferView<'_>,
    params: GdnParams,
) -> Result<()> {
    let total_heads = (params.hk as usize)
        .checked_mul(2)
        .and_then(|v| v.checked_add(params.hv as usize))
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_gdn_core",
            reason: format!("head count overflow: hk={}, hv={}", params.hk, params.hv),
        })?;
    // Extra simdgroup `head == total_heads` computes `(g_out, beta_out)` in parallel!
    let grid_y_pre = total_heads
        .checked_add(1)
        .and_then(|v| v.div_ceil(4).checked_mul(4))
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_gdn_core",
            reason: format!("grid_y overflow for total_heads={total_heads}"),
        })?;
    batch.set_pipeline(&pipes.gdn_pre_gbeta)?;
    batch.set_buffer(0, proj_all)?;
    batch.set_buffer(1, prev_conv_state)?;
    batch.set_buffer(2, conv_w)?;
    batch.set_buffer(3, a_log)?;
    batch.set_buffer(4, dt_bias)?;
    batch.set_buffer(5, q_buf)?;
    batch.set_buffer(6, k_buf)?;
    batch.set_buffer(7, v_buf)?;
    batch.set_buffer(8, new_conv_state)?;
    batch.set_buffer(9, g_buf)?;
    batch.set_buffer(10, beta_buf)?;
    batch.set_bytes(11, &params)?;
    batch.dispatch_threads((32, grid_y_pre, params.s as usize), (32, 4, 1))?;
    batch.barrier()?;

    batch.set_pipeline(&pipes.gdn_step)?;
    batch.set_buffer(0, q_buf)?;
    batch.set_buffer(1, k_buf)?;
    batch.set_buffer(2, v_buf)?;
    batch.set_buffer(3, g_buf)?;
    batch.set_buffer(4, beta_buf)?;
    batch.set_buffer(5, state_in)?;
    batch.set_buffer(6, y_buf)?;
    batch.set_buffer(7, state_out)?;
    batch.set_bytes(8, &params)?;
    let dv_groups = (params.d as usize).div_ceil(4);
    batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))?;
    batch.barrier()?;

    batch.set_pipeline(&pipes.gdn_norm_gated)?;
    batch.set_buffer(0, y_buf)?;
    batch.set_buffer(1, proj_all)?;
    batch.set_buffer(2, norm_w)?;
    batch.set_buffer(3, gated_out)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threads((32, params.hv as usize, params.s as usize), (32, 4, 1))
}

/// Uniform parameters for End-to-End Fused MoE kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Model hidden dimension `D` (`2048`).
    pub d: u32,
    /// Routed expert intermediate dimension `I` (`512`).
    pub i: u32,
    /// Total routed experts `E` (`256`).
    pub e: u32,
    /// Active experts per token (`8`).
    pub top_k: u32,
    /// Quantization group size (`64`).
    pub g: u32,
}

/// Encodes ONLY the parallel BF16 MoE router matvec (`logits[S, E] = x @ gate_w^T`), so callers
/// inside a concurrent encoder can overlap it with `moe_shared_fused`.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_moe_router_mv(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    x: BufferView<'_>,
    gate_w_bf16: BufferView<'_>,
    logits_scratch: BufferView<'_>,
    params: MoeParams,
) -> Result<()> {
    if params.e == 0 || !params.e.is_multiple_of(32) || params.e > 512 || params.top_k > 16 {
        return Err(MetalError::InvalidArgs {
            kernel: "moe_router_matvec_bf16_native",
            reason: format!("unsupported E={} top_k={}", params.e, params.top_k),
        });
    }
    if params.s >= 16 && params.d.is_multiple_of(64) {
        batch.set_pipeline(&pipes.moe_router_gemm_nax)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, gate_w_bf16)?;
        batch.set_buffer(2, logits_scratch)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups(
            (
                (params.e as usize).div_ceil(64),
                (params.s as usize).div_ceil(64),
                1,
            ),
            (32, 4, 1),
        )
    } else {
        batch.set_pipeline(&pipes.moe_router_mv)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, gate_w_bf16)?;
        batch.set_buffer(2, logits_scratch)?;
        batch.set_bytes(3, &params)?;
        let num_sgs = (params.e as usize).div_ceil(4);
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }
}

/// Encodes ONLY Top-K + Softmax over `logits[S, E]` so callers inside a concurrent encoder can
/// overlap it with `shared_down`.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_moe_topk8(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits_scratch: BufferView<'_>,
    top_idx_out: BufferView<'_>,
    top_weights_out: BufferView<'_>,
    params: MoeParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.moe_topk8)?;
    batch.set_buffer(0, logits_scratch)?;
    batch.set_buffer(1, top_idx_out)?;
    batch.set_buffer(2, top_weights_out)?;
    batch.set_bytes(3, &params)?;
    let tg_y = (params.s as usize).min(8);
    batch.dispatch_threads((32, params.s as usize, 1), (32, tg_y, 1))
}

/// Encodes full-GPU parallel BF16 MoE router matvec + Top-K selection + Softmax.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_router_topk(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    x: BufferView<'_>,
    gate_w_bf16: BufferView<'_>,
    logits_scratch: BufferView<'_>,
    top_idx_out: BufferView<'_>,
    top_weights_out: BufferView<'_>,
    params: MoeParams,
) -> Result<()> {
    encode_moe_router_mv(batch, pipes, x, gate_w_bf16, logits_scratch, params)?;
    batch.barrier()?;
    encode_moe_topk8(
        batch,
        pipes,
        logits_scratch,
        top_idx_out,
        top_weights_out,
        params,
    )
}

/// Encodes fused 4-bit g64 MoE `gate_proj + up_proj + SwiGLU` reading `x` once.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_gate_up_swiglu_4b(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    x: BufferView<'_>,
    top_idx: BufferView<'_>,
    gate_w: BufferView<'_>,
    gate_s: BufferView<'_>,
    gate_b: BufferView<'_>,
    up_w: BufferView<'_>,
    up_s: BufferView<'_>,
    up_b: BufferView<'_>,
    inter_out: BufferView<'_>,
    params: MoeParams,
) -> Result<()> {
    let num_sgs = (params.i as usize).div_ceil(2);
    let grid_y = num_sgs
        .div_ceil(4)
        .checked_mul(4)
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_moe_gate_up_swiglu_4b",
            reason: format!("grid_y overflow for i={}", params.i),
        })?;
    let grid_z = params
        .s
        .checked_mul(params.top_k)
        .map(|v| v as usize)
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_moe_gate_up_swiglu_4b",
            reason: format!("grid_z overflow: s={}, top_k={}", params.s, params.top_k),
        })?;
    batch.set_pipeline(&pipes.moe_gate_up_swiglu_4b)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, top_idx)?;
    batch.set_buffer(2, gate_w)?;
    batch.set_buffer(3, gate_s)?;
    batch.set_buffer(4, gate_b)?;
    batch.set_buffer(5, up_w)?;
    batch.set_buffer(6, up_s)?;
    batch.set_buffer(7, up_b)?;
    batch.set_buffer(8, inter_out)?;
    batch.set_bytes(9, &params)?;
    batch.dispatch_threads((32, grid_y, grid_z), (32, 4, 1))
}

/// Encodes fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + sigmoid(shared_gate) *
/// shared_out` in one dispatch (zero `[S, 8, D]` intermediate DRAM buffer!).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_down_combine_4b(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    inter: BufferView<'_>,
    top_idx: BufferView<'_>,
    top_weights: BufferView<'_>,
    down_w: BufferView<'_>,
    down_s: BufferView<'_>,
    down_b: BufferView<'_>,
    shared_out: BufferView<'_>,
    shared_gate_logit: BufferView<'_>,
    out: BufferView<'_>,
    params: MoeParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.moe_down_combine_4b)?;
    batch.set_buffer(0, inter)?;
    batch.set_buffer(1, top_idx)?;
    batch.set_buffer(2, top_weights)?;
    batch.set_buffer(3, down_w)?;
    batch.set_buffer(4, down_s)?;
    batch.set_buffer(5, down_b)?;
    batch.set_buffer(6, shared_out)?;
    batch.set_buffer(7, shared_gate_logit)?;
    batch.set_buffer(8, out)?;
    batch.set_bytes(9, &params)?;
    let num_sgs = (params.d as usize).div_ceil(4);
    let grid_y = num_sgs
        .div_ceil(4)
        .checked_mul(4)
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_moe_down_combine_4b",
            reason: format!("grid_y overflow for d={}", params.d),
        })?;
    batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
}

/// Encodes Expert-Grouped Sorted 4-bit MoE Prefill (`S >= 8`, up to `S = 512`):
/// 1. `moe_bucket_sort_native` -> groups all `S * top_k` token-expert pairs by expert (`< 5 us`)
/// 2. `moe_grouped_gate_up_swiglu_4b` -> reads each expert's 4-bit `gate/up` ONCE per 16 tokens
/// 3. `moe_grouped_down_4b` -> reads each expert's 4-bit `down` ONCE per 16 tokens
/// 4. `moe_combine_shared_native` -> reduces `top_k` weighted outputs + `sigmoid(shared_gate) *
///    shared_out`.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_grouped_prefill_4b(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    x: BufferView<'_>,
    top_idx: BufferView<'_>,
    top_weights: BufferView<'_>,
    gate_w: BufferView<'_>,
    gate_s: BufferView<'_>,
    gate_b: BufferView<'_>,
    up_w: BufferView<'_>,
    up_s: BufferView<'_>,
    up_b: BufferView<'_>,
    down_w: BufferView<'_>,
    down_s: BufferView<'_>,
    down_b: BufferView<'_>,
    shared_out: BufferView<'_>,
    shared_gate_logit: BufferView<'_>,
    expert_offsets: BufferView<'_>,
    sorted_slots: BufferView<'_>,
    inter_buf: BufferView<'_>,
    expert_out_buf: BufferView<'_>,
    out: BufferView<'_>,
    params: MoeParams,
) -> Result<()> {
    // 1. Counting sort `S * top_k` slots into 256 expert buckets on GPU.
    batch.set_pipeline(&pipes.moe_bucket_sort)?;
    batch.set_buffer(0, top_idx)?;
    batch.set_buffer(1, expert_offsets)?;
    batch.set_buffer(2, sorted_slots)?;
    batch.set_bytes(3, &params)?;
    batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
    batch.barrier()?;

    // 2. Expert-grouped Apple M5 NAX fused `gate_proj + up_proj + SwiGLU` (`TM=32, BN=64, BK=64`).
    batch.set_pipeline(&pipes.moe_grouped_gate_up_4b)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, expert_offsets)?;
    batch.set_buffer(2, sorted_slots)?;
    batch.set_buffer(3, gate_w)?;
    batch.set_buffer(4, gate_s)?;
    batch.set_buffer(5, gate_b)?;
    batch.set_buffer(6, up_w)?;
    batch.set_buffer(7, up_s)?;
    batch.set_buffer(8, up_b)?;
    batch.set_buffer(9, inter_buf)?;
    batch.set_bytes(10, &params)?;
    batch.dispatch_threadgroups(
        ((params.i as usize).div_ceil(64), 1, params.e as usize),
        (32, 4, 1),
    )?;
    batch.barrier()?;

    // 3. Expert-grouped Apple M5 NAX `down_proj` (`TM=32, BN=64, BK=64`).
    batch.set_pipeline(&pipes.moe_grouped_down_4b)?;
    batch.set_buffer(0, inter_buf)?;
    batch.set_buffer(1, expert_offsets)?;
    batch.set_buffer(2, sorted_slots)?;
    batch.set_buffer(3, top_weights)?;
    batch.set_buffer(4, down_w)?;
    batch.set_buffer(5, down_s)?;
    batch.set_buffer(6, down_b)?;
    batch.set_buffer(7, expert_out_buf)?;
    batch.set_bytes(8, &params)?;
    batch.dispatch_threadgroups(
        ((params.d as usize).div_ceil(64), 1, params.e as usize),
        (32, 4, 1),
    )?;
    batch.barrier()?;

    // 4. Vectorized `bfloat4` reduction across `top_k` slots + `sigmoid(shared_gate) * shared_out`.
    batch.set_pipeline(&pipes.moe_combine_shared)?;
    batch.set_buffer(0, expert_out_buf)?;
    batch.set_buffer(1, shared_out)?;
    batch.set_buffer(2, shared_gate_logit)?;
    batch.set_buffer(3, out)?;
    batch.set_bytes(4, &params)?;
    let d4 = (params.d as usize) / 4;
    batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
}

/// Uniform parameters for native Metal 4 QSA attention kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Query heads (`16`).
    pub hq: u32,
    /// KV heads (`2`).
    pub hk: u32,
    /// Head dimension (`256`).
    pub d: u32,
    /// Stride of fused `in_proj` (`10880`).
    pub in_stride: u32,
    /// Offset of `k` inside `in_proj` (`8192`).
    pub k_off: u32,
    /// Offset of `v` inside `in_proj` (`8704`).
    pub v_off: u32,
    /// Partial rotary dimension (`64`).
    pub rotary_dim: u32,
    /// Current KV cache offset before appending `s` tokens.
    pub offset: u32,
    /// Pre-allocated KV cache time capacity.
    pub max_ctx: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// `-2.0 * log2(rope_theta) / rotary_dim`.
    pub log_theta_inv: f32,
    /// Attention scale `1.0 / sqrt(D)`.
    pub scale: f32,
}

/// Encodes zero-copy QSA Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append, followed by
/// causal GQA dense SDPA + fused output `mul_sigmoid` gate (only 2 launches total!).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_dense_gated(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    proj_all: BufferView<'_>,
    q_w: BufferView<'_>,
    k_w: BufferView<'_>,
    q_buf: BufferView<'_>,
    k_cache: BufferView<'_>,
    v_cache: BufferView<'_>,
    gated_out: BufferView<'_>,
    params: QsaParams,
) -> Result<()> {
    let qk_grid_y = (params.hk as usize)
        .checked_mul(2)
        .and_then(|v| v.checked_add(params.hq as usize))
        .and_then(|v| v.div_ceil(4).checked_mul(4))
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_qsa_dense_gated",
            reason: format!("qk grid_y overflow: hq={}, hk={}", params.hq, params.hk),
        })?;
    batch.set_pipeline(&pipes.qsa_qk_rope_kv)?;
    batch.set_buffer(0, proj_all)?;
    batch.set_buffer(1, q_w)?;
    batch.set_buffer(2, k_w)?;
    batch.set_buffer(3, q_buf)?;
    batch.set_buffer(4, k_cache)?;
    batch.set_buffer(5, v_cache)?;
    batch.set_bytes(6, &params)?;
    batch.dispatch_threads((32, qk_grid_y, params.s as usize), (32, 4, 1))?;
    batch.barrier()?;

    let use_gqa8 = params.s >= 8 && params.hk.checked_mul(8) == Some(params.hq) && params.d == 256;
    if use_gqa8 {
        batch.set_pipeline(&pipes.qsa_dense_sdpa_prefill_gqa8)?;
    } else {
        batch.set_pipeline(&pipes.qsa_dense_sdpa_gated)?;
    }
    batch.set_buffer(0, q_buf)?;
    batch.set_buffer(1, k_cache)?;
    batch.set_buffer(2, v_cache)?;
    batch.set_buffer(3, proj_all)?;
    batch.set_buffer(4, gated_out)?;
    batch.set_bytes(5, &params)?;
    let grid_y = if use_gqa8 {
        params.hk as usize
    } else {
        params.hq as usize
    };
    batch.dispatch_threadgroups((1, grid_y, params.s as usize), (256, 1, 1))
}

/// Uniform parameters for PLE n-gram hash + 16-head lookup.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleHashParams {
    /// Sequence length `S`.
    pub s: u32,
    /// N-gram order (`3`).
    pub ngram_size: u32,
    /// Heads per n-gram order (`8`).
    pub heads_per_ngram: u32,
    /// Total n-gram heads (`16`).
    pub num_heads: u32,
    /// Per-head embedding dim (`128`).
    pub head_dim: u32,
    /// Quantization bits (`4`).
    pub bits: u32,
    /// Quantization group size (`32`).
    pub group_size: u32,
    /// Explicit padding matching MSL `long` 8-byte alignment.
    pub _pad0: u32,
    /// EOS token ID used for n-gram boundary clamping.
    pub eos_token_id: i64,
    /// Scalar weight scale multiplier.
    pub weight_scale: f32,
    /// Trailing struct alignment padding to 8 bytes.
    pub _pad1: u32,
}

/// Uniform parameters for PLE gate + dilated short convolution.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleGateParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Stream count `HC` (`4`).
    pub hc: u32,
    /// Per-stream hidden dimension `D` (`2048`).
    pub d: u32,
    /// Short conv kernel size (`4`).
    pub conv_k: u32,
    /// Short conv dilation (`3`).
    pub dilation: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Encodes fused PLE n-gram hash + 16-head quantized embedding lookup + rolling tail update.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_hash_lookup(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    prev_tail: BufferView<'_>,
    token_ids: BufferView<'_>,
    mults: BufferView<'_>,
    head_sizes: BufferView<'_>,
    head_row_offs: BufferView<'_>,
    table_w: BufferView<'_>,
    table_s: BufferView<'_>,
    table_b: BufferView<'_>,
    emb_out: BufferView<'_>,
    new_tail: BufferView<'_>,
    params: PleHashParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.ple_hash_lookup)?;
    batch.set_buffer(0, prev_tail)?;
    batch.set_buffer(1, token_ids)?;
    batch.set_buffer(2, mults)?;
    batch.set_buffer(3, head_sizes)?;
    batch.set_buffer(4, head_row_offs)?;
    batch.set_buffer(5, table_w)?;
    batch.set_buffer(6, table_s)?;
    batch.set_buffer(7, table_b)?;
    batch.set_buffer(8, emb_out)?;
    batch.set_buffer(9, new_tail)?;
    batch.set_bytes(10, &params)?;
    let tg_x = (params.head_dim as usize).min(128);
    batch.dispatch_threads(
        (
            params.head_dim as usize,
            params.num_heads as usize,
            params.s as usize,
        ),
        (tg_x, 1, 1),
    )
}

/// Encodes PLE gate/norm + dilated short-conv1d + residual add straight into `hidden_inout`.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_gate_and_conv(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    key_raw: BufferView<'_>,
    val_raw: BufferView<'_>,
    hidden_inout: BufferView<'_>,
    w_key: BufferView<'_>,
    w_query: BufferView<'_>,
    w_conv: BufferView<'_>,
    conv_w: BufferView<'_>,
    prev_conv_state: BufferView<'_>,
    new_conv_state: BufferView<'_>,
    gated_buf: BufferView<'_>,
    conv_in_buf: BufferView<'_>,
    params: PleGateParams,
) -> Result<()> {
    let dim = params
        .hc
        .checked_mul(params.d)
        .map(|v| v as usize)
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_ple_gate_and_conv",
            reason: format!("dim overflow: hc={}, d={}", params.hc, params.d),
        })?;
    batch.set_pipeline(&pipes.ple_gate_norm)?;
    batch.set_buffer(0, key_raw)?;
    batch.set_buffer(1, val_raw)?;
    batch.set_buffer(2, hidden_inout)?;
    batch.set_buffer(3, w_key)?;
    batch.set_buffer(4, w_query)?;
    batch.set_buffer(5, w_conv)?;
    batch.set_buffer(6, gated_buf)?;
    batch.set_buffer(7, conv_in_buf)?;
    batch.set_bytes(8, &params)?;
    batch.dispatch_threads(
        (32, params.hc as usize, params.s as usize),
        (32, params.hc as usize, 1),
    )?;
    batch.barrier()?;

    batch.set_pipeline(&pipes.ple_short_conv_add)?;
    batch.set_buffer(0, conv_in_buf)?;
    batch.set_buffer(1, gated_buf)?;
    batch.set_buffer(2, prev_conv_state)?;
    batch.set_buffer(3, conv_w)?;
    batch.set_buffer(4, new_conv_state)?;
    batch.set_buffer(5, hidden_inout)?;
    batch.set_bytes(6, &params)?;
    batch.dispatch_threads((dim, params.s as usize, 1), (dim.min(256), 1, 1))
}

/// Encodes vectorized single-pass GPU argmax over BF16 `logits[S, V] -> out_ids[S]` (`u32`),
/// optionally remapping compact vocabulary indices to original token IDs via `vocab_map`.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_argmax_bf16(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits: BufferView<'_>,
    out_ids: BufferView<'_>,
    s: u32,
    vocab: u32,
) -> Result<()> {
    encode_argmax_bf16_mapped(batch, pipes, logits, out_ids, None, s, vocab)
}

/// Encodes GPU argmax with optional compact-to-original vocabulary index remapping
/// (`clade:DES-399`).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_argmax_bf16_mapped(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits: BufferView<'_>,
    out_ids: BufferView<'_>,
    vocab_map: Option<BufferView<'_>>,
    s: u32,
    vocab: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ArgmaxParams {
        s: u32,
        v: u32,
        use_vocab_map: u32,
    }
    let use_vocab_map = u32::from(vocab_map.is_some());
    let map_view = vocab_map.unwrap_or_else(|| pipes.dummy_vocab_map.view());
    batch.set_pipeline(&pipes.argmax_bf16)?;
    batch.set_buffer(0, logits)?;
    batch.set_buffer(1, out_ids)?;
    batch.set_buffer(2, map_view)?;
    batch.set_bytes(
        3,
        &ArgmaxParams {
            s,
            v: vocab,
            use_vocab_map,
        },
    )?;
    batch.dispatch_threadgroups((s as usize, 1, 1), (256, 1, 1))
}

/// Encodes full-vector BF16 RMSNorm `[S, D]` (used by MTP `pre_fc_norm_embedding` &
/// `pre_fc_norm_hidden`).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_rms_norm_full(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    x: BufferView<'_>,
    w: BufferView<'_>,
    out: BufferView<'_>,
    s: u32,
    d: u32,
    eps: f32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FullRmsParams {
        s: u32,
        d: u32,
        eps: f32,
    }
    batch.set_pipeline(&pipes.rms_norm_full)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, w)?;
    batch.set_buffer(2, out)?;
    batch.set_bytes(3, &FullRmsParams { s, d, eps })?;
    batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
}

/// Encodes MTP broadcast fusion `out[s, c, d] = proj_emb[s, d] + proj_hid[s, c, d]`.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_mtp_add_broadcast(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    proj_emb: BufferView<'_>,
    proj_hid: BufferView<'_>,
    out: BufferView<'_>,
    s: u32,
    hc: u32,
    d: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MtpAddParams {
        s: u32,
        hc: u32,
        d: u32,
    }
    batch.set_pipeline(&pipes.mtp_add_broadcast)?;
    batch.set_buffer(0, proj_emb)?;
    batch.set_buffer(1, proj_hid)?;
    batch.set_buffer(2, out)?;
    batch.set_bytes(3, &MtpAddParams { s, hc, d })?;
    let d4 = (d / 4) as usize;
    batch.dispatch_threads((d4, hc as usize, s as usize), (d4.min(256), 1, 1))
}

/// Encodes GPU-side token ID slot copy `dst[dst_idx] = src[src_idx]`.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_mtp_pack_token(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    src: BufferView<'_>,
    dst: BufferView<'_>,
    src_idx: u32,
    dst_idx: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PackTokParams {
        src_idx: u32,
        dst_idx: u32,
    }
    batch.set_pipeline(&pipes.mtp_pack_token)?;
    batch.set_buffer(0, src)?;
    batch.set_buffer(1, dst)?;
    batch.set_bytes(2, &PackTokParams { src_idx, dst_idx })?;
    batch.dispatch_threads((1, 1, 1), (1, 1, 1))
}

/// Encodes fast vectorized BF16 slice copy (`count_elems` must be a multiple of 4).
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_copy_bf16_slice(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    src: BufferView<'_>,
    dst: BufferView<'_>,
    src_elem_off: u32,
    dst_elem_off: u32,
    count_elems: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CopySliceParams {
        src_b4_off: u32,
        dst_b4_off: u32,
        count_b4: u32,
    }
    let count_b4 = count_elems / 4;
    batch.set_pipeline(&pipes.mtp_copy_bf16_slice)?;
    batch.set_buffer(0, src)?;
    batch.set_buffer(1, dst)?;
    batch.set_bytes(
        2,
        &CopySliceParams {
            src_b4_off: src_elem_off / 4,
            dst_b4_off: dst_elem_off / 4,
            count_b4,
        },
    )?;
    let n = count_b4 as usize;
    batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
}

/// Encodes standalone Gated DeltaNet recurrence replay (`state_in -> state_out`) over `params.s`
/// accepted tokens during partial speculative rollback.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_step_only(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    q_buf: BufferView<'_>,
    k_buf: BufferView<'_>,
    v_buf: BufferView<'_>,
    g_buf: BufferView<'_>,
    beta_buf: BufferView<'_>,
    state_in: BufferView<'_>,
    y_buf: BufferView<'_>,
    state_out: BufferView<'_>,
    params: GdnParams,
) -> Result<()> {
    batch.set_pipeline(&pipes.gdn_step)?;
    batch.set_buffer(0, q_buf)?;
    batch.set_buffer(1, k_buf)?;
    batch.set_buffer(2, v_buf)?;
    batch.set_buffer(3, g_buf)?;
    batch.set_buffer(4, beta_buf)?;
    batch.set_buffer(5, state_in)?;
    batch.set_buffer(6, y_buf)?;
    batch.set_buffer(7, state_out)?;
    batch.set_bytes(8, &params)?;
    let dv_groups = (params.d as usize).div_ceil(4);
    batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
}

/// Encodes Gated DeltaNet Conv1d state rollback after partial speculative accept.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_conv_rollback(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    prev_conv: BufferView<'_>,
    saved_proj: BufferView<'_>,
    out_conv: BufferView<'_>,
    conv_dim: u32,
    in_stride: u32,
    keep: u32,
    accepted: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ConvRollbackParams {
        conv_dim: u32,
        in_stride: u32,
        keep: u32,
        accepted: u32,
    }
    batch.set_pipeline(&pipes.gdn_conv_rollback)?;
    batch.set_buffer(0, prev_conv)?;
    batch.set_buffer(1, saved_proj)?;
    batch.set_buffer(2, out_conv)?;
    batch.set_bytes(
        3,
        &ConvRollbackParams {
            conv_dim,
            in_stride,
            keep,
            accepted,
        },
    )?;
    batch.dispatch_threads(
        (conv_dim as usize, 1, 1),
        ((conv_dim as usize).min(256), 1, 1),
    )
}

/// Encodes Layer-2 PLE Conv1d + n-gram tail rollback after partial speculative accept.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_rollback(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    prev_conv: BufferView<'_>,
    saved_conv_in: BufferView<'_>,
    out_conv: BufferView<'_>,
    prev_tail: BufferView<'_>,
    verify_ids: BufferView<'_>,
    out_tail: BufferView<'_>,
    dim: u32,
    conv_keep: u32,
    tail_len: u32,
    accepted: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PleRollbackParams {
        dim: u32,
        conv_keep: u32,
        tail_len: u32,
        accepted: u32,
    }
    batch.set_pipeline(&pipes.ple_rollback)?;
    batch.set_buffer(0, prev_conv)?;
    batch.set_buffer(1, saved_conv_in)?;
    batch.set_buffer(2, out_conv)?;
    batch.set_buffer(3, prev_tail)?;
    batch.set_buffer(4, verify_ids)?;
    batch.set_buffer(5, out_tail)?;
    batch.set_bytes(
        6,
        &PleRollbackParams {
            dim,
            conv_keep,
            tail_len,
            accepted,
        },
    )?;
    batch.dispatch_threads((dim as usize, 1, 1), ((dim as usize).min(256), 1, 1))
}

/// Uniform parameters for [`encode_sample_top_p`] and [`encode_target_prob_of_token`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    /// Batch/sequence rows `S`.
    pub s: u32,
    /// Active (possibly compacted) vocabulary size `V`.
    pub v: u32,
    /// `0` = BF16 logits, `1` = F32 preprocessed logits.
    pub src_is_f32: u32,
    /// Top-K limit (`0` = disabled).
    pub top_k: u32,
    /// `1.0 / temperature` (`<= 0.0` triggers greedy argmax).
    pub inv_temp: f32,
    /// Top-P nucleus probability threshold (`0 < top_p <= 1.0`).
    pub top_p: f32,
    /// Min-P relative threshold (`0.0` = disabled).
    pub min_p: f32,
    /// Per-step deterministic RNG seed.
    pub rng_seed: u32,
    /// Non-zero when a compact vocabulary map is bound at buffer(3).
    pub use_vocab_map: u32,
    /// Full original vocabulary size (bounds-check for `orig_to_compact`).
    pub full_vocab: u32,
}

/// Encodes BF16 -> F32 logits conversion with optional `llguidance` u32 grammar bitmask.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_logits_bf16_to_f32_mask(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits_bf16: BufferView<'_>,
    grammar_mask: BufferView<'_>,
    logits_f32: BufferView<'_>,
    s: u32,
    vocab: u32,
    has_mask: bool,
    mask_words: u32,
) -> Result<()> {
    encode_logits_bf16_to_f32_mask_mapped(
        batch,
        pipes,
        logits_bf16,
        grammar_mask,
        logits_f32,
        None,
        s,
        vocab,
        has_mask,
        mask_words,
    )
}

/// Encodes BF16 -> F32 logits conversion + `llguidance` u32 bitmask with optional compact-to-orig
/// vocabulary remapping (`clade:DES-399`).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_logits_bf16_to_f32_mask_mapped(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits_bf16: BufferView<'_>,
    grammar_mask: BufferView<'_>,
    logits_f32: BufferView<'_>,
    vocab_map: Option<BufferView<'_>>,
    s: u32,
    vocab: u32,
    has_mask: bool,
    mask_words: u32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PenaltyMaskParams {
        s: u32,
        v: u32,
        has_mask: u32,
        mask_words: u32,
        use_vocab_map: u32,
    }
    let use_vocab_map = u32::from(vocab_map.is_some());
    let map_view = vocab_map.unwrap_or_else(|| pipes.dummy_vocab_map.view());
    batch.set_pipeline(&pipes.logits_bf16_to_f32_mask)?;
    batch.set_buffer(0, logits_bf16)?;
    batch.set_buffer(1, grammar_mask)?;
    batch.set_buffer(2, logits_f32)?;
    batch.set_buffer(3, map_view)?;
    batch.set_bytes(
        4,
        &PenaltyMaskParams {
            s,
            v: vocab,
            has_mask: u32::from(has_mask),
            mask_words,
            use_vocab_map,
        },
    )?;
    batch.dispatch_threads((vocab as usize, s as usize, 1), (256, 1, 1))
}

/// Encodes in-place repetition, presence, and frequency penalties on F32 logits.
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_logits_apply_penalties(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits_f32: BufferView<'_>,
    tok_ids: BufferView<'_>,
    tok_counts: BufferView<'_>,
    s: u32,
    vocab: u32,
    unique_count: u32,
    rep_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PenaltyApplyParams {
        s: u32,
        v: u32,
        unique_count: u32,
        rep_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
    }
    if unique_count == 0 {
        return Ok(());
    }
    batch.set_pipeline(&pipes.logits_apply_penalties)?;
    batch.set_buffer(0, logits_f32)?;
    batch.set_buffer(1, tok_ids)?;
    batch.set_buffer(2, tok_counts)?;
    batch.set_bytes(
        3,
        &PenaltyApplyParams {
            s,
            v: vocab,
            unique_count,
            rep_penalty,
            presence_penalty,
            frequency_penalty,
        },
    )?;
    let n = unique_count as usize;
    batch.dispatch_threads((n, s as usize, 1), (n.min(256), 1, 1))
}

/// Encodes single-kernel GPU Top-P / Top-K / Min-P / Temperature categorical sampling.
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_sample_top_p(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits_raw: BufferView<'_>,
    out_ids: BufferView<'_>,
    out_probs: BufferView<'_>,
    params: SampleParams,
) -> Result<()> {
    encode_sample_top_p_mapped(batch, pipes, logits_raw, out_ids, out_probs, None, params)
}

/// Encodes GPU Top-P sampling with optional compact-to-original vocabulary remapping
/// (`clade:DES-399`).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_sample_top_p_mapped(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits_raw: BufferView<'_>,
    out_ids: BufferView<'_>,
    out_probs: BufferView<'_>,
    vocab_map: Option<BufferView<'_>>,
    mut params: SampleParams,
) -> Result<()> {
    params.use_vocab_map = u32::from(vocab_map.is_some());
    let map_view = vocab_map.unwrap_or_else(|| pipes.dummy_vocab_map.view());
    batch.set_pipeline(&pipes.sample_top_p)?;
    batch.set_buffer(0, logits_raw)?;
    batch.set_buffer(1, out_ids)?;
    batch.set_buffer(2, out_probs)?;
    batch.set_buffer(3, map_view)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups((params.s as usize, 1, 1), (256, 1, 1))
}

/// Encodes exact target-distribution probability lookup for drafted tokens (Leviathan
/// verification).
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_target_prob_of_token(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits_raw: BufferView<'_>,
    draft_ids: BufferView<'_>,
    out_target_probs: BufferView<'_>,
    params: SampleParams,
) -> Result<()> {
    encode_target_prob_of_token_mapped(
        batch,
        pipes,
        logits_raw,
        draft_ids,
        out_target_probs,
        None,
        params,
    )
}

/// Encodes exact target-distribution probability lookup with optional `orig_to_compact` mapping
/// (`clade:DES-399`).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_target_prob_of_token_mapped(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    logits_raw: BufferView<'_>,
    draft_ids: BufferView<'_>,
    out_target_probs: BufferView<'_>,
    orig_to_compact: Option<BufferView<'_>>,
    mut params: SampleParams,
) -> Result<()> {
    params.use_vocab_map = u32::from(orig_to_compact.is_some());
    let map_view = orig_to_compact.unwrap_or_else(|| pipes.dummy_vocab_map.view());
    batch.set_pipeline(&pipes.target_prob_of_token)?;
    batch.set_buffer(0, logits_raw)?;
    batch.set_buffer(1, draft_ids)?;
    batch.set_buffer(2, out_target_probs)?;
    batch.set_buffer(3, map_view)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups((params.s as usize, 1, 1), (256, 1, 1))
}

/// Uniform parameters for long-context QSA sparse indexer kernels (`kv_len > 2048`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IndexerParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Fused QSA `in_proj` output stride (`10880`).
    pub in_stride: u32,
    /// Offset of `index_qk` inside `in_proj` (`9216`).
    pub idx_off: u32,
    /// Indexer query heads (`4`).
    pub n_heads: u32,
    /// Indexer head dimension (`128`).
    pub head_dim: u32,
    /// Partial rotary dim (`64`).
    pub rotary_dim: u32,
    /// Block compression ratio (`4`).
    pub r: u32,
    /// KV offset BEFORE appending `s` tokens.
    pub prev_offset: u32,
    /// Total completed blocks AFTER appending `s` tokens.
    pub n_blocks: u32,
    /// Number of top blocks selected (`512` -> `2048` tokens).
    pub block_topk: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// `-2.0 * log2(rope_theta) / rotary_dim`.
    pub log_theta_inv: f32,
    /// `1.0 / sqrt(head_dim)`.
    pub scale: f32,
}

/// Encodes QSA sparse indexer block-key update (`r=4` mean-pool + RMSNorm + RoPE).
///
/// # Errors
///
/// Propagates encoder errors.
pub fn encode_qsa_indexer_update(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    proj_all: BufferView<'_>,
    k_norm_w: BufferView<'_>,
    pending_k: BufferView<'_>,
    block_keys: BufferView<'_>,
    params: IndexerParams,
) -> Result<()> {
    if params.r == 0 {
        return Err(MetalError::InvalidArgs {
            kernel: "encode_qsa_indexer_update",
            reason: "compress ratio r must be positive".to_owned(),
        });
    }
    let prev_blocks = params.prev_offset / params.r;
    let new_blocks = params.n_blocks.saturating_sub(prev_blocks).max(1) as usize;
    batch.set_pipeline(&pipes.qsa_indexer_update)?;
    batch.set_buffer(0, proj_all)?;
    batch.set_buffer(1, k_norm_w)?;
    batch.set_buffer(2, pending_k)?;
    batch.set_buffer(3, block_keys)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threads((32, new_blocks, 1), (32, 1, 1))
}

/// Encodes QSA sparse indexer block scoring + Top-512 selection + zero-copy Flash-Decoding sparse
/// attention + fused `mul_sigmoid` gate (for long contexts `kv_len > 2048`).
///
/// # Errors
///
/// Propagates encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_indexed_gated(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    proj_all: BufferView<'_>,
    q_norm_w: BufferView<'_>,
    k_norm_w: BufferView<'_>,
    idx_q_norm_w: BufferView<'_>,
    q_buf: BufferView<'_>,
    q_idx_buf: BufferView<'_>,
    k_cache: BufferView<'_>,
    v_cache: BufferView<'_>,
    block_keys: BufferView<'_>,
    block_scores: BufferView<'_>,
    tok_indices: BufferView<'_>,
    gated_out: BufferView<'_>,
    qsa_params: QsaParams,
    idx_params: IndexerParams,
) -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaSparseParams {
        base: QsaParams,
        sel_k: u32,
    }
    let qk_grid_y = (qsa_params.hk as usize)
        .checked_mul(2)
        .and_then(|v| v.checked_add(qsa_params.hq as usize))
        .and_then(|v| v.div_ceil(4).checked_mul(4))
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_qsa_indexed_gated",
            reason: format!(
                "qk grid_y overflow: hq={}, hk={}",
                qsa_params.hq, qsa_params.hk
            ),
        })?;
    let block_groups = (idx_params.n_blocks as usize).div_ceil(16);
    let score_grid_y =
        block_groups
            .div_ceil(4)
            .checked_mul(4)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "encode_qsa_indexed_gated",
                reason: format!("score grid_y overflow: n_blocks={}", idx_params.n_blocks),
            })?;
    let sel_k = idx_params
        .block_topk
        .checked_add(1)
        .and_then(|v| v.checked_mul(idx_params.r))
        .ok_or_else(|| MetalError::InvalidArgs {
            kernel: "encode_qsa_indexed_gated",
            reason: format!(
                "sel_k overflow: block_topk={}, r={}",
                idx_params.block_topk, idx_params.r
            ),
        })?;

    // 1. Q/K RMSNorm + RoPE + direct KV append (runs concurrently with `indexer_update` &
    //    `prep_q`!)
    batch.set_pipeline(&pipes.qsa_qk_rope_kv)?;
    batch.set_buffer(0, proj_all)?;
    batch.set_buffer(1, q_norm_w)?;
    batch.set_buffer(2, k_norm_w)?;
    batch.set_buffer(3, q_buf)?;
    batch.set_buffer(4, k_cache)?;
    batch.set_buffer(5, v_cache)?;
    batch.set_bytes(6, &qsa_params)?;
    batch.dispatch_threads((32, qk_grid_y, qsa_params.s as usize), (32, 4, 1))?;

    // 2a. Precompute normalized + NeoX-RoPE'd + scaled indexer queries `q_idx[S, 4, 128]` ONCE.
    batch.set_pipeline(&pipes.qsa_indexer_prep_q)?;
    batch.set_buffer(0, proj_all)?;
    batch.set_buffer(1, idx_q_norm_w)?;
    batch.set_buffer(2, q_idx_buf)?;
    batch.set_bytes(3, &idx_params)?;
    batch.dispatch_threads(
        (32, idx_params.n_heads as usize, idx_params.s as usize),
        (32, idx_params.n_heads as usize, 1),
    )?;
    // Single barrier synchronizes `indexer_update` (if encoded right before), `qk_rope_kv`, and
    // `prep_q`!
    batch.barrier()?;

    // 2b. Score all visible blocks via register-resident `q_idx` sweeping 16 blocks/simdgroup.
    batch.set_pipeline(&pipes.qsa_indexer_score)?;
    batch.set_buffer(0, q_idx_buf)?;
    batch.set_buffer(1, block_keys)?;
    batch.set_buffer(2, block_scores)?;
    batch.set_bytes(3, &idx_params)?;
    batch.dispatch_threads((32, score_grid_y, idx_params.s as usize), (32, 4, 1))?;
    batch.barrier()?;

    // 3. Top-512 block selection + token index expansion
    batch.set_pipeline(&pipes.qsa_indexer_topk)?;
    batch.set_buffer(0, block_scores)?;
    batch.set_buffer(1, tok_indices)?;
    batch.set_bytes(2, &idx_params)?;
    batch.dispatch_threadgroups((idx_params.s as usize, 1, 1), (256, 1, 1))?;
    batch.barrier()?;

    // 4. Zero-copy sparse GQA SDPA + fused `mul_sigmoid` gate (GQA-8 shared-KV for `S >= 8`!)
    let use_gqa8 = qsa_params.s >= 8
        && qsa_params.hk.checked_mul(8) == Some(qsa_params.hq)
        && qsa_params.d == 256;
    if use_gqa8 {
        batch.set_pipeline(&pipes.qsa_indexed_sdpa_prefill_gqa8)?;
    } else {
        batch.set_pipeline(&pipes.qsa_indexed_sdpa_gated)?;
    }
    batch.set_buffer(0, q_buf)?;
    batch.set_buffer(1, k_cache)?;
    batch.set_buffer(2, v_cache)?;
    batch.set_buffer(3, proj_all)?;
    batch.set_buffer(4, tok_indices)?;
    batch.set_buffer(5, gated_out)?;
    batch.set_bytes(
        6,
        &QsaSparseParams {
            base: qsa_params,
            sel_k,
        },
    )?;
    let grid_y = if use_gqa8 {
        qsa_params.hk as usize
    } else {
        qsa_params.hq as usize
    };
    batch.dispatch_threadgroups((1, grid_y, qsa_params.s as usize), (256, 1, 1))
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use half::bf16;
    use mlx_rs::{
        Array, Dtype, fast, nn, ops,
        ops::{
            GatherQmmOptions, QuantizationMode, QuantizeOptions, gather_qmm,
            indexing::{TryIndexOp, argmax_axis, take_along_axis},
            quantize,
        },
        random, transforms,
    };

    use super::{
        GdnParams, HcMixParams, HcNormParams, IndexerParams, MoeParams, NativePipelines,
        PleGateParams, PleHashParams, QsaParams, SampleParams, encode_argmax_bf16,
        encode_argmax_bf16_mapped, encode_gdn_core, encode_hc_inject_and_norm, encode_hc_post_mix,
        encode_hc_scale_silu, encode_logits_bf16_to_f32_mask_mapped, encode_moe_down_combine_4b,
        encode_moe_gate_up_swiglu_4b, encode_moe_router_topk, encode_ple_gate_and_conv,
        encode_ple_hash_lookup, encode_qsa_dense_gated, encode_qsa_indexed_gated,
        encode_qsa_indexer_update, encode_sample_top_p_mapped, encode_target_prob_of_token_mapped,
    };
    use crate::{
        MetalBuffer, MetalContext, MetalError, StorageMode, encode_moe_grouped_prefill_4b,
    };

    fn to_u16(a: &Array) -> Result<Vec<u16>> {
        let f = a.contiguous()?.as_dtype(Dtype::Float32)?;
        transforms::eval([&f])?;
        Ok(f.as_slice::<f32>()
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect())
    }

    fn to_u32(a: &Array) -> Result<Vec<u32>> {
        let c = a.contiguous()?;
        transforms::eval([&c])?;
        Ok(c.as_slice::<u32>().to_vec())
    }

    fn max_bf16_diff(got_u16: &[u16], ref_f32: &[f32]) -> f32 {
        got_u16
            .iter()
            .zip(ref_f32.iter())
            .map(|(&u, &r)| (bf16::from_bits(u).to_f32() - r).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn test_should_match_mlx_for_fused_256_expert_moe_s1_and_s3() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;
        let (d, i_dim, e, top_k) = (2048_i32, 512_i32, 256_i32, 8_i32);

        let gate_w =
            random::normal::<f32>(&[e, d], None, Some(0.05), None)?.as_dtype(Dtype::Bfloat16)?;
        let qopts = QuantizeOptions {
            group_size: Some(64),
            bits: Some(4),
            mode: QuantizationMode::Affine,
        };
        let (gw, gs, gb) = quantize(
            &random::normal::<f32>(&[e, i_dim, d], None, Some(0.05), None)?
                .as_dtype(Dtype::Bfloat16)?,
            qopts,
        )?;
        let (uw, us, ub) = quantize(
            &random::normal::<f32>(&[e, i_dim, d], None, Some(0.05), None)?
                .as_dtype(Dtype::Bfloat16)?,
            qopts,
        )?;
        let (dw, ds, db) = quantize(
            &random::normal::<f32>(&[e, d, i_dim], None, Some(0.05), None)?
                .as_dtype(Dtype::Bfloat16)?,
            qopts,
        )?;
        let (gb, ub, db) = (
            gb.ok_or_else(|| anyhow::anyhow!("gb"))?,
            ub.ok_or_else(|| anyhow::anyhow!("ub"))?,
            db.ok_or_else(|| anyhow::anyhow!("db"))?,
        );
        transforms::eval([&gate_w, &gw, &gs, &gb, &uw, &us, &ub, &dw, &ds, &db])?;

        let gate_w_buf = ctx.buffer_from_slice(&to_u16(&gate_w)?)?;
        let gw_buf = ctx.buffer_from_slice(&to_u32(&gw)?)?;
        let gs_buf = ctx.buffer_from_slice(&to_u16(&gs)?)?;
        let gb_buf = ctx.buffer_from_slice(&to_u16(&gb)?)?;
        let uw_buf = ctx.buffer_from_slice(&to_u32(&uw)?)?;
        let us_buf = ctx.buffer_from_slice(&to_u16(&us)?)?;
        let ub_buf = ctx.buffer_from_slice(&to_u16(&ub)?)?;
        let dw_buf = ctx.buffer_from_slice(&to_u32(&dw)?)?;
        let ds_buf = ctx.buffer_from_slice(&to_u16(&ds)?)?;
        let db_buf = ctx.buffer_from_slice(&to_u16(&db)?)?;

        for s in [1_i32, 3_i32] {
            let x = random::normal::<f32>(&[1, s, d], None, Some(0.25), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let shared_out = random::normal::<f32>(&[1, s, d], None, Some(0.2), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let shared_gate = random::normal::<f32>(&[1, s, 1], None, Some(0.5), None)?
                .as_dtype(Dtype::Bfloat16)?;

            // MLX reference
            let logits = ops::matmul(
                &x.as_dtype(Dtype::Float32)?,
                &gate_w.as_dtype(Dtype::Float32)?.transpose()?,
            )?;
            let idx = ops::argpartition_axis(&logits.negative()?, top_k - 1, -1)?.try_index((
                ..,
                ..,
                ..top_k,
            ))?;
            let top_l = take_along_axis(&logits, &idx, -1)?;
            let w_ref = ops::softmax_axis(&top_l, -1, false)?;
            let gqmm = GatherQmmOptions {
                lhs_indices: None,
                rhs_indices: Some(&idx),
                transpose: true,
                group_size: Some(64),
                bits: Some(4),
                mode: QuantizationMode::Affine,
                sorted_indices: false,
            };
            let x_exp = x.reshape(&[1, s, 1, 1, d])?;
            let g_out = gather_qmm(&x_exp, &gw, &gs, Some(&gb), gqmm)?;
            let u_out = gather_qmm(&x_exp, &uw, &us, Some(&ub), gqmm)?;
            let act = nn::silu(&g_out)?.multiply(&u_out)?;
            let routed = gather_qmm(&act, &dw, &ds, Some(&db), gqmm)?.reshape(&[1, s, top_k, d])?;
            let out_ref = routed
                .multiply(&w_ref.reshape(&[1, s, top_k, 1])?)?
                .sum_axis(-2, false)?
                .as_dtype(Dtype::Bfloat16)?
                .add(&ops::sigmoid(&shared_gate)?.multiply(&shared_out)?)?
                .as_dtype(Dtype::Float32)?;
            transforms::eval([&out_ref])?;

            // Native Metal 4 fused MoE
            let x_buf = ctx.buffer_from_slice(&to_u16(&x)?)?;
            let sh_buf = ctx.buffer_from_slice(&to_u16(&shared_out)?)?;
            let sg_buf = ctx.buffer_from_slice(&to_u16(&shared_gate)?)?;
            let logits_buf = ctx.alloc_buffer((s * e) as usize * 4, StorageMode::Private)?;
            let idx_buf = ctx.alloc_buffer((s * top_k) as usize * 4, StorageMode::Shared)?;
            let wt_buf = ctx.alloc_buffer((s * top_k) as usize * 4, StorageMode::Shared)?;
            let inter_buf =
                ctx.alloc_buffer((s * top_k * i_dim) as usize * 2, StorageMode::Shared)?;
            let out_buf = ctx.alloc_buffer((s * d) as usize * 2, StorageMode::Shared)?;

            let params = MoeParams {
                s: s as u32,
                d: d as u32,
                i: i_dim as u32,
                e: e as u32,
                top_k: top_k as u32,
                g: 64,
            };
            let mut batch = ctx.begin_batch()?;
            encode_moe_router_topk(
                &mut batch,
                &pipes,
                x_buf.view(),
                gate_w_buf.view(),
                logits_buf.view(),
                idx_buf.view(),
                wt_buf.view(),
                params,
            )?;
            encode_moe_gate_up_swiglu_4b(
                &mut batch,
                &pipes,
                x_buf.view(),
                idx_buf.view(),
                gw_buf.view(),
                gs_buf.view(),
                gb_buf.view(),
                uw_buf.view(),
                us_buf.view(),
                ub_buf.view(),
                inter_buf.view(),
                params,
            )?;
            encode_moe_down_combine_4b(
                &mut batch,
                &pipes,
                inter_buf.view(),
                idx_buf.view(),
                wt_buf.view(),
                dw_buf.view(),
                ds_buf.view(),
                db_buf.view(),
                sh_buf.view(),
                sg_buf.view(),
                out_buf.view(),
                params,
            )?;
            batch.commit_and_wait()?;

            let diff = max_bf16_diff(&out_buf.to_vec::<u16>()?, out_ref.as_slice::<f32>());
            assert!(diff < 3e-2, "fused MoE mismatch s={s}: max_diff={diff}");
        }
        Ok(())
    }

    #[test]
    fn test_should_match_mlx_for_hc_gdn_qsa_and_argmax() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;

        // 1. Hyper-Connections (inject_and_norm + scale_silu + post_mix)
        {
            let (s, hc, d, lr) = (3_i32, 4_i32, 2048_i32, 256_i32);
            let h = random::normal::<f32>(&[1, s, hc * d], None, Some(0.2), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let px = random::normal::<f32>(&[1, s, d], None, Some(0.2), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let pinj = random::normal::<f32>(&[1, s, hc], None, Some(0.5), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let nw = ops::ones::<f32>(&[hc * d])?.as_dtype(Dtype::Bfloat16)?;
            let down = random::normal::<f32>(&[1, s, lr + hc], None, Some(0.3), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let up = random::normal::<f32>(&[1, s, hc * d], None, Some(0.3), None)?
                .as_dtype(Dtype::Bfloat16)?;

            // Reference
            let h_upd_ref = h.reshape(&[1, s, hc, d])?.add(
                &pinj
                    .reshape(&[1, s, hc, 1])?
                    .multiply(&px.reshape(&[1, s, 1, d])?)?,
            )?;
            let normed_ref = fast::rms_norm(&h_upd_ref, None, 1e-6)?
                .multiply(&nw.reshape(&[1, 1, hc, d])?)?
                .reshape(&[1, s, hc * d])?;
            let inv_hc = Array::from_f32(1.0 / hc as f32);
            let up_gate = ops::sigmoid(&up.as_dtype(Dtype::Float32)?)?;
            let mixed_ref = up_gate
                .multiply(&normed_ref.as_dtype(Dtype::Float32)?)?
                .reshape(&[1, s, hc, d])?
                .sum_axis(2, false)?
                .multiply(&inv_hc)?;
            transforms::eval([&normed_ref, &mixed_ref])?;

            let h_buf = ctx.buffer_from_slice(&to_u16(&h)?)?;
            let px_buf = ctx.buffer_from_slice(&to_u16(&px)?)?;
            let pinj_buf = ctx.buffer_from_slice(&to_u16(&pinj)?)?;
            let nw_buf = ctx.buffer_from_slice(&to_u16(&nw)?)?;
            let normed_buf = ctx.alloc_buffer((s * hc * d) as usize * 2, StorageMode::Shared)?;
            let down_buf = ctx.buffer_from_slice(&to_u16(&down)?)?;
            let up_buf = ctx.buffer_from_slice(&to_u16(&up)?)?;
            let w_buf = ctx.alloc_buffer((s * lr) as usize * 2, StorageMode::Shared)?;
            let mixed_buf = ctx.alloc_buffer((s * d) as usize * 2, StorageMode::Shared)?;
            let inj_out_buf = ctx.alloc_buffer((s * hc) as usize * 2, StorageMode::Shared)?;

            let mut b = ctx.begin_batch()?;
            encode_hc_inject_and_norm(
                &mut b,
                &pipes,
                h_buf.view(),
                px_buf.view(),
                pinj_buf.view(),
                nw_buf.view(),
                normed_buf.view(),
                HcNormParams {
                    s: s as u32,
                    hc: hc as u32,
                    d: d as u32,
                    eps: 1e-6,
                },
            )?;
            let mp = HcMixParams {
                s: s as u32,
                hc: hc as u32,
                d: d as u32,
                lowrank: lr as u32,
                down_dim: (lr + hc) as u32,
                emit_inject: 1,
            };
            encode_hc_scale_silu(&mut b, &pipes, down_buf.view(), w_buf.view(), mp)?;
            encode_hc_post_mix(
                &mut b,
                &pipes,
                up_buf.view(),
                normed_buf.view(),
                down_buf.view(),
                mixed_buf.view(),
                inj_out_buf.view(),
                mp,
            )?;
            b.commit_and_wait()?;

            let d_mixed = max_bf16_diff(&mixed_buf.to_vec::<u16>()?, mixed_ref.as_slice::<f32>());
            assert!(d_mixed < 5e-2, "HC post_mix diff={d_mixed}");
        }

        // 2. GDN core smoke + finite state update for S=3
        {
            let (s, hk, hv, d, ck) = (3_u32, 16_u32, 32_u32, 128_u32, 4_u32);
            let conv_dim = (2 * hk + hv) * d;
            let stride = conv_dim + hv * d + 2 * hv;
            let proj = ctx.buffer_from_slice(&to_u16(
                &random::normal::<f32>(&[s as i32, stride as i32], None, Some(0.1), None)?
                    .as_dtype(Dtype::Bfloat16)?,
            )?)?;
            let cs0 = ctx.alloc_buffer(3 * conv_dim as usize * 2, StorageMode::Shared)?;
            let cs1 = ctx.alloc_buffer(3 * conv_dim as usize * 2, StorageMode::Shared)?;
            let cw = ctx.buffer_from_slice(&to_u16(
                &random::normal::<f32>(&[conv_dim as i32, ck as i32], None, Some(0.1), None)?
                    .as_dtype(Dtype::Bfloat16)?,
            )?)?;
            let alog = ctx.buffer_from_slice(&vec![0.0_f32; hv as usize])?;
            let dtb = ctx.buffer_from_slice(&to_u16(
                &ops::zeros::<f32>(&[hv as i32])?.as_dtype(Dtype::Bfloat16)?,
            )?)?;
            let nw = ctx.buffer_from_slice(&to_u16(
                &ops::ones::<f32>(&[d as i32])?.as_dtype(Dtype::Bfloat16)?,
            )?)?;
            let st = ctx.alloc_buffer((hv * d * d) as usize * 4, StorageMode::Shared)?;
            let qb = ctx.alloc_buffer((s * hk * d) as usize * 2, StorageMode::Shared)?;
            let kb = ctx.alloc_buffer((s * hk * d) as usize * 2, StorageMode::Shared)?;
            let vb = ctx.alloc_buffer((s * hv * d) as usize * 2, StorageMode::Shared)?;
            let gb = ctx.alloc_buffer((s * hv) as usize * 4, StorageMode::Shared)?;
            let bb = ctx.alloc_buffer((s * hv) as usize * 4, StorageMode::Shared)?;
            let yb = ctx.alloc_buffer((s * hv * d) as usize * 2, StorageMode::Shared)?;
            let outb = ctx.alloc_buffer((s * hv * d) as usize * 2, StorageMode::Shared)?;

            let mut b = ctx.begin_batch()?;
            encode_gdn_core(
                &mut b,
                &pipes,
                proj.view(),
                cs0.view(),
                cs1.view(),
                cw.view(),
                alog.view(),
                dtb.view(),
                nw.view(),
                st.view(),
                st.view(),
                qb.view(),
                kb.view(),
                vb.view(),
                gb.view(),
                bb.view(),
                yb.view(),
                outb.view(),
                GdnParams {
                    s,
                    hk,
                    hv,
                    d,
                    conv_k: ck,
                    in_stride: stride,
                    z_off: conv_dim,
                    b_off: conv_dim + hv * d,
                    a_off: conv_dim + hv * d + hv,
                    use_sigmoid: 0,
                    eps: 1e-6,
                },
            )?;
            b.commit_and_wait()?;
            let outs = outb.to_vec::<u16>()?;
            assert!(
                outs.iter()
                    .all(|&u| bf16::from_bits(u).to_f32().is_finite())
            );
        }

        // 3. QSA zero-copy QK norm + RoPE + KV write + dense SDPA + fused gate
        {
            let (s, hq, hk, d, max_ctx) = (3_u32, 16_u32, 2_u32, 256_u32, 64_u32);
            let stride = hq * 2 * d + hk * d + hk * d + 640;
            let proj = ctx.buffer_from_slice(&to_u16(
                &random::normal::<f32>(&[s as i32, stride as i32], None, Some(0.2), None)?
                    .as_dtype(Dtype::Bfloat16)?,
            )?)?;
            let qw = ctx.buffer_from_slice(&to_u16(
                &ops::ones::<f32>(&[d as i32])?.as_dtype(Dtype::Bfloat16)?,
            )?)?;
            let kw = ctx.buffer_from_slice(&to_u16(
                &ops::ones::<f32>(&[d as i32])?.as_dtype(Dtype::Bfloat16)?,
            )?)?;
            let qbuf = ctx.alloc_buffer((s * hq * d) as usize * 2, StorageMode::Shared)?;
            let kc = ctx.alloc_buffer((hk * max_ctx * d) as usize * 2, StorageMode::Shared)?;
            let vc = ctx.alloc_buffer((hk * max_ctx * d) as usize * 2, StorageMode::Shared)?;
            let outb = ctx.alloc_buffer((s * hq * d) as usize * 2, StorageMode::Shared)?;

            let mut b = ctx.begin_batch()?;
            encode_qsa_dense_gated(
                &mut b,
                &pipes,
                proj.view(),
                qw.view(),
                kw.view(),
                qbuf.view(),
                kc.view(),
                vc.view(),
                outb.view(),
                QsaParams {
                    s,
                    hq,
                    hk,
                    d,
                    in_stride: stride,
                    k_off: hq * 2 * d,
                    v_off: hq * 2 * d + hk * d,
                    rotary_dim: 64,
                    offset: 0,
                    max_ctx,
                    eps: 1e-6,
                    log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
                    scale: (d as f32).sqrt().recip(),
                },
            )?;
            b.commit_and_wait()?;
            let outs = outb.to_vec::<u16>()?;
            assert!(
                outs.iter()
                    .all(|&u| bf16::from_bits(u).to_f32().is_finite())
            );
        }

        // 4. Vectorized BF16 Argmax over 248,320 vocab (exact ID parity vs MLX)
        {
            let (s, v) = (3_i32, 248_320_i32);
            let logits =
                random::normal::<f32>(&[s, v], None, Some(2.0), None)?.as_dtype(Dtype::Bfloat16)?;
            let ref_ids = argmax_axis(&logits, -1, false)?;
            transforms::eval([&ref_ids])?;

            let l_buf = ctx.buffer_from_slice(&to_u16(&logits)?)?;
            let out_ids = ctx.alloc_buffer((s as usize) * 4, StorageMode::Shared)?;
            let mut b = ctx.begin_batch()?;
            encode_argmax_bf16(
                &mut b,
                &pipes,
                l_buf.view(),
                out_ids.view(),
                s as u32,
                v as u32,
            )?;
            b.commit_and_wait()?;

            let got = out_ids.to_vec::<u32>()?;
            assert_eq!(got, ref_ids.as_slice::<u32>());
        }

        Ok(())
    }

    #[test]
    fn test_should_match_qmv_for_sorted_grouped_moe_prefill_s64() -> anyhow::Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;
        let (s, d, inter, e, top_k, g) = (64_u32, 2048_u32, 512_u32, 256_u32, 8_u32, 64_u32);
        let moe_p = MoeParams {
            s,
            d,
            i: inter,
            e,
            top_k,
            g,
        };

        let x_mlx = random::normal::<f32>(&[s as i32, d as i32], None, Some(0.25), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let gate_w_mlx = random::normal::<f32>(&[e as i32, d as i32], None, Some(0.15), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let sh_out_mlx = random::normal::<f32>(&[s as i32, d as i32], None, Some(0.2), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let sh_gate_mlx =
            random::normal::<f32>(&[s as i32], None, Some(0.5), None)?.as_dtype(Dtype::Bfloat16)?;

        let qopts = QuantizeOptions {
            group_size: Some(g as i32),
            bits: Some(4),
            mode: QuantizationMode::Affine,
        };
        let quant_3d =
            |rows: i32, cols: i32| -> anyhow::Result<(MetalBuffer, MetalBuffer, MetalBuffer)> {
                let w_f = random::normal::<f32>(&[e as i32, rows, cols], None, Some(0.1), None)?
                    .as_dtype(Dtype::Bfloat16)?;
                let (wq, sc, bi_opt) = quantize(&w_f, qopts)?;
                let bi = bi_opt.ok_or_else(|| anyhow::anyhow!("missing affine bias"))?;
                transforms::eval([&wq, &sc, &bi])?;
                Ok((
                    ctx.buffer_from_slice(&to_u32(&wq)?)?,
                    ctx.buffer_from_slice(&to_u16(&sc)?)?,
                    ctx.buffer_from_slice(&to_u16(&bi)?)?,
                ))
            };

        let (gw, gs, gb) = quant_3d(inter as i32, d as i32)?;
        let (uw, us, ub) = quant_3d(inter as i32, d as i32)?;
        let (dw, ds, db) = quant_3d(d as i32, inter as i32)?;

        let x_buf = ctx.buffer_from_slice(&to_u16(&x_mlx)?)?;
        let router_w = ctx.buffer_from_slice(&to_u16(&gate_w_mlx)?)?;
        let sh_out = ctx.buffer_from_slice(&to_u16(&sh_out_mlx)?)?;
        let sh_gate = ctx.buffer_from_slice(&to_u16(&sh_gate_mlx)?)?;

        let logits = ctx.alloc_buffer((s * e) as usize * 4, StorageMode::Shared)?;
        let top_idx = ctx.alloc_buffer((s * top_k) as usize * 4, StorageMode::Shared)?;
        let top_w = ctx.alloc_buffer((s * top_k) as usize * 4, StorageMode::Shared)?;
        let inter_ref = ctx.alloc_buffer((s * top_k * inter) as usize * 2, StorageMode::Shared)?;
        let out_ref = ctx.alloc_buffer((s * d) as usize * 2, StorageMode::Shared)?;

        let inter_grp = ctx.alloc_buffer((s * top_k * inter) as usize * 2, StorageMode::Shared)?;
        let offsets = ctx.alloc_buffer((e as usize + 1) * 4, StorageMode::Shared)?;
        let sorted_slots = ctx.alloc_buffer((s * top_k) as usize * 4, StorageMode::Shared)?;
        let expert_out = ctx.alloc_buffer((s * top_k * d) as usize * 2, StorageMode::Shared)?;
        let out_grp = ctx.alloc_buffer((s * d) as usize * 2, StorageMode::Shared)?;

        let mut b = ctx.begin_batch()?;
        encode_moe_router_topk(
            &mut b,
            &pipes,
            x_buf.view(),
            router_w.view(),
            logits.view(),
            top_idx.view(),
            top_w.view(),
            moe_p,
        )?;
        encode_moe_gate_up_swiglu_4b(
            &mut b,
            &pipes,
            x_buf.view(),
            top_idx.view(),
            gw.view(),
            gs.view(),
            gb.view(),
            uw.view(),
            us.view(),
            ub.view(),
            inter_ref.view(),
            moe_p,
        )?;
        encode_moe_down_combine_4b(
            &mut b,
            &pipes,
            inter_ref.view(),
            top_idx.view(),
            top_w.view(),
            dw.view(),
            ds.view(),
            db.view(),
            sh_out.view(),
            sh_gate.view(),
            out_ref.view(),
            moe_p,
        )?;
        encode_moe_grouped_prefill_4b(
            &mut b,
            &pipes,
            x_buf.view(),
            top_idx.view(),
            top_w.view(),
            gw.view(),
            gs.view(),
            gb.view(),
            uw.view(),
            us.view(),
            ub.view(),
            dw.view(),
            ds.view(),
            db.view(),
            sh_out.view(),
            sh_gate.view(),
            offsets.view(),
            sorted_slots.view(),
            inter_grp.view(),
            expert_out.view(),
            out_grp.view(),
            moe_p,
        )?;
        b.commit_and_wait()?;

        let ref_v: Vec<f32> = out_ref
            .to_vec::<u16>()?
            .into_iter()
            .map(|u| bf16::from_bits(u).to_f32())
            .collect();
        let grp_v: Vec<f32> = out_grp
            .to_vec::<u16>()?
            .into_iter()
            .map(|u| bf16::from_bits(u).to_f32())
            .collect();

        let mut max_err = 0.0_f32;
        let mut sum_err = 0.0_f64;
        for (a, b) in ref_v.iter().zip(grp_v.iter()) {
            assert!(b.is_finite(), "non-finite grouped MoE output");
            let e = (a - b).abs();
            max_err = max_err.max(e);
            sum_err += f64::from(e);
        }
        let mean_err = sum_err / (ref_v.len() as f64);
        assert!(
            max_err <= 5e-2 && mean_err <= 5e-3,
            "sorted grouped MoE prefill diverged from QMV reference: max_err={max_err} \
             mean_err={mean_err}"
        );
        Ok(())
    }

    #[test]
    fn test_should_match_flash_decoding_for_gqa8_prefill_qsa() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;
        let (s, hq, hk, d, max_ctx) = (16_u32, 16_u32, 2_u32, 256_u32, 128_u32);
        let in_stride = hq * 2 * d + 2 * hk * d;
        let q = random::normal::<f32>(&[s as i32, hq as i32, d as i32], None, Some(0.3), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let kc = random::normal::<f32>(
            &[hk as i32, max_ctx as i32, d as i32],
            None,
            Some(0.3),
            None,
        )?
        .as_dtype(Dtype::Bfloat16)?;
        let vc = random::normal::<f32>(
            &[hk as i32, max_ctx as i32, d as i32],
            None,
            Some(0.3),
            None,
        )?
        .as_dtype(Dtype::Bfloat16)?;
        let proj = random::normal::<f32>(&[s as i32, in_stride as i32], None, Some(0.3), None)?
            .as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&q, &kc, &vc, &proj])?;

        let q_buf = ctx.buffer_from_slice(&to_u16(&q)?)?;
        let kc_buf = ctx.buffer_from_slice(&to_u16(&kc)?)?;
        let vc_buf = ctx.buffer_from_slice(&to_u16(&vc)?)?;
        let proj_buf = ctx.buffer_from_slice(&to_u16(&proj)?)?;
        let out_ref = ctx.alloc_buffer((s * hq * d) as usize * 2, StorageMode::Shared)?;
        let out_gqa8 = ctx.alloc_buffer((s * hq * d) as usize * 2, StorageMode::Shared)?;

        let params = QsaParams {
            s,
            hq,
            hk,
            d,
            in_stride,
            k_off: hq * 2 * d,
            v_off: hq * 2 * d + hk * d,
            rotary_dim: 64,
            offset: 48,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -2.0 * 1_000_000.0_f32.log2() / 64.0,
            scale: (d as f32).sqrt().recip(),
        };

        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&pipes.qsa_dense_sdpa_gated)?;
        batch.set_buffer(0, q_buf.view())?;
        batch.set_buffer(1, kc_buf.view())?;
        batch.set_buffer(2, vc_buf.view())?;
        batch.set_buffer(3, proj_buf.view())?;
        batch.set_buffer(4, out_ref.view())?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, hq as usize, s as usize), (256, 1, 1))?;

        batch.set_pipeline(&pipes.qsa_dense_sdpa_prefill_gqa8)?;
        batch.set_buffer(0, q_buf.view())?;
        batch.set_buffer(1, kc_buf.view())?;
        batch.set_buffer(2, vc_buf.view())?;
        batch.set_buffer(3, proj_buf.view())?;
        batch.set_buffer(4, out_gqa8.view())?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, hk as usize, s as usize), (256, 1, 1))?;
        batch.commit_and_wait()?;

        let mut max_dense = 0.0_f32;
        for (a, b) in out_ref
            .to_vec::<u16>()?
            .iter()
            .zip(out_gqa8.to_vec::<u16>()?.iter())
        {
            let e = (bf16::from_bits(*a).to_f32() - bf16::from_bits(*b).to_f32()).abs();
            max_dense = max_dense.max(e);
        }
        assert!(
            max_dense <= 2e-2,
            "dense GQA-8 QSA diverged from Flash-Decoding: max_err={max_dense}"
        );

        let sel_k = 36_u32;
        let mut idx_host = Vec::with_capacity((s * sel_k) as usize);
        for tok in 0..s {
            for j in 0..sel_k {
                idx_host.push(if j < 30 {
                    ((tok * 3 + j) % (48 + tok + 1)) as i32
                } else {
                    -1
                });
            }
        }
        let idx_buf = ctx.buffer_from_slice(&idx_host)?;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        let sp = QsaSparseParams {
            base: params,
            sel_k,
        };

        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&pipes.qsa_indexed_sdpa_gated)?;
        batch.set_buffer(0, q_buf.view())?;
        batch.set_buffer(1, kc_buf.view())?;
        batch.set_buffer(2, vc_buf.view())?;
        batch.set_buffer(3, proj_buf.view())?;
        batch.set_buffer(4, idx_buf.view())?;
        batch.set_buffer(5, out_ref.view())?;
        batch.set_bytes(6, &sp)?;
        batch.dispatch_threadgroups((1, hq as usize, s as usize), (256, 1, 1))?;

        batch.set_pipeline(&pipes.qsa_indexed_sdpa_prefill_gqa8)?;
        batch.set_buffer(0, q_buf.view())?;
        batch.set_buffer(1, kc_buf.view())?;
        batch.set_buffer(2, vc_buf.view())?;
        batch.set_buffer(3, proj_buf.view())?;
        batch.set_buffer(4, idx_buf.view())?;
        batch.set_buffer(5, out_gqa8.view())?;
        batch.set_bytes(6, &sp)?;
        batch.dispatch_threadgroups((1, hk as usize, s as usize), (256, 1, 1))?;
        batch.commit_and_wait()?;

        let mut max_sparse = 0.0_f32;
        for (a, b) in out_ref
            .to_vec::<u16>()?
            .iter()
            .zip(out_gqa8.to_vec::<u16>()?.iter())
        {
            let e = (bf16::from_bits(*a).to_f32() - bf16::from_bits(*b).to_f32()).abs();
            max_sparse = max_sparse.max(e);
        }
        assert!(
            max_sparse <= 2e-2,
            "sparse GQA-8 QSA diverged from Flash-Decoding: max_err={max_sparse}"
        );
        Ok(())
    }

    #[test]
    fn test_should_compact_quant_rows_and_remap_sampler_and_grammar_mask() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;
        let (full_v, d) = (128_u32, 256_u32);
        let qopts = QuantizeOptions {
            group_size: Some(64),
            bits: Some(6),
            mode: QuantizationMode::Affine,
        };
        let w_full = random::normal::<f32>(&[full_v as i32, d as i32], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let (wq, ws, wb) = quantize(&w_full, qopts)?;
        let wb = wb.ok_or_else(|| anyhow::anyhow!("missing biases"))?;
        let x = random::normal::<f32>(&[1, d as i32], None, Some(0.4), None)?
            .as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&wq, &ws, &wb, &x])?;

        let owned = crate::OwnedQuantWeight {
            w_q: ctx.buffer_from_slice(&to_u32(&wq)?)?,
            scales: ctx.buffer_from_slice(&to_u16(&ws)?)?,
            biases: ctx.buffer_from_slice(&to_u16(&wb)?)?,
            out_dim: full_v,
            in_dim: d,
            bits: 6,
            group_size: 64,
        };
        // Keep only even rows (64 out of 128) -> compact row `c` corresponds to orig ID `2*c`.
        let keep: Vec<u32> = (0..full_v).filter(|id| id % 2 == 0).collect();
        let compact_v = keep.len() as u32;
        let mut orig_to_compact = vec![-1_i32; full_v as usize];
        for (c, &orig) in keep.iter().enumerate() {
            orig_to_compact[orig as usize] = c as i32;
        }
        let compacted = owned.compact_rows(&ctx, &keep)?;
        assert_eq!(compacted.out_dim, compact_v);

        let x_buf = ctx.buffer_from_slice(&to_u16(&x)?)?;
        let map_c2o = ctx.buffer_from_slice(&keep)?;
        let map_o2c = ctx.buffer_from_slice(&orig_to_compact)?;
        let logits_full = ctx.alloc_buffer(full_v as usize * 2, StorageMode::Shared)?;
        let logits_comp = ctx.alloc_buffer(compact_v as usize * 2, StorageMode::Shared)?;
        let logits_f32 = ctx.alloc_buffer(compact_v as usize * 4, StorageMode::Shared)?;
        let out_id = ctx.alloc_buffer(4, StorageMode::Shared)?;
        let out_prob = ctx.alloc_buffer(4, StorageMode::Shared)?;

        let mut batch = ctx.begin_batch()?;
        crate::encode_qmv_or_qmm(
            &mut batch,
            &pipes.quant,
            x_buf.view(),
            owned.as_view(),
            logits_full.view(),
            1,
        )?;
        crate::encode_qmv_or_qmm(
            &mut batch,
            &pipes.quant,
            x_buf.view(),
            compacted.as_view(),
            logits_comp.view(),
            1,
        )?;
        encode_argmax_bf16_mapped(
            &mut batch,
            &pipes,
            logits_comp.view(),
            out_id.view(),
            Some(map_c2o.view()),
            1,
            compact_v,
        )?;
        batch.commit_and_wait()?;

        let full_l: Vec<f32> = logits_full
            .to_vec::<u16>()?
            .into_iter()
            .map(|u| bf16::from_bits(u).to_f32())
            .collect();
        let comp_l: Vec<f32> = logits_comp
            .to_vec::<u16>()?
            .into_iter()
            .map(|u| bf16::from_bits(u).to_f32())
            .collect();
        for (c, &orig) in keep.iter().enumerate() {
            assert_eq!(
                comp_l[c].to_bits(),
                full_l[orig as usize].to_bits(),
                "compacted logit mismatch at compact={c} orig={orig}"
            );
        }
        let expected_orig = keep
            .iter()
            .copied()
            .max_by(|&a, &b| {
                full_l[a as usize]
                    .partial_cmp(&full_l[b as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        let got_orig = out_id.to_vec::<u32>()?[0];
        assert_eq!(
            got_orig, expected_orig,
            "mapped argmax must emit original token_id"
        );

        // Verify `llguidance` original-ID bitmask only allows orig token `42` (compact `21`).
        let mut mask = vec![0_u32; (full_v as usize).div_ceil(32)];
        mask[42 / 32] |= 1_u32 << (42 % 32);
        let mask_buf = ctx.buffer_from_slice(&mask)?;
        let sp = SampleParams {
            s: 1,
            v: compact_v,
            src_is_f32: 1,
            top_k: 0,
            inv_temp: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            rng_seed: 7,
            use_vocab_map: 1,
            full_vocab: full_v,
        };
        let draft_buf = ctx.buffer_from_slice(&[42_i32])?;
        let tprob_buf = ctx.alloc_buffer(4, StorageMode::Shared)?;
        let mut batch = ctx.begin_batch()?;
        encode_logits_bf16_to_f32_mask_mapped(
            &mut batch,
            &pipes,
            logits_comp.view(),
            mask_buf.view(),
            logits_f32.view(),
            Some(map_c2o.view()),
            1,
            compact_v,
            true,
            mask.len() as u32,
        )?;
        encode_sample_top_p_mapped(
            &mut batch,
            &pipes,
            logits_f32.view(),
            out_id.view(),
            out_prob.view(),
            Some(map_c2o.view()),
            sp,
        )?;
        encode_target_prob_of_token_mapped(
            &mut batch,
            &pipes,
            logits_f32.view(),
            draft_buf.view(),
            tprob_buf.view(),
            Some(map_o2c.view()),
            SampleParams {
                inv_temp: 1.0,
                ..sp
            },
        )?;
        batch.commit_and_wait()?;

        assert_eq!(
            out_id.to_vec::<u32>()?[0],
            42,
            "masked sampler must select orig ID 42"
        );
        assert!(
            (tprob_buf.to_vec::<f32>()?[0] - 1.0).abs() < 1e-4,
            "target prob for sole allowed orig ID 42 must be 1.0"
        );
        Ok(())
    }

    #[test]
    fn test_should_match_4bit_ple_lookup_with_3bit_requantized_ple() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;
        let (rows, head_dim) = (256_u32, 128_u32);
        let qopts = QuantizeOptions {
            group_size: Some(32),
            bits: Some(4),
            mode: QuantizationMode::Affine,
        };
        let table = random::normal::<f32>(&[rows as i32, head_dim as i32], None, Some(0.25), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let (tw, ts, tb) = quantize(&table, qopts)?;
        let tb = tb.ok_or_else(|| anyhow::anyhow!("missing ple biases"))?;
        transforms::eval([&tw, &ts, &tb])?;

        let owned4 = crate::OwnedQuantWeight {
            w_q: ctx.buffer_from_slice(&to_u32(&tw)?)?,
            scales: ctx.buffer_from_slice(&to_u16(&ts)?)?,
            biases: ctx.buffer_from_slice(&to_u16(&tb)?)?,
            out_dim: rows,
            in_dim: head_dim,
            bits: 4,
            group_size: 32,
        };
        let owned3 = owned4.requantize_gpu(&ctx, 3)?;
        assert_eq!(owned3.bits, 3);
        assert_eq!(owned3.group_size, 64);

        let mults = ctx.buffer_from_slice(&[13_i64, 37, 97])?;
        let head_sizes = ctx.buffer_from_slice(&[64_i64; 4])?;
        let head_offs = ctx.buffer_from_slice(&[0_i64, 64, 128, 192])?;
        let prev_tail = ctx.buffer_from_slice(&[10_i32, 20])?;
        let toks = ctx.buffer_from_slice(&[30_i32, 40, 50])?;
        let new_tail4 = ctx.alloc_buffer(8, StorageMode::Shared)?;
        let new_tail3 = ctx.alloc_buffer(8, StorageMode::Shared)?;
        let out4 = ctx.alloc_buffer(3 * 4 * (head_dim as usize) * 2, StorageMode::Shared)?;
        let out3 = ctx.alloc_buffer(3 * 4 * (head_dim as usize) * 2, StorageMode::Shared)?;

        let base_p = PleHashParams {
            s: 3,
            ngram_size: 3,
            heads_per_ngram: 2,
            num_heads: 4,
            head_dim,
            bits: 4,
            group_size: 32,
            _pad0: 0,
            eos_token_id: 2,
            weight_scale: 1.0,
            _pad1: 0,
        };
        let mut batch = ctx.begin_batch()?;
        encode_ple_hash_lookup(
            &mut batch,
            &pipes,
            prev_tail.view(),
            toks.view(),
            mults.view(),
            head_sizes.view(),
            head_offs.view(),
            owned4.w_q.view(),
            owned4.scales.view(),
            owned4.biases.view(),
            out4.view(),
            new_tail4.view(),
            base_p,
        )?;
        encode_ple_hash_lookup(
            &mut batch,
            &pipes,
            prev_tail.view(),
            toks.view(),
            mults.view(),
            head_sizes.view(),
            head_offs.view(),
            owned3.w_q.view(),
            owned3.scales.view(),
            owned3.biases.view(),
            out3.view(),
            new_tail3.view(),
            PleHashParams {
                bits: 3,
                group_size: 64,
                ..base_p
            },
        )?;
        batch.commit_and_wait()?;

        assert_eq!(new_tail4.to_vec::<i32>()?, new_tail3.to_vec::<i32>()?);
        let v4: Vec<f32> = out4
            .to_vec::<u16>()?
            .into_iter()
            .map(|u| bf16::from_bits(u).to_f32())
            .collect();
        let v3: Vec<f32> = out3
            .to_vec::<u16>()?
            .into_iter()
            .map(|u| bf16::from_bits(u).to_f32())
            .collect();
        let dot: f64 = v4
            .iter()
            .zip(v3.iter())
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let n4: f64 = v4
            .iter()
            .map(|a| f64::from(*a) * f64::from(*a))
            .sum::<f64>()
            .sqrt();
        let n3: f64 = v3
            .iter()
            .map(|b| f64::from(*b) * f64::from(*b))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (n4 * n3);
        assert!(
            cos > 0.96,
            "3-bit PLE lookup cosine similarity too low: cos={cos}"
        );
        Ok(())
    }

    #[test]
    fn test_should_match_reference_for_small_m_fused_hc_shared_and_dedup_moe() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;

        // 1. Small-M fused HC `scale_silu + up_proj + post_mix + inject` (`s = 1..=4`, `8b/6b/4b`).
        let (hc, d, lr, down_dim) = (4_u32, 2048_u32, 256_u32, 260_u32);
        for bits in [8_u32, 6_u32, 4_u32] {
            let qopts = QuantizeOptions {
                group_size: Some(64),
                bits: Some(bits as i32),
                mode: QuantizationMode::Affine,
            };
            let (uw, us, ub) = quantize(
                &random::normal::<f32>(&[(hc * d) as i32, lr as i32], None, Some(0.05), None)?
                    .as_dtype(Dtype::Bfloat16)?,
                qopts,
            )?;
            let ub = ub.ok_or_else(|| anyhow::anyhow!("ub"))?;
            transforms::eval([&uw, &us, &ub])?;
            let uw_b = ctx.buffer_from_slice(&to_u32(&uw)?)?;
            let us_b = ctx.buffer_from_slice(&to_u16(&us)?)?;
            let ub_b = ctx.buffer_from_slice(&to_u16(&ub)?)?;
            let up_view = crate::QuantWeightView {
                w_q: uw_b.view(),
                scales: us_b.view(),
                biases: ub_b.view(),
                out_dim: hc * d,
                in_dim: lr,
                bits,
                group_size: 64,
            };

            for s in 1_u32..=4_u32 {
                let down =
                    random::normal::<f32>(&[s as i32, down_dim as i32], None, Some(0.3), None)?
                        .as_dtype(Dtype::Bfloat16)?;
                let normed =
                    random::normal::<f32>(&[s as i32, (hc * d) as i32], None, Some(0.3), None)?
                        .as_dtype(Dtype::Bfloat16)?;
                transforms::eval([&down, &normed])?;
                let down_b = ctx.buffer_from_slice(&to_u16(&down)?)?;
                let normed_b = ctx.buffer_from_slice(&to_u16(&normed)?)?;

                let w_tmp = ctx.alloc_buffer((s * lr) as usize * 2, StorageMode::Private)?;
                let up_tmp = ctx.alloc_buffer((s * hc * d) as usize * 2, StorageMode::Private)?;
                let mix_ref = ctx.alloc_buffer((s * d) as usize * 2, StorageMode::Shared)?;
                let inj_ref = ctx.alloc_buffer((s * hc) as usize * 2, StorageMode::Shared)?;
                let mix_got = ctx.alloc_buffer((s * d) as usize * 2, StorageMode::Shared)?;
                let inj_got = ctx.alloc_buffer((s * hc) as usize * 2, StorageMode::Shared)?;

                let mix_p = HcMixParams {
                    s,
                    hc,
                    d,
                    lowrank: lr,
                    down_dim,
                    emit_inject: 1,
                };
                let mut batch = ctx.begin_concurrent_batch(true)?;
                encode_hc_scale_silu(&mut batch, &pipes, down_b.view(), w_tmp.view(), mix_p)?;
                batch.barrier()?;
                crate::encode_qmv_or_qmm(
                    &mut batch,
                    &pipes.quant,
                    w_tmp.view(),
                    up_view,
                    up_tmp.view(),
                    s,
                )?;
                batch.barrier()?;
                encode_hc_post_mix(
                    &mut batch,
                    &pipes,
                    up_tmp.view(),
                    normed_b.view(),
                    down_b.view(),
                    mix_ref.view(),
                    inj_ref.view(),
                    mix_p,
                )?;
                super::encode_hc_up_post_mix_fused_m(
                    &mut batch,
                    &pipes,
                    down_b.view(),
                    normed_b.view(),
                    up_view,
                    mix_got.view(),
                    inj_got.view(),
                    s,
                    hc,
                    d,
                    lr,
                    down_dim,
                    true,
                )?;
                batch.commit_and_wait()?;

                let mr: Vec<f32> = mix_ref
                    .to_vec::<u16>()?
                    .into_iter()
                    .map(|u| bf16::from_bits(u).to_f32())
                    .collect();
                let ir: Vec<f32> = inj_ref
                    .to_vec::<u16>()?
                    .into_iter()
                    .map(|u| bf16::from_bits(u).to_f32())
                    .collect();
                let d_mix = max_bf16_diff(&mix_got.to_vec::<u16>()?, &mr);
                let d_inj = max_bf16_diff(&inj_got.to_vec::<u16>()?, &ir);
                assert!(
                    d_mix < 2e-2 && d_inj < 1e-2,
                    "hc_up_post_mix_fused_m mismatch bits={bits} s={s}: d_mix={d_mix} \
                     d_inj={d_inj}"
                );
            }
        }

        // 2. Small-M fused MoE shared expert `gate_up + SwiGLU + shared_gate` (`s = 1..=4`).
        let inter = 512_u32;
        for bits in [8_u32, 6_u32, 4_u32] {
            let qopts = QuantizeOptions {
                group_size: Some(64),
                bits: Some(bits as i32),
                mode: QuantizationMode::Affine,
            };
            let (guw, gus, gub) = quantize(
                &random::normal::<f32>(&[(2 * inter) as i32, d as i32], None, Some(0.05), None)?
                    .as_dtype(Dtype::Bfloat16)?,
                qopts,
            )?;
            let (sgw, sgs, sgb) = quantize(
                &random::normal::<f32>(&[1, d as i32], None, Some(0.05), None)?
                    .as_dtype(Dtype::Bfloat16)?,
                qopts,
            )?;
            let (gub, sgb) = (
                gub.ok_or_else(|| anyhow::anyhow!("gub"))?,
                sgb.ok_or_else(|| anyhow::anyhow!("sgb"))?,
            );
            transforms::eval([&guw, &gus, &gub, &sgw, &sgs, &sgb])?;
            let guw_b = ctx.buffer_from_slice(&to_u32(&guw)?)?;
            let gus_b = ctx.buffer_from_slice(&to_u16(&gus)?)?;
            let gub_b = ctx.buffer_from_slice(&to_u16(&gub)?)?;
            let sgw_b = ctx.buffer_from_slice(&to_u32(&sgw)?)?;
            let sgs_b = ctx.buffer_from_slice(&to_u16(&sgs)?)?;
            let sgb_b = ctx.buffer_from_slice(&to_u16(&sgb)?)?;
            let gu_view = crate::QuantWeightView {
                w_q: guw_b.view(),
                scales: gus_b.view(),
                biases: gub_b.view(),
                out_dim: 2 * inter,
                in_dim: d,
                bits,
                group_size: 64,
            };
            let sg_view = crate::QuantWeightView {
                w_q: sgw_b.view(),
                scales: sgs_b.view(),
                biases: sgb_b.view(),
                out_dim: 1,
                in_dim: d,
                bits,
                group_size: 64,
            };

            for s in 1_u32..=4_u32 {
                let x = random::normal::<f32>(&[s as i32, d as i32], None, Some(0.25), None)?
                    .as_dtype(Dtype::Bfloat16)?;
                transforms::eval([&x])?;
                let x_b = ctx.buffer_from_slice(&to_u16(&x)?)?;
                let gu_tmp =
                    ctx.alloc_buffer((s * 2 * inter) as usize * 2, StorageMode::Private)?;
                let act_ref = ctx.alloc_buffer((s * inter) as usize * 2, StorageMode::Shared)?;
                let gate_ref = ctx.alloc_buffer(s as usize * 2, StorageMode::Shared)?;
                let act_got = ctx.alloc_buffer((s * inter) as usize * 2, StorageMode::Shared)?;
                let gate_got = ctx.alloc_buffer(s as usize * 2, StorageMode::Shared)?;

                let mut batch = ctx.begin_concurrent_batch(true)?;
                crate::encode_qmv_or_qmm(
                    &mut batch,
                    &pipes.quant,
                    x_b.view(),
                    gu_view,
                    gu_tmp.view(),
                    s,
                )?;
                crate::encode_qmv_or_qmm(
                    &mut batch,
                    &pipes.quant,
                    x_b.view(),
                    sg_view,
                    gate_ref.view(),
                    s,
                )?;
                super::encode_moe_shared_fused_m(
                    &mut batch,
                    &pipes,
                    x_b.view(),
                    gu_view,
                    sg_view,
                    act_got.view(),
                    gate_got.view(),
                    s,
                    d,
                    inter,
                )?;
                batch.barrier()?;
                super::encode_swiglu_split_last(
                    &mut batch,
                    &pipes,
                    gu_tmp.view(),
                    act_ref.view(),
                    s,
                    inter,
                )?;
                batch.commit_and_wait()?;

                let ar: Vec<f32> = act_ref
                    .to_vec::<u16>()?
                    .into_iter()
                    .map(|u| bf16::from_bits(u).to_f32())
                    .collect();
                let gr: Vec<f32> = gate_ref
                    .to_vec::<u16>()?
                    .into_iter()
                    .map(|u| bf16::from_bits(u).to_f32())
                    .collect();
                let d_act = max_bf16_diff(&act_got.to_vec::<u16>()?, &ar);
                let d_gate = max_bf16_diff(&gate_got.to_vec::<u16>()?, &gr);
                assert!(
                    d_act < 2e-2 && d_gate < 2e-2,
                    "moe_shared_fused_m mismatch bits={bits} s={s}: d_act={d_act} d_gate={d_gate}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_reject_zero_compress_ratio_and_grid_overflow_in_ops() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;
        let dummy = ctx.alloc_buffer(64, StorageMode::Shared)?;
        let v = dummy.view();
        let mut batch = ctx.begin_batch()?;

        let idx_zero_r = IndexerParams {
            s: 1,
            in_stride: 128,
            idx_off: 0,
            n_heads: 4,
            head_dim: 128,
            rotary_dim: 64,
            r: 0,
            prev_offset: 16,
            n_blocks: 4,
            block_topk: 2,
            eps: 1e-6,
            log_theta_inv: -1.0,
            scale: 1.0,
        };
        assert!(matches!(
            encode_qsa_indexer_update(&mut batch, &pipes, v, v, v, v, idx_zero_r),
            Err(MetalError::InvalidArgs {
                kernel: "encode_qsa_indexer_update",
                ..
            })
        ));

        let qsa_ok = QsaParams {
            s: 1,
            hq: 16,
            hk: 2,
            d: 256,
            rotary_dim: 64,
            in_stride: 128,
            k_off: 0,
            v_off: 0,
            offset: 0,
            max_ctx: 64,
            eps: 1e-6,
            log_theta_inv: -1.0,
            scale: 1.0,
        };
        let idx_overflow = IndexerParams {
            r: 4,
            block_topk: u32::MAX,
            ..idx_zero_r
        };
        assert!(matches!(
            encode_qsa_indexed_gated(
                &mut batch,
                &pipes,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                qsa_ok,
                idx_overflow,
            ),
            Err(MetalError::InvalidArgs {
                kernel: "encode_qsa_indexed_gated",
                ..
            })
        ));

        let moe_overflow = MoeParams {
            s: u32::MAX,
            d: 2048,
            i: 512,
            e: 256,
            top_k: 8,
            g: 64,
        };
        assert!(matches!(
            encode_moe_gate_up_swiglu_4b(
                &mut batch,
                &pipes,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                moe_overflow
            ),
            Err(MetalError::InvalidArgs {
                kernel: "encode_moe_gate_up_swiglu_4b",
                ..
            })
        ));

        let ple_overflow = PleGateParams {
            s: 1,
            hc: u32::MAX,
            d: 2,
            conv_k: 3,
            dilation: 3,
            eps: 1e-6,
        };
        assert!(matches!(
            encode_ple_gate_and_conv(
                &mut batch,
                &pipes,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                v,
                ple_overflow,
            ),
            Err(MetalError::InvalidArgs {
                kernel: "encode_ple_gate_and_conv",
                ..
            })
        ));

        batch.commit_and_wait()?;
        Ok(())
    }
}
