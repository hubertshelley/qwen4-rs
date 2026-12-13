//! Embedded 1-layer Lightning MTP (Multi-Token Prediction) draft head, 3-bit `151,680` shortlist
//! projection, 6-gram Prompt Lookup hybrid drafter, and GPU sampling configuration
//! (`clade:DES-398` Phase M3).

use std::sync::Arc;

use qwen4_rs_backend::{
    Backend, CommandList, DeviceBuffer, DeviceView, EmbedParams, HcNormParams, QuantWeight,
    Qwen4Backend, Qwen4Kernels, Qwen4QuantExt, SafetensorsRepo, SampleParams,
};
use qwen4_rs_core::{DenseBits, FinishReason, SamplingParams};

use crate::{
    cache::{LayerCache, Scratch},
    config::TextConfig,
    error::Result,
    model::{
        GatedResidual, Layer, Mixer, encode_hc_block, encode_moe_block, encode_qsa_block, load_hc,
        load_moe, load_qsa, load_quant_linear,
    },
    vocab::VocabProjectionMap,
};

/// Default zero-copy draft shortlist vocabulary (`151,680` covers 99.9%+ of EN, Code, CJK, and
/// chat tokens in Qwen4's 248,320 vocabulary, cutting 3-bit `draft_lm_head` bandwidth by 39%!).
pub const DRAFT_SHORTLIST_VOCAB: u32 = 151_680;

/// Draft sampling outputs of one MTP step: draft token IDs, optional draft probabilities, the
/// sampler configuration, and its seed.
pub(crate) type DraftOutputs<'a, 'b, B> = (
    <B as Backend>::View<'a>,
    Option<<B as Backend>::View<'b>>,
    SamplingConfig,
    u32,
);

/// GPU sampling configuration for decode & Lightning MTP speculative decoding.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    /// Sampling temperature (`0.0` = deterministic greedy argmax).
    pub temperature: f32,
    /// Top-P nucleus probability threshold (`1.0` = disabled).
    pub top_p: f32,
    /// Top-K candidate cap (`0` = disabled).
    pub top_k: u32,
    /// Min-P relative probability floor (`0.0` = disabled).
    pub min_p: f32,
    /// Repetition penalty (`1.0` = disabled).
    pub repetition_penalty: f32,
    /// OpenAI-style presence penalty (`0.0` = disabled).
    pub presence_penalty: f32,
    /// OpenAI-style frequency penalty (`0.0` = disabled).
    pub frequency_penalty: f32,
    /// Deterministic RNG seed for reproducible stochastic decoding.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    /// Converts validated HTTP/CLI [`SamplingParams`] into GPU [`SamplingConfig`].
    #[must_use]
    pub fn from_sampling_params(params: &SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(42, |d| d.as_nanos() as u64)
        });
        Self {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: u32::try_from(params.top_k).unwrap_or(0),
            min_p: params.min_p,
            repetition_penalty: params.repetition_penalty,
            presence_penalty: params.presence_penalty,
            frequency_penalty: params.frequency_penalty,
            seed,
        }
    }

    /// Returns `true` when sampling is strictly greedy (`temperature <= 0.0`).
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Returns `true` if any history penalty is active.
    #[must_use]
    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() > 1e-6
            || self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
    }

    /// Converts to GPU [`SampleParams`] for `s` rows over vocabulary `vocab` at `step_seed`.
    #[must_use]
    pub fn to_gpu_params(
        &self,
        s: u32,
        vocab: u32,
        src_is_f32: bool,
        step_seed: u32,
    ) -> SampleParams {
        self.to_gpu_params_full(s, vocab, vocab, src_is_f32, step_seed)
    }

    /// Converts to GPU [`SampleParams`] with explicit `full_vocab` for compacted vocabulary
    /// remapping (`clade:DES-399`).
    #[must_use]
    pub fn to_gpu_params_full(
        &self,
        s: u32,
        active_vocab: u32,
        full_vocab: u32,
        src_is_f32: bool,
        step_seed: u32,
    ) -> SampleParams {
        SampleParams {
            s,
            v: active_vocab,
            src_is_f32: u32::from(src_is_f32),
            top_k: self.top_k,
            inv_temp: if self.temperature > 0.0 {
                1.0 / self.temperature
            } else {
                0.0
            },
            top_p: self.top_p.clamp(1e-4, 1.0),
            min_p: self.min_p.clamp(0.0, 0.9999),
            rng_seed: step_seed,
            use_vocab_map: 0,
            full_vocab,
        }
    }
}

/// Performance & acceptance telemetry for one Lightning MTP generation run.
#[derive(Debug, Clone)]
pub struct MtpReport {
    /// Emitted output token IDs.
    pub token_ids: Vec<u32>,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Steady-state decode duration in seconds (excluding first token).
    pub decode_secs: f64,
    /// Total speculative draft tokens proposed.
    pub total_drafted: usize,
    /// Total speculative draft tokens accepted by the 40-layer main model.
    pub total_accepted: usize,
    /// Total speculative verify cycles executed.
    pub verify_cycles: usize,
    /// Cycles satisfied at zero GPU draft cost by the 6-gram Prompt Lookup drafter.
    pub prompt_lookup_cycles: usize,
    /// Mean host CPU encoding latency per verify cycle in microseconds.
    pub mean_encode_us: f64,
}

impl MtpReport {
    /// Steady-state decode throughput in tokens/sec.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n = self.token_ids.len().saturating_sub(1);
        if n == 0 || self.decode_secs <= 0.0 {
            0.0
        } else {
            (n as f64) / self.decode_secs
        }
    }

    /// Mean tokens committed per verify cycle (`1.0 + accepted / cycles`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mean_tokens_per_cycle(&self) -> f64 {
        if self.verify_cycles == 0 {
            1.0
        } else {
            1.0 + (self.total_accepted as f64) / (self.verify_cycles as f64)
        }
    }

    /// Draft acceptance rate in `[0.0, 1.0]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            (self.total_accepted as f64) / (self.total_drafted as f64)
        }
    }
}

/// Result returned by [`GrammarDriver::next_mask`] on each decode step.
#[derive(Debug)]
pub enum MaskAction {
    /// Allow all vocabulary tokens unconstrained (e.g. inside `<think>...</think>`).
    Unconstrained,
    /// Restrict logits to tokens whose bit is set in the compact `u32` bitmask.
    Bitmask(Vec<u32>),
    /// Grammar reached a mandatory stop state; terminate generation cleanly.
    Stop,
}

/// Stateful grammar controller driving constrained decoding (`llguidance`).
pub trait GrammarDriver {
    /// Returns the allowed-token mask for the next decode position.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if mask computation fails.
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String>;

    /// Commits one accepted token into the grammar state.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if `tok` violates the active grammar.
    fn commit_token(&mut self, tok: u32) -> std::result::Result<(), String>;
}

/// Telemetry returned by [`crate::Qwen4Model::generate_server_stream`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StreamGenerationStats {
    /// Total prompt tokens (including cached prefix).
    pub prompt_tokens: usize,
    /// Prompt tokens skipped via `/v1/state/fork` or automatic prefix cache reuse.
    pub cached_prefix_tokens: usize,
    /// Number of newly generated tokens emitted.
    pub generated_tokens: usize,
    /// Generated token IDs emitted to the caller.
    pub generated_ids: Vec<u32>,
    /// Exact generated token IDs actually fed into `ModelCache` (invariant:
    /// `prompt_tokens + cached_generated_ids.len() == cache.processed_tokens as usize`).
    pub cached_generated_ids: Vec<u32>,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Decode duration after the first token in seconds.
    pub decode_secs: f64,
    /// Terminal stop reason.
    pub finish_reason: FinishReason,
    /// Whether embedded Lightning MTP speculative decoding ran.
    pub mtp_used: bool,
    /// Total draft tokens proposed by MTP.
    pub mtp_total_drafts: usize,
    /// Total draft tokens accepted by the 40-layer main model.
    pub mtp_accepted_drafts: usize,
    /// Number of MTP verify passes executed.
    pub mtp_verify_steps: usize,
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
        }
    }
}

impl StreamGenerationStats {
    /// Constructs telemetry for a request cancelled before prefill started.
    #[must_use]
    pub fn cancelled(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            finish_reason: FinishReason::Cancelled,
            ..Self::default()
        }
    }

    /// Steady-state decode throughput in tokens/sec (excluding first token prefill).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n = self.generated_tokens.saturating_sub(1);
        if n == 0 || self.decode_secs <= 0.0 {
            0.0
        } else {
            (n as f64) / self.decode_secs
        }
    }

    /// Fraction of drafted tokens accepted (`0.0..=1.0`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mtp_acceptance_rate(&self) -> f64 {
        if self.mtp_total_drafts == 0 {
            0.0
        } else {
            (self.mtp_accepted_drafts as f64) / (self.mtp_total_drafts as f64)
        }
    }
}

/// Zero-cost 6-gram / 4-gram Prompt Lookup hybrid drafter (used in greedy mode for refactoring,
/// editing, and structured repetition where exact suffix matches give 0.00 ms drafting!).
#[derive(Debug, Default)]
pub struct PromptLookupDrafter {
    history: Vec<u32>,
}

impl PromptLookupDrafter {
    /// Seeds history with the prompt tokens.
    #[must_use]
    pub fn new(prompt_ids: &[u32]) -> Self {
        Self {
            history: prompt_ids.to_vec(),
        }
    }

    /// Appends newly committed tokens.
    pub fn extend(&mut self, toks: &[u32]) {
        self.history.extend_from_slice(toks);
    }

    /// Attempts to propose `k` continuation tokens by finding the most recent exact suffix match
    /// of length `6` (falling back to `5`, `4`) inside `history`.
    #[must_use]
    pub fn try_draft(&self, k: usize) -> Option<Vec<u32>> {
        let n = self.history.len();
        if k == 0 || n < 6 {
            return None;
        }
        for ngram in [6_usize, 5, 4] {
            if n < ngram + k + 1 {
                continue;
            }
            let needle = &self.history[n - ngram..n];
            let search_end = n - ngram - k;
            // Scan backwards from the most recent occurrence for freshest code/variable matches.
            let mut i = search_end;
            loop {
                if &self.history[i..i + ngram] == needle {
                    return Some(self.history[i + ngram..i + ngram + k].to_vec());
                }
                if i == 0 {
                    break;
                }
                i -= 1;
            }
        }
        None
    }
}

/// Embedded 1-layer Lightning MTP draft head + 3-bit `151,680` shortlist
/// `draft_lm_head`.
#[derive(Debug)]
pub struct MtpHead<B: Backend> {
    /// Full-vector RMSNorm (`[D]`) applied to token embeddings before `fc_embedding`.
    pub(crate) pre_fc_norm_embedding: B::Buffer,
    /// Full-vector RMSNorm (`[HC * D]`) applied to 4-stream hidden state before `fc_hidden`.
    pub(crate) pre_fc_norm_hidden: B::Buffer,
    /// Embedding linear projection `[D, D]`.
    pub(crate) fc_embedding: QuantWeight<B>,
    /// Per-stream hidden linear projection `[D, D]` (applied to `[S * HC, D]`).
    pub(crate) fc_hidden: QuantWeight<B>,
    /// Single QSA + 256-expert MoE + 4-stream HC decoder layer (`mtp.layers.0`).
    pub(crate) layer: Layer<B>,
    /// Final MTP Hyper-Connection mixer (`mtp.hyper_connection_mixer`).
    pub(crate) final_hc: GatedResidual<B>,
    /// 3-bit GPU-compressed `draft_lm_head` (`[vocab_size, D]`, sliced zero-copy to
    /// `shortlist_vocab`).
    pub(crate) draft_lm_head: QuantWeight<B>,
    /// Active shortlist row count (`min(151_680, vocab_size)`, or full `active_vocab` when
    /// `--vocab-filter zh-en` is enabled).
    pub(crate) shortlist_vocab: u32,
    /// Optional shared compact-to-original vocabulary map (`clade:DES-399`).
    pub(crate) vocab_map: Option<Arc<VocabProjectionMap<B>>>,
}

impl<B: Qwen4Backend> MtpHead<B> {
    /// Detects and loads embedded `mtp.*` draft-head weights from `repo`, building the 3-bit
    /// `draft_lm_head` on GPU from `lm_head` in ~20 ms.
    ///
    /// Returns `Ok(None)` cleanly if the checkpoint does not include an embedded MTP head.
    ///
    /// # Errors
    ///
    /// Propagates safetensors or GPU allocation/requantization errors.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load(
        ctx: &B,
        kernels: &Qwen4Kernels<B>,
        repo: &SafetensorsRepo,
        tc: &TextConfig,
        lm_head: &QuantWeight<B>,
        fold_one: bool,
        dense_bits: DenseBits,
        vocab_map: Option<Arc<VocabProjectionMap<B>>>,
    ) -> Result<Option<Self>> {
        let pfx = if repo.meta("mtp.fc_embedding.weight").is_some() {
            "mtp."
        } else if repo.meta("model.mtp.fc_embedding.weight").is_some() {
            "model.mtp."
        } else {
            return Ok(None);
        };

        let d = tc.hidden_size;
        let pre_fc_norm_embedding = repo.load_bf16_norm_weight(
            ctx,
            &format!("{pfx}pre_fc_norm_embedding.weight"),
            fold_one,
        )?;
        let pre_fc_norm_hidden =
            repo.load_bf16_norm_weight(ctx, &format!("{pfx}pre_fc_norm_hidden.weight"), fold_one)?;
        let mut fc_embedding = load_quant_linear(ctx, repo, &format!("{pfx}fc_embedding"), d)?;
        let mut fc_hidden = load_quant_linear(ctx, repo, &format!("{pfx}fc_hidden"), d)?;

        let lp = format!("{pfx}layers.0");
        let mut attn_hc = load_hc(
            ctx,
            repo,
            &format!("{lp}.attn_hyper_connection"),
            tc,
            fold_one,
            true,
        )?;
        let mut qsa = load_qsa(ctx, repo, &format!("{lp}.self_attn"), tc, fold_one)?;
        let mut mlp_hc = load_hc(
            ctx,
            repo,
            &format!("{lp}.mlp_hyper_connection"),
            tc,
            fold_one,
            true,
        )?;
        let mut mlp = load_moe(ctx, repo, &format!("{lp}.mlp"), tc)?;

        let mut final_hc = load_hc(
            ctx,
            repo,
            &format!("{pfx}hyper_connection_mixer"),
            tc,
            fold_one,
            false,
        )?;

        // Lossless MTP draft-layer dense compression (`clade:DES-399`, batched in 1 B::Batch
        // via `clade:RFC-69`): the main model strictly verifies all drafted tokens, so compressing
        // MTP's dense projections matches `--dense-bits` with zero output drift.
        if let Some(dense_target) = dense_bits.target_bits() {
            let mut to_compress: [&mut QuantWeight<B>; 12] = [
                &mut fc_embedding,
                &mut fc_hidden,
                &mut attn_hc.down,
                &mut attn_hc.up,
                &mut qsa.in_proj,
                &mut qsa.o_proj,
                &mut mlp_hc.down,
                &mut mlp_hc.up,
                &mut mlp.shared_gate_up,
                &mut mlp.shared_down,
                &mut final_hc.down,
                &mut final_hc.up,
            ];
            let _ =
                QuantWeight::compress_batch_in_place(ctx, kernels, &mut to_compress, dense_target)?;
        }

        // Build 3-bit g64 `draft_lm_head` on GPU ONLY for the active `shortlist_vocab` rows
        // (`clade:RFC-69` — saves ~78 MiB RAM and 39% requant time when `--vocab-filter all`!).
        let shortlist_vocab = if vocab_map.is_some() {
            lm_head.out_dim
        } else {
            DRAFT_SHORTLIST_VOCAB.min(lm_head.out_dim)
        };
        let draft_lm_head = lm_head.requantize_rows(ctx, kernels, 3, shortlist_vocab)?;

        tracing::info!(
            shortlist_vocab,
            draft_bits = draft_lm_head.bits,
            dense_bits = %dense_bits,
            vocab_filtered = vocab_map.is_some(),
            "loaded embedded Lightning MTP head + 3-bit shortlist draft_lm_head"
        );

        Ok(Some(Self {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layer: Layer {
                ple: None,
                attn_hc,
                mixer: Mixer::Qsa(qsa),
                mlp_hc,
                mlp,
            },
            final_hc,
            draft_lm_head,
            shortlist_vocab,
            vocab_map,
        }))
    }
}

impl<B: Backend> MtpHead<B> {
    /// Collects all weight `B::Buffer` references for inclusion in the backend residency set.
    pub(crate) fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        fn push_qw<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, q: &'a QuantWeight<B>) {
            v.push(&q.w_q);
            v.push(&q.scales);
            v.push(&q.biases);
        }
        fn push_hc<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, h: &'a GatedResidual<B>) {
            v.push(&h.hc_norm);
            push_qw(v, &h.down);
            push_qw(v, &h.up);
        }
        out.push(&self.pre_fc_norm_embedding);
        out.push(&self.pre_fc_norm_hidden);
        push_qw(out, &self.fc_embedding);
        push_qw(out, &self.fc_hidden);
        push_hc(out, &self.layer.attn_hc);
        push_hc(out, &self.layer.mlp_hc);
        if let Mixer::Qsa(q) = &self.layer.mixer {
            push_qw(out, &q.in_proj);
            out.push(&q.q_norm);
            out.push(&q.k_norm);
            out.push(&q.idx_q_norm);
            out.push(&q.idx_k_norm);
            push_qw(out, &q.o_proj);
        }
        out.push(&self.layer.mlp.gate_w);
        out.push(&self.layer.mlp.switch_gate_w);
        out.push(&self.layer.mlp.switch_gate_s);
        out.push(&self.layer.mlp.switch_gate_b);
        out.push(&self.layer.mlp.switch_up_w);
        out.push(&self.layer.mlp.switch_up_s);
        out.push(&self.layer.mlp.switch_up_b);
        out.push(&self.layer.mlp.switch_down_w);
        out.push(&self.layer.mlp.switch_down_s);
        out.push(&self.layer.mlp.switch_down_b);
        push_qw(out, &self.layer.mlp.shared_gate_up);
        push_qw(out, &self.layer.mlp.shared_down);
        push_qw(out, &self.layer.mlp.shared_gate);
        push_hc(out, &self.final_hc);
        push_qw(out, &self.draft_lm_head);
    }

    /// Encodes one Lightning MTP step (`s` tokens) into `batch`:
    /// - If `out_draft_tok` is `None`: **prime mode** (advances `mtp_cache` only, skips `final_hc`
    ///   & `draft_lm_head`!).
    /// - If `out_draft_tok` is `Some((tok_buf, prob_buf_opt, sampling, step_seed))`: computes the
    ///   final position's `h_last` (copied into `out_h_last` if provided) AND drafts the next token
    ///   via the 3-bit `151,680` shortlist `draft_lm_head`!
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step(
        &self,
        batch: &mut B::Batch,
        pipes: &Qwen4Kernels<B>,
        tc: &TextConfig,
        embed: &QuantWeight<B>,
        hidden_in: B::View<'_>,
        next_token_ids: B::View<'_>,
        s: u32,
        mtp_cache: &mut LayerCache<B>,
        scratch: &Scratch<B>,
        out_h_last: Option<B::View<'_>>,
        out_draft: Option<DraftOutputs<'_, '_, B>>,
    ) -> Result<()> {
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let a = &scratch.arena;

        let emb_v = a.view(scratch.mtp_emb)?;
        let emb_norm_v = a.view(scratch.mtp_emb_norm)?;
        let proj_emb_v = a.view(scratch.mtp_proj_emb)?;
        let hid_norm_v = a.view(scratch.mtp_hid_norm)?;
        let proj_hid_v = a.view(scratch.mtp_proj_hid)?;
        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let block_out_v = a.view(scratch.block_out)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let logits_v = a.view(scratch.logits)?;

        // 1+2. Concurrent MTP input branches (`clade:RFC-69`):
        //      Stage A: `[embed_tile || pre_fc_norm_hidden]`
        //      Stage B: `[pre_fc_norm_embedding || fc_hidden]`
        //      Stage C: `fc_embedding`
        pipes.embedding_tile(
            batch,
            next_token_ids,
            embed.w_q.view(),
            embed.scales.view(),
            embed.biases.view(),
            emb_v,
            EmbedParams {
                s,
                d,
                hc: 1,
                bits: embed.bits,
                g: embed.group_size,
            },
        )?;
        pipes.rms_norm_full(
            batch,
            hidden_in,
            self.pre_fc_norm_hidden.view(),
            hid_norm_v,
            s,
            hc * d,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        pipes.rms_norm_full(
            batch,
            emb_v,
            self.pre_fc_norm_embedding.view(),
            emb_norm_v,
            s,
            d,
            tc.rms_norm_eps,
        )?;
        pipes.qmv_or_qmm(
            batch,
            hid_norm_v,
            self.fc_hidden.as_view(),
            proj_hid_v,
            s * hc,
        )?;
        batch.barrier()?;

        pipes.qmv_or_qmm(
            batch,
            emb_norm_v,
            self.fc_embedding.as_view(),
            proj_emb_v,
            s,
        )?;
        batch.barrier()?;

        // 3. Broadcast add -> `h_stream[S, HC*D]`
        pipes.mtp_add_broadcast(batch, proj_emb_v, proj_hid_v, h_view, s, hc, d)?;
        batch.barrier()?;

        // 4. Single MTP DecoderLayer (`attn_hc` -> `QSA` -> `mlp_hc` -> `256-expert MoE`)
        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.attn_hc,
            h_view,
            h_alt_view,
            None,
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        if let Mixer::Qsa(qsa) = &self.layer.mixer {
            encode_qsa_block(batch, pipes, tc, qsa, mtp_cache, scratch, s)?;
        }

        // Prime-only mode stops right after updating `mtp_cache` — skips 256-expert MoE + HC!
        let Some((draft_tok_out, draft_prob_out, sampling, step_seed)) = out_draft else {
            return Ok(());
        };

        let next_h = encode_hc_block(
            batch,
            pipes,
            &self.layer.mlp_hc,
            h_view,
            h_alt_view,
            Some((block_out_v, inj_a_v)),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_b_v,
            norm_p,
            lr,
        )?;
        if next_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        encode_moe_block(batch, pipes, tc, &self.layer.mlp, scratch, s)?;

        // 5. Final MTP `hyper_connection_mixer` on the last position (`proj_s = 1`) -> updates
        //    `h_tail` with the deferred MLP residual AND computes `mixed_v[1, D]`!
        let (h_tail, h_alt_tail, bo_tail, inj_tail) = if s > 1 {
            let last = (s - 1) as usize;
            (
                h_view.subslice(last * (hc * d) as usize * 2, (hc * d) as usize * 2)?,
                h_alt_view.subslice(last * (hc * d) as usize * 2, (hc * d) as usize * 2)?,
                block_out_v.subslice(last * d as usize * 2, d as usize * 2)?,
                inj_b_v.subslice(last * hc as usize * 2, hc as usize * 2)?,
            )
        } else {
            (h_view, h_alt_view, block_out_v, inj_b_v)
        };
        let final_h_tail = encode_hc_block(
            batch,
            pipes,
            &self.final_hc,
            h_tail,
            h_alt_tail,
            Some((bo_tail, inj_tail)),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            HcNormParams {
                s: 1,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        // Concurrent: `[copy final_h_tail -> out_h_last || 3-bit shortlist draft_lm_head]`!
        if let Some(h_dst) = out_h_last {
            pipes.copy_bf16_slice(batch, final_h_tail, h_dst, 0, 0, hc * d)?;
        }

        // 6. 3-bit shortlist `draft_lm_head` + GPU argmax / Top-P sampler (emitting original IDs!)
        let shortlist_w = self.draft_lm_head.slice_rows_view(self.shortlist_vocab)?;
        let c2o = self.vocab_map.as_ref().map(|m| m.compact_to_orig.view());
        pipes.qmv_or_qmm(batch, mixed_v, shortlist_w, logits_v, 1)?;
        batch.barrier()?;
        if sampling.is_greedy() {
            pipes.argmax_bf16_mapped(
                batch,
                logits_v,
                draft_tok_out,
                c2o,
                1,
                self.shortlist_vocab,
            )?;
        } else if let Some(prob_out) = draft_prob_out {
            pipes.sample_top_p_mapped(
                batch,
                logits_v,
                draft_tok_out,
                prob_out,
                c2o,
                sampling.to_gpu_params_full(
                    1,
                    self.shortlist_vocab,
                    tc.vocab_size,
                    false,
                    step_seed,
                ),
            )?;
        } else {
            pipes.argmax_bf16_mapped(
                batch,
                logits_v,
                draft_tok_out,
                c2o,
                1,
                self.shortlist_vocab,
            )?;
        }
        batch.barrier()?;
        Ok(())
    }
}

/// Zero-GPU-overhead sliding-window detector for degenerate token repetition loops (e.g. an
/// agent trapped emitting the same phrase or tool call verbatim until `max_tokens`).
///
/// Thresholds are deliberately conservative so legitimate repetitive code, markdown tables, or
/// JSON arrays never false-positive, while runaway loops halt cleanly within ~64–128 tokens
/// without disabling Lightning MTP speculative decoding.
#[derive(Debug, Default)]
pub struct DegenerateLoopDetector {
    recent: Vec<u32>,
}

impl DegenerateLoopDetector {
    const WINDOW_KEEP: usize = 512;
    const WINDOW_TRIM_AT: usize = 768;
    const MAX_PERIOD: usize = 64;

    /// Creates an empty detector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            recent: Vec::with_capacity(256),
        }
    }

    /// Appends `tok` and returns `Some(period)` if the tail exhibits a degenerate repeating cycle.
    pub fn push(&mut self, tok: u32) -> Option<usize> {
        self.recent.push(tok);
        if self.recent.len() > Self::WINDOW_TRIM_AT {
            let drain_n = self.recent.len() - Self::WINDOW_KEEP;
            self.recent.drain(..drain_n);
        }
        let n = self.recent.len();
        let max_p = Self::MAX_PERIOD.min(n / 6);
        for p in 1..=max_p {
            // Fast reject on the very last element before checking full blocks.
            if self.recent[n - 1] != self.recent[n - 1 - p] {
                continue;
            }
            let (min_reps, min_total) = match p {
                1 => (64, 64),
                2..=8 => (16, 64),
                _ => (6, 128),
            };
            let need_len = (p * min_reps).max(min_total);
            if n < need_len {
                continue;
            }
            let pattern = &self.recent[n - p..n];
            let mut matched_len = p;
            while matched_len + p <= n
                && &self.recent[n - matched_len - p..n - matched_len] == pattern
            {
                matched_len += p;
                if matched_len >= need_len {
                    return Some(p);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::DegenerateLoopDetector;

    #[test]
    fn test_should_detect_single_short_and_long_degenerate_loops() {
        // 1. Single-token loop (64 identical tokens)
        let mut d1 = DegenerateLoopDetector::new();
        let mut hit = None;
        for _ in 0..70 {
            if let Some(p) = d1.push(42) {
                hit = Some(p);
                break;
            }
        }
        assert_eq!(hit, Some(1));

        // 2. Short 4-token cycle repeated 16 times (64 tokens)
        let mut d4 = DegenerateLoopDetector::new();
        let mut hit4 = None;
        for i in 0..80_u32 {
            if let Some(p) = d4.push(100 + (i % 4)) {
                hit4 = Some(p);
                break;
            }
        }
        assert_eq!(hit4, Some(4));

        // 3. Long 24-token sentence repeated 6 times (144 tokens)
        let mut d24 = DegenerateLoopDetector::new();
        let mut hit24 = None;
        for i in 0..200_u32 {
            if let Some(p) = d24.push(1000 + (i % 24)) {
                hit24 = Some(p);
                break;
            }
        }
        assert_eq!(hit24, Some(24));
    }

    #[test]
    fn test_should_not_false_positive_on_normal_or_moderately_repetitive_code() {
        let mut d = DegenerateLoopDetector::new();
        // 10 lines of identical 12-token boilerplate (120 tokens < 128 min_total) with slight
        // variation
        for line in 0..40_u32 {
            for col in 0..12_u32 {
                let tok = if col == 11 { 5000 + line } else { col + 10 };
                assert_eq!(d.push(tok), None);
            }
        }
        // Short burst of 20 spaces / newlines (< 64)
        for _ in 0..20 {
            assert_eq!(d.push(198), None);
        }
    }
}
