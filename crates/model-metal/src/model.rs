//! Complete zero-MLX, `#![forbid(unsafe_code)]` 40-layer Native Metal 4 `MetalQwen4Model`
//! (`clade:DES-398` Phase M2).
//!
//! Encodes all 40 decoder layers (30 Gated DeltaNet, 10 QSA, Layer-1 PLE, 81 Hyper-Connections,
//! 40 End-to-End Fused 256-Expert MoE, 6-bit `lm_head`, and GPU Argmax) into **ONE single
//! `MTLComputeCommandEncoder`** over pre-allocated static [`crate::MetalScratch`] slots, achieving
//! `< 0.2 ms` host CPU encoding per token and zero per-step GPU allocations.

use std::{
    collections::HashMap,
    ops::ControlFlow,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use qwen4_rs_core::{DenseBits, FinishReason, PleBits, SamplingParams, VocabFilter};
use qwen4_rs_metal_runtime::{
    BufferView, CommandBatch, EmbedParams, GdnParams, HcMixParams, HcNormParams, IndexerParams,
    MetalBuffer, MetalContext, MetalResidencySet, MoeParams, NativePipelines, OwnedQuantWeight,
    PleGateParams, PleHashParams, QsaParams, SafetensorsRepo, StorageMode,
    encode_argmax_bf16_mapped, encode_copy_bf16_slice, encode_embedding_tile,
    encode_gdn_conv_rollback, encode_gdn_core, encode_gdn_step_only, encode_hc_inject_add,
    encode_hc_inject_and_norm, encode_hc_norm, encode_hc_post_mix, encode_hc_scale_silu,
    encode_hc_up_post_mix_fused, encode_logits_apply_penalties,
    encode_logits_bf16_to_f32_mask_mapped, encode_moe_down_combine_4b,
    encode_moe_gate_up_swiglu_4b, encode_moe_grouped_prefill_4b, encode_moe_router_mv,
    encode_moe_shared_fused, encode_moe_topk8, encode_mtp_pack_token, encode_ple_gate_and_conv,
    encode_ple_hash_lookup, encode_ple_rollback, encode_qmv_or_qmm, encode_qsa_dense_gated,
    encode_qsa_indexed_gated, encode_qsa_indexer_update, encode_sample_top_p_mapped,
    encode_swiglu_split_last, encode_target_prob_of_token_mapped,
};

use crate::{
    cache::{MetalLayerCache, MetalModelCache, MetalScratch, MetalVerifyTrace},
    config::{NgramLayout, Qwen4MetalConfig, TextConfig},
    error::{MetalModelError, Result},
    mtp::{
        MetalGrammarDriver, MetalMaskAction, MetalMtpHead, MetalMtpReport, MetalSamplingConfig,
        PromptLookupDrafter, StreamGenerationStats,
    },
    vocab::{ModelLoadOptions, VocabProjectionMap, build_zh_en_vocab_keep_ids},
};

/// Native Metal 4 generation telemetry.
#[derive(Debug, Clone)]
pub struct MetalGenReport {
    /// Generated token IDs (excluding prompt).
    pub token_ids: Vec<u32>,
    /// Prompt length processed.
    pub prompt_tokens: usize,
    /// Time to first token (seconds).
    pub ttft_secs: f64,
    /// Steady-state decode elapsed seconds (after token 0).
    pub decode_secs: f64,
    /// Mean CPU command-encoding time per decode step in microseconds.
    pub mean_encode_us: f64,
}

impl MetalGenReport {
    /// Steady-state decode throughput in tokens/sec.
    #[must_use]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n = self.token_ids.len().saturating_sub(1);
        if n == 0 || self.decode_secs <= 0.0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            (n as f64) / self.decode_secs
        }
    }
}

#[derive(Debug)]
pub(crate) struct MetalGatedResidual {
    pub(crate) hc_norm: MetalBuffer,
    pub(crate) down: OwnedQuantWeight,
    pub(crate) up: OwnedQuantWeight,
    pub(crate) emit_inject: bool,
}

#[derive(Debug)]
pub(crate) struct MetalGdn {
    pub(crate) in_proj: OwnedQuantWeight,
    pub(crate) splits: [u32; 3],
    pub(crate) conv_w: MetalBuffer,
    pub(crate) a_log: MetalBuffer,
    pub(crate) dt_bias: MetalBuffer,
    pub(crate) norm_w: MetalBuffer,
    pub(crate) out_proj: OwnedQuantWeight,
}

#[derive(Debug)]
pub(crate) struct MetalQsa {
    pub(crate) in_proj: OwnedQuantWeight,
    pub(crate) splits: [u32; 3],
    pub(crate) q_norm: MetalBuffer,
    pub(crate) k_norm: MetalBuffer,
    pub(crate) idx_q_norm: MetalBuffer,
    pub(crate) idx_k_norm: MetalBuffer,
    pub(crate) o_proj: OwnedQuantWeight,
}

#[derive(Debug)]
pub(crate) enum MetalMixer {
    Gdn(MetalGdn),
    Qsa(MetalQsa),
}

#[derive(Debug)]
pub(crate) struct MetalPle {
    pub(crate) mults: MetalBuffer,
    pub(crate) head_sizes: MetalBuffer,
    pub(crate) head_row_offs: MetalBuffer,
    pub(crate) table_w: MetalBuffer,
    pub(crate) table_s: MetalBuffer,
    pub(crate) table_b: MetalBuffer,
    pub(crate) head_dim: u32,
    pub(crate) bits: u32,
    pub(crate) group_size: u32,
    pub(crate) num_heads: u32,
    pub(crate) key_proj: OwnedQuantWeight,
    pub(crate) value_proj: OwnedQuantWeight,
    pub(crate) norm_key: MetalBuffer,
    pub(crate) norm_query: MetalBuffer,
    pub(crate) norm_conv: MetalBuffer,
    pub(crate) conv_w: MetalBuffer,
}

#[derive(Debug)]
pub(crate) struct MetalMoe {
    pub(crate) gate_w: MetalBuffer,
    pub(crate) switch_gate_w: MetalBuffer,
    pub(crate) switch_gate_s: MetalBuffer,
    pub(crate) switch_gate_b: MetalBuffer,
    pub(crate) switch_up_w: MetalBuffer,
    pub(crate) switch_up_s: MetalBuffer,
    pub(crate) switch_up_b: MetalBuffer,
    pub(crate) switch_down_w: MetalBuffer,
    pub(crate) switch_down_s: MetalBuffer,
    pub(crate) switch_down_b: MetalBuffer,
    pub(crate) shared_gate_up: OwnedQuantWeight,
    pub(crate) shared_down: OwnedQuantWeight,
    pub(crate) shared_gate: OwnedQuantWeight,
}

#[derive(Debug)]
pub(crate) struct MetalLayer {
    pub(crate) ple: Option<MetalPle>,
    pub(crate) attn_hc: MetalGatedResidual,
    pub(crate) mixer: MetalMixer,
    pub(crate) mlp_hc: MetalGatedResidual,
    pub(crate) mlp: MetalMoe,
}

/// Complete 40-layer zero-MLX native Metal 4 Qwen4-35B-A3B model (+ optional embedded Lightning
/// MTP speculative draft head).
#[derive(Debug)]
pub struct MetalQwen4Model {
    ctx: MetalContext,
    pipes: NativePipelines,
    config: Qwen4MetalConfig,
    embed: OwnedQuantWeight,
    layers: Vec<MetalLayer>,
    final_hc: MetalGatedResidual,
    lm_head: OwnedQuantWeight,
    vocab_map: Option<Arc<VocabProjectionMap>>,
    mtp: Option<MetalMtpHead>,
    eos_token_id: i32,
    _residency: Option<MetalResidencySet>,
}

impl MetalQwen4Model {
    /// Loads a Qwen4-35B-A3B safetensors checkpoint directly into Apple Metal 4 GPU memory with
    /// zero MLX involvement and optional load-time GPU dense compression (`native` | `6` | `4`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalModelError`] on missing files/tensors or GPU allocation errors.
    pub fn from_dir(model_dir: &Path, dense_bits: DenseBits) -> Result<Self> {
        Self::from_dir_with_load_options(
            model_dir,
            &ModelLoadOptions {
                dense_bits,
                ..ModelLoadOptions::default()
            },
        )
    }

    /// Loads a Qwen4-35B-A3B safetensors checkpoint directly into Apple Metal 4 GPU memory with
    /// zero MLX involvement, optional GPU dense compression (`native` | `6` | `4`), and optional
    /// embedded Lightning MTP draft head loading.
    ///
    /// # Errors
    ///
    /// Returns [`MetalModelError`] on missing files/tensors or GPU allocation errors.
    pub fn from_dir_with_options(
        model_dir: &Path,
        dense_bits: DenseBits,
        include_mtp: bool,
    ) -> Result<Self> {
        Self::from_dir_with_load_options(
            model_dir,
            &ModelLoadOptions {
                dense_bits,
                include_mtp,
                ..ModelLoadOptions::default()
            },
        )
    }

    /// Loads a Qwen4-35B-A3B checkpoint with full [`ModelLoadOptions`] (`--dense-bits`,
    /// `--vocab-filter`, `--lm-head-bits`, `--ple-bits`, `--ple-resident`, `clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalModelError`] on missing files/tensors, invalid tokenizer path, or GPU
    /// allocation errors.
    pub fn from_dir_with_load_options(model_dir: &Path, opts: &ModelLoadOptions) -> Result<Self> {
        let dense_bits = opts.dense_bits;
        let include_mtp = opts.include_mtp;
        let t0 = Instant::now();
        let ctx = MetalContext::new()?;
        let pipes = NativePipelines::load(&ctx)?;
        let config = Qwen4MetalConfig::from_dir(model_dir)?;
        let repo = SafetensorsRepo::open(model_dir)?;
        let tc = &config.text_config;

        // Detect weight prefix & HF/mlx-vlm offset-norm (`1 + w`) convention.
        let (root_pfx, lm_head_key, fold_one) = detect_prefix_and_fold(&repo)?;
        let eos_ids = config.all_eos_token_ids();
        let eos_token_id =
            i32::try_from(eos_ids.first().copied().unwrap_or(248_046)).unwrap_or(248_046);

        let embed = load_quant_linear(
            &ctx,
            &repo,
            &format!("{root_pfx}embed_tokens"),
            tc.hidden_size,
        )?;
        let mut lm_head = load_quant_linear(&ctx, &repo, &lm_head_key, tc.hidden_size)?;

        // Optional output-head language pruning (`--vocab-filter zh-en`, `clade:DES-399`):
        // compacts ONLY `lm_head` (and downstream 3-bit `draft_lm_head`) while leaving
        // `embed_tokens` and the 12.23 GiB Layer-1 PLE n-gram hash table 100% untouched!
        let vocab_map: Option<Arc<VocabProjectionMap>> = match opts.vocab_filter {
            VocabFilter::All => None,
            VocabFilter::ZhEn => {
                let tok_path = opts
                    .tokenizer_path
                    .clone()
                    .unwrap_or_else(|| model_dir.join("tokenizer.json"));
                let keep_ids = build_zh_en_vocab_keep_ids(&tok_path, tc.vocab_size, &eos_ids)?;
                let vm = VocabProjectionMap::from_keep_ids(&ctx, &keep_ids, tc.vocab_size)?;
                lm_head = lm_head.compact_rows(&ctx, &keep_ids)?;
                Some(Arc::new(vm))
            }
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut compressed_count = 0_usize;

        for i in 0..tc.num_hidden_layers {
            let lp = format!("{root_pfx}layers.{i}");
            let ple = if let Some(ple_idx) = tc.ple_index_for_layer(i) {
                Some(load_ple(
                    &ctx,
                    &repo,
                    &format!("{lp}.ple"),
                    tc,
                    ple_idx,
                    fold_one,
                    opts.ple_bits,
                )?)
            } else {
                None
            };

            let mut attn_hc = load_hc(
                &ctx,
                &repo,
                &format!("{lp}.attn_hyper_connection"),
                tc,
                fold_one,
                true,
            )?;
            compressed_count += compress_hc(&ctx, &mut attn_hc, dense_bits)?;

            let mixer = if tc.is_full_attention(i) {
                let mut qsa = load_qsa(&ctx, &repo, &format!("{lp}.self_attn"), tc, fold_one)?;
                if qsa.in_proj.maybe_compress_in_place(&ctx, dense_bits)? {
                    compressed_count += 1;
                }
                if qsa.o_proj.maybe_compress_in_place(&ctx, dense_bits)? {
                    compressed_count += 1;
                }
                MetalMixer::Qsa(qsa)
            } else {
                let mut gdn = load_gdn(&ctx, &repo, &format!("{lp}.linear_attn"), tc)?;
                if gdn.in_proj.maybe_compress_in_place(&ctx, dense_bits)? {
                    compressed_count += 1;
                }
                if gdn.out_proj.maybe_compress_in_place(&ctx, dense_bits)? {
                    compressed_count += 1;
                }
                MetalMixer::Gdn(gdn)
            };

            let mut mlp_hc = load_hc(
                &ctx,
                &repo,
                &format!("{lp}.mlp_hyper_connection"),
                tc,
                fold_one,
                true,
            )?;
            compressed_count += compress_hc(&ctx, &mut mlp_hc, dense_bits)?;

            let mut mlp = load_moe(&ctx, &repo, &format!("{lp}.mlp"), tc)?;
            if mlp
                .shared_gate_up
                .maybe_compress_in_place(&ctx, dense_bits)?
            {
                compressed_count += 1;
            }
            if mlp.shared_down.maybe_compress_in_place(&ctx, dense_bits)? {
                compressed_count += 1;
            }
            if mlp.shared_gate.maybe_compress_in_place(&ctx, dense_bits)? {
                compressed_count += 1;
            }

            layers.push(MetalLayer {
                ple,
                attn_hc,
                mixer,
                mlp_hc,
                mlp,
            });
        }

        let mut final_hc = load_hc(
            &ctx,
            &repo,
            &format!("{root_pfx}hyper_connection_mixer"),
            tc,
            fold_one,
            false,
        )?;
        compressed_count += compress_hc(&ctx, &mut final_hc, dense_bits)?;

        // Detect and load embedded 1-layer Lightning MTP draft head + 3-bit shortlist
        // `draft_lm_head` BEFORE optional 4-bit `lm_head` requantization so 3-bit drafting
        // quantizes straight from the higher-precision 6-bit source (`clade:DES-399`).
        let mtp = if include_mtp {
            MetalMtpHead::try_load(
                &ctx,
                &repo,
                tc,
                &lm_head,
                fold_one,
                dense_bits,
                vocab_map.clone(),
            )?
        } else {
            None
        };

        // Optional load-time 6-bit -> 4-bit GPU compression on `lm_head` (`clade:DES-399`).
        if let Some(target_bits) = opts.lm_head_bits.target_bits()
            && lm_head.bits > target_bits
        {
            lm_head = lm_head.requantize_gpu(&ctx, target_bits)?;
        }

        // Wire all active model weight buffers into a native Metal 4 `MTLResidencySet` attached
        // to the command queue (eliminating per-token IOAccelerator wire/unwire overhead across
        // ~1,800+ model buffers!).
        let residency = {
            let mut bufs: Vec<&MetalBuffer> = Vec::with_capacity(1900);
            fn push_qw<'a>(v: &mut Vec<&'a MetalBuffer>, q: &'a OwnedQuantWeight) {
                v.push(&q.w_q);
                v.push(&q.scales);
                v.push(&q.biases);
            }
            fn push_hc<'a>(v: &mut Vec<&'a MetalBuffer>, h: &'a MetalGatedResidual) {
                v.push(&h.hc_norm);
                push_qw(v, &h.down);
                push_qw(v, &h.up);
            }
            push_qw(&mut bufs, &embed);
            push_qw(&mut bufs, &lm_head);
            if let Some(vm) = &vocab_map {
                bufs.push(&vm.compact_to_orig);
                bufs.push(&vm.orig_to_compact);
            }
            push_hc(&mut bufs, &final_hc);
            if let Some(m) = &mtp {
                m.collect_buffers(&mut bufs);
            }
            for l in &layers {
                if let Some(p) = &l.ple {
                    bufs.push(&p.mults);
                    bufs.push(&p.head_sizes);
                    bufs.push(&p.head_row_offs);
                    if opts.ple_resident {
                        bufs.push(&p.table_w);
                        bufs.push(&p.table_s);
                        bufs.push(&p.table_b);
                    }
                    push_qw(&mut bufs, &p.key_proj);
                    push_qw(&mut bufs, &p.value_proj);
                    bufs.push(&p.norm_key);
                    bufs.push(&p.norm_query);
                    bufs.push(&p.norm_conv);
                    bufs.push(&p.conv_w);
                }
                push_hc(&mut bufs, &l.attn_hc);
                push_hc(&mut bufs, &l.mlp_hc);
                match &l.mixer {
                    MetalMixer::Gdn(g) => {
                        push_qw(&mut bufs, &g.in_proj);
                        bufs.push(&g.conv_w);
                        bufs.push(&g.a_log);
                        bufs.push(&g.dt_bias);
                        bufs.push(&g.norm_w);
                        push_qw(&mut bufs, &g.out_proj);
                    }
                    MetalMixer::Qsa(q) => {
                        push_qw(&mut bufs, &q.in_proj);
                        bufs.push(&q.q_norm);
                        bufs.push(&q.k_norm);
                        bufs.push(&q.idx_q_norm);
                        bufs.push(&q.idx_k_norm);
                        push_qw(&mut bufs, &q.o_proj);
                    }
                }
                bufs.push(&l.mlp.gate_w);
                bufs.push(&l.mlp.switch_gate_w);
                bufs.push(&l.mlp.switch_gate_s);
                bufs.push(&l.mlp.switch_gate_b);
                bufs.push(&l.mlp.switch_up_w);
                bufs.push(&l.mlp.switch_up_s);
                bufs.push(&l.mlp.switch_up_b);
                bufs.push(&l.mlp.switch_down_w);
                bufs.push(&l.mlp.switch_down_s);
                bufs.push(&l.mlp.switch_down_b);
                push_qw(&mut bufs, &l.mlp.shared_gate_up);
                push_qw(&mut bufs, &l.mlp.shared_down);
                push_qw(&mut bufs, &l.mlp.shared_gate);
            }
            ctx.wire_buffers(&bufs).ok()
        };

        let lm_head_mib =
            (lm_head.w_q.len_bytes() + lm_head.scales.len_bytes() + lm_head.biases.len_bytes())
                / (1024 * 1024);
        let (ple_bits_actual, ple_mib) =
            layers
                .iter()
                .find_map(|l| l.ple.as_ref())
                .map_or((0, 0), |p| {
                    (
                        p.bits,
                        (p.table_w.len_bytes() + p.table_s.len_bytes() + p.table_b.len_bytes())
                            / (1024 * 1024),
                    )
                });

        tracing::info!(
            device = ctx.device_name(),
            load_secs = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            dense_bits = %dense_bits,
            vocab_filter = %opts.vocab_filter,
            active_vocab = lm_head.out_dim,
            lm_head_bits = lm_head.bits,
            lm_head_mib,
            ple_bits = ple_bits_actual,
            ple_mib,
            ple_resident = opts.ple_resident,
            compressed_count,
            fold_one,
            has_mtp = mtp.is_some(),
            wired_mib = residency.as_ref().map_or(0, |r| r.allocated_bytes() / (1024 * 1024)),
            "loaded 40-layer Native Metal 4 Qwen4Model (zero MLX!)"
        );

        Ok(Self {
            ctx,
            pipes,
            config,
            embed,
            layers,
            final_hc,
            lm_head,
            vocab_map,
            mtp,
            eos_token_id,
            _residency: residency,
        })
    }

    /// Returns the active output vocabulary size (`<= config.text_config.vocab_size`).
    #[must_use]
    pub const fn active_vocab(&self) -> u32 {
        self.lm_head.out_dim
    }

    /// Returns the loaded `lm_head` quantization bit-width (`6` or `4`).
    #[must_use]
    pub const fn lm_head_bits(&self) -> u32 {
        self.lm_head.bits
    }

    #[inline]
    fn vocab_c2o(&self) -> Option<BufferView<'_>> {
        self.vocab_map.as_ref().map(|m| m.compact_to_orig.view())
    }

    #[inline]
    fn vocab_o2c(&self) -> Option<BufferView<'_>> {
        self.vocab_map.as_ref().map(|m| m.orig_to_compact.view())
    }

    /// Builds GPU penalty `(tok_ids, tok_counts, unique_n)` buffers, automatically remapping
    /// original token IDs to compact indices when `--vocab-filter` is active.
    fn build_penalty_bufs(
        &self,
        freq_map: &HashMap<u32, u32>,
    ) -> Result<Option<(MetalBuffer, MetalBuffer, u32)>> {
        if freq_map.is_empty() {
            return Ok(None);
        }
        let mut ids = Vec::with_capacity(freq_map.len());
        let mut cnts = Vec::with_capacity(freq_map.len());
        for (&orig_id, &cnt) in freq_map {
            let mapped = match &self.vocab_map {
                Some(vm) => match vm.orig_to_compact(orig_id) {
                    Some(c) => c,
                    None => continue,
                },
                None => orig_id,
            };
            ids.push(mapped);
            cnts.push(cnt);
        }
        if ids.is_empty() {
            return Ok(None);
        }
        let n = u32::try_from(ids.len()).unwrap_or(0);
        Ok(Some((
            self.ctx.buffer_from_slice(&ids)?,
            self.ctx.buffer_from_slice(&cnts)?,
            n,
        )))
    }

    /// Reference to the underlying [`MetalContext`].
    #[must_use]
    pub const fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    /// Reference to the preloaded [`NativePipelines`].
    #[must_use]
    pub const fn pipes(&self) -> &NativePipelines {
        &self.pipes
    }

    /// Whether this checkpoint includes an embedded Lightning MTP draft head.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Primary EOS token ID (`i32`) used for PLE n-gram boundary clamping.
    #[must_use]
    pub const fn primary_eos_id(&self) -> i32 {
        self.eos_token_id
    }

    /// Parsed [`Qwen4MetalConfig`].
    #[must_use]
    pub const fn config(&self) -> &Qwen4MetalConfig {
        &self.config
    }

    /// Host Apple Silicon GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Total weight bytes permanently wired in the Metal 4 `MTLResidencySet`.
    #[must_use]
    pub fn wired_bytes(&self) -> u64 {
        self._residency
            .as_ref()
            .map_or(0, MetalResidencySet::allocated_bytes)
    }

    /// Current total GPU bytes allocated on the Apple Silicon Metal device.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.ctx.current_allocated_bytes()
    }

    /// Size in bytes of the embedded AOT Metal 4 shader library.
    #[must_use]
    pub const fn aot_metallib_bytes(&self) -> usize {
        self.ctx.aot_metallib_bytes()
    }

    /// Deep-clones an existing [`MetalModelCache`] on GPU (for `/v1/state/fork` and `PrefixCache`).
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation or command-buffer errors.
    pub fn clone_cache(&self, cache: &MetalModelCache) -> Result<MetalModelCache> {
        cache.clone_on_gpu(
            &self.ctx,
            &self.pipes,
            &self.config.text_config,
            self.eos_token_id,
        )
    }

    /// Runs a tiny 4-token prefill + 1-token decode warmup pass so GPU shader pipelines and
    /// residency page tables are hot before the server serves Request #1.
    ///
    /// # Errors
    ///
    /// Propagates Metal execution errors.
    pub fn warmup(&self) -> Result<()> {
        let mut cache = self.new_cache(64)?;
        let prompt = [1_u32, 2, 3, 4];
        let eos = self.config.all_eos_token_ids();
        let depth = usize::from(self.has_mtp()) * 2;
        let _ = self.generate_streaming_with_cache(
            &mut cache,
            &prompt,
            4,
            &eos,
            depth,
            MetalSamplingConfig::default(),
            None,
            |_| ControlFlow::Continue(()),
        )?;
        Ok(())
    }

    /// Prefills `token_ids` into `cache` (advancing both 40-layer hybrid state and the 1-layer
    /// MTP cache when available) without generating output tokens.
    ///
    /// Returns `Ok(true)` if completed, or `Ok(false)` if `cancel` was tripped mid-prefill.
    ///
    /// # Errors
    ///
    /// Propagates Metal execution errors.
    pub fn prefill_only(
        &self,
        token_ids: &[u32],
        cache: &mut MetalModelCache,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        if token_ids.is_empty() {
            return Ok(true);
        }
        let tc = &self.config.text_config;
        let hc_d = tc.hc_count * tc.hidden_size;
        let needed = cache
            .processed_tokens
            .saturating_add(u32::try_from(token_ids.len()).unwrap_or(0))
            .saturating_add(16);
        cache.ensure_capacity(&self.ctx, &self.pipes, tc, needed)?;

        let use_mtp = self.mtp.is_some();
        if use_mtp && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(MetalModelCache::new_qsa_layer(
                &self.ctx,
                tc,
                cache.max_ctx,
            )?);
        }

        const PREFILL_CHUNK: usize = 512;
        let max_s = u32::try_from(token_ids.len().clamp(1, PREFILL_CHUNK)).unwrap_or(1);
        let scratch = self.new_scratch_for_ctx(max_s, cache.max_ctx)?;
        let tok_out = self.ctx.alloc_buffer(4, StorageMode::Shared)?;
        let prefill_h = if use_mtp {
            Some(
                self.ctx
                    .alloc_buffer((max_s as usize) * (hc_d as usize) * 2, StorageMode::Private)?,
            )
        } else {
            None
        };
        let mut prev_h = if use_mtp {
            Some(
                cache.last_h.take().unwrap_or(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?,
                ),
            )
        } else {
            None
        };
        let mut had_prev = cache.processed_tokens > 0;

        let ids_i32: Vec<i32> = token_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        for chunk in ids_i32.chunks(PREFILL_CHUNK) {
            if cancel.load(Ordering::Relaxed) {
                cache.last_h = prev_h;
                return Ok(false);
            }
            let cs = u32::try_from(chunk.len()).unwrap_or(1);
            let ids_buf = self.ctx.buffer_from_slice(chunk)?;
            let mut batch = self.ctx.begin_batch()?;
            self.encode_forward_core(
                &mut batch,
                ids_buf.view(),
                cs,
                cache,
                &scratch,
                None,
                prefill_h.as_ref().map(MetalBuffer::view),
                tok_out.view(),
                None,
                MetalSamplingConfig::default(),
                0,
                None,
                None,
                true,
            )?;
            if let (Some(mtp), Some(mtp_c), Some(ph), Some(ph_prev)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h.as_ref(),
                prev_h.as_ref(),
            ) {
                if had_prev {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        ph_prev.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &scratch,
                        None,
                        None,
                    )?;
                }
                if cs > 1 {
                    let h_prefix = ph.slice(0, ((cs - 1) as usize) * (hc_d as usize) * 2)?;
                    let ids_shift = ids_buf.slice(4, ((cs - 1) as usize) * 4)?;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_prefix,
                        ids_shift,
                        cs - 1,
                        mtp_c,
                        &scratch,
                        None,
                        None,
                    )?;
                }
                encode_copy_bf16_slice(
                    &mut batch,
                    &self.pipes,
                    ph.view(),
                    ph_prev.view(),
                    (cs - 1) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev = true;
            }
            batch.commit_and_wait()?;
        }
        cache.last_h = prev_h.take();
        Ok(true)
    }

    /// Allocates a fresh 40-layer GPU cache for up to `max_ctx` tokens.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new_cache(&self, max_ctx: u32) -> Result<MetalModelCache> {
        MetalModelCache::new(
            &self.ctx,
            &self.config.text_config,
            max_ctx,
            self.eos_token_id,
        )
    }

    /// Allocates a static GPU [`MetalScratch`] arena for sequences up to `max_s`.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new_scratch(&self, max_s: u32) -> Result<MetalScratch> {
        MetalScratch::new(&self.ctx, &self.config.text_config, max_s)
    }

    /// Allocates a static GPU [`MetalScratch`] arena for sequences up to `max_s` and context
    /// up to `max_ctx`.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new_scratch_for_ctx(&self, max_s: u32, max_ctx: u32) -> Result<MetalScratch> {
        MetalScratch::with_max_ctx(&self.ctx, &self.config.text_config, max_s, max_ctx)
    }

    /// Allocates reusable GPU verify-trace rollback buffers for speculative depth `max_m = K + 1`.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new_verify_trace(&self, max_m: u32) -> Result<MetalVerifyTrace> {
        MetalVerifyTrace::new(&self.ctx, &self.config.text_config, max_m)
    }

    /// Encodes a complete 40-layer forward pass + final HC mixer + `lm_head` + `gpu_argmax_bf16`
    /// into ONE single `CommandBatch` (`MTLComputeCommandEncoder`) with ZERO heap allocations!
    ///
    /// # Errors
    ///
    /// Propagates encoder or buffer view errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_and_argmax(
        &self,
        batch: &mut CommandBatch,
        token_ids: BufferView<'_>,
        s: u32,
        cache: &mut MetalModelCache,
        scratch: &MetalScratch,
        out_tok_ids: BufferView<'_>,
        last_only: bool,
    ) -> Result<()> {
        self.encode_forward_core(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            None,
            None,
            out_tok_ids,
            None,
            MetalSamplingConfig::default(),
            0,
            None,
            None,
            last_only,
        )
    }

    /// Full-featured 40-layer forward + sampling pass supporting:
    /// - Optional [`MetalVerifyTrace`] (for zero-copy MTP verify & `~0.35 ms` partial rollback)
    /// - Optional `save_h_out` (captures post-layer-39 4-stream hidden state `[S, 8192]` for MTP)
    /// - Greedy argmax OR GPU Top-P/Top-K/Min-P/Temperature sampling + penalties + `llguidance`
    ///   grammar bitmask!
    ///
    /// # Errors
    ///
    /// Propagates Metal encoder or cache-overflow errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_core(
        &self,
        batch: &mut CommandBatch,
        token_ids: BufferView<'_>,
        s: u32,
        cache: &mut MetalModelCache,
        scratch: &MetalScratch,
        trace: Option<&MetalVerifyTrace>,
        save_h_out: Option<BufferView<'_>>,
        out_tok_ids: BufferView<'_>,
        out_probs: Option<BufferView<'_>>,
        sampling: MetalSamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(BufferView<'_>, BufferView<'_>, u32)>,
        grammar_mask: Option<(BufferView<'_>, u32)>,
        last_only: bool,
    ) -> Result<()> {
        if s == 0 || s > scratch.max_s {
            return Err(MetalModelError::InvalidInput(format!(
                "sequence length s={s} exceeds scratch.max_s={}",
                scratch.max_s
            )));
        }
        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let a = &scratch.arena;

        let h_view = a.view(scratch.h_stream)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let block_out_v = a.view(scratch.block_out)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let k_v = a.view(scratch.k_buf)?;
        let v_v = a.view(scratch.v_buf)?;
        let g_v = a.view(scratch.g_buf)?;
        let beta_v = a.view(scratch.beta_buf)?;
        let gdn_y_v = a.view(scratch.gdn_y)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let logits_v = a.view(scratch.logits)?;

        // 1. Quantized Embedding Lookup + 4-Stream HC Tile -> h_stream[S, HC*D]
        encode_embedding_tile(
            batch,
            &self.pipes,
            token_ids,
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            h_view,
            EmbedParams {
                s,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;

        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let mut has_pending = false;
        let mut pending_inj = inj_a_v;

        // 2. All 40 Decoder Layers inside ONE Metal Compute Command Encoder!
        for (li, (layer, lcache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            // Optional Layer-1 PLE block
            if let Some(ref ple) = layer.ple {
                if has_pending {
                    encode_hc_inject_add(
                        batch,
                        &self.pipes,
                        h_view,
                        block_out_v,
                        pending_inj,
                        HcMixParams {
                            s,
                            hc,
                            d,
                            lowrank: lr,
                            down_dim: lr + hc,
                            emit_inject: 0,
                        },
                    )?;
                    has_pending = false;
                }
                let MetalLayerCache::DeltaNet {
                    ple_conv_state: Some(ple_cs),
                    ple_ngram_tail: Some(ple_nt),
                    ple_active,
                    ..
                } = lcache
                else {
                    return Err(MetalModelError::InvalidInput(
                        "missing PLE cache state on PLE layer".to_owned(),
                    ));
                };
                let cur_p = *ple_active;
                let nxt_p = 1 - cur_p;
                let ple_emb_v = a.view(scratch.ple_emb)?;
                let ple_key_v = a.view(scratch.ple_key)?;
                let ple_val_v = a.view(scratch.ple_val)?;
                let ple_gated_v = a.view(scratch.ple_gated)?;
                let ple_cin_v = trace
                    .map(|tr| tr.ple_conv_in.view())
                    .unwrap_or(a.view(scratch.ple_conv_in)?);

                encode_ple_hash_lookup(
                    batch,
                    &self.pipes,
                    ple_nt[cur_p].view(),
                    token_ids,
                    ple.mults.view(),
                    ple.head_sizes.view(),
                    ple.head_row_offs.view(),
                    ple.table_w.view(),
                    ple.table_s.view(),
                    ple.table_b.view(),
                    ple_emb_v,
                    ple_nt[nxt_p].view(),
                    PleHashParams {
                        s,
                        ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                        heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                        num_heads: ple.num_heads,
                        head_dim: ple.head_dim,
                        bits: ple.bits,
                        group_size: ple.group_size,
                        _pad0: 0,
                        eos_token_id: i64::from(self.eos_token_id),
                        weight_scale: 1.0,
                        _pad1: 0,
                    },
                )?;
                encode_qmv_or_qmm(
                    batch,
                    &self.pipes.quant,
                    ple_emb_v,
                    ple.key_proj.as_view(),
                    ple_key_v,
                    s,
                )?;
                encode_qmv_or_qmm(
                    batch,
                    &self.pipes.quant,
                    ple_emb_v,
                    ple.value_proj.as_view(),
                    ple_val_v,
                    s,
                )?;
                encode_ple_gate_and_conv(
                    batch,
                    &self.pipes,
                    ple_key_v,
                    ple_val_v,
                    h_view,
                    ple.norm_key.view(),
                    ple.norm_query.view(),
                    ple.norm_conv.view(),
                    ple.conv_w.view(),
                    ple_cs[cur_p].view(),
                    ple_cs[nxt_p].view(),
                    ple_gated_v,
                    ple_cin_v,
                    PleGateParams {
                        s,
                        hc,
                        d,
                        conv_k: tc.ple_conv_kernel_size,
                        dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                        eps: tc.rms_norm_eps,
                    },
                )?;
                *ple_active = nxt_p;
            }

            // Attention Hyper-Connection (fusing previous MLP's deferred inject into norm!)
            let next_inj = if pending_inj.offset() == inj_a_v.offset() {
                inj_b_v
            } else {
                inj_a_v
            };
            encode_hc_block(
                batch,
                &self.pipes,
                &layer.attn_hc,
                h_view,
                if has_pending {
                    Some((block_out_v, pending_inj))
                } else {
                    None
                },
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                next_inj,
                norm_p,
                lr,
            )?;
            pending_inj = next_inj;

            // Sequence Mixer (Gated DeltaNet or QSA) -> block_out[S, D]
            match (&layer.mixer, lcache) {
                (
                    MetalMixer::Gdn(gdn),
                    MetalLayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        rec_active,
                        ..
                    },
                ) => {
                    let gtr = trace.and_then(|tr| tr.gdn.get(li).and_then(Option::as_ref));
                    let ip_dst = gtr.map_or(in_proj_v, |t| t.in_proj.view());
                    let q_dst = gtr.map_or(q_v, |t| t.q.view());
                    let k_dst = gtr.map_or(k_v, |t| t.k.view());
                    let v_dst = gtr.map_or(v_v, |t| t.v.view());
                    let g_dst = gtr.map_or(g_v, |t| t.g.view());
                    let b_dst = gtr.map_or(beta_v, |t| t.beta.view());

                    encode_qmv_or_qmm(
                        batch,
                        &self.pipes.quant,
                        mixed_v,
                        gdn.in_proj.as_view(),
                        ip_dst,
                        s,
                    )?;
                    let cur_c = *conv_active;
                    let nxt_c = 1 - cur_c;
                    let cur_r = *rec_active;
                    let nxt_r = if gtr.is_some() { 1 - cur_r } else { cur_r };
                    encode_gdn_core(
                        batch,
                        &self.pipes,
                        ip_dst,
                        conv_state[cur_c].view(),
                        conv_state[nxt_c].view(),
                        gdn.conv_w.view(),
                        gdn.a_log.view(),
                        gdn.dt_bias.view(),
                        gdn.norm_w.view(),
                        recurrent_state[cur_r].view(),
                        recurrent_state[nxt_r].view(),
                        q_dst,
                        k_dst,
                        v_dst,
                        g_dst,
                        b_dst,
                        gdn_y_v,
                        attn_gated_v,
                        GdnParams {
                            s,
                            hk: tc.linear_num_key_heads,
                            hv: tc.linear_num_value_heads,
                            d: tc.linear_key_head_dim,
                            conv_k: tc.linear_conv_kernel_dim,
                            in_stride: gdn.in_proj.out_dim,
                            z_off: gdn.splits[0],
                            b_off: gdn.splits[1],
                            a_off: gdn.splits[2],
                            use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                            eps: tc.rms_norm_eps,
                        },
                    )?;
                    *conv_active = nxt_c;
                    *rec_active = nxt_r;
                    encode_qmv_or_qmm(
                        batch,
                        &self.pipes.quant,
                        attn_gated_v,
                        gdn.out_proj.as_view(),
                        block_out_v,
                        s,
                    )?;
                }
                (MetalMixer::Qsa(qsa), qcache) => {
                    encode_qsa_block(batch, &self.pipes, tc, qsa, qcache, scratch, s)?;
                }
                _ => {
                    return Err(MetalModelError::InvalidInput(
                        "mismatched layer mixer and cache slot".to_owned(),
                    ));
                }
            }

            // MLP Hyper-Connection (fusing attention's deferred inject into norm!)
            let mlp_inj = if pending_inj.offset() == inj_a_v.offset() {
                inj_b_v
            } else {
                inj_a_v
            };
            encode_hc_block(
                batch,
                &self.pipes,
                &layer.mlp_hc,
                h_view,
                Some((block_out_v, pending_inj)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                mlp_inj,
                norm_p,
                lr,
            )?;
            pending_inj = mlp_inj;
            has_pending = true;

            // End-to-End Fused 256-Expert MoE + Shared Expert -> block_out[S, D]
            encode_moe_block(batch, &self.pipes, tc, &layer.mlp, scratch, s)?;
        }
        cache.processed_tokens += s;

        // 3. Final Hyper-Connection Mixer + Optional 4-Stream Hidden Capture + 6-bit lm_head
        let pending_for_final = if save_h_out.is_some() && last_only && s > 1 {
            encode_hc_inject_add(
                batch,
                &self.pipes,
                h_view,
                block_out_v,
                pending_inj,
                HcMixParams {
                    s,
                    hc,
                    d,
                    lowrank: lr,
                    down_dim: lr + hc,
                    emit_inject: 0,
                },
            )?;
            false
        } else {
            true
        };

        let (proj_s, h_tail, bo_tail, inj_tail) = if last_only && s > 1 {
            let last = (s - 1) as usize;
            (
                1_u32,
                h_view.subslice(last * (hc * d) as usize * 2, (hc * d) as usize * 2)?,
                block_out_v.subslice(last * d as usize * 2, d as usize * 2)?,
                pending_inj.subslice(last * hc as usize * 2, hc as usize * 2)?,
            )
        } else {
            (s, h_view, block_out_v, pending_inj)
        };

        encode_hc_block(
            batch,
            &self.pipes,
            &self.final_hc,
            h_tail,
            if pending_for_final {
                Some((bo_tail, inj_tail))
            } else {
                None
            },
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            HcNormParams {
                s: proj_s,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;

        if let Some(h_dst) = save_h_out {
            encode_copy_bf16_slice(batch, &self.pipes, h_view, h_dst, 0, 0, s * hc * d)?;
        }

        encode_qmv_or_qmm(
            batch,
            &self.pipes.quant,
            mixed_v,
            self.lm_head.as_view(),
            logits_v,
            proj_s,
        )?;

        // 4. GPU Sampling (Fast BF16 Argmax, or Penalties/Grammar Mask + GPU Top-P)
        let active_v = self.active_vocab();
        let c2o = self.vocab_c2o();
        let need_f32_preproc = grammar_mask.is_some()
            || (sampling.has_penalties() && penalty_bufs.is_some_and(|(_, _, n)| n > 0));
        if need_f32_preproc {
            let logits_f32_v = a.view(scratch.logits_f32)?;
            let (mask_v, has_mask, mask_words) = match grammar_mask {
                Some((mv, mw)) => (mv, true, mw),
                None => (logits_v, false, 0),
            };
            encode_logits_bf16_to_f32_mask_mapped(
                batch,
                &self.pipes,
                logits_v,
                mask_v,
                logits_f32_v,
                c2o,
                proj_s,
                active_v,
                has_mask,
                mask_words,
            )?;
            if let Some((ids_v, cnts_v, unique_n)) = penalty_bufs
                && unique_n > 0
                && sampling.has_penalties()
            {
                encode_logits_apply_penalties(
                    batch,
                    &self.pipes,
                    logits_f32_v,
                    ids_v,
                    cnts_v,
                    proj_s,
                    active_v,
                    unique_n,
                    sampling.repetition_penalty,
                    sampling.presence_penalty,
                    sampling.frequency_penalty,
                )?;
            }
            let prob_dst = out_probs.unwrap_or(a.view(scratch.moe_top_w)?);
            encode_sample_top_p_mapped(
                batch,
                &self.pipes,
                logits_f32_v,
                out_tok_ids,
                prob_dst,
                c2o,
                sampling.to_gpu_params_full(proj_s, active_v, tc.vocab_size, true, step_seed),
            )?;
        } else if sampling.is_greedy() {
            encode_argmax_bf16_mapped(
                batch,
                &self.pipes,
                logits_v,
                out_tok_ids,
                c2o,
                proj_s,
                active_v,
            )?;
        } else {
            let prob_dst = out_probs.unwrap_or(a.view(scratch.moe_top_w)?);
            encode_sample_top_p_mapped(
                batch,
                &self.pipes,
                logits_v,
                out_tok_ids,
                prob_dst,
                c2o,
                sampling.to_gpu_params_full(proj_s, active_v, tc.vocab_size, false, step_seed),
            )?;
        }
        Ok(())
    }

    /// Runs greedy decoding with chunked prompt prefill and **true double-buffered asynchronous
    /// Metal 4 command buffers**: `step t+1` is encoded and committed to the M5 GPU (reading
    /// `tok_slot[t % 2]` directly on GPU) *before* waiting on `step t`!
    ///
    /// # Errors
    ///
    /// Propagates Metal runtime or invalid-input errors.
    pub fn generate_greedy(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
    ) -> Result<MetalGenReport> {
        if prompt_ids.is_empty() {
            return Err(MetalModelError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }

        let max_ctx = u32::try_from(prompt_ids.len() + max_new_tokens + 16).unwrap_or(4096);
        let mut cache = self.new_cache(max_ctx)?;

        let prefill_start = Instant::now();
        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();

        // Ping-pong GPU-resident scalar token buffers for zero-copy double-buffered decode.
        let tok_slots = [
            self.ctx.alloc_buffer(4, StorageMode::Shared)?,
            self.ctx.alloc_buffer(4, StorageMode::Shared)?,
        ];

        const PREFILL_CHUNK: usize = 512;
        let prefill_scratch =
            self.new_scratch(u32::try_from(prompt_i32.len().clamp(1, PREFILL_CHUNK)).unwrap_or(1))?;
        for chunk in prompt_i32.chunks(PREFILL_CHUNK) {
            let ids_buf = self.ctx.buffer_from_slice(chunk)?;
            let mut batch = self.ctx.begin_batch()?;
            self.encode_forward_and_argmax(
                &mut batch,
                ids_buf.view(),
                u32::try_from(chunk.len()).unwrap_or(1),
                &mut cache,
                &prefill_scratch,
                tok_slots[0].view(),
                true,
            )?;
            batch.commit_and_wait()?;
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(MetalGenReport {
                token_ids: generated,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }

        let first_tok = tok_slots[0].to_vec::<u32>()?[0];
        generated.push(first_tok);
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            return Ok(MetalGenReport {
                token_ids: generated,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }

        // Static S=1 decode arena (~6 MB Private SRAM/SLC-resident, ZERO allocations in loop!).
        let decode_scratch = self.new_scratch(1)?;
        let decode_start = Instant::now();
        let mut encode_secs_sum = 0.0_f64;
        let mut encode_steps = 0_usize;

        // Kick off step 1 asynchronously reading `tok_slots[0]` -> writing `tok_slots[1]`.
        let t_enc0 = Instant::now();
        let mut b1 = self.ctx.begin_batch()?;
        self.encode_forward_and_argmax(
            &mut b1,
            tok_slots[0].view(),
            1,
            &mut cache,
            &decode_scratch,
            tok_slots[1].view(),
            true,
        )?;
        let mut inflight = Some(b1.commit_async());
        encode_secs_sum += t_enc0.elapsed().as_secs_f64();
        encode_steps += 1;
        let mut cur_out_slot = 1_usize;

        for step in 1..max_new_tokens {
            let has_next = step + 1 < max_new_tokens;
            let next_out_slot = 1 - cur_out_slot;
            let next_inflight = if has_next {
                let t_enc = Instant::now();
                let mut bn = self.ctx.begin_batch()?;
                self.encode_forward_and_argmax(
                    &mut bn,
                    tok_slots[cur_out_slot].view(),
                    1,
                    &mut cache,
                    &decode_scratch,
                    tok_slots[next_out_slot].view(),
                    true,
                )?;
                let h = bn.commit_async();
                encode_secs_sum += t_enc.elapsed().as_secs_f64();
                encode_steps += 1;
                Some(h)
            } else {
                None
            };

            if let Some(h) = inflight.take() {
                h.wait()?;
            }
            let emitted = tok_slots[cur_out_slot].to_vec::<u32>()?[0];
            generated.push(emitted);
            if eos_ids.contains(&emitted) {
                if let Some(h) = next_inflight {
                    let _ = h.wait();
                }
                break;
            }
            inflight = next_inflight;
            cur_out_slot = next_out_slot;
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        #[allow(clippy::cast_precision_loss)]
        let mean_encode_us = if encode_steps > 0 {
            (encode_secs_sum * 1e6) / (encode_steps as f64)
        } else {
            0.0
        };

        Ok(MetalGenReport {
            token_ids: generated,
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs,
            mean_encode_us,
        })
    }

    /// Runs **Single-CommandBuffer Native Metal 4 Lightning MTP Speculative Decoding**
    /// (`clade:DES-398` Phase M3):
    /// - Encodes ALL `K` draft steps + `M = K + 1` 40-layer main-model verify + sampling in **ONE
    ///   SINGLE `MTLCommandBuffer`** (zero CPU sync between draft steps or between draft &
    ///   verify!).
    /// - Zero-cost 6-gram Prompt Lookup hybrid drafter in greedy mode (0.00 ms drafting on code
    ///   refactoring & repetition!).
    /// - `0.00 ms` commit on full accept (`accepted == K`) and `~0.35 ms` GPU-only partial replay
    ///   on partial accept (`accepted < K`) — zero re-forward!
    /// - Supports both greedy (`temperature == 0`) AND stochastic (`temperature > 0`, Top-P/Min-P/
    ///   Top-K/Penalties) via exact lossless Leviathan rejection sampling!
    ///
    /// # Errors
    ///
    /// Propagates Metal runtime or invalid-input errors.
    pub fn generate_mtp(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        draft_depth: usize,
        sampling: MetalSamplingConfig,
    ) -> Result<MetalMtpReport> {
        let max_ctx = u32::try_from(prompt_ids.len() + max_new_tokens + 64).unwrap_or(8192);
        let mut cache = self.new_cache(max_ctx)?;
        let mut tokens = Vec::with_capacity(max_new_tokens);
        self.generate_streaming_with_cache(
            &mut cache,
            prompt_ids,
            max_new_tokens,
            eos_ids,
            draft_depth,
            sampling,
            None,
            |tok| {
                tokens.push(tok);
                ControlFlow::Continue(())
            },
        )
        .map(|mut rep| {
            rep.token_ids = tokens;
            rep
        })
    }

    /// Full streaming generation engine over a reusable [`MetalModelCache`] (powers both
    /// `generate_mtp` and Phase M4 `apps/server` SSE / `/v1/state/*` / `PrefixCache` /
    /// `llguidance` structured output!).
    ///
    /// When `cache.processed_tokens == 0`, prefills `prompt_ids`; when continuing an existing
    /// cached session, prefills only the suffix `prompt_ids` tokens.
    ///
    /// # Errors
    ///
    /// Propagates Metal runtime or invalid-input errors.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_cache<F>(
        &self,
        cache: &mut MetalModelCache,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        draft_depth: usize,
        sampling: MetalSamplingConfig,
        mut grammar_mask_fn: Option<&mut dyn FnMut(Option<u32>) -> Option<Vec<u32>>>,
        mut on_token: F,
    ) -> Result<MetalMtpReport>
    where
        F: FnMut(u32) -> ControlFlow<()>,
    {
        if prompt_ids.is_empty() {
            return Err(MetalModelError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }

        let tc = &self.config.text_config;
        let hc_d = tc.hc_count * tc.hidden_size;
        let use_mtp = self.mtp.is_some()
            && draft_depth > 0
            && grammar_mask_fn.is_none()
            && !sampling.has_penalties();
        let k_depth = draft_depth.clamp(1, 4);
        let m_verify = u32::try_from(k_depth + 1).unwrap_or(3);

        if use_mtp && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(MetalModelCache::new_qsa_layer(
                &self.ctx,
                tc,
                cache.max_ctx,
            )?);
        }

        // Track history frequencies for repetition/presence/frequency penalties if enabled.
        let mut freq_map: HashMap<u32, u32> = HashMap::new();
        if sampling.has_penalties() {
            for &id in prompt_ids {
                *freq_map.entry(id).or_insert(0) += 1;
            }
        }
        let mut rng_counter: u64 = sampling
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);
        let mut next_seed = || -> u32 {
            rng_counter = rng_counter
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng_counter >> 32) as u32
        };

        let prefill_start = Instant::now();
        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();

        const PREFILL_CHUNK: usize = 512;
        let prefill_max_s = u32::try_from(prompt_i32.len().clamp(1, PREFILL_CHUNK)).unwrap_or(1);
        let prefill_scratch = self.new_scratch_for_ctx(prefill_max_s, cache.max_ctx)?;
        let tok_out_buf = self
            .ctx
            .alloc_buffer(4 * (m_verify as usize).max(2), StorageMode::Shared)?;
        let prob_out_buf = self
            .ctx
            .alloc_buffer(4 * (m_verify as usize).max(2), StorageMode::Shared)?;

        let prefill_h_buf = if use_mtp {
            Some(self.ctx.alloc_buffer(
                (prefill_max_s as usize) * (hc_d as usize) * 2,
                StorageMode::Private,
            )?)
        } else {
            None
        };
        let prev_chunk_last_h = if use_mtp {
            Some(
                cache.last_h.take().unwrap_or(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?,
                ),
            )
        } else {
            None
        };
        let mut had_prev_chunk_h = cache.processed_tokens > 0;

        let total_chunks = prompt_i32.chunks(PREFILL_CHUNK).len();
        for (ci, chunk) in prompt_i32.chunks(PREFILL_CHUNK).enumerate() {
            let is_last_chunk = ci + 1 == total_chunks;
            let cs = u32::try_from(chunk.len()).unwrap_or(1);
            let ids_buf = self.ctx.buffer_from_slice(chunk)?;

            let gmask_buf = if is_last_chunk {
                grammar_mask_fn
                    .as_mut()
                    .and_then(|f| f(None))
                    .map(|words| {
                        let n = u32::try_from(words.len()).unwrap_or(0);
                        self.ctx.buffer_from_slice(&words).map(|b| (b, n))
                    })
                    .transpose()?
            } else {
                None
            };
            let pen_bufs = if is_last_chunk && sampling.has_penalties() {
                self.build_penalty_bufs(&freq_map)?
            } else {
                None
            };

            let mut batch = self.ctx.begin_batch()?;
            self.encode_forward_core(
                &mut batch,
                ids_buf.view(),
                cs,
                cache,
                &prefill_scratch,
                None,
                prefill_h_buf.as_ref().map(MetalBuffer::view),
                tok_out_buf.view(),
                Some(prob_out_buf.view()),
                if is_last_chunk {
                    sampling
                } else {
                    MetalSamplingConfig::default()
                },
                next_seed(),
                pen_bufs
                    .as_ref()
                    .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                true,
            )?;

            // Prime the 1-layer MTP QSA cache on this prompt chunk!
            if let (Some(mtp), Some(mtp_c), Some(ph), Some(prev_h)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h_buf.as_ref(),
                prev_chunk_last_h.as_ref(),
            ) {
                // If we already have a boundary hidden state from an earlier chunk, pair it with
                // `chunk[0]`.
                if had_prev_chunk_h {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        prev_h.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &prefill_scratch,
                        None,
                        None,
                    )?;
                }
                if cs > 1 {
                    let h_prefix = ph.slice(0, ((cs - 1) as usize) * (hc_d as usize) * 2)?;
                    let ids_shift = ids_buf.slice(4, ((cs - 1) as usize) * 4)?;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_prefix,
                        ids_shift,
                        cs - 1,
                        mtp_c,
                        &prefill_scratch,
                        None,
                        None,
                    )?;
                }
                // Save last row of `ph` as `prev_chunk_last_h` for next chunk or MTP cycle 0!
                encode_copy_bf16_slice(
                    &mut batch,
                    &self.pipes,
                    ph.view(),
                    prev_h.view(),
                    (cs - 1) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev_chunk_h = true;
            }
            batch.commit_and_wait()?;
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        if max_new_tokens == 0 {
            cache.last_h = prev_chunk_last_h;
            return Ok(MetalMtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }

        let first_tok = tok_out_buf.to_vec::<u32>()?[0];
        if sampling.has_penalties() {
            *freq_map.entry(first_tok).or_insert(0) += 1;
        }
        if let ControlFlow::Break(()) = on_token(first_tok) {
            cache.last_h = prev_chunk_last_h;
            return Ok(MetalMtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            cache.last_h = prev_chunk_last_h;
            return Ok(MetalMtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }

        let decode_start = Instant::now();
        let mut emitted_count = 1_usize;
        let mut encode_secs_sum = 0.0_f64;
        let mut encode_steps = 0_usize;

        // -------------------------------------------------------------------
        // PATH A: Single-Token Decode (no MTP, or active grammar/penalties)
        // -------------------------------------------------------------------
        if !use_mtp {
            let decode_scratch = self.new_scratch_for_ctx(1, cache.max_ctx)?;
            let mut last_tok = first_tok;
            let tok_slots = [
                self.ctx
                    .buffer_from_slice(&[i32::try_from(first_tok).unwrap_or(0)])?,
                self.ctx.alloc_buffer(4, StorageMode::Shared)?,
            ];
            let can_double_buf = grammar_mask_fn.is_none() && !sampling.has_penalties();

            if can_double_buf {
                let t_e0 = Instant::now();
                let mut b1 = self.ctx.begin_batch()?;
                self.encode_forward_core(
                    &mut b1,
                    tok_slots[0].view(),
                    1,
                    cache,
                    &decode_scratch,
                    None,
                    None,
                    tok_slots[1].view(),
                    None,
                    sampling,
                    next_seed(),
                    None,
                    None,
                    true,
                )?;
                let mut inflight = Some(b1.commit_async());
                encode_secs_sum += t_e0.elapsed().as_secs_f64();
                encode_steps += 1;
                let mut cur_out = 1_usize;

                while emitted_count < max_new_tokens {
                    let has_next = emitted_count + 1 < max_new_tokens;
                    let next_out = 1 - cur_out;
                    let next_h = if has_next {
                        let t_e = Instant::now();
                        let mut bn = self.ctx.begin_batch()?;
                        self.encode_forward_core(
                            &mut bn,
                            tok_slots[cur_out].view(),
                            1,
                            cache,
                            &decode_scratch,
                            None,
                            None,
                            tok_slots[next_out].view(),
                            None,
                            sampling,
                            next_seed(),
                            None,
                            None,
                            true,
                        )?;
                        let h = bn.commit_async();
                        encode_secs_sum += t_e.elapsed().as_secs_f64();
                        encode_steps += 1;
                        Some(h)
                    } else {
                        None
                    };

                    if let Some(h) = inflight.take() {
                        h.wait()?;
                    }
                    let tok = tok_slots[cur_out].to_vec::<u32>()?[0];
                    emitted_count += 1;
                    let stop =
                        matches!(on_token(tok), ControlFlow::Break(())) || eos_ids.contains(&tok);
                    if stop {
                        if let Some(h) = next_h {
                            let _ = h.wait();
                        }
                        break;
                    }
                    inflight = next_h;
                    cur_out = next_out;
                }
            } else {
                while emitted_count < max_new_tokens {
                    let gmask_buf = grammar_mask_fn
                        .as_mut()
                        .and_then(|f| f(Some(last_tok)))
                        .map(|words| {
                            let n = u32::try_from(words.len()).unwrap_or(0);
                            self.ctx.buffer_from_slice(&words).map(|b| (b, n))
                        })
                        .transpose()?;
                    let pen_bufs = if sampling.has_penalties() {
                        self.build_penalty_bufs(&freq_map)?
                    } else {
                        None
                    };
                    let in_buf = self
                        .ctx
                        .buffer_from_slice(&[i32::try_from(last_tok).unwrap_or(0)])?;
                    let t_e = Instant::now();
                    let mut b = self.ctx.begin_batch()?;
                    self.encode_forward_core(
                        &mut b,
                        in_buf.view(),
                        1,
                        cache,
                        &decode_scratch,
                        None,
                        None,
                        tok_out_buf.view(),
                        None,
                        sampling,
                        next_seed(),
                        pen_bufs
                            .as_ref()
                            .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                        gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                        true,
                    )?;
                    let h = b.commit_async();
                    encode_secs_sum += t_e.elapsed().as_secs_f64();
                    encode_steps += 1;
                    h.wait()?;

                    let tok = tok_out_buf.to_vec::<u32>()?[0];
                    if sampling.has_penalties() {
                        *freq_map.entry(tok).or_insert(0) += 1;
                    }
                    last_tok = tok;
                    emitted_count += 1;
                    if matches!(on_token(tok), ControlFlow::Break(())) || eos_ids.contains(&tok) {
                        break;
                    }
                }
            }

            let decode_secs = decode_start.elapsed().as_secs_f64();
            #[allow(clippy::cast_precision_loss)]
            let mean_encode_us = if encode_steps > 0 {
                (encode_secs_sum * 1e6) / (encode_steps as f64)
            } else {
                0.0
            };
            cache.last_h = prev_chunk_last_h;
            return Ok(MetalMtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us,
            });
        }

        // -------------------------------------------------------------------
        // PATH B: Single-CommandBuffer Native Metal 4 Lightning MTP (K = draft_depth)
        // -------------------------------------------------------------------
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            MetalModelError::InvalidInput("MTP requested without loaded MTP head".to_owned())
        })?;
        let verify_scratch = self.new_scratch_for_ctx(m_verify, cache.max_ctx)?;
        let verify_trace = self.new_verify_trace(m_verify)?;

        // Reusable GPU buffers for single-CommandBuffer `K` draft + `K + 1` verify!
        let verify_ids_buf = self
            .ctx
            .alloc_buffer((m_verify as usize) * 4, StorageMode::Shared)?;
        let draft_tok_bufs: Vec<MetalBuffer> = (0..k_depth)
            .map(|_| self.ctx.alloc_buffer(4, StorageMode::Shared))
            .collect::<qwen4_rs_metal_runtime::Result<Vec<_>>>()?;
        let draft_prob_bufs: Vec<MetalBuffer> = (0..k_depth)
            .map(|_| self.ctx.alloc_buffer(4, StorageMode::Shared))
            .collect::<qwen4_rs_metal_runtime::Result<Vec<_>>>()?;
        let target_draft_probs_buf = self.ctx.alloc_buffer(k_depth * 4, StorageMode::Shared)?;
        let mtp_chain_h = [
            self.ctx
                .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?,
            self.ctx
                .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?,
        ];
        // Saved true main-model 4-stream hidden states `[m_verify, hc_d]` from the previous verify!
        let saved_verify_h = self.ctx.alloc_buffer(
            (m_verify as usize) * (hc_d as usize) * 2,
            StorageMode::Private,
        )?;
        // Copy initial `prev_chunk_last_h` into `saved_verify_h[0]` so cycle 0 syncs `(h_{P-1},
        // first_tok)`!
        if let Some(ref lh) = prev_chunk_last_h {
            let mut b0 = self.ctx.begin_batch()?;
            encode_copy_bf16_slice(
                &mut b0,
                &self.pipes,
                lh.view(),
                saved_verify_h.view(),
                0,
                0,
                hc_d,
            )?;
            b0.commit_and_wait()?;
        }

        let mut pending_sync_toks: Vec<i32> = vec![i32::try_from(first_tok).unwrap_or(0)];
        let mut last_committed_tok = first_tok;
        let mut lookup = if sampling.is_greedy() {
            let mut pl = PromptLookupDrafter::new(prompt_ids);
            pl.extend(&[first_tok]);
            Some(pl)
        } else {
            None
        };

        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        let mut verify_cycles = 0_usize;
        let mut prompt_lookup_cycles = 0_usize;
        let mut mtp_synced_offset: u32 = match cache.mtp_layer.as_ref() {
            Some(MetalLayerCache::Qsa { offset, .. }) => *offset,
            _ => 0,
        };

        while emitted_count < max_new_tokens {
            let rem = max_new_tokens - emitted_count;
            let cur_k = k_depth.min(rem.saturating_sub(1));
            if cur_k == 0 {
                // Only 1 token left to emit — run a clean S=1 step!
                let in_b = self
                    .ctx
                    .buffer_from_slice(&[i32::try_from(last_committed_tok).unwrap_or(0)])?;
                let mut b = self.ctx.begin_batch()?;
                self.encode_forward_core(
                    &mut b,
                    in_b.view(),
                    1,
                    cache,
                    &verify_scratch,
                    None,
                    None,
                    tok_out_buf.view(),
                    None,
                    sampling,
                    next_seed(),
                    None,
                    None,
                    true,
                )?;
                b.commit_and_wait()?;
                let tok = tok_out_buf.to_vec::<u32>()?[0];
                let _ = on_token(tok);
                break;
            }
            let cur_m = u32::try_from(cur_k + 1).unwrap_or(3);

            // Snapshot pre-verify QSA offsets and DeltaNet ping-pong indices (O(1) CPU metadata!).
            let prev_qsa_offsets: Vec<u32> = cache
                .layers
                .iter()
                .map(|l| match l {
                    MetalLayerCache::Qsa { offset, .. } => *offset,
                    MetalLayerCache::DeltaNet { .. } => 0,
                })
                .collect();
            let prev_processed = cache.processed_tokens;

            // Check 6-gram Prompt Lookup in greedy mode (0.00 ms GPU draft!).
            let lookup_draft = lookup.as_ref().and_then(|pl| pl.try_draft(cur_k));

            let t_enc = Instant::now();
            let mut batch = self.ctx.begin_batch()?;

            let sync_len = u32::try_from(pending_sync_toks.len()).unwrap_or(1);
            let pending_toks_buf = self.ctx.buffer_from_slice(&pending_sync_toks)?;
            let last_tok_buf = self.ctx.buffer_from_slice(&[last_committed_tok])?;
            let mut _lookup_ids_keepalive: Option<MetalBuffer> = None;

            if let Some(ref pl_toks) = lookup_draft {
                // Prompt Lookup HIT! Pack `[last_tok, d_0, ..., d_{K-1}]` on host -> ZERO GPU
                // draft!
                let mut v_ids = Vec::with_capacity(cur_k + 1);
                v_ids.push(i32::try_from(last_committed_tok).unwrap_or(0));
                for &d_tok in pl_toks {
                    v_ids.push(i32::try_from(d_tok).unwrap_or(0));
                }
                let v_ids_host = self.ctx.buffer_from_slice(&v_ids)?;

                if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                    let h_slice =
                        saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_slice,
                        pending_toks_buf.view(),
                        sync_len,
                        mtp_c,
                        &verify_scratch,
                        None,
                        None,
                    )?;
                    mtp_synced_offset += sync_len;
                }
                for j in 0..=cur_k {
                    encode_mtp_pack_token(
                        &mut batch,
                        &self.pipes,
                        v_ids_host.view(),
                        verify_ids_buf.view(),
                        u32::try_from(j).unwrap_or(0),
                        u32::try_from(j).unwrap_or(0),
                    )?;
                }
                _lookup_ids_keepalive = Some(v_ids_host);
                prompt_lookup_cycles += 1;
            } else {
                // Full Native Metal 4 GPU Lightning MTP Drafting (`K` steps inside THIS SAME
                // CommandBatch!)
                encode_mtp_pack_token(
                    &mut batch,
                    &self.pipes,
                    last_tok_buf.view(),
                    verify_ids_buf.view(),
                    0,
                    0,
                )?;
                let mtp_c = cache.mtp_layer.as_mut().ok_or_else(|| {
                    MetalModelError::InvalidInput("missing MTP layer cache".to_owned())
                })?;

                // Draft Step 0: fused sync of `pending_sync_toks` (`1..=K+1` true main-model hidden
                // states!) + draft `d_0` -> `mtp_chain_h[0]` + `draft_tok_bufs[0]`!
                let h_slice = saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                mtp.encode_step(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    h_slice,
                    pending_toks_buf.view(),
                    sync_len,
                    mtp_c,
                    &verify_scratch,
                    Some(mtp_chain_h[0].view()),
                    Some((
                        draft_tok_bufs[0].view(),
                        Some(draft_prob_bufs[0].view()),
                        sampling,
                        next_seed(),
                    )),
                )?;
                mtp_synced_offset += sync_len;
                encode_mtp_pack_token(
                    &mut batch,
                    &self.pipes,
                    draft_tok_bufs[0].view(),
                    verify_ids_buf.view(),
                    0,
                    1,
                )?;

                // Draft Steps `1..cur_k`: chain `mtp_chain_h` + `draft_tok_bufs[j-1]` ->
                // `draft_tok_bufs[j]`!
                for j in 1..cur_k {
                    let prev_h_slot = (j - 1) & 1;
                    let next_h_slot = j & 1;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        mtp_chain_h[prev_h_slot].view(),
                        draft_tok_bufs[j - 1].view(),
                        1,
                        mtp_c,
                        &verify_scratch,
                        Some(mtp_chain_h[next_h_slot].view()),
                        Some((
                            draft_tok_bufs[j].view(),
                            Some(draft_prob_bufs[j].view()),
                            sampling,
                            next_seed(),
                        )),
                    )?;
                    encode_mtp_pack_token(
                        &mut batch,
                        &self.pipes,
                        draft_tok_bufs[j].view(),
                        verify_ids_buf.view(),
                        0,
                        u32::try_from(j + 1).unwrap_or(1),
                    )?;
                }
            }

            // Rewind MTP QSA cache back to `mtp_synced_offset` (keeping ALL true main-model hidden
            // states, discarding only speculative `j >= 1` slots!)
            if let Some(MetalLayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                *offset = mtp_synced_offset;
            }

            // Main-Model 40-Layer Verify (`M = cur_k + 1`) IN THE EXACT SAME COMMAND BUFFER!
            let verify_seed = next_seed();
            self.encode_forward_core(
                &mut batch,
                verify_ids_buf.view(),
                cur_m,
                cache,
                &verify_scratch,
                Some(&verify_trace),
                Some(saved_verify_h.view()),
                tok_out_buf.view(),
                Some(prob_out_buf.view()),
                sampling,
                verify_seed,
                None,
                None,
                false, // verify ALL `cur_m` positions!
            )?;

            // For stochastic sampling (`temperature > 0`), also extract exact `p_target(draft_j)`
            // right inside the SAME command buffer for lossless Leviathan rejection!
            if !sampling.is_greedy() {
                let logits_v = verify_scratch.arena.view(verify_scratch.logits)?;
                let draft_slice_v = verify_ids_buf.slice(4, cur_k * 4)?;
                encode_target_prob_of_token_mapped(
                    &mut batch,
                    &self.pipes,
                    logits_v,
                    draft_slice_v,
                    target_draft_probs_buf.view(),
                    self.vocab_o2c(),
                    sampling.to_gpu_params_full(
                        u32::try_from(cur_k).unwrap_or(2),
                        self.active_vocab(),
                        tc.vocab_size,
                        false,
                        verify_seed,
                    ),
                )?;
            }

            let committed = batch.commit_async();
            encode_secs_sum += t_enc.elapsed().as_secs_f64();
            encode_steps += 1;
            committed.wait()?;

            // Read `cur_m` drafted + verified token IDs (only 12–16 bytes!)
            let verify_ids_vec = verify_ids_buf.to_vec::<i32>()?;
            let target_ids_vec = tok_out_buf.to_vec::<u32>()?;
            let mut accepted = 0_usize;

            if sampling.is_greedy() {
                for j in 0..cur_k {
                    let drafted = u32::try_from(verify_ids_vec[j + 1]).unwrap_or(0);
                    if drafted == target_ids_vec[j] {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
            } else {
                // Exact Leviathan speculative rejection sampling!
                let p_targets = target_draft_probs_buf.to_vec::<f32>()?;
                for j in 0..cur_k {
                    let p_t = p_targets[j];
                    let p_d = draft_prob_bufs[j].to_vec::<f32>()?[0].max(1e-12);
                    let accept_prob = (p_t / p_d).min(1.0);
                    #[allow(clippy::cast_precision_loss)]
                    let u = (next_seed() >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32);
                    if u < accept_prob {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
            }

            total_drafted += cur_k;
            total_accepted += accepted;
            verify_cycles += 1;

            // Emit `accepted` verified draft tokens + 1 bonus/correction token from main model!
            let mut newly_emitted: Vec<u32> = Vec::with_capacity(accepted + 1);
            for j in 0..accepted {
                newly_emitted.push(u32::try_from(verify_ids_vec[j + 1]).unwrap_or(0));
            }
            let bonus_tok = target_ids_vec[accepted];
            newly_emitted.push(bonus_tok);

            let committed_len = u32::try_from(accepted + 1).unwrap_or(1);

            // Commit or O(1) GPU Partial Rollback!
            if accepted < cur_k {
                self.rollback_partial_verify(
                    cache,
                    &verify_trace,
                    &verify_scratch,
                    &prev_qsa_offsets,
                    prev_processed,
                    verify_ids_buf.view(),
                    committed_len,
                )?;
            }

            // Prepare next cycle's MTP sync inputs: `saved_verify_h[0..committed_len]` paired with
            // `newly_emitted`!
            pending_sync_toks.clear();
            for &t in &newly_emitted {
                pending_sync_toks.push(i32::try_from(t).unwrap_or(0));
            }
            last_committed_tok = bonus_tok;
            if let Some(ref mut pl) = lookup {
                pl.extend(&newly_emitted);
            }

            let mut should_stop = false;
            for tok in newly_emitted {
                emitted_count += 1;
                if matches!(on_token(tok), ControlFlow::Break(()))
                    || eos_ids.contains(&tok)
                    || emitted_count >= max_new_tokens
                {
                    should_stop = true;
                    break;
                }
            }
            if should_stop {
                break;
            }
        }

        // Save final `last_h` on `cache` for seamless multi-turn `/v1/state/*` continuation!
        let final_h = self
            .ctx
            .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?;
        let last_row_idx = u32::try_from(pending_sync_toks.len().saturating_sub(1)).unwrap_or(0);
        let mut b_end = self.ctx.begin_batch()?;
        encode_copy_bf16_slice(
            &mut b_end,
            &self.pipes,
            saved_verify_h.view(),
            final_h.view(),
            last_row_idx * hc_d,
            0,
            hc_d,
        )?;
        b_end.commit_and_wait()?;
        cache.last_h = Some(final_h);

        let decode_secs = decode_start.elapsed().as_secs_f64();
        #[allow(clippy::cast_precision_loss)]
        let mean_encode_us = if encode_steps > 0 {
            (encode_secs_sum * 1e6) / (encode_steps as f64)
        } else {
            0.0
        };

        Ok(MetalMtpReport {
            token_ids: Vec::new(),
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs,
            total_drafted,
            total_accepted,
            verify_cycles,
            prompt_lookup_cycles,
            mean_encode_us,
        })
    }

    /// Production streaming generation entry point for `qwen4-rs-server` (Phase M4):
    /// supports dynamic KV capacity growth, mid-prefill prefix-cache checkpoints, cooperative
    /// cancellation (`AtomicBool`), `llguidance` structured-output grammar masking, exact
    /// `cached_generated_ids` state accounting, and single-CommandBuffer Lightning MTP!
    ///
    /// # Errors
    ///
    /// Propagates Metal runtime, invalid-input, or grammar driver errors.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn generate_server_stream<G, F, C>(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut MetalModelCache,
        params: &SamplingParams,
        eos_ids: &[u32],
        mtp_enabled: bool,
        mtp_draft_depth: usize,
        cancel: &AtomicBool,
        checkpoints: &[usize],
        mut on_checkpoint: C,
        mut grammar: Option<&mut G>,
        mut on_token: F,
    ) -> Result<StreamGenerationStats>
    where
        G: MetalGrammarDriver,
        F: FnMut(u32) -> bool,
        C: FnMut(&MetalModelCache, usize),
    {
        if new_prompt_ids.is_empty() {
            return Err(MetalModelError::InvalidInput(
                "new_prompt_ids must be non-empty".to_owned(),
            ));
        }

        let tc = &self.config.text_config;
        let hc_d = tc.hc_count * tc.hidden_size;
        let total_prompt = cached_prefix_tokens + new_prompt_ids.len();
        let max_new_tokens = params.max_tokens;
        let sampling = MetalSamplingConfig::from_sampling_params(params);

        let needed_ctx = u32::try_from(total_prompt + max_new_tokens + 64).unwrap_or(131_072);
        cache.ensure_capacity(&self.ctx, &self.pipes, tc, needed_ctx)?;

        let use_mtp = mtp_enabled
            && self.mtp.is_some()
            && mtp_draft_depth > 0
            && grammar.is_none()
            && !sampling.has_penalties();
        let k_depth = mtp_draft_depth.clamp(1, 4);
        let m_verify = u32::try_from(k_depth + 1).unwrap_or(3);

        if self.mtp.is_some() && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(MetalModelCache::new_qsa_layer(
                &self.ctx,
                tc,
                cache.max_ctx,
            )?);
        }

        let mut freq_map: HashMap<u32, u32> = HashMap::new();
        if sampling.has_penalties() {
            for &id in new_prompt_ids {
                *freq_map.entry(id).or_insert(0) += 1;
            }
        }
        let mut rng_counter: u64 = sampling
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);
        let mut next_seed = || -> u32 {
            rng_counter = rng_counter
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng_counter >> 32) as u32
        };

        let make_stats = |generated_ids: Vec<u32>,
                          cached_generated_ids: Vec<u32>,
                          ttft_secs: f64,
                          decode_secs: f64,
                          finish_reason: FinishReason,
                          mtp_used: bool,
                          mtp_total_drafts: usize,
                          mtp_accepted_drafts: usize,
                          mtp_verify_steps: usize| {
            StreamGenerationStats {
                prompt_tokens: total_prompt,
                cached_prefix_tokens,
                generated_tokens: generated_ids.len(),
                generated_ids,
                cached_generated_ids,
                ttft_secs,
                decode_secs,
                finish_reason,
                mtp_used,
                mtp_total_drafts,
                mtp_accepted_drafts,
                mtp_verify_steps,
            }
        };

        // Split prefill into <= 256-token chunks aligned to any requested `checkpoints`.
        const PREFILL_CHUNK: usize = 512;
        let mut chunk_bounds: Vec<(usize, usize, bool)> = Vec::new();
        let mut sorted_cps: Vec<usize> = checkpoints
            .iter()
            .copied()
            .filter(|&cp| cp > cached_prefix_tokens && cp < total_prompt)
            .collect();
        sorted_cps.sort_unstable();
        sorted_cps.dedup();
        let mut rel_pos = 0_usize;
        for abs_cp in sorted_cps {
            let rel_cp = abs_cp - cached_prefix_tokens;
            while rel_pos < rel_cp {
                let end = (rel_pos + PREFILL_CHUNK).min(rel_cp);
                chunk_bounds.push((rel_pos, end, end == rel_cp));
                rel_pos = end;
            }
        }
        while rel_pos < new_prompt_ids.len() {
            let end = (rel_pos + PREFILL_CHUNK).min(new_prompt_ids.len());
            chunk_bounds.push((rel_pos, end, false));
            rel_pos = end;
        }

        let prefill_start = Instant::now();
        let prompt_i32: Vec<i32> = new_prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let prefill_max_s = u32::try_from(
            chunk_bounds
                .iter()
                .map(|(a, b, _)| b - a)
                .max()
                .unwrap_or(1),
        )
        .unwrap_or(1);
        let prefill_scratch = self.new_scratch_for_ctx(prefill_max_s, cache.max_ctx)?;
        let tok_out_buf = self
            .ctx
            .alloc_buffer(4 * (m_verify as usize).max(2), StorageMode::Shared)?;
        let prob_out_buf = self
            .ctx
            .alloc_buffer(4 * (m_verify as usize).max(2), StorageMode::Shared)?;

        let keep_mtp_synced = self.mtp.is_some();
        let prefill_h_buf = if keep_mtp_synced {
            Some(self.ctx.alloc_buffer(
                (prefill_max_s as usize) * (hc_d as usize) * 2,
                StorageMode::Private,
            )?)
        } else {
            None
        };
        let mut prev_chunk_last_h = if keep_mtp_synced {
            Some(
                cache.last_h.take().unwrap_or(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?,
                ),
            )
        } else {
            None
        };
        let mut had_prev_chunk_h = cache.processed_tokens > 0;

        let mut grammar_stopped_at_zero = false;
        let n_chunks = chunk_bounds.len();
        for (ci, &(start, end, is_cp)) in chunk_bounds.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                cache.last_h = prev_chunk_last_h;
                return Ok(make_stats(
                    Vec::new(),
                    Vec::new(),
                    prefill_start.elapsed().as_secs_f64(),
                    0.0,
                    FinishReason::Cancelled,
                    false,
                    0,
                    0,
                    0,
                ));
            }
            let is_last_chunk = ci + 1 == n_chunks;
            let chunk = &prompt_i32[start..end];
            let cs = u32::try_from(chunk.len()).unwrap_or(1);
            let ids_buf = self.ctx.buffer_from_slice(chunk)?;

            let gmask_buf = if is_last_chunk {
                if let Some(drv) = grammar.as_deref_mut() {
                    match drv.next_mask().map_err(MetalModelError::InvalidInput)? {
                        MetalMaskAction::Unconstrained => None,
                        MetalMaskAction::Bitmask(words) => {
                            let mw = u32::try_from(words.len()).unwrap_or(0);
                            Some((self.ctx.buffer_from_slice(&words)?, mw))
                        }
                        MetalMaskAction::Stop => {
                            grammar_stopped_at_zero = true;
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let pen_bufs = if is_last_chunk && sampling.has_penalties() {
                self.build_penalty_bufs(&freq_map)?
            } else {
                None
            };

            let mut batch = self.ctx.begin_batch()?;
            self.encode_forward_core(
                &mut batch,
                ids_buf.view(),
                cs,
                cache,
                &prefill_scratch,
                None,
                prefill_h_buf.as_ref().map(MetalBuffer::view),
                tok_out_buf.view(),
                Some(prob_out_buf.view()),
                if is_last_chunk {
                    sampling
                } else {
                    MetalSamplingConfig::default()
                },
                next_seed(),
                pen_bufs
                    .as_ref()
                    .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                true,
            )?;

            if let (Some(mtp), Some(mtp_c), Some(ph), Some(prev_h)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h_buf.as_ref(),
                prev_chunk_last_h.as_ref(),
            ) {
                if had_prev_chunk_h {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        prev_h.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &prefill_scratch,
                        None,
                        None,
                    )?;
                }
                if cs > 1 {
                    let h_prefix = ph.slice(0, ((cs - 1) as usize) * (hc_d as usize) * 2)?;
                    let ids_shift = ids_buf.slice(4, ((cs - 1) as usize) * 4)?;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_prefix,
                        ids_shift,
                        cs - 1,
                        mtp_c,
                        &prefill_scratch,
                        None,
                        None,
                    )?;
                }
                encode_copy_bf16_slice(
                    &mut batch,
                    &self.pipes,
                    ph.view(),
                    prev_h.view(),
                    (cs - 1) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev_chunk_h = true;
            }
            batch.commit_and_wait()?;

            if is_cp {
                cache.last_h = prev_chunk_last_h.take();
                on_checkpoint(cache, cached_prefix_tokens + end);
                prev_chunk_last_h = cache.last_h.take();
            }
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        if max_new_tokens == 0 || grammar_stopped_at_zero {
            cache.last_h = prev_chunk_last_h;
            return Ok(make_stats(
                Vec::new(),
                Vec::new(),
                ttft_secs,
                0.0,
                FinishReason::Stop,
                false,
                0,
                0,
                0,
            ));
        }

        let first_tok = tok_out_buf.to_vec::<u32>()?[0];
        if eos_ids.contains(&first_tok) {
            cache.last_h = prev_chunk_last_h;
            return Ok(make_stats(
                Vec::new(),
                Vec::new(),
                ttft_secs,
                0.0,
                FinishReason::Stop,
                false,
                0,
                0,
                0,
            ));
        }

        if let Some(drv) = grammar.as_deref_mut() {
            drv.commit_token(first_tok)
                .map_err(MetalModelError::InvalidInput)?;
        }
        if sampling.has_penalties() {
            *freq_map.entry(first_tok).or_insert(0) += 1;
        }
        let mut generated_ids = Vec::with_capacity(max_new_tokens.min(4096));
        let mut cached_generated_ids = Vec::with_capacity(max_new_tokens.min(4096));
        generated_ids.push(first_tok);

        if !on_token(first_tok) {
            cache.last_h = prev_chunk_last_h;
            let reason = if cancel.load(Ordering::Relaxed) {
                FinishReason::Cancelled
            } else {
                FinishReason::Stop
            };
            return Ok(make_stats(
                generated_ids,
                cached_generated_ids,
                ttft_secs,
                0.0,
                reason,
                false,
                0,
                0,
                0,
            ));
        }
        if max_new_tokens == 1 {
            cache.last_h = prev_chunk_last_h;
            return Ok(make_stats(
                generated_ids,
                cached_generated_ids,
                ttft_secs,
                0.0,
                FinishReason::Length,
                false,
                0,
                0,
                0,
            ));
        }

        let decode_start = Instant::now();

        // -------------------------------------------------------------------
        // PATH A: Single-Token Decode (no MTP, active grammar, or penalties)
        // -------------------------------------------------------------------
        if !use_mtp {
            let decode_scratch = self.new_scratch_for_ctx(1, cache.max_ctx)?;
            let mut last_tok = first_tok;
            let mut finish_reason = FinishReason::Length;

            while generated_ids.len() < max_new_tokens {
                if cancel.load(Ordering::Relaxed) {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                let gmask_buf = if let Some(drv) = grammar.as_deref_mut() {
                    match drv.next_mask().map_err(MetalModelError::InvalidInput)? {
                        MetalMaskAction::Unconstrained => None,
                        MetalMaskAction::Bitmask(words) => {
                            let mw = u32::try_from(words.len()).unwrap_or(0);
                            Some((self.ctx.buffer_from_slice(&words)?, mw))
                        }
                        MetalMaskAction::Stop => {
                            finish_reason = FinishReason::Stop;
                            break;
                        }
                    }
                } else {
                    None
                };
                let pen_bufs = if sampling.has_penalties() {
                    self.build_penalty_bufs(&freq_map)?
                } else {
                    None
                };
                let in_buf = self
                    .ctx
                    .buffer_from_slice(&[i32::try_from(last_tok).unwrap_or(0)])?;
                let mut b = self.ctx.begin_batch()?;
                self.encode_forward_core(
                    &mut b,
                    in_buf.view(),
                    1,
                    cache,
                    &decode_scratch,
                    None,
                    prev_chunk_last_h.as_ref().map(MetalBuffer::view),
                    tok_out_buf.view(),
                    None,
                    sampling,
                    next_seed(),
                    pen_bufs
                        .as_ref()
                        .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                    gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                    true,
                )?;
                if let (Some(mtp), Some(mtp_c), Some(prev_h)) = (
                    self.mtp.as_ref(),
                    cache.mtp_layer.as_mut(),
                    prev_chunk_last_h.as_ref(),
                ) {
                    mtp.encode_step(
                        &mut b,
                        &self.pipes,
                        tc,
                        &self.embed,
                        prev_h.view(),
                        in_buf.view(),
                        1,
                        mtp_c,
                        &decode_scratch,
                        None,
                        None,
                    )?;
                }
                b.commit_and_wait()?;
                cached_generated_ids.push(last_tok);

                let tok = tok_out_buf.to_vec::<u32>()?[0];
                if eos_ids.contains(&tok) {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                if let Some(drv) = grammar.as_deref_mut() {
                    drv.commit_token(tok)
                        .map_err(MetalModelError::InvalidInput)?;
                }
                if sampling.has_penalties() {
                    *freq_map.entry(tok).or_insert(0) += 1;
                }
                generated_ids.push(tok);
                last_tok = tok;
                if !on_token(tok) {
                    finish_reason = if cancel.load(Ordering::Relaxed) {
                        FinishReason::Cancelled
                    } else {
                        FinishReason::Stop
                    };
                    break;
                }
            }

            cache.last_h = prev_chunk_last_h;
            return Ok(make_stats(
                generated_ids,
                cached_generated_ids,
                ttft_secs,
                decode_start.elapsed().as_secs_f64(),
                finish_reason,
                false,
                0,
                0,
                0,
            ));
        }

        // -------------------------------------------------------------------
        // PATH B: Single-CommandBuffer Native Metal 4 Lightning MTP (K = draft_depth)
        // -------------------------------------------------------------------
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            MetalModelError::InvalidInput("MTP requested without loaded MTP head".to_owned())
        })?;
        let verify_scratch = self.new_scratch_for_ctx(m_verify, cache.max_ctx)?;
        let verify_trace = self.new_verify_trace(m_verify)?;

        let verify_ids_buf = self
            .ctx
            .alloc_buffer((m_verify as usize) * 4, StorageMode::Shared)?;
        let draft_tok_bufs: Vec<MetalBuffer> = (0..k_depth)
            .map(|_| self.ctx.alloc_buffer(4, StorageMode::Shared))
            .collect::<qwen4_rs_metal_runtime::Result<Vec<_>>>()?;
        let draft_prob_bufs: Vec<MetalBuffer> = (0..k_depth)
            .map(|_| self.ctx.alloc_buffer(4, StorageMode::Shared))
            .collect::<qwen4_rs_metal_runtime::Result<Vec<_>>>()?;
        let target_draft_probs_buf = self.ctx.alloc_buffer(k_depth * 4, StorageMode::Shared)?;
        let mtp_chain_h = [
            self.ctx
                .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?,
            self.ctx
                .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?,
        ];
        let saved_verify_h = self.ctx.alloc_buffer(
            (m_verify as usize) * (hc_d as usize) * 2,
            StorageMode::Private,
        )?;
        if let Some(ref lh) = prev_chunk_last_h {
            let mut b0 = self.ctx.begin_batch()?;
            encode_copy_bf16_slice(
                &mut b0,
                &self.pipes,
                lh.view(),
                saved_verify_h.view(),
                0,
                0,
                hc_d,
            )?;
            b0.commit_and_wait()?;
        }

        let mut pending_sync_toks: Vec<i32> = vec![i32::try_from(first_tok).unwrap_or(0)];
        let mut last_committed_tok = first_tok;
        let mut lookup = if sampling.is_greedy() {
            let mut pl = PromptLookupDrafter::new(new_prompt_ids);
            pl.extend(&[first_tok]);
            Some(pl)
        } else {
            None
        };

        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        let mut verify_cycles = 0_usize;
        let mut mtp_synced_offset: u32 = match cache.mtp_layer.as_ref() {
            Some(MetalLayerCache::Qsa { offset, .. }) => *offset,
            _ => 0,
        };
        let mut last_saved_h_row: u32 = 0;
        let mut finish_reason = FinishReason::Length;

        while generated_ids.len() < max_new_tokens {
            if cancel.load(Ordering::Relaxed) {
                finish_reason = FinishReason::Cancelled;
                break;
            }
            let rem = max_new_tokens - generated_ids.len();
            let cur_k = k_depth.min(rem.saturating_sub(1));
            if cur_k == 0 {
                let in_b = self
                    .ctx
                    .buffer_from_slice(&[i32::try_from(last_committed_tok).unwrap_or(0)])?;
                let mut b = self.ctx.begin_batch()?;
                self.encode_forward_core(
                    &mut b,
                    in_b.view(),
                    1,
                    cache,
                    &verify_scratch,
                    None,
                    Some(saved_verify_h.view()),
                    tok_out_buf.view(),
                    None,
                    sampling,
                    next_seed(),
                    None,
                    None,
                    true,
                )?;
                b.commit_and_wait()?;
                cached_generated_ids.push(last_committed_tok);
                let tok = tok_out_buf.to_vec::<u32>()?[0];
                if eos_ids.contains(&tok) {
                    finish_reason = FinishReason::Stop;
                } else {
                    generated_ids.push(tok);
                    if !on_token(tok) {
                        finish_reason = if cancel.load(Ordering::Relaxed) {
                            FinishReason::Cancelled
                        } else {
                            FinishReason::Stop
                        };
                    }
                }
                pending_sync_toks.clear();
                pending_sync_toks.push(i32::try_from(tok).unwrap_or(0));
                last_saved_h_row = 0;
                break;
            }
            let cur_m = u32::try_from(cur_k + 1).unwrap_or(3);
            let prev_qsa_offsets: Vec<u32> = cache
                .layers
                .iter()
                .map(|l| match l {
                    MetalLayerCache::Qsa { offset, .. } => *offset,
                    MetalLayerCache::DeltaNet { .. } => 0,
                })
                .collect();
            let prev_processed = cache.processed_tokens;

            let lookup_draft = lookup.as_ref().and_then(|pl| pl.try_draft(cur_k));
            let mut batch = self.ctx.begin_batch()?;
            let sync_len = u32::try_from(pending_sync_toks.len()).unwrap_or(1);
            let pending_toks_buf = self.ctx.buffer_from_slice(&pending_sync_toks)?;
            let last_tok_buf = self.ctx.buffer_from_slice(&[last_committed_tok])?;
            let mut _lookup_ids_keepalive: Option<MetalBuffer> = None;

            if let Some(ref pl_toks) = lookup_draft {
                let mut v_ids = Vec::with_capacity(cur_k + 1);
                v_ids.push(i32::try_from(last_committed_tok).unwrap_or(0));
                for &d_tok in pl_toks {
                    v_ids.push(i32::try_from(d_tok).unwrap_or(0));
                }
                let v_ids_host = self.ctx.buffer_from_slice(&v_ids)?;
                if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                    let h_slice =
                        saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_slice,
                        pending_toks_buf.view(),
                        sync_len,
                        mtp_c,
                        &verify_scratch,
                        None,
                        None,
                    )?;
                    mtp_synced_offset += sync_len;
                }
                for j in 0..=cur_k {
                    encode_mtp_pack_token(
                        &mut batch,
                        &self.pipes,
                        v_ids_host.view(),
                        verify_ids_buf.view(),
                        u32::try_from(j).unwrap_or(0),
                        u32::try_from(j).unwrap_or(0),
                    )?;
                }
                _lookup_ids_keepalive = Some(v_ids_host);
            } else {
                encode_mtp_pack_token(
                    &mut batch,
                    &self.pipes,
                    last_tok_buf.view(),
                    verify_ids_buf.view(),
                    0,
                    0,
                )?;
                let mtp_c = cache.mtp_layer.as_mut().ok_or_else(|| {
                    MetalModelError::InvalidInput("missing MTP layer cache".to_owned())
                })?;
                let h_slice = saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                mtp.encode_step(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    h_slice,
                    pending_toks_buf.view(),
                    sync_len,
                    mtp_c,
                    &verify_scratch,
                    Some(mtp_chain_h[0].view()),
                    Some((
                        draft_tok_bufs[0].view(),
                        Some(draft_prob_bufs[0].view()),
                        sampling,
                        next_seed(),
                    )),
                )?;
                mtp_synced_offset += sync_len;
                encode_mtp_pack_token(
                    &mut batch,
                    &self.pipes,
                    draft_tok_bufs[0].view(),
                    verify_ids_buf.view(),
                    0,
                    1,
                )?;
                for j in 1..cur_k {
                    let prev_h_slot = (j - 1) & 1;
                    let next_h_slot = j & 1;
                    mtp.encode_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        mtp_chain_h[prev_h_slot].view(),
                        draft_tok_bufs[j - 1].view(),
                        1,
                        mtp_c,
                        &verify_scratch,
                        Some(mtp_chain_h[next_h_slot].view()),
                        Some((
                            draft_tok_bufs[j].view(),
                            Some(draft_prob_bufs[j].view()),
                            sampling,
                            next_seed(),
                        )),
                    )?;
                    encode_mtp_pack_token(
                        &mut batch,
                        &self.pipes,
                        draft_tok_bufs[j].view(),
                        verify_ids_buf.view(),
                        0,
                        u32::try_from(j + 1).unwrap_or(1),
                    )?;
                }
            }

            if let Some(MetalLayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                *offset = mtp_synced_offset;
            }

            let verify_seed = next_seed();
            self.encode_forward_core(
                &mut batch,
                verify_ids_buf.view(),
                cur_m,
                cache,
                &verify_scratch,
                Some(&verify_trace),
                Some(saved_verify_h.view()),
                tok_out_buf.view(),
                Some(prob_out_buf.view()),
                sampling,
                verify_seed,
                None,
                None,
                false,
            )?;

            if !sampling.is_greedy() {
                let logits_v = verify_scratch.arena.view(verify_scratch.logits)?;
                let draft_slice_v = verify_ids_buf.slice(4, cur_k * 4)?;
                encode_target_prob_of_token_mapped(
                    &mut batch,
                    &self.pipes,
                    logits_v,
                    draft_slice_v,
                    target_draft_probs_buf.view(),
                    self.vocab_o2c(),
                    sampling.to_gpu_params_full(
                        u32::try_from(cur_k).unwrap_or(2),
                        self.active_vocab(),
                        tc.vocab_size,
                        false,
                        verify_seed,
                    ),
                )?;
            }

            batch.commit_and_wait()?;

            let verify_ids_vec = verify_ids_buf.to_vec::<i32>()?;
            let target_ids_vec = tok_out_buf.to_vec::<u32>()?;
            let mut accepted = 0_usize;

            if sampling.is_greedy() {
                for j in 0..cur_k {
                    let drafted = u32::try_from(verify_ids_vec[j + 1]).unwrap_or(0);
                    if drafted == target_ids_vec[j] {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
            } else {
                let p_targets = target_draft_probs_buf.to_vec::<f32>()?;
                for j in 0..cur_k {
                    let p_t = p_targets[j];
                    let p_d = draft_prob_bufs[j].to_vec::<f32>()?[0].max(1e-12);
                    let accept_prob = (p_t / p_d).min(1.0);
                    #[allow(clippy::cast_precision_loss)]
                    let u = (next_seed() >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32);
                    if u < accept_prob {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
            }

            total_drafted += cur_k;
            total_accepted += accepted;
            verify_cycles += 1;

            // Clamp `effective_accepted` BEFORE rollback if an accepted draft hits EOS or
            // max_tokens so we never commit post-EOS tokens into `cache`!
            let mut effective_accepted = accepted;
            let mut hit_eos = false;
            for j in 0..accepted {
                let tok = u32::try_from(verify_ids_vec[j + 1]).unwrap_or(0);
                if eos_ids.contains(&tok) {
                    effective_accepted = j;
                    hit_eos = true;
                    break;
                }
            }
            let bonus_tok = target_ids_vec[effective_accepted];
            if !hit_eos && eos_ids.contains(&bonus_tok) {
                hit_eos = true;
            }

            let committed_len = u32::try_from(effective_accepted + 1).unwrap_or(1);
            last_saved_h_row = committed_len.saturating_sub(1);
            if effective_accepted < cur_k {
                self.rollback_partial_verify(
                    cache,
                    &verify_trace,
                    &verify_scratch,
                    &prev_qsa_offsets,
                    prev_processed,
                    verify_ids_buf.view(),
                    committed_len,
                )?;
            }

            // Record the exact `committed_len` tokens fed into `cache`:
            // `[last_committed_tok, d_0, ..., d_{effective_accepted - 1}]`!
            cached_generated_ids.push(last_committed_tok);
            let mut newly_emitted = Vec::with_capacity(effective_accepted + 1);
            for j in 0..effective_accepted {
                let d_tok = u32::try_from(verify_ids_vec[j + 1]).unwrap_or(0);
                cached_generated_ids.push(d_tok);
                newly_emitted.push(d_tok);
            }
            if !hit_eos {
                newly_emitted.push(bonus_tok);
            }

            pending_sync_toks.clear();
            for &t in &newly_emitted {
                pending_sync_toks.push(i32::try_from(t).unwrap_or(0));
            }
            if !newly_emitted.is_empty() {
                last_committed_tok = *newly_emitted.last().unwrap_or(&bonus_tok);
            }
            if let Some(ref mut pl) = lookup {
                pl.extend(&newly_emitted);
            }

            let mut stop_now = hit_eos;
            for tok in newly_emitted {
                generated_ids.push(tok);
                if !on_token(tok) {
                    finish_reason = if cancel.load(Ordering::Relaxed) {
                        FinishReason::Cancelled
                    } else {
                        FinishReason::Stop
                    };
                    stop_now = true;
                    break;
                }
                if generated_ids.len() >= max_new_tokens {
                    finish_reason = FinishReason::Length;
                    stop_now = true;
                    break;
                }
            }
            if hit_eos && finish_reason == FinishReason::Length {
                finish_reason = FinishReason::Stop;
            }
            if stop_now {
                break;
            }
        }

        let final_h = self
            .ctx
            .alloc_buffer((hc_d as usize) * 2, StorageMode::Private)?;
        let mut b_end = self.ctx.begin_batch()?;
        encode_copy_bf16_slice(
            &mut b_end,
            &self.pipes,
            saved_verify_h.view(),
            final_h.view(),
            last_saved_h_row * hc_d,
            0,
            hc_d,
        )?;
        b_end.commit_and_wait()?;
        cache.last_h = Some(final_h);

        Ok(make_stats(
            generated_ids,
            cached_generated_ids,
            ttft_secs,
            decode_start.elapsed().as_secs_f64(),
            finish_reason,
            true,
            total_drafted,
            total_accepted,
            verify_cycles,
        ))
    }

    /// Executes exact `~0.35 ms` GPU-only rollback after partial speculative acceptance
    /// (`committed_len = accepted + 1 <= K`):
    /// - Trims all 10 QSA KV caches in O(1) (`offset = prev_offset + committed_len`)
    /// - Replays `committed_len` DeltaNet recurrence steps from the untouched pre-verify
    ///   `recurrent_state[prev]` -> `recurrent_state[cur]` across all 30 layers
    /// - Reconstructs all 30 DeltaNet `conv_state`s and Layer-1 PLE `conv_state` + `ngram_tail`!
    #[allow(clippy::too_many_arguments)]
    fn rollback_partial_verify(
        &self,
        cache: &mut MetalModelCache,
        trace: &MetalVerifyTrace,
        scratch: &MetalScratch,
        prev_qsa_offsets: &[u32],
        prev_processed: u32,
        verify_ids: BufferView<'_>,
        committed_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let conv_keep = tc.linear_conv_kernel_dim - 1;
        let hc_d = tc.hc_count * tc.hidden_size;
        let ple_keep = (tc.ple_conv_kernel_size - 1) * u32::try_from(tc.ngram_size).unwrap_or(3);
        let tail_len = u32::try_from(tc.ngram_size.saturating_sub(1)).unwrap_or(2);
        let y_scratch = scratch.arena.view(scratch.gdn_y)?;

        let mut batch = self.ctx.begin_batch()?;
        for (li, (layer, lcache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            match (&layer.mixer, lcache) {
                (MetalMixer::Qsa(_), MetalLayerCache::Qsa { offset, .. }) => {
                    *offset = prev_qsa_offsets[li] + committed_len;
                }
                (
                    MetalMixer::Gdn(gdn),
                    MetalLayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        rec_active,
                        ple_conv_state,
                        ple_ngram_tail,
                        ple_active,
                    },
                ) => {
                    let Some(gtr) = trace.gdn.get(li).and_then(Option::as_ref) else {
                        continue;
                    };
                    // During verify, `active` was flipped to `nxt`; so `1 - active` holds the
                    // untouched pre-verify state! Replay `committed_len` steps from `prev ->
                    // active`.
                    let cur_r = *rec_active;
                    let prev_r = 1 - cur_r;
                    encode_gdn_step_only(
                        &mut batch,
                        &self.pipes,
                        gtr.q.view(),
                        gtr.k.view(),
                        gtr.v.view(),
                        gtr.g.view(),
                        gtr.beta.view(),
                        recurrent_state[prev_r].view(),
                        y_scratch,
                        recurrent_state[cur_r].view(),
                        GdnParams {
                            s: committed_len,
                            hk: tc.linear_num_key_heads,
                            hv: tc.linear_num_value_heads,
                            d: tc.linear_key_head_dim,
                            conv_k: tc.linear_conv_kernel_dim,
                            in_stride: gdn.in_proj.out_dim,
                            z_off: gdn.splits[0],
                            b_off: gdn.splits[1],
                            a_off: gdn.splits[2],
                            use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                            eps: tc.rms_norm_eps,
                        },
                    )?;

                    let cur_c = *conv_active;
                    let prev_c = 1 - cur_c;
                    encode_gdn_conv_rollback(
                        &mut batch,
                        &self.pipes,
                        conv_state[prev_c].view(),
                        gtr.in_proj.view(),
                        conv_state[cur_c].view(),
                        conv_dim,
                        gdn.in_proj.out_dim,
                        conv_keep,
                        committed_len,
                    )?;

                    if let (Some(ple_cs), Some(ple_nt)) = (ple_conv_state, ple_ngram_tail) {
                        let cur_p = *ple_active;
                        let prev_p = 1 - cur_p;
                        encode_ple_rollback(
                            &mut batch,
                            &self.pipes,
                            ple_cs[prev_p].view(),
                            trace.ple_conv_in.view(),
                            ple_cs[cur_p].view(),
                            ple_nt[prev_p].view(),
                            verify_ids,
                            ple_nt[cur_p].view(),
                            hc_d,
                            ple_keep,
                            tail_len,
                            committed_len,
                        )?;
                    }
                }
                _ => {}
            }
        }
        cache.processed_tokens = prev_processed + committed_len;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Profiles one `S = 1` decode step broken down by operator family (ms) to pinpoint any
    /// remaining hardware bottleneck (`clade:DES-398`).
    ///
    /// # Errors
    ///
    /// Propagates Metal runtime errors.
    pub fn profile_decode_breakdown(&self) -> Result<Vec<(&'static str, f64)>> {
        let tc = &self.config.text_config;
        let mut cache = self.new_cache(512)?;
        let scratch = self.new_scratch(1)?;
        let tok = self.ctx.buffer_from_slice(&[42_i32])?;
        let out_tok = self.ctx.alloc_buffer(4, StorageMode::Shared)?;

        // Warm up 5 steps so all weights are resident in GPU page tables.
        for _ in 0..5 {
            let mut b = self.ctx.begin_batch()?;
            self.encode_forward_and_argmax(
                &mut b,
                tok.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )?;
            b.commit_and_wait()?;
        }

        let a = &scratch.arena;
        let h_v = a.view(scratch.h_stream)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let k_v = a.view(scratch.k_buf)?;
        let v_v = a.view(scratch.v_buf)?;
        let g_v = a.view(scratch.g_buf)?;
        let beta_v = a.view(scratch.beta_buf)?;
        let gdn_y_v = a.view(scratch.gdn_y)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let block_out_v = a.view(scratch.block_out)?;
        let moe_logits_v = a.view(scratch.moe_logits)?;
        let moe_idx_v = a.view(scratch.moe_top_idx)?;
        let moe_w_v = a.view(scratch.moe_top_w)?;
        let moe_inter_v = a.view(scratch.moe_inter)?;
        let sh_act_v = a.view(scratch.shared_act)?;
        let sh_out_v = a.view(scratch.shared_out)?;
        let sh_gate_v = a.view(scratch.shared_gate)?;
        let logits_v = a.view(scratch.logits)?;

        let (d, hc, lr) = (tc.hidden_size, tc.hc_count, tc.hc_lowrank_dim);
        let norm_p = HcNormParams {
            s: 1,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let iters = 10_usize;

        let bench = |f: &mut dyn FnMut(&mut CommandBatch) -> Result<()>| -> Result<f64> {
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut b = self.ctx.begin_batch()?;
                f(&mut b)?;
                b.commit_and_wait()?;
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / (iters as f64))
        };

        let ms_hc = bench(&mut |b| {
            for layer in &self.layers {
                encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.attn_hc,
                    h_v,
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
                encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.mlp_hc,
                    h_v,
                    Some((block_out_v, inj_a_v)),
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    inj_a_v,
                    norm_p,
                    lr,
                )?;
            }
            encode_hc_block(
                b,
                &self.pipes,
                &self.final_hc,
                h_v,
                Some((block_out_v, inj_a_v)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                inj_a_v,
                norm_p,
                lr,
            )
        })?;

        let ms_gdn_proj = bench(&mut |b| {
            for layer in &self.layers {
                if let MetalMixer::Gdn(gdn) = &layer.mixer {
                    encode_qmv_or_qmm(
                        b,
                        &self.pipes.quant,
                        mixed_v,
                        gdn.in_proj.as_view(),
                        in_proj_v,
                        1,
                    )?;
                    encode_qmv_or_qmm(
                        b,
                        &self.pipes.quant,
                        attn_gated_v,
                        gdn.out_proj.as_view(),
                        block_out_v,
                        1,
                    )?;
                }
            }
            Ok(())
        })?;

        let ms_gdn_core = bench(&mut |b| {
            for (li, layer) in self.layers.iter().enumerate() {
                if let (
                    MetalMixer::Gdn(gdn),
                    MetalLayerCache::DeltaNet {
                        conv_state,
                        recurrent_state,
                        rec_active,
                        ..
                    },
                ) = (&layer.mixer, &cache.layers[li])
                {
                    encode_gdn_core(
                        b,
                        &self.pipes,
                        in_proj_v,
                        conv_state[0].view(),
                        conv_state[1].view(),
                        gdn.conv_w.view(),
                        gdn.a_log.view(),
                        gdn.dt_bias.view(),
                        gdn.norm_w.view(),
                        recurrent_state[*rec_active].view(),
                        recurrent_state[*rec_active].view(),
                        q_v,
                        k_v,
                        v_v,
                        g_v,
                        beta_v,
                        gdn_y_v,
                        attn_gated_v,
                        GdnParams {
                            s: 1,
                            hk: tc.linear_num_key_heads,
                            hv: tc.linear_num_value_heads,
                            d: tc.linear_key_head_dim,
                            conv_k: tc.linear_conv_kernel_dim,
                            in_stride: gdn.in_proj.out_dim,
                            z_off: gdn.splits[0],
                            b_off: gdn.splits[1],
                            a_off: gdn.splits[2],
                            use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                            eps: tc.rms_norm_eps,
                        },
                    )?;
                }
            }
            Ok(())
        })?;

        let ms_qsa = bench(&mut |b| {
            for (li, layer) in self.layers.iter().enumerate() {
                if let (
                    MetalMixer::Qsa(qsa),
                    MetalLayerCache::Qsa {
                        k_cache,
                        v_cache,
                        max_ctx,
                        offset,
                        ..
                    },
                ) = (&layer.mixer, &cache.layers[li])
                {
                    encode_qmv_or_qmm(
                        b,
                        &self.pipes.quant,
                        mixed_v,
                        qsa.in_proj.as_view(),
                        in_proj_v,
                        1,
                    )?;
                    let rotary_dim = tc.rotary_dim();
                    encode_qsa_dense_gated(
                        b,
                        &self.pipes,
                        in_proj_v,
                        qsa.q_norm.view(),
                        qsa.k_norm.view(),
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        attn_gated_v,
                        QsaParams {
                            s: 1,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim,
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: *offset,
                            max_ctx: *max_ctx,
                            eps: tc.rms_norm_eps,
                            log_theta_inv: -2.0_f32 * tc.rope_parameters.rope_theta.log2()
                                / (rotary_dim as f32),
                            scale: (tc.head_dim as f32).sqrt().recip(),
                        },
                    )?;
                    encode_qmv_or_qmm(
                        b,
                        &self.pipes.quant,
                        attn_gated_v,
                        qsa.o_proj.as_view(),
                        block_out_v,
                        1,
                    )?;
                }
            }
            Ok(())
        })?;

        let ms_moe = bench(&mut |b| {
            let moe_p = MoeParams {
                s: 1,
                d,
                i: tc.moe_intermediate_size,
                e: tc.num_experts,
                top_k: tc.num_experts_per_tok,
                g: 64,
            };
            for layer in &self.layers {
                encode_moe_router_mv(
                    b,
                    &self.pipes,
                    mixed_v,
                    layer.mlp.gate_w.view(),
                    moe_logits_v,
                    moe_p,
                )?;
                encode_moe_shared_fused(
                    b,
                    &self.pipes,
                    mixed_v,
                    layer.mlp.shared_gate_up.as_view(),
                    layer.mlp.shared_gate.as_view(),
                    sh_act_v,
                    sh_gate_v,
                    d,
                    tc.shared_expert_intermediate_size,
                )?;
                encode_moe_topk8(b, &self.pipes, moe_logits_v, moe_idx_v, moe_w_v, moe_p)?;
                encode_qmv_or_qmm(
                    b,
                    &self.pipes.quant,
                    sh_act_v,
                    layer.mlp.shared_down.as_view(),
                    sh_out_v,
                    1,
                )?;
                encode_moe_gate_up_swiglu_4b(
                    b,
                    &self.pipes,
                    mixed_v,
                    moe_idx_v,
                    layer.mlp.switch_gate_w.view(),
                    layer.mlp.switch_gate_s.view(),
                    layer.mlp.switch_gate_b.view(),
                    layer.mlp.switch_up_w.view(),
                    layer.mlp.switch_up_s.view(),
                    layer.mlp.switch_up_b.view(),
                    moe_inter_v,
                    moe_p,
                )?;
                encode_moe_down_combine_4b(
                    b,
                    &self.pipes,
                    moe_inter_v,
                    moe_idx_v,
                    moe_w_v,
                    layer.mlp.switch_down_w.view(),
                    layer.mlp.switch_down_s.view(),
                    layer.mlp.switch_down_b.view(),
                    sh_out_v,
                    sh_gate_v,
                    block_out_v,
                    moe_p,
                )?;
            }
            Ok(())
        })?;

        let ms_lm = bench(&mut |b| {
            encode_qmv_or_qmm(
                b,
                &self.pipes.quant,
                mixed_v,
                self.lm_head.as_view(),
                logits_v,
                1,
            )?;
            encode_argmax_bf16_mapped(
                b,
                &self.pipes,
                logits_v,
                out_tok.view(),
                self.vocab_c2o(),
                1,
                self.active_vocab(),
            )?;
            Ok(())
        })?;

        let ms_full = bench(&mut |b| {
            self.encode_forward_and_argmax(
                b,
                tok.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )
        })?;

        // Measure 20 consecutive steps with distinct token IDs (realistic PLE random-row access).
        let t_rand = Instant::now();
        for step in 0..20_i32 {
            let tbuf = self.ctx.buffer_from_slice(&[1000 + step * 997])?;
            let mut b = self.ctx.begin_batch()?;
            self.encode_forward_and_argmax(
                &mut b,
                tbuf.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )?;
            b.commit_and_wait()?;
        }
        let ms_full_rand = t_rand.elapsed().as_secs_f64() * 1e3 / 20.0;

        Ok(vec![
            ("81x HC", ms_hc),
            ("30x GDN proj", ms_gdn_proj),
            ("30x GDN core", ms_gdn_core),
            ("10x QSA", ms_qsa),
            ("40x MoE+shared", ms_moe),
            ("lm_head+argmax", ms_lm),
            ("FULL 1-step", ms_full),
            ("FULL rand-tok", ms_full_rand),
        ])
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_hc_block(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    hc: &MetalGatedResidual,
    h_view: BufferView<'_>,
    pending: Option<(BufferView<'_>, BufferView<'_>)>,
    normed_v: BufferView<'_>,
    hc_down_v: BufferView<'_>,
    hc_w_v: BufferView<'_>,
    hc_up_v: BufferView<'_>,
    mixed_v: BufferView<'_>,
    inject_out_v: BufferView<'_>,
    norm_p: HcNormParams,
    lowrank: u32,
) -> Result<()> {
    if let Some((px, pinj)) = pending {
        encode_hc_inject_and_norm(
            batch,
            pipes,
            h_view,
            px,
            pinj,
            hc.hc_norm.view(),
            normed_v,
            norm_p,
        )?;
    } else {
        encode_hc_norm(batch, pipes, h_view, hc.hc_norm.view(), normed_v, norm_p)?;
    }
    encode_qmv_or_qmm(
        batch,
        &pipes.quant,
        normed_v,
        hc.down.as_view(),
        hc_down_v,
        norm_p.s,
    )?;
    if norm_p.s == 1 && matches!(hc.up.bits, 8 | 6 | 4) {
        encode_hc_up_post_mix_fused(
            batch,
            pipes,
            hc_down_v,
            normed_v,
            hc.up.as_view(),
            mixed_v,
            inject_out_v,
            norm_p.hc,
            norm_p.d,
            lowrank,
            hc.down.out_dim,
            hc.emit_inject,
        )?;
        return Ok(());
    }
    let mix_p = HcMixParams {
        s: norm_p.s,
        hc: norm_p.hc,
        d: norm_p.d,
        lowrank,
        down_dim: hc.down.out_dim,
        emit_inject: u32::from(hc.emit_inject),
    };
    encode_hc_scale_silu(batch, pipes, hc_down_v, hc_w_v, mix_p)?;
    encode_qmv_or_qmm(
        batch,
        &pipes.quant,
        hc_w_v,
        hc.up.as_view(),
        hc_up_v,
        norm_p.s,
    )?;
    encode_hc_post_mix(
        batch,
        pipes,
        hc_up_v,
        normed_v,
        hc_down_v,
        mixed_v,
        inject_out_v,
        mix_p,
    )?;
    Ok(())
}

/// Encodes one QSA attention block (used by both the 10 main QSA layers AND the 1-layer MTP head):
/// updates compact `IndexerCache` (`r=4` block keys) and automatically switches from dense
/// Flash-Decoding (`kv_len <= 2048`) to zero-copy sparse Top-512 Flash-Decoding (`kv_len > 2048`)!
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_block(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    tc: &TextConfig,
    qsa: &MetalQsa,
    qcache: &mut MetalLayerCache,
    scratch: &MetalScratch,
    s: u32,
) -> Result<()> {
    let MetalLayerCache::Qsa {
        k_cache,
        v_cache,
        pending_k,
        block_keys,
        max_ctx,
        offset,
    } = qcache
    else {
        return Err(MetalModelError::InvalidInput(
            "expected QSA cache slot for QSA layer".to_owned(),
        ));
    };
    if *offset + s > *max_ctx {
        return Err(MetalModelError::InvalidInput(format!(
            "QSA KV cache overflow: offset={} + s={s} > max_ctx={}",
            *offset, *max_ctx
        )));
    }
    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let in_proj_v = a.view(scratch.in_proj_all)?;
    let q_v = a.view(scratch.q_buf)?;
    let attn_gated_v = a.view(scratch.attn_gated)?;
    let block_out_v = a.view(scratch.block_out)?;

    encode_qmv_or_qmm(
        batch,
        &pipes.quant,
        mixed_v,
        qsa.in_proj.as_view(),
        in_proj_v,
        s,
    )?;

    let rotary_dim = tc.rotary_dim();
    let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
    let qsa_p = QsaParams {
        s,
        hq: tc.num_attention_heads,
        hk: tc.num_key_value_heads,
        d: tc.head_dim,
        in_stride: qsa.in_proj.out_dim,
        k_off: qsa.splits[0],
        v_off: qsa.splits[1],
        rotary_dim,
        offset: *offset,
        max_ctx: *max_ctx,
        eps: tc.rms_norm_eps,
        log_theta_inv,
        scale: (tc.head_dim as f32).sqrt().recip(),
    };

    let r = tc.indexer_compress_ratio.max(1);
    let new_offset = *offset + s;
    let n_blocks = new_offset / r;
    let idx_p = IndexerParams {
        s,
        in_stride: qsa.in_proj.out_dim,
        idx_off: qsa.splits[2],
        n_heads: tc.indexer_n_heads,
        head_dim: tc.indexer_head_dim,
        rotary_dim,
        r,
        prev_offset: *offset,
        n_blocks,
        block_topk: tc.indexer_budget / r,
        eps: tc.rms_norm_eps,
        log_theta_inv,
        scale: (tc.indexer_head_dim as f32).sqrt().recip(),
    };

    // Always maintain compact block keys (`~2 us`), so long contexts (> 2048) are ready
    // immediately.
    encode_qsa_indexer_update(
        batch,
        pipes,
        in_proj_v,
        qsa.idx_k_norm.view(),
        pending_k.view(),
        block_keys.view(),
        idx_p,
    )?;

    if new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks {
        let q_idx_v = a.view(scratch.k_buf)?;
        let scores_v = a.view(scratch.idx_scores)?;
        let tok_idx_v = a.view(scratch.idx_tok_ids)?;
        encode_qsa_indexed_gated(
            batch,
            pipes,
            in_proj_v,
            qsa.q_norm.view(),
            qsa.k_norm.view(),
            qsa.idx_q_norm.view(),
            q_v,
            q_idx_v,
            k_cache.view(),
            v_cache.view(),
            block_keys.view(),
            scores_v,
            tok_idx_v,
            attn_gated_v,
            qsa_p,
            idx_p,
        )?;
    } else {
        encode_qsa_dense_gated(
            batch,
            pipes,
            in_proj_v,
            qsa.q_norm.view(),
            qsa.k_norm.view(),
            q_v,
            k_cache.view(),
            v_cache.view(),
            attn_gated_v,
            qsa_p,
        )?;
    }

    *offset = new_offset;
    encode_qmv_or_qmm(
        batch,
        &pipes.quant,
        attn_gated_v,
        qsa.o_proj.as_view(),
        block_out_v,
        s,
    )?;
    Ok(())
}

/// Encodes one end-to-end fused 256-expert MoE + shared expert block (reused by both the 40 main
/// layers and the 1-layer Lightning MTP head).
pub(crate) fn encode_moe_block(
    batch: &mut CommandBatch,
    pipes: &NativePipelines,
    tc: &TextConfig,
    mlp: &MetalMoe,
    scratch: &MetalScratch,
    s: u32,
) -> Result<()> {
    let d = tc.hidden_size;
    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let moe_logits_v = a.view(scratch.moe_logits)?;
    let moe_idx_v = a.view(scratch.moe_top_idx)?;
    let moe_w_v = a.view(scratch.moe_top_w)?;
    let moe_inter_v = a.view(scratch.moe_inter)?;
    let sh_gu_v = a.view(scratch.shared_gu)?;
    let sh_act_v = a.view(scratch.shared_act)?;
    let sh_out_v = a.view(scratch.shared_out)?;
    let sh_gate_v = a.view(scratch.shared_gate)?;
    let block_out_v = a.view(scratch.block_out)?;

    let moe_p = MoeParams {
        s,
        d,
        i: tc.moe_intermediate_size,
        e: tc.num_experts,
        top_k: tc.num_experts_per_tok,
        g: 64,
    };
    let use_fused_shared = s == 1
        && mlp.shared_gate_up.bits == mlp.shared_gate.bits
        && matches!(mlp.shared_gate_up.bits, 8 | 6 | 4);

    encode_moe_router_mv(
        batch,
        pipes,
        mixed_v,
        mlp.gate_w.view(),
        moe_logits_v,
        moe_p,
    )?;
    if use_fused_shared {
        encode_moe_shared_fused(
            batch,
            pipes,
            mixed_v,
            mlp.shared_gate_up.as_view(),
            mlp.shared_gate.as_view(),
            sh_act_v,
            sh_gate_v,
            d,
            tc.shared_expert_intermediate_size,
        )?;
    } else {
        encode_qmv_or_qmm(
            batch,
            &pipes.quant,
            mixed_v,
            mlp.shared_gate_up.as_view(),
            sh_gu_v,
            s,
        )?;
        encode_qmv_or_qmm(
            batch,
            &pipes.quant,
            mixed_v,
            mlp.shared_gate.as_view(),
            sh_gate_v,
            s,
        )?;
    }
    encode_moe_topk8(batch, pipes, moe_logits_v, moe_idx_v, moe_w_v, moe_p)?;
    if !use_fused_shared {
        encode_swiglu_split_last(
            batch,
            pipes,
            sh_gu_v,
            sh_act_v,
            s,
            tc.shared_expert_intermediate_size,
        )?;
    }
    encode_qmv_or_qmm(
        batch,
        &pipes.quant,
        sh_act_v,
        mlp.shared_down.as_view(),
        sh_out_v,
        s,
    )?;
    if s >= 8 && scratch.max_s >= 8 {
        let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
        let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
        let expert_out_v = a.view(scratch.moe_expert_out)?;
        encode_moe_grouped_prefill_4b(
            batch,
            pipes,
            mixed_v,
            moe_idx_v,
            moe_w_v,
            mlp.switch_gate_w.view(),
            mlp.switch_gate_s.view(),
            mlp.switch_gate_b.view(),
            mlp.switch_up_w.view(),
            mlp.switch_up_s.view(),
            mlp.switch_up_b.view(),
            mlp.switch_down_w.view(),
            mlp.switch_down_s.view(),
            mlp.switch_down_b.view(),
            sh_out_v,
            sh_gate_v,
            expert_offsets_v,
            sorted_slots_v,
            moe_inter_v,
            expert_out_v,
            block_out_v,
            moe_p,
        )?;
    } else {
        encode_moe_gate_up_swiglu_4b(
            batch,
            pipes,
            mixed_v,
            moe_idx_v,
            mlp.switch_gate_w.view(),
            mlp.switch_gate_s.view(),
            mlp.switch_gate_b.view(),
            mlp.switch_up_w.view(),
            mlp.switch_up_s.view(),
            mlp.switch_up_b.view(),
            moe_inter_v,
            moe_p,
        )?;
        encode_moe_down_combine_4b(
            batch,
            pipes,
            moe_inter_v,
            moe_idx_v,
            moe_w_v,
            mlp.switch_down_w.view(),
            mlp.switch_down_s.view(),
            mlp.switch_down_b.view(),
            sh_out_v,
            sh_gate_v,
            block_out_v,
            moe_p,
        )?;
    }
    Ok(())
}

fn detect_prefix_and_fold(repo: &SafetensorsRepo) -> Result<(String, String, bool)> {
    if repo
        .meta("language_model.model.embed_tokens.weight")
        .is_some()
    {
        let has_ple_shards = repo
            .meta("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight")
            .is_some();
        return Ok((
            "language_model.model.".to_owned(),
            "language_model.lm_head".to_owned(),
            has_ple_shards,
        ));
    }
    if repo
        .meta("model.language_model.embed_tokens.weight")
        .is_some()
    {
        return Ok((
            "model.language_model.".to_owned(),
            "lm_head".to_owned(),
            true,
        ));
    }
    if repo.meta("model.embed_tokens.weight").is_some() {
        return Ok(("model.".to_owned(), "lm_head".to_owned(), false));
    }
    Err(MetalModelError::InvalidConfig(
        "could not detect Qwen4 tensor prefix in safetensors repo".to_owned(),
    ))
}

pub(crate) fn load_quant_linear(
    ctx: &MetalContext,
    repo: &SafetensorsRepo,
    prefix: &str,
    in_dim: u32,
) -> Result<OwnedQuantWeight> {
    let (w_meta, w_q) = repo.load_buffer(ctx, &format!("{prefix}.weight"))?;
    let (s_meta, scales) = repo.load_buffer(ctx, &format!("{prefix}.scales"))?;
    let (_, biases) = repo.load_buffer(ctx, &format!("{prefix}.biases"))?;
    let out_dim = u32::try_from(*w_meta.shape.first().unwrap_or(&0)).unwrap_or(0);
    let w_cols = u32::try_from(*w_meta.shape.get(1).unwrap_or(&0)).unwrap_or(0);
    let s_cols = u32::try_from(*s_meta.shape.get(1).unwrap_or(&1)).unwrap_or(1);
    let group_size = in_dim / s_cols.max(1);
    let bits = (w_cols * 32) / in_dim.max(1);
    Ok(OwnedQuantWeight {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

pub(crate) fn load_hc(
    ctx: &MetalContext,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    fold_one: bool,
    emit_inject: bool,
) -> Result<MetalGatedResidual> {
    let hc_d = tc.hc_count * tc.hidden_size;
    let hc_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.hc_norm.weight"), fold_one)?;
    let down_base = load_quant_linear(ctx, repo, &format!("{prefix}.input_mix_weight_down"), hc_d)?;
    let down = if emit_inject
        && repo
            .meta(&format!("{prefix}.block_inject_weight.weight"))
            .is_some()
    {
        let inj = load_quant_linear(ctx, repo, &format!("{prefix}.block_inject_weight"), hc_d)?;
        OwnedQuantWeight::concat_rows(ctx, &[&down_base, &inj])?
    } else {
        down_base
    };
    let up = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.input_mix_weight_up"),
        tc.hc_lowrank_dim,
    )?;
    Ok(MetalGatedResidual {
        hc_norm,
        down,
        up,
        emit_inject,
    })
}

pub(crate) fn compress_hc(
    ctx: &MetalContext,
    hc: &mut MetalGatedResidual,
    dense_bits: DenseBits,
) -> Result<usize> {
    let mut c = 0_usize;
    if hc.down.maybe_compress_in_place(ctx, dense_bits)? {
        c += 1;
    }
    if hc.up.maybe_compress_in_place(ctx, dense_bits)? {
        c += 1;
    }
    Ok(c)
}

fn load_gdn(
    ctx: &MetalContext,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
) -> Result<MetalGdn> {
    let d = tc.hidden_size;
    let qkv = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_qkv"), d)?;
    let z = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_z"), d)?;
    let b = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_b"), d)?;
    let a = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_a"), d)?;
    let splits = [
        qkv.out_dim,
        qkv.out_dim + z.out_dim,
        qkv.out_dim + z.out_dim + b.out_dim,
    ];
    let in_proj = OwnedQuantWeight::concat_rows(ctx, &[&qkv, &z, &b, &a])?;
    let (_, conv_w) = repo.load_buffer(ctx, &format!("{prefix}.conv1d.weight"))?;
    let a_log = repo.load_f32_buffer(ctx, &format!("{prefix}.A_log"))?;
    let dt_bias = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.dt_bias"), false)?;
    // Note: `linear_attn.norm.weight` is NEVER `1 + w` folded!
    let norm_w = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.norm.weight"), false)?;
    let out_proj = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.out_proj"),
        tc.linear_num_value_heads * tc.linear_value_head_dim,
    )?;
    Ok(MetalGdn {
        in_proj,
        splits,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out_proj,
    })
}

pub(crate) fn load_qsa(
    ctx: &MetalContext,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    fold_one: bool,
) -> Result<MetalQsa> {
    let d = tc.hidden_size;
    let q = load_quant_linear(ctx, repo, &format!("{prefix}.q_proj"), d)?;
    let k = load_quant_linear(ctx, repo, &format!("{prefix}.k_proj"), d)?;
    let v = load_quant_linear(ctx, repo, &format!("{prefix}.v_proj"), d)?;
    let idx = load_quant_linear(ctx, repo, &format!("{prefix}.indexer.index_qk_proj"), d)?;
    let splits = [
        q.out_dim,
        q.out_dim + k.out_dim,
        q.out_dim + k.out_dim + v.out_dim,
    ];
    let in_proj = OwnedQuantWeight::concat_rows(ctx, &[&q, &k, &v, &idx])?;
    let q_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.q_norm.weight"), fold_one)?;
    let k_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.k_norm.weight"), fold_one)?;
    let idx_q_norm = repo.load_bf16_norm_weight(
        ctx,
        &format!("{prefix}.indexer.q_layernorm.weight"),
        fold_one,
    )?;
    let idx_k_norm = repo.load_bf16_norm_weight(
        ctx,
        &format!("{prefix}.indexer.k_layernorm.weight"),
        fold_one,
    )?;
    let o_proj = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.o_proj"),
        tc.num_attention_heads * tc.head_dim,
    )?;
    Ok(MetalQsa {
        in_proj,
        splits,
        q_norm,
        k_norm,
        idx_q_norm,
        idx_k_norm,
        o_proj,
    })
}

pub(crate) fn load_moe(
    ctx: &MetalContext,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
) -> Result<MetalMoe> {
    let d = tc.hidden_size;
    let (_, gate_w) = repo.load_buffer(ctx, &format!("{prefix}.gate.weight"))?;
    let (_, switch_gate_w) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.weight"))?;
    let (_, switch_gate_s) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.scales"))?;
    let (_, switch_gate_b) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.biases"))?;
    let (_, switch_up_w) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.weight"))?;
    let (_, switch_up_s) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.scales"))?;
    let (_, switch_up_b) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.biases"))?;
    let (_, switch_down_w) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.weight"))?;
    let (_, switch_down_s) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.scales"))?;
    let (_, switch_down_b) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.biases"))?;

    let sh_g = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.gate_proj"), d)?;
    let sh_u = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.up_proj"), d)?;
    let shared_gate_up = OwnedQuantWeight::concat_rows(ctx, &[&sh_g, &sh_u])?;
    let shared_down = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.shared_expert.down_proj"),
        tc.shared_expert_intermediate_size,
    )?;
    let shared_gate = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert_gate"), d)?;

    Ok(MetalMoe {
        gate_w,
        switch_gate_w,
        switch_gate_s,
        switch_gate_b,
        switch_up_w,
        switch_up_s,
        switch_up_b,
        switch_down_w,
        switch_down_s,
        switch_down_b,
        shared_gate_up,
        shared_down,
        shared_gate,
    })
}

fn load_ple(
    ctx: &MetalContext,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    ple_idx: usize,
    fold_one: bool,
    ple_bits: PleBits,
) -> Result<MetalPle> {
    let layout = NgramLayout::build(
        tc.vocab_size as usize,
        tc.ngram_size,
        tc.heads_per_ngram,
        tc.ngram_vocab_size_base,
        tc.seed,
        ple_idx,
    );
    let mults = ctx.buffer_from_slice(&layout.multipliers)?;
    let head_sizes = ctx.buffer_from_slice(&layout.head_vocab_sizes)?;
    let head_row_offs = ctx.buffer_from_slice(&layout.head_offsets)?;

    let ng_pfx = format!("{prefix}.ple_embedding.ngram_embedding");
    let num_shards = (0..)
        .take_while(|i| repo.meta(&format!("{ng_pfx}.shards.{i}.weight")).is_some())
        .count();

    let (prefixes, first_w, first_s) = if num_shards > 0 {
        let pfx_list: Vec<String> = (0..num_shards)
            .map(|i| format!("{ng_pfx}.shards.{i}"))
            .collect();
        (
            pfx_list,
            format!("{ng_pfx}.shards.0.weight"),
            format!("{ng_pfx}.shards.0.scales"),
        )
    } else {
        let pfx_list: Vec<String> = (0..layout.ngram_heads)
            .map(|h| format!("{ng_pfx}.{h}"))
            .collect();
        (
            pfx_list,
            format!("{ng_pfx}.0.weight"),
            format!("{ng_pfx}.0.scales"),
        )
    };

    let m0 = repo
        .meta(&first_w)
        .ok_or_else(|| MetalModelError::InvalidConfig(format!("missing {first_w}")))?;
    let s0 = repo
        .meta(&first_s)
        .ok_or_else(|| MetalModelError::InvalidConfig(format!("missing {first_s}")))?;
    let w_cols = *m0.shape.get(1).unwrap_or(&16) as u32;
    let s_cols = *s0.shape.get(1).unwrap_or(&4) as u32;
    let head_dim = tc.hidden_size / u32::try_from(layout.ngram_heads).unwrap_or(16);
    let src_bits = (w_cols * 32) / head_dim.max(1);
    let src_group_size = head_dim / s_cols.max(1);

    let (table_w, table_s, table_b, bits, group_size) =
        if ple_bits == PleBits::Bits3 && src_bits > 3 {
            let (tw, ts, tb) = repo.load_concat_ple_requantized_3bit(
                ctx,
                &prefixes,
                head_dim,
                src_bits,
                src_group_size,
            )?;
            (tw, ts, tb, 3_u32, 64_u32)
        } else {
            let load_part = |part: &str| -> Result<MetalBuffer> {
                let names: Vec<String> = prefixes.iter().map(|p| format!("{p}.{part}")).collect();
                Ok(repo.load_concat_parallel(ctx, &names)?)
            };
            (
                load_part("weight")?,
                load_part("scales")?,
                load_part("biases")?,
                src_bits,
                src_group_size,
            )
        };

    let key_proj = load_quant_linear(ctx, repo, &format!("{prefix}.key_proj"), tc.hidden_size)?;
    let value_proj = load_quant_linear(ctx, repo, &format!("{prefix}.value_proj"), tc.hidden_size)?;
    let norm_key =
        repo.load_bf16_norm_weight(ctx, &format!("{prefix}.norm_key.weight"), fold_one)?;
    let norm_query =
        repo.load_bf16_norm_weight(ctx, &format!("{prefix}.norm_query.weight"), fold_one)?;
    let norm_conv =
        repo.load_bf16_norm_weight(ctx, &format!("{prefix}.norm_conv.weight"), fold_one)?;
    let (_, conv_w) = repo.load_buffer(ctx, &format!("{prefix}.conv1d.weight"))?;

    Ok(MetalPle {
        mults,
        head_sizes,
        head_row_offs,
        table_w,
        table_s,
        table_b,
        head_dim,
        bits,
        group_size,
        num_heads: u32::try_from(layout.ngram_heads).unwrap_or(16),
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv_w,
    })
}
