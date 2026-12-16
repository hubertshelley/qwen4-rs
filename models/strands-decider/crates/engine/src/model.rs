//! Native Metal 4 NAX / CUDA SM80+ Gemma 4 Strands Decider v2 inference engine (`clade:RFC-135`).
//!
//! Supports E2B, E4B, 12B, and 31B dense checkpoints (text + `vision_tower` images) with:
//! - Shared `tensa-ops` dense BF16 GEMM/GEMV (Metal 4 NAX multi-tile/Split-K & CUDA 146 TFLOPS TC)
//! - Load-time fused `qkv_proj` + fused `qkv_norm_rope_split` and fused `gate_up_proj` +
//!   `geglu_split`
//! - Full Per-Layer Embeddings (PLE) + KV-Sharing + Double-Wide MLP
//! - GQA-shared tiled `prefix_bidir` attention + tiled FlashAttention-2 Vision Tower SDPA
//! - Zero-copy multi-question shared-prefix KV caching + exact last-token slicing ahead of
//!   KV-shared layers
//! - Pre-cached GPU RoPE tables and monotonically-grown GPU scratch workspace (zero per-request
//!   large allocations in steady state)

use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tokenizers::Tokenizer;

use crate::{
    codes::MAX_CODES,
    config::{Gemma4DeciderTextConfig, LayerAttentionType, StrandsDeciderConfig},
    error::{Result, StrandsDeciderError},
    kernels::{Gemma4DeciderKernels, StrandsDeciderBackend},
    params::{PrefixBidirSdpaParams, QkvNormRopeSplitParams, SharedPrefixSdpaParams},
    prompt::{RenderedRequest, render_request},
    readout::{code_probabilities, format_answer, readout_logits_bf16},
    request::{DecideRequest, DecideResponse, DecideUsage, OrderedMap},
    vision::{PreparedImage, VisionScratch, VisionTower},
};

const INITIAL_ROPE_CACHE_POS: usize = 4096;

struct PleWeights<B: Backend> {
    embed_tokens_per_layer: B::Buffer,
    per_layer_model_projection: B::Buffer,
    per_layer_projection_norm: B::Buffer,
}

struct LayerPleWeights<B: Backend> {
    input_gate: B::Buffer,
    projection: B::Buffer,
    post_norm: B::Buffer,
}

enum AttnProj<B: Backend> {
    /// Non-KV-shared layer: fused `[q_proj; k_proj (; v_proj)]` weight + `k_norm`.
    FusedQkv {
        qkv_proj: B::Buffer,
        k_norm: B::Buffer,
        k_eq_v: bool,
    },
    /// KV-shared layer (`l >= first_kv_shared_layer`): Q projection only.
    SharedQOnly { q_proj: B::Buffer },
}

struct DeciderLayer<B: Backend> {
    attn_type: LayerAttentionType,
    head_dim: usize,
    kv_heads: usize,
    inter_dim: usize,
    stores_shared_kv: bool,
    input_layernorm: B::Buffer,
    attn_proj: AttnProj<B>,
    q_norm: B::Buffer,
    o_proj: B::Buffer,
    post_attention_layernorm: B::Buffer,
    pre_feedforward_layernorm: B::Buffer,
    /// Load-time fused `[gate_proj; up_proj]` (`[2 * inter_dim, hidden_size]`).
    gate_up_proj: B::Buffer,
    down_proj: B::Buffer,
    post_feedforward_layernorm: B::Buffer,
    ple: Option<LayerPleWeights<B>>,
    layer_scalar: f32,
}

impl<B: Backend> DeciderLayer<B> {
    fn memory_bytes(&self) -> usize {
        let proj_bytes = match &self.attn_proj {
            AttnProj::FusedQkv {
                qkv_proj, k_norm, ..
            } => qkv_proj.len_bytes() + k_norm.len_bytes(),
            AttnProj::SharedQOnly { q_proj } => q_proj.len_bytes(),
        };
        let mut total = self.input_layernorm.len_bytes()
            + proj_bytes
            + self.q_norm.len_bytes()
            + self.o_proj.len_bytes()
            + self.post_attention_layernorm.len_bytes()
            + self.pre_feedforward_layernorm.len_bytes()
            + self.gate_up_proj.len_bytes()
            + self.down_proj.len_bytes()
            + self.post_feedforward_layernorm.len_bytes();
        if let Some(ple) = &self.ple {
            total +=
                ple.input_gate.len_bytes() + ple.projection.len_bytes() + ple.post_norm.len_bytes();
        }
        total
    }

    fn collect_weight_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.input_layernorm);
        match &self.attn_proj {
            AttnProj::FusedQkv {
                qkv_proj, k_norm, ..
            } => {
                out.push(qkv_proj);
                out.push(k_norm);
            }
            AttnProj::SharedQOnly { q_proj } => out.push(q_proj),
        }
        out.push(&self.q_norm);
        out.push(&self.o_proj);
        out.push(&self.post_attention_layernorm);
        out.push(&self.pre_feedforward_layernorm);
        out.push(&self.gate_up_proj);
        out.push(&self.down_proj);
        out.push(&self.post_feedforward_layernorm);
        if let Some(ple) = &self.ple {
            out.push(&ple.input_gate);
            out.push(&ple.projection);
            out.push(&ple.post_norm);
        }
    }
}

struct RopeCache<B: Backend> {
    max_pos: usize,
    sl_cos: B::Buffer,
    sl_sin: B::Buffer,
    fl_cos: B::Buffer,
    fl_sin: B::Buffer,
}

impl<B: Backend> RopeCache<B> {
    fn build(dev: &B, tc: &Gemma4DeciderTextConfig, max_pos: usize) -> Result<Self> {
        let (sl_cos, sl_sin) = Gemma4DeciderTextConfig::build_rope_tables(
            max_pos,
            tc.head_dim,
            &tc.rope_parameters.sliding_attention,
        );
        let (fl_cos, fl_sin) = Gemma4DeciderTextConfig::build_rope_tables(
            max_pos,
            tc.global_head_dim,
            &tc.rope_parameters.full_attention,
        );
        Ok(Self {
            max_pos,
            sl_cos: dev.buffer_from_slice(&sl_cos)?,
            sl_sin: dev.buffer_from_slice(&sl_sin)?,
            fl_cos: dev.buffer_from_slice(&fl_cos)?,
            fl_sin: dev.buffer_from_slice(&fl_sin)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        needed_pos: usize,
    ) -> Result<()> {
        if needed_pos > self.max_pos {
            let next = needed_pos.next_power_of_two().max(self.max_pos * 2);
            *self = Self::build(dev, tc, next)?;
        }
        Ok(())
    }
}

/// Monotonically-grown GPU activation scratchpad for zero-allocation steady-state inference.
struct TextScratch<B: Backend> {
    cap_seq: usize,
    cap_q: usize,
    cap_state: usize,
    cap_non_shared: usize,
    // Primary working buffers
    hidden: B::Buffer,
    hidden_sliced: B::Buffer,
    norm: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    o_out: B::Buffer,
    gate_up: B::Buffer,
    ff_mid: B::Buffer,
    // Shared KV buffers (for sliding & full layers)
    shared_sl_k: B::Buffer,
    shared_sl_v: B::Buffer,
    shared_fl_k: B::Buffer,
    shared_fl_v: B::Buffer,
    // Per-layer state KV caches for multi-question shared-prefix mode
    state_k: Vec<B::Buffer>,
    state_v: Vec<B::Buffer>,
    // Optional PLE scratch buffers
    ple_tok: Option<B::Buffer>,
    ple_ctx: Option<B::Buffer>,
    ple_layer_major: Option<B::Buffer>,
    ple_sliced: Option<B::Buffer>,
    ple_gate: Option<B::Buffer>,
    // Vision -> text embedding scatter staging buffer (`[max_soft_tokens, D]`)
    vision_embeds: Option<B::Buffer>,
    // Reusable host-visible readout buffer (`[cap_q, D]`)
    out_host: B::Buffer,
}

impl<B: Backend> TextScratch<B> {
    fn allocate(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
        cap_seq: usize,
        cap_q: usize,
        cap_state: usize,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let n_heads = tc.num_attention_heads;
        let max_q_dim = (n_heads * tc.head_dim).max(n_heads * tc.global_head_dim);
        let fl_kv_h = tc
            .num_global_key_value_heads
            .unwrap_or(tc.num_key_value_heads);
        let max_kv_heads = tc.num_key_value_heads.max(fl_kv_h);
        let max_kv_dim = (max_kv_heads * tc.head_dim).max(max_kv_heads * tc.global_head_dim);
        let max_qkv_dim = (n_heads * tc.head_dim + 2 * tc.num_key_value_heads * tc.head_dim)
            .max(n_heads * tc.global_head_dim + 2 * fl_kv_h * tc.global_head_dim);

        let max_inter_non_shared = (0..first_shared.max(1))
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let max_inter_shared = (first_shared..num_layers)
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let mlp_elems = (cap_seq * max_inter_non_shared).max(cap_q * max_inter_shared);

        let mut state_k = Vec::with_capacity(first_shared);
        let mut state_v = Vec::with_capacity(first_shared);
        for l in 0..first_shared {
            let (hd, kvh, _) = tc.layer_attn_dims(l);
            let bytes = (cap_state * kvh * hd * 2).max(64);
            state_k.push(dev.alloc_buffer(bytes, Placement::Device)?);
            state_v.push(dev.alloc_buffer(bytes, Placement::Device)?);
        }

        let (ple_tok, ple_ctx, ple_layer_major, ple_sliced, ple_gate) = if ple_dim > 0 {
            let ple_total = cap_seq * num_layers * ple_dim;
            (
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(num_layers * cap_q * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_seq * ple_dim * 2, Placement::Device)?),
            )
        } else {
            (None, None, None, None, None)
        };

        let vision_embeds = if has_vision {
            // 280 soft tokens max per image (reserve up to 512 for safety).
            Some(dev.alloc_buffer(512 * d * 2, Placement::Device)?)
        } else {
            None
        };

        Ok(Self {
            cap_seq,
            cap_q,
            cap_state,
            cap_non_shared: first_shared,
            hidden: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            hidden_sliced: dev.alloc_buffer(cap_q * d * 2, Placement::Device)?,
            norm: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            qkv: dev.alloc_buffer(cap_seq * max_qkv_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap_seq * max_q_dim * 2, Placement::Device)?,
            k: dev.alloc_buffer(cap_seq * max_kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(cap_seq * max_kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_seq * max_q_dim * 2, Placement::Device)?,
            o_out: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(mlp_elems * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(mlp_elems * 2, Placement::Device)?,
            shared_sl_k: dev.alloc_buffer(
                cap_seq * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            shared_sl_v: dev.alloc_buffer(
                cap_seq * tc.num_key_value_heads * tc.head_dim * 2,
                Placement::Device,
            )?,
            shared_fl_k: dev.alloc_buffer(
                cap_seq * fl_kv_h * tc.global_head_dim * 2,
                Placement::Device,
            )?,
            shared_fl_v: dev.alloc_buffer(
                cap_seq * fl_kv_h * tc.global_head_dim * 2,
                Placement::Device,
            )?,
            state_k,
            state_v,
            ple_tok,
            ple_ctx,
            ple_layer_major,
            ple_sliced,
            ple_gate,
            vision_embeds,
            out_host: dev.alloc_buffer(cap_q * d * 2, Placement::Host)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        has_vision: bool,
        need_seq: usize,
        need_q: usize,
        need_state: usize,
    ) -> Result<()> {
        if need_seq <= self.cap_seq
            && need_q <= self.cap_q
            && need_state <= self.cap_state
            && self.cap_non_shared == tc.first_kv_shared_layer()
        {
            return Ok(());
        }
        let next_seq = need_seq.max(self.cap_seq).next_power_of_two().max(512);
        let next_q = need_q.max(self.cap_q).next_power_of_two().max(32);
        let next_state = need_state.max(self.cap_state).next_power_of_two().max(512);
        *self = Self::allocate(dev, tc, has_vision, next_seq, next_q, next_state)?;
        Ok(())
    }
}

struct RuntimeScratch<B: Backend> {
    rope: RopeCache<B>,
    text: Option<TextScratch<B>>,
    vision: Option<VisionScratch<B>>,
}

/// GPU-resident Gemma 4 Strands Decider v2 model (`E2B` / `E4B` / `12B` / `31B`, text + vision).
pub struct StrandsDeciderModel<B: Backend> {
    dev: Arc<B>,
    config: StrandsDeciderConfig,
    kernels: Gemma4DeciderKernels<B>,
    tokenizer: Tokenizer,
    embed_tokens: B::Buffer,
    ple: Option<PleWeights<B>>,
    vision: Option<VisionTower<B>>,
    layers: Vec<DeciderLayer<B>>,
    final_norm: B::Buffer,
    readout_weight: Vec<bf16>,
    memory_bytes: usize,
    _residency: B::Residency,
    scratch: Mutex<RuntimeScratch<B>>,
}

impl<B: Backend> std::fmt::Debug for StrandsDeciderModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrandsDeciderModel")
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.config.text.hidden_size)
            .field("has_vision", &self.vision.is_some())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
    /// Loads a Strands Decider v2 checkpoint directory onto `dev`.
    ///
    /// Automatically loads `vision_tower` + `embed_vision` when present, fuses `qkv_proj` and
    /// `gate_up_proj` weights on load, and skips unused `audio_tower.*` and redundant `k_proj` /
    /// `v_proj` / `k_norm` tensors on KV-shared layers (`l >= first_kv_shared_layer`).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if config, tokenizer, weights, or GPU kernels fail to load.
    #[allow(clippy::disallowed_methods)]
    pub fn load(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        let config = StrandsDeciderConfig::load_from_dir(model_dir)?;
        let kernels = Gemma4DeciderKernels::load(dev.as_ref())?;
        let repo = SafetensorsRepo::open(model_dir)?;

        let mut tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| StrandsDeciderError::Tokenizer(e.to_string()))?;
        tokenizer.set_encode_special_tokens(true);

        let readout_repo = SafetensorsRepo::open_file(&model_dir.join("readout.safetensors"))?;
        let readout_weight = load_bf16_vec(&readout_repo, "weight")?;
        let expected_readout = MAX_CODES * config.text.hidden_size;
        if readout_weight.len() != expected_readout {
            return Err(StrandsDeciderError::Weight {
                name: "readout.safetensors:weight".to_owned(),
                reason: format!(
                    "expected {expected_readout} BF16 elements ([{MAX_CODES}, {}]), got {}",
                    config.text.hidden_size,
                    readout_weight.len()
                ),
            });
        }

        let pfx = if repo.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else if repo.contains("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else {
            "model"
        };

        let tc = &config.text;
        let embed_tokens =
            load_bf16_buf(dev.as_ref(), &repo, &format!("{pfx}.embed_tokens.weight"))?;
        let ple: Option<PleWeights<B>> = if tc.hidden_size_per_layer_input > 0 {
            Some(PleWeights {
                embed_tokens_per_layer: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.embed_tokens_per_layer.weight"),
                )?,
                per_layer_model_projection: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.per_layer_model_projection.weight"),
                )?,
                per_layer_projection_norm: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{pfx}.per_layer_projection_norm.weight"),
                )?,
            })
        } else {
            None
        };

        let vision = if let Some(vcfg) = &config.vision
            && (repo.contains("model.vision_tower.patch_embedder.input_proj.weight")
                || repo.contains("vision_tower.patch_embedder.input_proj.weight"))
        {
            Some(VisionTower::load(
                dev.as_ref(),
                &repo,
                vcfg,
                tc.hidden_size,
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let lp = format!("{pfx}.layers.{l}");
            let attn_type = tc.layer_types[l];
            let (head_dim, kv_heads, k_eq_v) = tc.layer_attn_dims(l);
            let inter_dim = tc.layer_intermediate_size(l);
            let is_shared = tc.is_kv_shared_layer(l);
            let stores_shared_kv = tc.stores_shared_kv(l);

            let input_layernorm =
                load_bf16_buf(dev.as_ref(), &repo, &format!("{lp}.input_layernorm.weight"))?;
            let q_norm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.self_attn.q_norm.weight"),
            )?;

            let attn_proj = if is_shared {
                AttnProj::SharedQOnly {
                    q_proj: load_bf16_buf(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.self_attn.q_proj.weight"),
                    )?,
                }
            } else {
                let q_name = format!("{lp}.self_attn.q_proj.weight");
                let k_name = format!("{lp}.self_attn.k_proj.weight");
                let v_name = format!("{lp}.self_attn.v_proj.weight");
                let qkv_proj = if k_eq_v {
                    load_concat_bf16_buf(dev.as_ref(), &repo, &[&q_name, &k_name])?
                } else {
                    load_concat_bf16_buf(dev.as_ref(), &repo, &[&q_name, &k_name, &v_name])?
                };
                let k_norm = load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.self_attn.k_norm.weight"),
                )?;
                AttnProj::FusedQkv {
                    qkv_proj,
                    k_norm,
                    k_eq_v,
                }
            };

            let o_proj = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.self_attn.o_proj.weight"),
            )?;
            let post_attention_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.post_attention_layernorm.weight"),
            )?;
            let pre_feedforward_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.pre_feedforward_layernorm.weight"),
            )?;
            let gate_up_proj = load_concat_bf16_buf(
                dev.as_ref(),
                &repo,
                &[
                    &format!("{lp}.mlp.gate_proj.weight"),
                    &format!("{lp}.mlp.up_proj.weight"),
                ],
            )?;
            let down_proj =
                load_bf16_buf(dev.as_ref(), &repo, &format!("{lp}.mlp.down_proj.weight"))?;
            let post_feedforward_layernorm = load_bf16_buf(
                dev.as_ref(),
                &repo,
                &format!("{lp}.post_feedforward_layernorm.weight"),
            )?;

            let layer_ple = if tc.hidden_size_per_layer_input > 0 {
                Some(LayerPleWeights {
                    input_gate: load_bf16_buf(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.per_layer_input_gate.weight"),
                    )?,
                    projection: load_bf16_buf(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.per_layer_projection.weight"),
                    )?,
                    post_norm: load_bf16_buf(
                        dev.as_ref(),
                        &repo,
                        &format!("{lp}.post_per_layer_input_norm.weight"),
                    )?,
                })
            } else {
                None
            };

            let layer_scalar = {
                let sname = format!("{lp}.layer_scalar");
                if repo.contains(&sname) {
                    let vals = load_bf16_vec(&repo, &sname)?;
                    vals.first().map_or(1.0, |v| v.to_f32())
                } else {
                    1.0
                }
            };

            layers.push(DeciderLayer {
                attn_type,
                head_dim,
                kv_heads,
                inter_dim,
                stores_shared_kv,
                input_layernorm,
                attn_proj,
                q_norm,
                o_proj,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                gate_up_proj,
                down_proj,
                post_feedforward_layernorm,
                ple: layer_ple,
                layer_scalar,
            });
        }

        let final_norm = load_bf16_buf(dev.as_ref(), &repo, &format!("{pfx}.norm.weight"))?;

        let mut memory_bytes =
            embed_tokens.len_bytes() + final_norm.len_bytes() + readout_weight.len() * 2;
        if let Some(p) = &ple {
            memory_bytes += p.embed_tokens_per_layer.len_bytes()
                + p.per_layer_model_projection.len_bytes()
                + p.per_layer_projection_norm.len_bytes();
        }
        if let Some(v) = &vision {
            memory_bytes += v.memory_bytes();
        }
        for layer in &layers {
            memory_bytes += layer.memory_bytes();
        }

        let rope = RopeCache::build(dev.as_ref(), tc, INITIAL_ROPE_CACHE_POS)?;

        // Wire & prefetch 100% of weights into GPU VRAM (CUDA `cuMemPrefetchAsync` / Metal
        // `MTLResidencySet`) so kernels stream at full VRAM bandwidth instead of PCIe faults!
        let mut weight_bufs: Vec<&B::Buffer> = Vec::with_capacity(512);
        weight_bufs.push(&embed_tokens);
        weight_bufs.push(&final_norm);
        weight_bufs.push(&rope.sl_cos);
        weight_bufs.push(&rope.sl_sin);
        weight_bufs.push(&rope.fl_cos);
        weight_bufs.push(&rope.fl_sin);
        if let Some(p) = &ple {
            weight_bufs.push(&p.embed_tokens_per_layer);
            weight_bufs.push(&p.per_layer_model_projection);
            weight_bufs.push(&p.per_layer_projection_norm);
        }
        if let Some(v) = &vision {
            v.collect_weight_buffers(&mut weight_bufs);
        }
        for layer in &layers {
            layer.collect_weight_buffers(&mut weight_bufs);
        }
        let residency = dev.wire_buffers(&weight_bufs)?;

        let scratch = Mutex::new(RuntimeScratch {
            rope,
            text: None,
            vision: None,
        });

        Ok(Self {
            dev,
            config,
            kernels,
            tokenizer,
            embed_tokens,
            ple,
            vision,
            layers,
            final_norm,
            readout_weight,
            memory_bytes,
            _residency: residency,
            scratch,
        })
    }

    /// Returns the loaded checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &StrandsDeciderConfig {
        &self.config
    }

    /// Returns the loaded tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Returns whether this loaded checkpoint supports image inputs (`vision_tower` resident).
    #[must_use]
    pub const fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    /// Resident GPU + readout memory footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Evaluates a System-One [`DecideRequest`] end-to-end and returns calibrated probabilities,
    /// answers, confidences, and latency metrics.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, missing vision tower for image inputs,
    /// context overflow, or GPU execution error.
    pub fn decide(&self, request: &DecideRequest, model_id: &str) -> Result<DecideResponse> {
        let t0 = Instant::now();
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let final_hidden = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;

        let mut answers = OrderedMap::new();
        for (idx, q) in rendered.questions.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            let probs = code_probabilities(
                &raw_logits[..q.options.len()],
                self.config.decision.final_logit_softcapping,
                self.config.decision.temperature,
            );
            let answer = format_answer(q, &probs);
            answers.push(q.name.clone(), answer);
        }

        let state_tokens = rendered.state_ids.len();
        let question_tokens: usize = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.len())
            .sum();
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DecideResponse {
            model: model_id.to_owned(),
            answers,
            usage: DecideUsage {
                state_tokens,
                question_tokens,
                total_tokens: state_tokens + question_tokens,
                latency_ms,
            },
        })
    }

    /// Low-level probability forward over pre-tokenized `state_ids` + `question_ids` slices
    /// (optional `images`), returning one calibrated probability vector per question.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid input errors.
    pub fn forward_token_ids(
        &self,
        state_ids: &[u32],
        question_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        self.forward_token_ids_with_images(state_ids, &[], question_ids, option_counts)
    }

    /// Low-level probability forward supporting both pre-tokenized IDs and prepared images.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid input errors.
    pub fn forward_token_ids_with_images(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        question_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        let final_hidden = if question_ids.len() == 1 {
            self.forward_single(state_ids, images, question_ids[0])?
        } else {
            self.forward_shared_prefix(state_ids, images, question_ids)?
        };
        let d = self.config.text.hidden_size;
        let mut out = Vec::with_capacity(question_ids.len());
        for (idx, &n_opts) in option_counts.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            out.push(code_probabilities(
                &raw_logits[..n_opts],
                self.config.decision.final_logit_softcapping,
                self.config.decision.temperature,
            ));
        }
        Ok(out)
    }

    fn forward_rendered(&self, rendered: &RenderedRequest) -> Result<Vec<bf16>> {
        if rendered.questions.len() == 1 {
            self.forward_single(
                &rendered.state_ids,
                &rendered.images,
                &rendered.questions[0].question_ids,
            )
        } else {
            let q_slices: Vec<&[u32]> = rendered
                .questions
                .iter()
                .map(|q| q.question_ids.as_slice())
                .collect();
            self.forward_shared_prefix(&rendered.state_ids, &rendered.images, &q_slices)
        }
    }

    /// Encodes `images` via `vision_tower` + `embed_vision` and scatters them into `hidden` at
    /// each image's `[span_start .. span_start + num_soft_tokens]` inside the active `batch`.
    #[allow(clippy::too_many_arguments)]
    fn encode_and_scatter_images(
        &self,
        batch: &mut B::Batch,
        vision_scratch: &VisionScratch<B>,
        vision_embeds: B::View<'_>,
        hidden: B::View<'_>,
        images: &[PreparedImage],
        patch_bufs: &[B::Buffer],
    ) -> Result<()> {
        let Some(vision) = &self.vision else {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        };
        let d = self.config.text.hidden_size as u32;
        for (img, pbuf) in images.iter().zip(patch_bufs) {
            vision.encode_image(
                &self.kernels,
                batch,
                vision_scratch,
                pbuf.view(),
                img.patch_w,
                img.patch_h,
                B::reborrow(vision_embeds),
            )?;
            self.kernels.scatter_rows(
                batch,
                B::reborrow(vision_embeds),
                B::reborrow(hidden),
                img.num_soft_tokens as u32,
                d,
                img.span_start as u32,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    /// Single-question fast path: one `StateSplit` pass over layers `0..first_kv_shared`, then
    /// exact slice to `S = 1` (last token only!) across all `num_kv_shared_layers` layers.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn forward_single(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        question_ids: &[u32],
    ) -> Result<Vec<bf16>> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let s_state = state_ids.len();
        let total_s = s_state + question_ids.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;

        // Replace `<|image|>` placeholders with `pad_token_id` for text & PLE embedding tables
        // (matching `Gemma4Model.forward` lines 2375-2390).
        let mut llm_ids = Vec::with_capacity(total_s);
        for &id in state_ids {
            llm_ids.push(if !images.is_empty() && id == img_tok {
                pad_tok
            } else {
                id
            });
        }
        llm_ids.extend_from_slice(question_ids);
        let pos_all: Vec<u32> = (0..total_s as u32).collect();
        let last_pos = [(total_s - 1) as u32];

        let dev = self.dev.as_ref();
        let ids_buf = dev.device_buffer_from_slice(&llm_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_pos)?;
        let patch_bufs: Vec<B::Buffer> = images
            .iter()
            .map(|im| dev.device_buffer_from_slice(&im.patches_bf16))
            .collect::<std::result::Result<_, _>>()?;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        rt.rope.ensure_capacity(dev, tc, total_s)?;
        if rt.text.is_none() {
            rt.text = Some(TextScratch::allocate(
                dev,
                tc,
                self.vision.is_some(),
                total_s.next_power_of_two().max(512),
                32,
                s_state.next_power_of_two().max(512),
            )?);
        }
        if let Some(ts) = rt.text.as_mut() {
            ts.ensure_capacity(dev, tc, self.vision.is_some(), total_s, 1, s_state)?;
        }
        if !images.is_empty()
            && let Some(vis) = &self.vision
        {
            let max_p = images
                .iter()
                .map(|im| im.patch_w * im.patch_h)
                .max()
                .unwrap_or(2520);
            match rt.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    rt.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?)
                }
            }
        }

        let RuntimeScratch {
            rope,
            text: Some(ts),
            vision: vis_scratch,
        } = &mut *rt
        else {
            unreachable!();
        };

        let mut batch = dev.begin_batch()?;

        // 1. Text token embeddings + optional Vision Tower scatter
        self.kernels.embed_gather_scaled(
            &mut batch,
            ids_buf.view(),
            self.embed_tokens.view(),
            ts.hidden.view(),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        if !images.is_empty()
            && let (Some(vs), Some(vemb)) = (vis_scratch.as_ref(), ts.vision_embeds.as_ref())
        {
            self.encode_and_scatter_images(
                &mut batch,
                vs,
                vemb.view(),
                ts.hidden.view(),
                images,
                &patch_bufs,
            )?;
        }

        // 2. Per-Layer Embeddings (computed AFTER vision embeddings are scattered into `hidden`)
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_gather_scaled(
                &mut batch,
                ids_buf.view(),
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            self.kernels.linear_bf16(
                &mut batch,
                ts.hidden.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_s as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        // 3. Non-KV-shared layers (`0..first_shared`) on full `[total_s]` sequence with
        //    `StateSplit`
        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (k_dst, v_dst) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => {
                        (ts.shared_sl_k.view(), ts.shared_sl_v.view())
                    }
                    LayerAttentionType::FullAttention => {
                        (ts.shared_fl_k.view(), ts.shared_fl_v.view())
                    }
                }
            } else {
                (ts.k.view(), ts.v.view())
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_non_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                k_dst,
                v_dst,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                pos_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                total_s as u32,
                s_state as u32,
            )?;
        }

        // 4. Exact last-token slice before KV-shared layers
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            1,
            d as u32,
            1,
            (total_s * d) as u32,
            d as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                1,
                ple_dim as u32,
                num_layers as u32,
                (total_s * ple_dim) as u32,
                ple_dim as u32,
            )?;
        }
        batch.barrier()?;

        // 5. KV-shared layers (`first_shared..num_layers`) on `S = 1` ONLY!
        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, k_src, v_src) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    ts.shared_sl_k.view(),
                    ts.shared_sl_v.view(),
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    ts.shared_fl_k.view(),
                    ts.shared_fl_v.view(),
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * ple_dim * 2, ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                k_src,
                v_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_row_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                total_s as u32,
            )?;
        }

        // 6. Final RMSNorm directly into host-visible `out_host`
        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            1,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        let bytes = &ts.out_host.as_bytes()?[..d * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect())
    }

    /// Multi-question zero-copy shared-prefix fast path:
    /// 1. State pass (`0..first_shared`): encodes shared state (+ any images ONCE!) into per-layer
    ///    `state_k[l] / state_v[l]`. Completely skips KV-shared layers (`first_shared..`)!
    /// 2. Batched question pass (`0..first_shared`): packs all `Q` questions into `total_q` tokens
    ///    and attends over `state_k[l]/v[l]` + each question's own KV with ZERO state KV copy.
    /// 3. Exact last-token slice (`total_q -> Q` rows) before `first_shared`.
    /// 4. Batched KV-shared layers (`first_shared..num_layers`) on ONLY `Q` rows!
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn forward_shared_prefix(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        questions: &[&[u32]],
    ) -> Result<Vec<bf16>> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let s_state = state_ids.len();
        let num_q = questions.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;

        let mut llm_state_ids = Vec::with_capacity(s_state);
        for &id in state_ids {
            llm_state_ids.push(if !images.is_empty() && id == img_tok {
                pad_tok
            } else {
                id
            });
        }

        let mut q_all_ids = Vec::new();
        let mut q_pos_ids = Vec::new();
        let mut q_owner = Vec::new();
        let mut q_starts = Vec::with_capacity(num_q);
        let mut q_lens = Vec::with_capacity(num_q);
        let mut last_row_indices = Vec::with_capacity(num_q);
        let mut last_pos_ids = Vec::with_capacity(num_q);
        let mut last_owner = Vec::with_capacity(num_q);
        let mut max_q_len = 0_usize;

        for (r, q) in questions.iter().enumerate() {
            let start = q_all_ids.len();
            let qlen = q.len();
            max_q_len = max_q_len.max(qlen);
            q_starts.push(start as u32);
            q_lens.push(qlen as u32);
            q_all_ids.extend_from_slice(q);
            for offset in 0..qlen {
                q_pos_ids.push((s_state + offset) as u32);
                q_owner.push(r as u32);
            }
            last_row_indices.push((start + qlen - 1) as u32);
            last_pos_ids.push((s_state + qlen - 1) as u32);
            last_owner.push(r as u32);
        }

        let total_q = q_all_ids.len();
        let max_pos = s_state + max_q_len;
        let state_pos: Vec<u32> = (0..s_state as u32).collect();
        let max_seq = s_state.max(total_q);

        let dev = self.dev.as_ref();
        let state_ids_buf = dev.device_buffer_from_slice(&llm_state_ids)?;
        let state_pos_buf = dev.device_buffer_from_slice(&state_pos)?;
        let q_ids_buf = dev.device_buffer_from_slice(&q_all_ids)?;
        let q_pos_buf = dev.device_buffer_from_slice(&q_pos_ids)?;
        let q_owner_buf = dev.device_buffer_from_slice(&q_owner)?;
        let q_starts_buf = dev.device_buffer_from_slice(&q_starts)?;
        let q_lens_buf = dev.device_buffer_from_slice(&q_lens)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_row_indices)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos_ids)?;
        let last_owner_buf = dev.device_buffer_from_slice(&last_owner)?;
        let patch_bufs: Vec<B::Buffer> = images
            .iter()
            .map(|im| dev.device_buffer_from_slice(&im.patches_bf16))
            .collect::<std::result::Result<_, _>>()?;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        rt.rope.ensure_capacity(dev, tc, max_pos)?;
        if rt.text.is_none() {
            rt.text = Some(TextScratch::allocate(
                dev,
                tc,
                self.vision.is_some(),
                max_seq.next_power_of_two().max(512),
                num_q.next_power_of_two().max(32),
                s_state.next_power_of_two().max(512),
            )?);
        }
        if let Some(ts) = rt.text.as_mut() {
            ts.ensure_capacity(dev, tc, self.vision.is_some(), max_seq, num_q, s_state)?;
        }
        if !images.is_empty()
            && let Some(vis) = &self.vision
        {
            let max_p = images
                .iter()
                .map(|im| im.patch_w * im.patch_h)
                .max()
                .unwrap_or(2520);
            match rt.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    rt.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?)
                }
            }
        }

        let RuntimeScratch {
            rope,
            text: Some(ts),
            vision: vis_scratch,
        } = &mut *rt
        else {
            unreachable!();
        };

        let mut batch = dev.begin_batch()?;

        // ===================================================================
        // PASS 1: Shared State Prefix (`0..first_shared`)
        // ===================================================================
        self.kernels.embed_gather_scaled(
            &mut batch,
            state_ids_buf.view(),
            self.embed_tokens.view(),
            ts.hidden.view(),
            s_state as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        if !images.is_empty()
            && let (Some(vs), Some(vemb)) = (vis_scratch.as_ref(), ts.vision_embeds.as_ref())
        {
            self.encode_and_scatter_images(
                &mut batch,
                vs,
                vemb.view(),
                ts.hidden.view(),
                images,
                &patch_bufs,
            )?;
        }

        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_gather_scaled(
                &mut batch,
                state_ids_buf.view(),
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                s_state as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            self.kernels.linear_bf16(
                &mut batch,
                ts.hidden.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                s_state as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                s_state as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        let mut sl_state_src: usize = 0;
        let mut fl_state_src: usize = 0;
        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => sl_state_src = l,
                    LayerAttentionType::FullAttention => fl_state_src = l,
                }
            }
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * s_state * ple_dim * 2, s_state * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_non_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                ts.state_k[l].view(),
                ts.state_v[l].view(),
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                state_pos_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                0, // full bidirectional over state
            )?;
        }

        // ===================================================================
        // PASS 2: Batched Questions (`0..first_shared`) over Frozen State KV
        // ===================================================================
        self.kernels.embed_gather_scaled(
            &mut batch,
            q_ids_buf.view(),
            self.embed_tokens.view(),
            ts.hidden.view(),
            total_q as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_gather_scaled(
                &mut batch,
                q_ids_buf.view(),
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            batch.barrier()?;
            self.kernels.linear_bf16(
                &mut batch,
                ts.hidden.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_q as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (kq_dst, vq_dst) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => {
                        (ts.shared_sl_k.view(), ts.shared_sl_v.view())
                    }
                    LayerAttentionType::FullAttention => {
                        (ts.shared_fl_k.view(), ts.shared_fl_v.view())
                    }
                }
            } else {
                (ts.k.view(), ts.v.view())
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_q * ple_dim * 2, total_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_non_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                ts.state_k[l].view(),
                ts.state_v[l].view(),
                kq_dst,
                vq_dst,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                q_pos_buf.view(),
                q_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                total_q as u32,
            )?;
        }

        // ===================================================================
        // PASS 3: Exact Last-Token Slice (`total_q -> Q`) + KV-Shared Layers
        // ===================================================================
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            num_q as u32,
            d as u32,
            1,
            (total_q * d) as u32,
            (num_q * d) as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                num_q as u32,
                ple_dim as u32,
                num_layers as u32,
                (total_q * ple_dim) as u32,
                (num_q * ple_dim) as u32,
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, ks_src, vs_src, kq_src, vq_src) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    ts.state_k[sl_state_src].view(),
                    ts.state_v[sl_state_src].view(),
                    ts.shared_sl_k.view(),
                    ts.shared_sl_v.view(),
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    ts.state_k[fl_state_src].view(),
                    ts.state_v[fl_state_src].view(),
                    ts.shared_fl_k.view(),
                    ts.shared_fl_v.view(),
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * num_q * ple_dim * 2, num_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                ks_src,
                vs_src,
                kq_src,
                vq_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_pos_buf.view(),
                last_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                num_q as u32,
            )?;
        }

        // Final RMSNorm directly into host-visible `out_host` (`[num_q, D]`)
        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            num_q as u32,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        let bytes = &ts.out_host.as_bytes()?[..num_q * d * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect())
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_dst: B::View<'_>,
        v_dst: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
        split: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.linear_bf16(
            batch,
            B::reborrow(norm_buf),
            qkv_proj.view(),
            B::reborrow(qkv_buf),
            seq_len,
            qkv_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.qkv_norm_rope_split(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            pos_ids,
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            B::reborrow(k_dst),
            B::reborrow(v_dst),
            QkvNormRopeSplitParams {
                s: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_dst,
            v_dst,
            B::reborrow(attn_out),
            PrefixBidirSdpaParams {
                q_len: seq_len,
                kv_len: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                split,
                scale: 1.0,
                _pad: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, seq_len,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_src: B::View<'_>,
        v_src: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        last_pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        kv_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            1,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.linear_bf16(
            batch,
            B::reborrow(norm_buf),
            q_proj.view(),
            B::reborrow(q_buf),
            1,
            q_dim,
            d,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(q_buf),
            Some(layer.q_norm.view()),
            B::reborrow(q_buf),
            n_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.rope_half(
            batch,
            B::reborrow(q_buf),
            last_pos_ids,
            cos_tbl,
            sin_tbl,
            1,
            n_heads,
            hd,
        )?;
        batch.barrier()?;

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_src,
            v_src,
            B::reborrow(attn_out),
            PrefixBidirSdpaParams {
                q_len: 1,
                kv_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                split: 0,
                scale: 1.0,
                _pad: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, 1,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_batched(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        kq_dst: B::View<'_>,
        vq_dst: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        q_pos_ids: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        state_len: u32,
        total_q: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            total_q,
            d,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.linear_bf16(
            batch,
            B::reborrow(norm_buf),
            qkv_proj.view(),
            B::reborrow(qkv_buf),
            total_q,
            qkv_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.qkv_norm_rope_split(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            q_pos_ids,
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            B::reborrow(kq_dst),
            B::reborrow(vq_dst),
            QkvNormRopeSplitParams {
                s: total_q,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        self.kernels.shared_prefix_sdpa(
            batch,
            q_buf,
            k_state,
            v_state,
            kq_dst,
            vq_dst,
            q_owner,
            q_starts,
            q_lens,
            B::reborrow(attn_out),
            SharedPrefixSdpaParams {
                total_q_tokens: total_q,
                state_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, total_q,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_shared_layer_batched(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q: B::View<'_>,
        v_q: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        last_pos_ids: B::View<'_>,
        last_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        state_len: u32,
        num_q: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            num_q,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.linear_bf16(
            batch,
            B::reborrow(norm_buf),
            q_proj.view(),
            B::reborrow(q_buf),
            num_q,
            q_dim,
            d,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(q_buf),
            Some(layer.q_norm.view()),
            B::reborrow(q_buf),
            num_q * n_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.rope_half(
            batch,
            B::reborrow(q_buf),
            last_pos_ids,
            cos_tbl,
            sin_tbl,
            num_q,
            n_heads,
            hd,
        )?;
        batch.barrier()?;

        self.kernels.shared_prefix_sdpa(
            batch,
            q_buf,
            k_state,
            v_state,
            k_q,
            v_q,
            last_owner,
            q_starts,
            q_lens,
            B::reborrow(attn_out),
            SharedPrefixSdpaParams {
                total_q_tokens: num_q,
                state_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, num_q,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_post_attn_ffn_ple(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let q_dim = (tc.num_attention_heads * layer.head_dim) as u32;
        let inter = layer.inter_dim as u32;
        let ple_dim = tc.hidden_size_per_layer_input as u32;
        let eps = tc.rms_norm_eps;
        let total_d = seq_len * d;

        // Post-attention projection + post_attn_layernorm + fused residual_add + pre_ff_layernorm
        self.kernels.linear_bf16(
            batch,
            attn_out,
            layer.o_proj.view(),
            B::reborrow(o_out),
            seq_len,
            d,
            q_dim,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(o_out),
            Some(layer.post_attention_layernorm.view()),
            B::reborrow(o_out),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.residual_add_rmsnorm(
            batch,
            B::reborrow(hidden),
            B::reborrow(o_out),
            layer.pre_feedforward_layernorm.view(),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
            1.0,
        )?;
        batch.barrier()?;

        // Fused gate+up projection -> split GeGLU -> down projection -> post_ff_layernorm
        self.kernels.linear_bf16(
            batch,
            norm_buf,
            layer.gate_up_proj.view(),
            B::reborrow(gate_up),
            seq_len,
            inter * 2,
            d,
        )?;
        batch.barrier()?;
        self.kernels
            .geglu_split(batch, gate_up, B::reborrow(ff_mid), seq_len, inter)?;
        batch.barrier()?;
        self.kernels.linear_bf16(
            batch,
            ff_mid,
            layer.down_proj.view(),
            B::reborrow(o_out),
            seq_len,
            d,
            inter,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(o_out),
            Some(layer.post_feedforward_layernorm.view()),
            B::reborrow(o_out),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;

        if let (Some(lple), Some((ple_in, ple_gate))) = (&layer.ple, ple_view) {
            self.kernels.residual_add_scaled(
                batch,
                B::reborrow(hidden),
                B::reborrow(o_out),
                total_d,
                1.0,
            )?;
            batch.barrier()?;

            self.kernels.linear_bf16(
                batch,
                B::reborrow(hidden),
                lple.input_gate.view(),
                B::reborrow(ple_gate),
                seq_len,
                ple_dim,
                d,
            )?;
            batch.barrier()?;
            self.kernels.geglu_mul(
                batch,
                B::reborrow(ple_gate),
                ple_in,
                B::reborrow(ple_gate),
                seq_len * ple_dim,
            )?;
            batch.barrier()?;
            self.kernels.linear_bf16(
                batch,
                ple_gate,
                lple.projection.view(),
                B::reborrow(o_out),
                seq_len,
                d,
                ple_dim,
            )?;
            batch.barrier()?;
            self.kernels.rmsnorm(
                batch,
                B::reborrow(o_out),
                Some(lple.post_norm.view()),
                B::reborrow(o_out),
                seq_len,
                d,
                eps,
            )?;
            batch.barrier()?;
            self.kernels
                .residual_add_scaled(batch, hidden, o_out, total_d, layer.layer_scalar)?;
        } else {
            self.kernels
                .residual_add_scaled(batch, hidden, o_out, total_d, layer.layer_scalar)?;
        }
        batch.barrier()?;
        Ok(())
    }
}

fn load_bf16_buf<B: Backend>(dev: &B, repo: &SafetensorsRepo, name: &str) -> Result<B::Buffer> {
    let meta = repo.meta(name).ok_or_else(|| StrandsDeciderError::Weight {
        name: name.to_owned(),
        reason: "tensor not found".to_owned(),
    })?;
    match meta.dtype {
        StDtype::BF16 => Ok(repo.load_buffer(dev, name)?.1),
        StDtype::F32 => {
            let (_, raw) = repo.read_vec(name)?;
            let out: Vec<u16> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| bf16::from_f32(f32::from_le_bytes(b)).to_bits())
                .collect();
            Ok(dev.buffer_from_slice(&out)?)
        }
        other => Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?} (expected BF16 or F32)"),
        }),
    }
}

/// Concatenates multiple row-major BF16/F32 weight matrices along axis 0 into a single contiguous
/// GPU buffer at load time (zero extra VRAM; enables fused QKV & Gate+Up GEMM dispatches).
fn load_concat_bf16_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    names: &[&str],
) -> Result<B::Buffer> {
    let mut total_bytes = 0_usize;
    for &name in names {
        let meta = repo.meta(name).ok_or_else(|| StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: "tensor not found".to_owned(),
        })?;
        let elems: usize = meta.shape.iter().product();
        total_bytes += elems * 2;
    }
    let mut combined = Vec::with_capacity(total_bytes);
    for &name in names {
        let (meta, raw) = repo.read_vec(name)?;
        match meta.dtype {
            StDtype::BF16 => combined.extend_from_slice(&raw),
            StDtype::F32 => {
                for &b in raw.as_chunks::<4>().0 {
                    let bits = bf16::from_f32(f32::from_le_bytes(b))
                        .to_bits()
                        .to_le_bytes();
                    combined.extend_from_slice(&bits);
                }
            }
            other => {
                return Err(StrandsDeciderError::Weight {
                    name: name.to_owned(),
                    reason: format!("unsupported tensor dtype {other:?} (expected BF16 or F32)"),
                });
            }
        }
    }
    Ok(dev.buffer_from_slice(&combined)?)
}

fn load_bf16_vec(repo: &SafetensorsRepo, name: &str) -> Result<Vec<bf16>> {
    let (meta, raw) = repo.read_vec(name)?;
    match meta.dtype {
        StDtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()),
        StDtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| bf16::from_f32(f32::from_le_bytes(b)))
            .collect()),
        other => Err(StrandsDeciderError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?} (expected BF16 or F32)"),
        }),
    }
}
