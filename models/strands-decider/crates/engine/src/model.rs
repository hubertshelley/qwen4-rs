//! Native Metal 4 / CUDA Gemma 4 Strands Decider v2 inference engine (`clade:RFC-135`).
//!
//! Supports E2B, E4B, 12B, and 31B dense checkpoints with:
//! - Full Per-Layer Embeddings (PLE) + KV-Sharing + Double-Wide MLP
//! - `prefix_bidir` attention (no sliding window, bidirectional state & question)
//! - Zero-copy multi-question shared-prefix KV caching
//! - Mathematically exact last-token slicing ahead of KV-shared layers (cutting E2B FLOPs > 3x)

use std::{path::Path, sync::Arc, time::Instant};

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tokenizers::Tokenizer;

use crate::{
    codes::MAX_CODES,
    config::{LayerAttentionType, StrandsDeciderConfig},
    error::{Result, StrandsDeciderError},
    kernels::{Gemma4DeciderKernels, StrandsDeciderBackend},
    params::{PrefixBidirSdpaParams, SharedPrefixSdpaParams},
    prompt::{RenderedRequest, render_request},
    readout::{code_probabilities, format_answer, readout_logits_bf16},
    request::{DecideRequest, DecideResponse, DecideUsage, OrderedMap},
};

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

struct DeciderLayer<B: Backend> {
    attn_type: LayerAttentionType,
    head_dim: usize,
    kv_heads: usize,
    inter_dim: usize,
    stores_shared_kv: bool,
    input_layernorm: B::Buffer,
    q_proj: B::Buffer,
    q_norm: B::Buffer,
    k_proj: Option<B::Buffer>,
    v_proj: Option<B::Buffer>,
    k_norm: Option<B::Buffer>,
    o_proj: B::Buffer,
    post_attention_layernorm: B::Buffer,
    pre_feedforward_layernorm: B::Buffer,
    gate_proj: B::Buffer,
    up_proj: B::Buffer,
    down_proj: B::Buffer,
    post_feedforward_layernorm: B::Buffer,
    ple: Option<LayerPleWeights<B>>,
    layer_scalar: f32,
}

impl<B: Backend> DeciderLayer<B> {
    fn memory_bytes(&self) -> usize {
        let mut total = self.input_layernorm.len_bytes()
            + self.q_proj.len_bytes()
            + self.q_norm.len_bytes()
            + self.k_proj.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.v_proj.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.k_norm.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.o_proj.len_bytes()
            + self.post_attention_layernorm.len_bytes()
            + self.pre_feedforward_layernorm.len_bytes()
            + self.gate_proj.len_bytes()
            + self.up_proj.len_bytes()
            + self.down_proj.len_bytes()
            + self.post_feedforward_layernorm.len_bytes();
        if let Some(ple) = &self.ple {
            total +=
                ple.input_gate.len_bytes() + ple.projection.len_bytes() + ple.post_norm.len_bytes();
        }
        total
    }
}

/// GPU-resident Gemma 4 Strands Decider v2 model (`E2B` / `E4B` / `12B` / `31B`).
pub struct StrandsDeciderModel<B: Backend> {
    dev: Arc<B>,
    config: StrandsDeciderConfig,
    kernels: Gemma4DeciderKernels<B>,
    tokenizer: Tokenizer,
    embed_tokens: B::Buffer,
    ple: Option<PleWeights<B>>,
    layers: Vec<DeciderLayer<B>>,
    final_norm: B::Buffer,
    readout_weight: Vec<bf16>,
    memory_bytes: usize,
}

impl<B: Backend> std::fmt::Debug for StrandsDeciderModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrandsDeciderModel")
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.config.text.hidden_size)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
    /// Loads a Strands Decider v2 checkpoint directory onto `dev`.
    ///
    /// Automatically skips unused `audio_tower.*`, `vision_tower.*`, and redundant `k_proj` /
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
        // Match `strands_decider.core.tokenizer.prepare_tokenizer`: treat special-token strings in
        // caller text as plain text so only explicitly injected control IDs become control tokens.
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

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for (i, &attn_type) in tc.layer_types.iter().enumerate() {
            let lp = format!("{pfx}.layers.{i}");
            let (head_dim, kv_heads, k_eq_v) = tc.layer_attn_dims(i);
            let is_kv_shared = tc.is_kv_shared_layer(i);
            let stores_shared_kv = tc.stores_shared_kv(i);
            let inter_dim = tc.layer_intermediate_size(i);

            let (k_proj, v_proj, k_norm) = if is_kv_shared {
                (None, None, None)
            } else {
                let kp = load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.self_attn.k_proj.weight"),
                )?;
                let kn = load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.self_attn.k_norm.weight"),
                )?;
                let vp_key = format!("{lp}.self_attn.v_proj.weight");
                let vp = if !k_eq_v && repo.contains(&vp_key) {
                    Some(load_bf16_buf(dev.as_ref(), &repo, &vp_key)?)
                } else {
                    None
                };
                (Some(kp), vp, Some(kn))
            };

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

            let scalar_key = format!("{lp}.layer_scalar");
            let layer_scalar = if repo.contains(&scalar_key) {
                load_bf16_vec(&repo, &scalar_key)?
                    .first()
                    .map_or(1.0, |v| v.to_f32())
            } else {
                1.0
            };

            layers.push(DeciderLayer {
                attn_type,
                head_dim,
                kv_heads,
                inter_dim,
                stores_shared_kv,
                input_layernorm: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.input_layernorm.weight"),
                )?,
                q_proj: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.self_attn.q_proj.weight"),
                )?,
                q_norm: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.self_attn.q_norm.weight"),
                )?,
                k_proj,
                v_proj,
                k_norm,
                o_proj: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.self_attn.o_proj.weight"),
                )?,
                post_attention_layernorm: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?,
                pre_feedforward_layernorm: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.pre_feedforward_layernorm.weight"),
                )?,
                gate_proj: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.mlp.gate_proj.weight"),
                )?,
                up_proj: load_bf16_buf(dev.as_ref(), &repo, &format!("{lp}.mlp.up_proj.weight"))?,
                down_proj: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.mlp.down_proj.weight"),
                )?,
                post_feedforward_layernorm: load_bf16_buf(
                    dev.as_ref(),
                    &repo,
                    &format!("{lp}.post_feedforward_layernorm.weight"),
                )?,
                ple: layer_ple,
                layer_scalar,
            });
        }

        let final_norm = load_bf16_buf(dev.as_ref(), &repo, &format!("{pfx}.norm.weight"))?;

        let mut memory_bytes = embed_tokens.len_bytes() + final_norm.len_bytes();
        if let Some(p) = &ple {
            memory_bytes += p.embed_tokens_per_layer.len_bytes()
                + p.per_layer_model_projection.len_bytes()
                + p.per_layer_projection_norm.len_bytes();
        }
        for l in &layers {
            memory_bytes += l.memory_bytes();
        }

        Ok(Self {
            dev,
            config,
            kernels,
            tokenizer,
            embed_tokens,
            ple,
            layers,
            final_norm,
            readout_weight,
            memory_bytes,
        })
    }

    /// Returns the combined checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &StrandsDeciderConfig {
        &self.config
    }

    /// Returns the loaded Gemma 4 tokenizer (configured with `encode_special_tokens = true`).
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Approximate GPU memory footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Evaluates a System-One [`DecideRequest`] end-to-end and returns calibrated answers.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, context overflow, or GPU execution
    /// error.
    pub fn decide(&self, request: &DecideRequest, model_id: &str) -> Result<DecideResponse> {
        let t0 = Instant::now();
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let hidden_rows = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;
        let softcap = self.config.decision.final_logit_softcapping;
        let temp = self.config.decision.temperature;

        let mut answers = OrderedMap::new();
        for (q_idx, rq) in rendered.questions.iter().enumerate() {
            let h_row = &hidden_rows[q_idx * d..(q_idx + 1) * d];
            let all_logits = readout_logits_bf16(&self.readout_weight, h_row, d);
            let probs = code_probabilities(&all_logits[..rq.codes.len()], softcap, temp);
            answers.push(rq.name.clone(), format_answer(rq, &probs));
        }

        let state_tokens = rendered.state_ids.len();
        let question_tokens: usize = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.len())
            .sum();

        Ok(DecideResponse {
            model: model_id.to_owned(),
            answers,
            usage: DecideUsage {
                state_tokens,
                question_tokens,
                total_tokens: state_tokens + question_tokens,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
        })
    }

    /// Runs GPU forward on pre-tokenized `state_ids` + `question_ids_list`, returning each
    /// question's final-norm hidden vector (`[Q, D]` in BF16) AND calibrated probabilities.
    ///
    /// Exposed for direct golden-vector parity testing against `golden_vectors.jsonl`.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn forward_token_ids(
        &self,
        state_ids: &[u32],
        questions_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        let hidden_rows = if questions_ids.len() == 1 {
            self.forward_single(state_ids, questions_ids[0])?
        } else {
            self.forward_shared_prefix(state_ids, questions_ids)?
        };
        let d = self.config.text.hidden_size;
        let softcap = self.config.decision.final_logit_softcapping;
        let temp = self.config.decision.temperature;
        let mut out = Vec::with_capacity(questions_ids.len());
        for (i, &k) in option_counts.iter().enumerate() {
            let h_row = &hidden_rows[i * d..(i + 1) * d];
            let logits = readout_logits_bf16(&self.readout_weight, h_row, d);
            out.push(code_probabilities(&logits[..k], softcap, temp));
        }
        Ok(out)
    }

    fn forward_rendered(&self, rendered: &RenderedRequest) -> Result<Vec<bf16>> {
        if rendered.questions.len() == 1 {
            self.forward_single(&rendered.state_ids, &rendered.questions[0].question_ids)
        } else {
            let qs: Vec<&[u32]> = rendered
                .questions
                .iter()
                .map(|q| q.question_ids.as_slice())
                .collect();
            self.forward_shared_prefix(&rendered.state_ids, &qs)
        }
    }

    /// Single-question fast path: one `StateSplit` pass over layers `0..first_kv_shared`, then
    /// exact slice to `S = 1` (last token only!) across all `num_kv_shared_layers` layers.
    #[allow(clippy::cast_precision_loss)]
    fn forward_single(&self, state_ids: &[u32], question_ids: &[u32]) -> Result<Vec<bf16>> {
        let s_state = state_ids.len();
        let total_s = s_state + question_ids.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let n_heads = tc.num_attention_heads;
        let eps = tc.rms_norm_eps;

        let mut all_ids = Vec::with_capacity(total_s);
        all_ids.extend_from_slice(state_ids);
        all_ids.extend_from_slice(question_ids);
        let pos_all: Vec<u32> = (0..total_s as u32).collect();
        let last_pos = [(total_s - 1) as u32];

        let (sl_cos, sl_sin) = crate::config::Gemma4DeciderTextConfig::build_rope_tables(
            total_s,
            tc.head_dim,
            &tc.rope_parameters.sliding_attention,
        );
        let (fl_cos, fl_sin) = crate::config::Gemma4DeciderTextConfig::build_rope_tables(
            total_s,
            tc.global_head_dim,
            &tc.rope_parameters.full_attention,
        );

        let dev = self.dev.as_ref();
        let ids_buf = dev.buffer_from_slice(&all_ids)?;
        let pos_buf = dev.buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.buffer_from_slice(&last_pos)?;
        let sl_cos_buf = dev.buffer_from_slice(&sl_cos)?;
        let sl_sin_buf = dev.buffer_from_slice(&sl_sin)?;
        let fl_cos_buf = dev.buffer_from_slice(&fl_cos)?;
        let fl_sin_buf = dev.buffer_from_slice(&fl_sin)?;

        let max_q_dim = (n_heads * tc.head_dim).max(n_heads * tc.global_head_dim);
        let max_kv_heads = tc.num_key_value_heads.max(
            tc.num_global_key_value_heads
                .unwrap_or(tc.num_key_value_heads),
        );
        let max_kv_dim = (max_kv_heads * tc.head_dim).max(max_kv_heads * tc.global_head_dim);
        let max_inter_non_shared = (0..first_shared.max(1))
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let max_inter_shared = (first_shared..num_layers)
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);

        let hidden_full = dev.alloc_buffer(total_s * d * 2, Placement::Device)?;
        let hidden_sliced = dev.alloc_buffer(d * 2, Placement::Device)?;
        let norm_buf = dev.alloc_buffer(total_s * d * 2, Placement::Device)?;
        let q_buf = dev.alloc_buffer(total_s * max_q_dim * 2, Placement::Device)?;
        let k_buf = dev.alloc_buffer(total_s * max_kv_dim * 2, Placement::Device)?;
        let v_buf = dev.alloc_buffer(total_s * max_kv_dim * 2, Placement::Device)?;
        let attn_out = dev.alloc_buffer(total_s * max_q_dim * 2, Placement::Device)?;
        let o_out = dev.alloc_buffer(total_s * d * 2, Placement::Device)?;

        let mlp_elems = (total_s * max_inter_non_shared).max(max_inter_shared);
        let gate_buf = dev.alloc_buffer(mlp_elems * 2, Placement::Device)?;
        let up_buf = dev.alloc_buffer(mlp_elems * 2, Placement::Device)?;

        // Dedicated shared KV storage for sliding & full attention (written once at layers 13 & 14
        // on E2B).
        let shared_sl_k = dev.alloc_buffer(
            total_s * tc.num_key_value_heads * tc.head_dim * 2,
            Placement::Device,
        )?;
        let shared_sl_v = dev.alloc_buffer(
            total_s * tc.num_key_value_heads * tc.head_dim * 2,
            Placement::Device,
        )?;
        let fl_kv_h = tc
            .num_global_key_value_heads
            .unwrap_or(tc.num_key_value_heads);
        let shared_fl_k = dev.alloc_buffer(
            total_s * fl_kv_h * tc.global_head_dim * 2,
            Placement::Device,
        )?;
        let shared_fl_v = dev.alloc_buffer(
            total_s * fl_kv_h * tc.global_head_dim * 2,
            Placement::Device,
        )?;

        // Optional PLE buffers.
        let ple_bufs = if ple_dim > 0 {
            let ple_total = total_s * num_layers * ple_dim;
            let ple_gate_elems = total_s * ple_dim;
            Some((
                dev.alloc_buffer(ple_total * 2, Placement::Device)?, // tok_ple
                dev.alloc_buffer(ple_total * 2, Placement::Device)?, // ctx_ple
                dev.alloc_buffer(ple_total * 2, Placement::Device)?, // layer_major_ple [L, S, P]
                dev.alloc_buffer(num_layers * ple_dim * 2, Placement::Device)?, /* sliced_ple
                                                                      * [L, 1, P] */
                dev.alloc_buffer(ple_gate_elems * 2, Placement::Device)?, // ple_gate
            ))
        } else {
            None
        };

        let out_host = dev.alloc_buffer(d * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;

        // 1. Embeddings + PLE setup.
        self.kernels.embed_gather_scaled(
            &mut batch,
            ids_buf.view(),
            self.embed_tokens.view(),
            hidden_full.view(),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        if let (Some(ple_w), Some((tok_ple, ctx_ple, layer_ple, _, _))) = (&self.ple, &ple_bufs) {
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
            batch.barrier()?;
            self.kernels.linear(
                &mut batch,
                hidden_full.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
                (d as f32).sqrt().recip(),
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
            )?;
        }
        batch.barrier()?;

        // 2. Layers 0 .. first_kv_shared on full sequence `total_s` under `StateSplit`.
        for (idx, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_buf, sin_buf, dst_k, dst_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    let (dk, dv) = if layer.stores_shared_kv {
                        (shared_sl_k.view(), shared_sl_v.view())
                    } else {
                        (k_buf.view(), v_buf.view())
                    };
                    (&sl_cos_buf, &sl_sin_buf, dk, dv)
                }
                LayerAttentionType::FullAttention => {
                    let (dk, dv) = if layer.stores_shared_kv {
                        (shared_fl_k.view(), shared_fl_v.view())
                    } else {
                        (k_buf.view(), v_buf.view())
                    };
                    (&fl_cos_buf, &fl_sin_buf, dk, dv)
                }
            };
            let ple_slice = ple_bufs.as_ref().map(|(_, _, layer_ple, _, ple_gate)| {
                let off = idx * total_s * ple_dim * 2;
                (layer_ple.slice(off, total_s * ple_dim * 2), ple_gate.view())
            });
            let ple_view = match ple_slice {
                Some((Ok(pv), pg)) => Some((pv, pg)),
                Some((Err(e), _)) => return Err(e.into()),
                None => None,
            };

            self.encode_non_shared_layer_single(
                &mut batch,
                layer,
                hidden_full.view(),
                norm_buf.view(),
                q_buf.view(),
                dst_k,
                dst_v,
                attn_out.view(),
                o_out.view(),
                gate_buf.view(),
                up_buf.view(),
                pos_buf.view(),
                cos_buf.view(),
                sin_buf.view(),
                ple_view,
                total_s as u32,
                s_state as u32,
            )?;
        }

        // 3. Exact last-token slice before KV-shared layers (`total_s` -> `1`!).
        let final_hidden_view = if first_shared < num_layers {
            self.kernels.gather_rows(
                &mut batch,
                hidden_full.view(),
                last_row_buf.view(),
                hidden_sliced.view(),
                1,
                d as u32,
                1,
                (total_s * d) as u32,
                d as u32,
            )?;
            if let Some((_, _, layer_ple, sliced_ple, _)) = &ple_bufs {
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

            for (idx, layer) in self.layers.iter().enumerate().skip(first_shared) {
                let (cos_buf, sin_buf, sk, sv) = match layer.attn_type {
                    LayerAttentionType::SlidingAttention => (
                        &sl_cos_buf,
                        &sl_sin_buf,
                        shared_sl_k.view(),
                        shared_sl_v.view(),
                    ),
                    LayerAttentionType::FullAttention => (
                        &fl_cos_buf,
                        &fl_sin_buf,
                        shared_fl_k.view(),
                        shared_fl_v.view(),
                    ),
                };
                let ple_view = match &ple_bufs {
                    Some((_, _, _, sliced_ple, ple_gate)) => {
                        let off = idx * ple_dim * 2;
                        Some((sliced_ple.slice(off, ple_dim * 2)?, ple_gate.view()))
                    }
                    None => None,
                };
                self.encode_shared_layer_single(
                    &mut batch,
                    layer,
                    hidden_sliced.view(),
                    norm_buf.view(),
                    q_buf.view(),
                    sk,
                    sv,
                    attn_out.view(),
                    o_out.view(),
                    gate_buf.view(),
                    up_buf.view(),
                    last_row_buf.view(),
                    cos_buf.view(),
                    sin_buf.view(),
                    ple_view,
                    total_s as u32,
                )?;
            }
            hidden_sliced.view()
        } else {
            hidden_full.slice((total_s - 1) * d * 2, d * 2)?
        };

        // 4. Final RMSNorm on the single last token -> host readback buffer.
        self.kernels.rmsnorm(
            &mut batch,
            final_hidden_view,
            Some(self.final_norm.view()),
            out_host.view(),
            1,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        let mut bits = vec![0_u16; d];
        out_host.read_into(&mut bits)?;
        Ok(bits.into_iter().map(bf16::from_bits).collect())
    }

    /// Multi-question shared-prefix fast path (`Q > 1`):
    /// - Pass A encodes `state_ids` ONCE through ONLY layers `0..first_kv_shared` (skipping all
    ///   KV-shared layers completely!).
    /// - Pass B packs all `Q` questions (zero padding!), reads `K_state/V_state` with zero copies,
    ///   then slices to ONLY `Q` last tokens ahead of `first_kv_shared`!
    #[allow(clippy::cast_precision_loss)]
    fn forward_shared_prefix(
        &self,
        state_ids: &[u32],
        questions_ids: &[&[u32]],
    ) -> Result<Vec<bf16>> {
        let s_state = state_ids.len();
        let num_q = questions_ids.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let n_heads = tc.num_attention_heads;
        let eps = tc.rms_norm_eps;

        let mut q_all_ids = Vec::new();
        let mut q_pos_ids = Vec::new();
        let mut q_owner = Vec::new();
        let mut q_starts = Vec::with_capacity(num_q);
        let mut q_lens = Vec::with_capacity(num_q);
        let mut last_rows = Vec::with_capacity(num_q);
        let mut last_pos_ids = Vec::with_capacity(num_q);
        let mut sliced_owners = Vec::with_capacity(num_q);
        let mut max_pos = s_state;

        for (r, q_ids) in questions_ids.iter().enumerate() {
            let start = q_all_ids.len();
            let ql = q_ids.len();
            q_starts.push(start as u32);
            q_lens.push(ql as u32);
            last_rows.push((start + ql - 1) as u32);
            last_pos_ids.push((s_state + ql - 1) as u32);
            sliced_owners.push(r as u32);
            max_pos = max_pos.max(s_state + ql);
            for (local_i, &tid) in q_ids.iter().enumerate() {
                q_all_ids.push(tid);
                q_pos_ids.push((s_state + local_i) as u32);
                q_owner.push(r as u32);
            }
        }
        let total_q = q_all_ids.len();
        let state_pos: Vec<u32> = (0..s_state as u32).collect();

        let (sl_cos, sl_sin) = crate::config::Gemma4DeciderTextConfig::build_rope_tables(
            max_pos,
            tc.head_dim,
            &tc.rope_parameters.sliding_attention,
        );
        let (fl_cos, fl_sin) = crate::config::Gemma4DeciderTextConfig::build_rope_tables(
            max_pos,
            tc.global_head_dim,
            &tc.rope_parameters.full_attention,
        );

        let dev = self.dev.as_ref();
        let sl_cos_buf = dev.buffer_from_slice(&sl_cos)?;
        let sl_sin_buf = dev.buffer_from_slice(&sl_sin)?;
        let fl_cos_buf = dev.buffer_from_slice(&fl_cos)?;
        let fl_sin_buf = dev.buffer_from_slice(&fl_sin)?;

        let max_q_dim = (n_heads * tc.head_dim).max(n_heads * tc.global_head_dim);
        let max_kv_heads = tc.num_key_value_heads.max(
            tc.num_global_key_value_heads
                .unwrap_or(tc.num_key_value_heads),
        );
        let max_kv_dim = (max_kv_heads * tc.head_dim).max(max_kv_heads * tc.global_head_dim);
        let max_inter_non_shared = (0..first_shared.max(1))
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let max_inter_shared = (first_shared..num_layers)
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);

        // Allocate persistent per-layer state KV cache ONLY for layers `0..first_shared`.
        let mut state_k_cache = Vec::with_capacity(first_shared);
        let mut state_v_cache = Vec::with_capacity(first_shared);
        for layer in self.layers.iter().take(first_shared) {
            let bytes = s_state * layer.kv_heads * layer.head_dim * 2;
            state_k_cache.push(dev.alloc_buffer(bytes, Placement::Device)?);
            state_v_cache.push(dev.alloc_buffer(bytes, Placement::Device)?);
        }

        // -------------------------------------------------------------------
        // Pass A: State Prefix Pass (layers 0 .. first_shared ONLY!)
        // -------------------------------------------------------------------
        {
            let s_ids_buf = dev.buffer_from_slice(state_ids)?;
            let s_pos_buf = dev.buffer_from_slice(&state_pos)?;
            let hidden = dev.alloc_buffer(s_state * d * 2, Placement::Device)?;
            let norm_buf = dev.alloc_buffer(s_state * d * 2, Placement::Device)?;
            let q_buf = dev.alloc_buffer(s_state * max_q_dim * 2, Placement::Device)?;
            let attn_out = dev.alloc_buffer(s_state * max_q_dim * 2, Placement::Device)?;
            let o_out = dev.alloc_buffer(s_state * d * 2, Placement::Device)?;
            let gate_buf =
                dev.alloc_buffer(s_state * max_inter_non_shared * 2, Placement::Device)?;
            let up_buf = dev.alloc_buffer(s_state * max_inter_non_shared * 2, Placement::Device)?;

            let ple_bufs = if ple_dim > 0 {
                let ple_total = s_state * num_layers * ple_dim;
                Some((
                    dev.alloc_buffer(ple_total * 2, Placement::Device)?,
                    dev.alloc_buffer(ple_total * 2, Placement::Device)?,
                    dev.alloc_buffer(ple_total * 2, Placement::Device)?,
                    dev.alloc_buffer(s_state * ple_dim * 2, Placement::Device)?,
                ))
            } else {
                None
            };

            let mut batch = dev.begin_batch()?;
            self.kernels.embed_gather_scaled(
                &mut batch,
                s_ids_buf.view(),
                self.embed_tokens.view(),
                hidden.view(),
                s_state as u32,
                d as u32,
                tc.vocab_size as u32,
                (d as f32).sqrt(),
            )?;
            if let (Some(ple_w), Some((tok_ple, ctx_ple, layer_ple, _))) = (&self.ple, &ple_bufs) {
                self.kernels.embed_gather_scaled(
                    &mut batch,
                    s_ids_buf.view(),
                    ple_w.embed_tokens_per_layer.view(),
                    tok_ple.view(),
                    s_state as u32,
                    (num_layers * ple_dim) as u32,
                    tc.vocab_size_per_layer_input as u32,
                    (ple_dim as f32).sqrt(),
                )?;
                batch.barrier()?;
                self.kernels.linear(
                    &mut batch,
                    hidden.view(),
                    ple_w.per_layer_model_projection.view(),
                    ctx_ple.view(),
                    s_state as u32,
                    (num_layers * ple_dim) as u32,
                    d as u32,
                    (d as f32).sqrt().recip(),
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
                )?;
            }
            batch.barrier()?;

            for (idx, layer) in self.layers.iter().enumerate().take(first_shared) {
                let (cos_buf, sin_buf) = match layer.attn_type {
                    LayerAttentionType::SlidingAttention => (&sl_cos_buf, &sl_sin_buf),
                    LayerAttentionType::FullAttention => (&fl_cos_buf, &fl_sin_buf),
                };
                let ple_view = match &ple_bufs {
                    Some((_, _, layer_ple, ple_gate)) => {
                        let off = idx * s_state * ple_dim * 2;
                        Some((
                            layer_ple.slice(off, s_state * ple_dim * 2)?,
                            ple_gate.view(),
                        ))
                    }
                    None => None,
                };
                self.encode_non_shared_layer_single(
                    &mut batch,
                    layer,
                    hidden.view(),
                    norm_buf.view(),
                    q_buf.view(),
                    state_k_cache[idx].view(),
                    state_v_cache[idx].view(),
                    attn_out.view(),
                    o_out.view(),
                    gate_buf.view(),
                    up_buf.view(),
                    s_pos_buf.view(),
                    cos_buf.view(),
                    sin_buf.view(),
                    ple_view,
                    s_state as u32,
                    0, // full bidirectional over state
                )?;
            }
            batch.commit_and_wait()?;
        }

        // -------------------------------------------------------------------
        // Pass B: Batched Question Pass over Frozen State KV (zero copies!)
        // -------------------------------------------------------------------
        let q_ids_buf = dev.buffer_from_slice(&q_all_ids)?;
        let q_pos_buf = dev.buffer_from_slice(&q_pos_ids)?;
        let q_owner_buf = dev.buffer_from_slice(&q_owner)?;
        let q_starts_buf = dev.buffer_from_slice(&q_starts)?;
        let q_lens_buf = dev.buffer_from_slice(&q_lens)?;
        let last_rows_buf = dev.buffer_from_slice(&last_rows)?;
        let last_pos_buf = dev.buffer_from_slice(&last_pos_ids)?;
        let sliced_owner_buf = dev.buffer_from_slice(&sliced_owners)?;

        let hidden_q = dev.alloc_buffer(total_q * d * 2, Placement::Device)?;
        let hidden_sliced = dev.alloc_buffer(num_q * d * 2, Placement::Device)?;
        let norm_buf = dev.alloc_buffer(total_q * d * 2, Placement::Device)?;
        let q_buf = dev.alloc_buffer(total_q * max_q_dim * 2, Placement::Device)?;
        let k_q_buf = dev.alloc_buffer(total_q * max_kv_dim * 2, Placement::Device)?;
        let v_q_buf = dev.alloc_buffer(total_q * max_kv_dim * 2, Placement::Device)?;
        let attn_out = dev.alloc_buffer(total_q * max_q_dim * 2, Placement::Device)?;
        let o_out = dev.alloc_buffer(total_q * d * 2, Placement::Device)?;

        let mlp_elems = (total_q * max_inter_non_shared).max(num_q * max_inter_shared);
        let gate_buf = dev.alloc_buffer(mlp_elems * 2, Placement::Device)?;
        let up_buf = dev.alloc_buffer(mlp_elems * 2, Placement::Device)?;

        let shared_sl_kq = dev.alloc_buffer(
            total_q * tc.num_key_value_heads * tc.head_dim * 2,
            Placement::Device,
        )?;
        let shared_sl_vq = dev.alloc_buffer(
            total_q * tc.num_key_value_heads * tc.head_dim * 2,
            Placement::Device,
        )?;
        let fl_kv_h = tc
            .num_global_key_value_heads
            .unwrap_or(tc.num_key_value_heads);
        let shared_fl_kq = dev.alloc_buffer(
            total_q * fl_kv_h * tc.global_head_dim * 2,
            Placement::Device,
        )?;
        let shared_fl_vq = dev.alloc_buffer(
            total_q * fl_kv_h * tc.global_head_dim * 2,
            Placement::Device,
        )?;

        let ple_bufs = if ple_dim > 0 {
            let ple_total = total_q * num_layers * ple_dim;
            Some((
                dev.alloc_buffer(ple_total * 2, Placement::Device)?,
                dev.alloc_buffer(ple_total * 2, Placement::Device)?,
                dev.alloc_buffer(ple_total * 2, Placement::Device)?,
                dev.alloc_buffer(num_layers * num_q * ple_dim * 2, Placement::Device)?,
                dev.alloc_buffer(total_q * ple_dim * 2, Placement::Device)?,
            ))
        } else {
            None
        };

        let out_host = dev.alloc_buffer(num_q * d * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;

        self.kernels.embed_gather_scaled(
            &mut batch,
            q_ids_buf.view(),
            self.embed_tokens.view(),
            hidden_q.view(),
            total_q as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        if let (Some(ple_w), Some((tok_ple, ctx_ple, layer_ple, _, _))) = (&self.ple, &ple_bufs) {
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
            self.kernels.linear(
                &mut batch,
                hidden_q.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
                (d as f32).sqrt().recip(),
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
            )?;
        }
        batch.barrier()?;

        let mut shared_sl_src_idx = 0_usize;
        let mut shared_fl_src_idx = 0_usize;

        for (idx, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_buf, sin_buf, dst_kq, dst_vq) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    if layer.stores_shared_kv {
                        shared_sl_src_idx = idx;
                        (
                            &sl_cos_buf,
                            &sl_sin_buf,
                            shared_sl_kq.view(),
                            shared_sl_vq.view(),
                        )
                    } else {
                        (&sl_cos_buf, &sl_sin_buf, k_q_buf.view(), v_q_buf.view())
                    }
                }
                LayerAttentionType::FullAttention => {
                    if layer.stores_shared_kv {
                        shared_fl_src_idx = idx;
                        (
                            &fl_cos_buf,
                            &fl_sin_buf,
                            shared_fl_kq.view(),
                            shared_fl_vq.view(),
                        )
                    } else {
                        (&fl_cos_buf, &fl_sin_buf, k_q_buf.view(), v_q_buf.view())
                    }
                }
            };
            let ple_view = match &ple_bufs {
                Some((_, _, layer_ple, _, ple_gate)) => {
                    let off = idx * total_q * ple_dim * 2;
                    Some((
                        layer_ple.slice(off, total_q * ple_dim * 2)?,
                        ple_gate.view(),
                    ))
                }
                None => None,
            };

            self.encode_non_shared_layer_batched(
                &mut batch,
                layer,
                hidden_q.view(),
                norm_buf.view(),
                q_buf.view(),
                state_k_cache[idx].view(),
                state_v_cache[idx].view(),
                dst_kq,
                dst_vq,
                attn_out.view(),
                o_out.view(),
                gate_buf.view(),
                up_buf.view(),
                q_pos_buf.view(),
                q_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_buf.view(),
                sin_buf.view(),
                ple_view,
                total_q as u32,
                s_state as u32,
            )?;
        }

        // Exact last-token slice (`total_q` -> `num_q`!) right before KV-shared layers (or
        // final_norm).
        self.kernels.gather_rows(
            &mut batch,
            hidden_q.view(),
            last_rows_buf.view(),
            hidden_sliced.view(),
            num_q as u32,
            d as u32,
            1,
            (total_q * d) as u32,
            (num_q * d) as u32,
        )?;
        if first_shared < num_layers {
            if let Some((_, _, layer_ple, sliced_ple, _)) = &ple_bufs {
                self.kernels.gather_rows(
                    &mut batch,
                    layer_ple.view(),
                    last_rows_buf.view(),
                    sliced_ple.view(),
                    num_q as u32,
                    ple_dim as u32,
                    num_layers as u32,
                    (total_q * ple_dim) as u32,
                    (num_q * ple_dim) as u32,
                )?;
            }
            batch.barrier()?;

            for (idx, layer) in self.layers.iter().enumerate().skip(first_shared) {
                let (cos_buf, sin_buf, sk_st, sv_st, sk_q, sv_q) = match layer.attn_type {
                    LayerAttentionType::SlidingAttention => (
                        &sl_cos_buf,
                        &sl_sin_buf,
                        state_k_cache[shared_sl_src_idx].view(),
                        state_v_cache[shared_sl_src_idx].view(),
                        shared_sl_kq.view(),
                        shared_sl_vq.view(),
                    ),
                    LayerAttentionType::FullAttention => (
                        &fl_cos_buf,
                        &fl_sin_buf,
                        state_k_cache[shared_fl_src_idx].view(),
                        state_v_cache[shared_fl_src_idx].view(),
                        shared_fl_kq.view(),
                        shared_fl_vq.view(),
                    ),
                };
                let ple_view = match &ple_bufs {
                    Some((_, _, _, sliced_ple, ple_gate)) => {
                        let off = idx * num_q * ple_dim * 2;
                        Some((sliced_ple.slice(off, num_q * ple_dim * 2)?, ple_gate.view()))
                    }
                    None => None,
                };
                self.encode_shared_layer_batched(
                    &mut batch,
                    layer,
                    hidden_sliced.view(),
                    norm_buf.view(),
                    q_buf.view(),
                    sk_st,
                    sv_st,
                    sk_q,
                    sv_q,
                    attn_out.view(),
                    o_out.view(),
                    gate_buf.view(),
                    up_buf.view(),
                    last_pos_buf.view(),
                    sliced_owner_buf.view(),
                    q_starts_buf.view(),
                    q_lens_buf.view(),
                    cos_buf.view(),
                    sin_buf.view(),
                    ple_view,
                    num_q as u32,
                    s_state as u32,
                )?;
            }
        } else {
            batch.barrier()?;
        }

        self.kernels.rmsnorm(
            &mut batch,
            hidden_sliced.view(),
            Some(self.final_norm.view()),
            out_host.view(),
            num_q as u32,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        let mut bits = vec![0_u16; num_q * d];
        out_host.read_into(&mut bits)?;
        Ok(bits.into_iter().map(bf16::from_bits).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_non_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_buf: B::View<'_>,
        up_buf: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_buf: B::View<'_>,
        sin_buf: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
        split: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let kv_dim = kv_heads * hd;
        let eps = tc.rms_norm_eps;

        let k_proj = layer.k_proj.as_ref().ok_or_else(|| {
            StrandsDeciderError::Config("missing k_proj on non-shared layer".to_owned())
        })?;
        let k_norm = layer.k_norm.as_ref().ok_or_else(|| {
            StrandsDeciderError::Config("missing k_norm on non-shared layer".to_owned())
        })?;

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

        self.kernels.linear(
            batch,
            B::reborrow(norm_buf),
            layer.q_proj.view(),
            B::reborrow(q_buf),
            seq_len,
            q_dim,
            d,
            1.0,
        )?;
        self.kernels.linear(
            batch,
            B::reborrow(norm_buf),
            k_proj.view(),
            B::reborrow(k_buf),
            seq_len,
            kv_dim,
            d,
            1.0,
        )?;
        if let Some(vp) = &layer.v_proj {
            self.kernels.linear(
                batch,
                B::reborrow(norm_buf),
                vp.view(),
                B::reborrow(v_buf),
                seq_len,
                kv_dim,
                d,
                1.0,
            )?;
        }
        batch.barrier()?;

        // V-norm (parameter-free) reads raw K when k_eq_v (`v_proj` is None).
        let v_src = if layer.v_proj.is_some() {
            B::reborrow(v_buf)
        } else {
            B::reborrow(k_buf)
        };
        self.kernels.rmsnorm(
            batch,
            v_src,
            None,
            B::reborrow(v_buf),
            seq_len * kv_heads,
            hd,
            eps,
        )?;
        if layer.v_proj.is_none() {
            batch.barrier()?;
        }
        self.kernels.rmsnorm(
            batch,
            B::reborrow(q_buf),
            Some(layer.q_norm.view()),
            B::reborrow(q_buf),
            seq_len * n_heads,
            hd,
            eps,
        )?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(k_buf),
            Some(k_norm.view()),
            B::reborrow(k_buf),
            seq_len * kv_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.rope_half(
            batch,
            B::reborrow(q_buf),
            B::reborrow(pos_ids),
            B::reborrow(cos_buf),
            B::reborrow(sin_buf),
            seq_len,
            n_heads,
            hd,
        )?;
        self.kernels.rope_half(
            batch,
            B::reborrow(k_buf),
            pos_ids,
            cos_buf,
            sin_buf,
            seq_len,
            kv_heads,
            hd,
        )?;
        batch.barrier()?;

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_buf,
            v_buf,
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
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_buf, up_buf, ple_view, seq_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        shared_k: B::View<'_>,
        shared_v: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_buf: B::View<'_>,
        up_buf: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_buf: B::View<'_>,
        sin_buf: B::View<'_>,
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

        self.kernels.linear(
            batch,
            B::reborrow(norm_buf),
            layer.q_proj.view(),
            B::reborrow(q_buf),
            1,
            q_dim,
            d,
            1.0,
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
            pos_ids,
            cos_buf,
            sin_buf,
            1,
            n_heads,
            hd,
        )?;
        batch.barrier()?;

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            shared_k,
            shared_v,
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
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_buf, up_buf, ple_view, 1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_non_shared_layer_batched(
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
        gate_buf: B::View<'_>,
        up_buf: B::View<'_>,
        pos_ids: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_buf: B::View<'_>,
        sin_buf: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        total_q: u32,
        state_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let kv_dim = kv_heads * hd;
        let eps = tc.rms_norm_eps;

        let k_proj = layer.k_proj.as_ref().ok_or_else(|| {
            StrandsDeciderError::Config("missing k_proj on non-shared layer".to_owned())
        })?;
        let k_norm = layer.k_norm.as_ref().ok_or_else(|| {
            StrandsDeciderError::Config("missing k_norm on non-shared layer".to_owned())
        })?;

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

        self.kernels.linear(
            batch,
            B::reborrow(norm_buf),
            layer.q_proj.view(),
            B::reborrow(q_buf),
            total_q,
            q_dim,
            d,
            1.0,
        )?;
        self.kernels.linear(
            batch,
            B::reborrow(norm_buf),
            k_proj.view(),
            B::reborrow(k_q),
            total_q,
            kv_dim,
            d,
            1.0,
        )?;
        if let Some(vp) = &layer.v_proj {
            self.kernels.linear(
                batch,
                B::reborrow(norm_buf),
                vp.view(),
                B::reborrow(v_q),
                total_q,
                kv_dim,
                d,
                1.0,
            )?;
        }
        batch.barrier()?;

        let v_src = if layer.v_proj.is_some() {
            B::reborrow(v_q)
        } else {
            B::reborrow(k_q)
        };
        self.kernels.rmsnorm(
            batch,
            v_src,
            None,
            B::reborrow(v_q),
            total_q * kv_heads,
            hd,
            eps,
        )?;
        if layer.v_proj.is_none() {
            batch.barrier()?;
        }
        self.kernels.rmsnorm(
            batch,
            B::reborrow(q_buf),
            Some(layer.q_norm.view()),
            B::reborrow(q_buf),
            total_q * n_heads,
            hd,
            eps,
        )?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(k_q),
            Some(k_norm.view()),
            B::reborrow(k_q),
            total_q * kv_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.rope_half(
            batch,
            B::reborrow(q_buf),
            B::reborrow(pos_ids),
            B::reborrow(cos_buf),
            B::reborrow(sin_buf),
            total_q,
            n_heads,
            hd,
        )?;
        self.kernels.rope_half(
            batch,
            B::reborrow(k_q),
            pos_ids,
            cos_buf,
            sin_buf,
            total_q,
            kv_heads,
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
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_buf, up_buf, ple_view, total_q,
        )
    }

    #[allow(clippy::too_many_arguments)]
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
        gate_buf: B::View<'_>,
        up_buf: B::View<'_>,
        pos_ids: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        cos_buf: B::View<'_>,
        sin_buf: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        num_q: u32,
        state_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;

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

        self.kernels.linear(
            batch,
            B::reborrow(norm_buf),
            layer.q_proj.view(),
            B::reborrow(q_buf),
            num_q,
            q_dim,
            d,
            1.0,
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
            pos_ids,
            cos_buf,
            sin_buf,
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
            q_owner,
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
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_buf, up_buf, ple_view, num_q,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_post_attn_ffn_ple(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_buf: B::View<'_>,
        up_buf: B::View<'_>,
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

        // Post-attention projection + layernorm + residual add
        self.kernels.linear(
            batch,
            attn_out,
            layer.o_proj.view(),
            B::reborrow(o_out),
            seq_len,
            d,
            q_dim,
            1.0,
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
        self.kernels.residual_add_scaled(
            batch,
            B::reborrow(hidden),
            B::reborrow(o_out),
            total_d,
            1.0,
        )?;
        batch.barrier()?;

        // Pre-FFN layernorm + GeGLU MLP + post-FFN layernorm + residual add
        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.pre_feedforward_layernorm.view()),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.linear(
            batch,
            B::reborrow(norm_buf),
            layer.gate_proj.view(),
            B::reborrow(gate_buf),
            seq_len,
            inter,
            d,
            1.0,
        )?;
        self.kernels.linear(
            batch,
            norm_buf,
            layer.up_proj.view(),
            B::reborrow(up_buf),
            seq_len,
            inter,
            d,
            1.0,
        )?;
        batch.barrier()?;
        self.kernels.geglu_mul(
            batch,
            B::reborrow(gate_buf),
            up_buf,
            B::reborrow(gate_buf),
            seq_len * inter,
        )?;
        batch.barrier()?;
        self.kernels.linear(
            batch,
            gate_buf,
            layer.down_proj.view(),
            B::reborrow(o_out),
            seq_len,
            d,
            inter,
            1.0,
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

            self.kernels.linear(
                batch,
                B::reborrow(hidden),
                lple.input_gate.view(),
                B::reborrow(ple_gate),
                seq_len,
                ple_dim,
                d,
                1.0,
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
            self.kernels.linear(
                batch,
                ple_gate,
                lple.projection.view(),
                B::reborrow(o_out),
                seq_len,
                d,
                ple_dim,
                1.0,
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
