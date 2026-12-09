//! Qwen4-35B-A3B (`qwen4_moe`) architectural layers:
//! - [`GatedResidual`] (4-stream Hyper-Connections)
//! - [`GatedDeltaNet`] (30/40 layers, backed by `qwen4-rs-kernels` fused MSL recurrence)
//! - [`QsaIndexer`] & [`QsaAttention`] (10/40 layers, backed by Metal 4 `tensor_ops` QSA kernel)
//! - [`NGramEmbedding`] & [`PleLayer`] (Layer 2 n-gram memory + dilated short conv)
//! - [`SparseMoeBlock`] (256 routed experts top-8 with sorted `gather_qmm` + 1 gated shared expert)
//! - [`DecoderLayer`] (static dispatch across linear vs sparse full attention + optional PLE)

use std::collections::HashMap;

use mlx_rs::{
    Array, Dtype, fast,
    fast::{ScaledDotProductAttentionMask, scaled_dot_product_attention},
    nn, ops,
    ops::indexing::{TryIndexOp, take_along_axis},
    transforms,
};
use qwen4_rs_kernels::{
    SparseAttnVariant, compute_g_beta, compute_g_beta_strided, gated_delta_step,
    gdn_conv_silu_qknorm, hc_inject_add, hc_inject_and_norm, hc_post_mix, hc_scale_silu,
    moe_combine_shared, moe_router_topk8, mul_sigmoid, mul_sigmoid_qsa_strided, ple_ngram_hash,
    qk_norm_rope, qk_norm_rope_qsa_fused, qsa_indexed_attention, swiglu_fused, swiglu_split_last,
};
use qwen4_rs_loader::{LayerKind, NgramLayout, QuantizationConfig, TextConfig};

use crate::{
    cache::{
        ChunkedKvCache, DeltaNetLayerCache, DeltaNetVerifyTrace, IndexerCache, LayerCache,
        LayerVerifyTrace, PleVerifyTrace,
    },
    error::{ModelError, Result},
    linear::{EmbeddingLayer, LinearLayer, RmsNorm, RmsNormGated, SwitchLinear, take_weight},
};

/// Prefill top-k key-block chunk size (prevents huge `[S, n_blocks]` score matrices).
const TOPK_KEY_BLOCK: i32 = 4096;

/// Four-stream Hyper-Connections residual mixer (`attn_hyper_connection`, `mlp_hyper_connection`,
/// and final `hyper_connection_mixer`).
#[derive(Debug)]
pub struct GatedResidual {
    hc: i32,
    d: i32,
    lowrank: i32,
    use_combine: bool,
    hc_norm: RmsNorm,
    input_mix_weight_down: LinearLayer,
    input_mix_weight_up: LinearLayer,
}

impl GatedResidual {
    /// Loads a `GatedResidual` block at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required tensor is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
        use_combine: bool,
    ) -> Result<Self> {
        let hc_norm = RmsNorm::load(
            weights,
            &format!("{prefix}.hc_norm"),
            Some(cfg.hidden_size),
            cfg.rms_norm_eps,
        )?;
        let input_mix_weight_down = LinearLayer::load(
            weights,
            &format!("{prefix}.input_mix_weight_down"),
            quant_cfg,
        )?;
        let input_mix_weight_up =
            LinearLayer::load(weights, &format!("{prefix}.input_mix_weight_up"), quant_cfg)?;
        Ok(Self {
            hc: cfg.hc_count,
            d: cfg.hidden_size,
            lowrank: cfg.hc_lowrank,
            use_combine,
            hc_norm,
            input_mix_weight_down,
            input_mix_weight_up,
        })
    }

    fn forward_from_normed(&self, normed: &Array) -> Result<(Array, Option<Array>)> {
        let down = self.input_mix_weight_down.forward(normed)?;
        let w = hc_scale_silu(&down, self.lowrank, self.hc)?;
        let up = self.input_mix_weight_up.forward(&w)?;
        Ok(hc_post_mix(
            &up,
            normed,
            &down,
            self.hc,
            self.d,
            self.lowrank,
            self.use_combine,
        )?)
    }

    /// Mixes the 4 streams into `(mixed [B, S, d], optional inject [B, S, hc])`.
    ///
    /// # Errors
    ///
    /// Propagates MLX errors.
    pub fn forward(&self, hyper: &Array) -> Result<(Array, Option<Array>)> {
        let normed = self.hc_norm.forward(hyper)?;
        self.forward_from_normed(&normed)
    }

    /// Applies a deferred residual write `(prev_x, prev_inject)` fused with `self.hc_norm` in one
    /// Metal launch, returning `(updated_hyper, mixed, optional next_inject)`.
    ///
    /// # Errors
    ///
    /// Propagates MLX or Metal kernel errors.
    pub fn forward_with_inject(
        &self,
        hyper: &Array,
        prev_x: &Array,
        prev_inject: &Array,
    ) -> Result<(Array, Array, Option<Array>)> {
        let (h_updated, normed) = hc_inject_and_norm(
            hyper,
            prev_x,
            prev_inject,
            self.hc_norm.weight(),
            self.hc,
            self.d,
            self.hc_norm.eps(),
        )?;
        let (mixed, next_inject) = self.forward_from_normed(&normed)?;
        Ok((h_updated, mixed, next_inject))
    }

    /// Re-quantizes this Hyper-Connection's dense projections in place to `(target_bits, 64)` when
    /// currently stored at strictly higher bit-width (`clade:DES-397` Phase 3/4).
    ///
    /// # Errors
    ///
    /// Propagates MLX quantization errors.
    pub fn compress_dense_layers(&mut self, target_bits: i32) -> Result<usize> {
        let mut count = 0_usize;
        if self
            .input_mix_weight_down
            .requantize_in_place(target_bits, 64)?
        {
            count += 1;
        }
        if self
            .input_mix_weight_up
            .requantize_in_place(target_bits, 64)?
        {
            count += 1;
        }
        Ok(count)
    }
}

/// Adds `x` (`[B, S, d]`) back into every Hyper-Connection stream scaled by `inject` (`[B, S,
/// hc]`).
fn inject_residual(hyper: &Array, x: &Array, inject: &Array) -> Result<Array> {
    let d = *x.shape().get(2).unwrap_or(&1);
    let hc = *inject.shape().get(2).unwrap_or(&1);
    Ok(hc_inject_add(hyper, x, inject, hc, d)?)
}

/// Fused 4-way input projection for `GatedDeltaNet` (`in_proj_qkv + in_proj_z + in_proj_b +
/// in_proj_a`) when all four share identical quantization parameters, eliminating 90 matmul
/// launches per forward pass.
#[derive(Debug)]
enum GdnInProj {
    Fused {
        proj: LinearLayer,
        splits: [i32; 3],
    },
    Separate {
        qkv: LinearLayer,
        z: LinearLayer,
        b: LinearLayer,
        a: LinearLayer,
    },
}

/// Gated DeltaNet recurrent linear attention layer (30 of 40 layers).
#[derive(Debug)]
pub struct GatedDeltaNet {
    n_k: i32,
    n_v: i32,
    dk: i32,
    dv: i32,
    key_dim: i32,
    conv_kernel_size: i32,
    conv_dim: i32,
    conv1d_weight: Array,
    in_proj: GdnInProj,
    dt_bias: Array,
    a_log: Array,
    norm: RmsNormGated,
    out_proj: LinearLayer,
}

impl GatedDeltaNet {
    /// Loads a `GatedDeltaNet` block at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required tensor is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let key_dim = cfg
            .linear_key_head_dim
            .checked_mul(cfg.linear_num_key_heads)
            .ok_or_else(|| ModelError::InvalidInput("GDN key_dim overflow".to_owned()))?;
        let value_dim = cfg
            .linear_value_head_dim
            .checked_mul(cfg.linear_num_value_heads)
            .ok_or_else(|| ModelError::InvalidInput("GDN value_dim overflow".to_owned()))?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(value_dim))
            .ok_or_else(|| ModelError::InvalidInput("GDN conv_dim overflow".to_owned()))?;

        let conv1d_weight = take_weight(weights, &format!("{prefix}.conv1d.weight"))?;
        let qkv = LinearLayer::load(weights, &format!("{prefix}.in_proj_qkv"), quant_cfg)?;
        let z = LinearLayer::load(weights, &format!("{prefix}.in_proj_z"), quant_cfg)?;
        let b = LinearLayer::load(weights, &format!("{prefix}.in_proj_b"), quant_cfg)?;
        let a = LinearLayer::load(weights, &format!("{prefix}.in_proj_a"), quant_cfg)?;
        let in_proj = if let Some(proj) = LinearLayer::try_concat_rows(&[&qkv, &z, &b, &a])? {
            let d0 = qkv.out_dim();
            let d1 = d0.checked_add(z.out_dim()).ok_or_else(|| {
                ModelError::InvalidInput("GDN in_proj split d1 overflow".to_owned())
            })?;
            let d2 = d1.checked_add(b.out_dim()).ok_or_else(|| {
                ModelError::InvalidInput("GDN in_proj split d2 overflow".to_owned())
            })?;
            GdnInProj::Fused {
                proj,
                splits: [d0, d1, d2],
            }
        } else {
            GdnInProj::Separate { qkv, z, b, a }
        };
        let dt_bias = take_weight(weights, &format!("{prefix}.dt_bias"))?;
        let a_log = take_weight(weights, &format!("{prefix}.A_log"))?;
        let norm = RmsNormGated::load(
            weights,
            &format!("{prefix}.norm"),
            cfg.resolved_output_gate(),
            cfg.rms_norm_eps,
        )?;
        let out_proj = LinearLayer::load(weights, &format!("{prefix}.out_proj"), quant_cfg)?;

        Ok(Self {
            n_k: cfg.linear_num_key_heads,
            n_v: cfg.linear_num_value_heads,
            dk: cfg.linear_key_head_dim,
            dv: cfg.linear_value_head_dim,
            key_dim,
            conv_kernel_size: cfg.linear_conv_kernel_dim,
            conv_dim,
            conv1d_weight,
            in_proj,
            dt_bias,
            a_log,
            norm,
            out_proj,
        })
    }

    /// Runs Gated DeltaNet forward + updates `cache` in-place via fused `gated_delta_step.metal`.
    ///
    /// When `trace_out` is `Some`, records lightweight rollback tensors for speculative verify.
    ///
    /// # Errors
    ///
    /// Propagates MLX or Metal kernel errors.
    pub fn forward(
        &self,
        x: &Array,
        cache: &mut DeltaNetLayerCache,
        trace_out: Option<&mut Option<DeltaNetVerifyTrace>>,
    ) -> Result<Array> {
        let shape = x.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));

        let keep = self.conv_kernel_size.saturating_sub(1).max(0);
        let conv_state = match &cache.conv_state {
            Some(st) => st.clone(),
            None => ops::zeros_dtype(&[b, keep, self.conv_dim], x.dtype())?,
        };

        let (q_norm, k_norm, v, g, beta, fused_all, z_sep, conv_qkv_src) = match &self.in_proj {
            GdnInProj::Fused { proj, splits } if self.dk == self.dv && self.dk % 32 == 0 => {
                // Phase 2 (`clade:DES-397`): 6 total launches per DeltaNet layer (down from 17+
                // ops + 6 hidden Copy kernels). Zero `conv_input` concat, zero `split_at_indices`.
                let all = proj.forward(x)?;
                let (g, beta) = compute_g_beta_strided(
                    &all,
                    splits[2],
                    splits[1],
                    self.n_v,
                    &self.a_log,
                    &self.dt_bias,
                )?;
                let (q_norm, k_norm, v, new_cs) = gdn_conv_silu_qknorm(
                    &all,
                    &conv_state,
                    &self.conv1d_weight,
                    self.n_k,
                    self.n_v,
                    self.dk,
                    self.conv_kernel_size,
                )?;
                cache.conv_state = Some(new_cs);
                let src_for_trace = all.clone();
                (
                    q_norm,
                    k_norm,
                    v,
                    g,
                    beta,
                    Some((all, splits[0])),
                    None,
                    src_for_trace,
                )
            }
            GdnInProj::Fused { proj, splits } => {
                let all = proj.forward(x)?;
                let mixed_qkv = all.try_index((.., .., ..splits[0]))?;
                let (g, beta) = compute_g_beta_strided(
                    &all,
                    splits[2],
                    splits[1],
                    self.n_v,
                    &self.a_log,
                    &self.dt_bias,
                )?;
                let conv_input = ops::concatenate(&[&conv_state, &mixed_qkv], 1)?;
                let total_len = *conv_input.shape().get(1).unwrap_or(&keep);
                cache.conv_state = Some(
                    conv_input
                        .try_index((.., total_len.saturating_sub(keep)..total_len, ..))?
                        .contiguous()?,
                );
                let conv_out = nn::silu(&ops::conv1d(
                    &conv_input,
                    &self.conv1d_weight,
                    1,
                    0,
                    1,
                    self.conv_dim,
                )?)?;
                let parts = conv_out
                    .split_at_indices(&[self.key_dim, self.key_dim.saturating_mul(2)], -1)?;
                let (Some(q_raw), Some(k_raw), Some(v_raw)) =
                    (parts.first(), parts.get(1), parts.get(2))
                else {
                    return Err(ModelError::InvalidInput(
                        "conv_out split failed to yield q, k, v".to_owned(),
                    ));
                };
                let q = q_raw.reshape(&[b, s, self.n_k, self.dk])?;
                let k = k_raw.reshape(&[b, s, self.n_k, self.dk])?;
                let v = v_raw.reshape(&[b, s, self.n_v, self.dv])?;
                let inv_scale = (self.dk as f32).sqrt().recip();
                let inv_scale_sq = inv_scale * inv_scale;
                let rms_eps = 1e-6_f32 * inv_scale_sq;
                let q_norm = fast::rms_norm(&q, None, rms_eps)?
                    .multiply(&Array::from_f32(inv_scale_sq).as_dtype(q.dtype())?)?;
                let k_norm = fast::rms_norm(&k, None, rms_eps)?
                    .multiply(&Array::from_f32(inv_scale).as_dtype(k.dtype())?)?;
                (
                    q_norm,
                    k_norm,
                    v,
                    g,
                    beta,
                    Some((all, splits[0])),
                    None,
                    mixed_qkv,
                )
            }
            GdnInProj::Separate {
                qkv,
                z: zp,
                b: bp,
                a: ap,
            } => {
                let mixed_qkv = qkv.forward(x)?;
                let z_out = zp.forward(x)?.reshape(&[b, s, self.n_v, self.dv])?;
                let b_out = bp.forward(x)?;
                let a_out = ap.forward(x)?;
                let (g, beta) = compute_g_beta(&a_out, &b_out, &self.a_log, &self.dt_bias)?;
                let (q_norm, k_norm, v) = if self.dk == self.dv && self.dk % 32 == 0 {
                    let (qn, kn, vv, new_cs) = gdn_conv_silu_qknorm(
                        &mixed_qkv,
                        &conv_state,
                        &self.conv1d_weight,
                        self.n_k,
                        self.n_v,
                        self.dk,
                        self.conv_kernel_size,
                    )?;
                    cache.conv_state = Some(new_cs);
                    (qn, kn, vv)
                } else {
                    let conv_input = ops::concatenate(&[&conv_state, &mixed_qkv], 1)?;
                    let total_len = *conv_input.shape().get(1).unwrap_or(&keep);
                    cache.conv_state = Some(
                        conv_input
                            .try_index((.., total_len.saturating_sub(keep)..total_len, ..))?
                            .contiguous()?,
                    );
                    let conv_out = nn::silu(&ops::conv1d(
                        &conv_input,
                        &self.conv1d_weight,
                        1,
                        0,
                        1,
                        self.conv_dim,
                    )?)?;
                    let parts = conv_out
                        .split_at_indices(&[self.key_dim, self.key_dim.saturating_mul(2)], -1)?;
                    let (Some(q_raw), Some(k_raw), Some(v_raw)) =
                        (parts.first(), parts.get(1), parts.get(2))
                    else {
                        return Err(ModelError::InvalidInput(
                            "conv_out split failed to yield q, k, v".to_owned(),
                        ));
                    };
                    let q = q_raw.reshape(&[b, s, self.n_k, self.dk])?;
                    let k = k_raw.reshape(&[b, s, self.n_k, self.dk])?;
                    let v = v_raw.reshape(&[b, s, self.n_v, self.dv])?;
                    let inv_scale = (self.dk as f32).sqrt().recip();
                    let inv_scale_sq = inv_scale * inv_scale;
                    let rms_eps = 1e-6_f32 * inv_scale_sq;
                    let q_norm = fast::rms_norm(&q, None, rms_eps)?
                        .multiply(&Array::from_f32(inv_scale_sq).as_dtype(q.dtype())?)?;
                    let k_norm = fast::rms_norm(&k, None, rms_eps)?
                        .multiply(&Array::from_f32(inv_scale).as_dtype(k.dtype())?)?;
                    (q_norm, k_norm, v)
                };
                (q_norm, k_norm, v, g, beta, None, Some(z_out), mixed_qkv)
            }
        };

        let state_in = match &cache.recurrent_state {
            Some(st) => st.clone(),
            None => ops::zeros_dtype(&[b, self.n_v, self.dv, self.dk], Dtype::Float32)?,
        };

        let (out, state_out) = gated_delta_step(&q_norm, &k_norm, &v, &g, &beta, &state_in, None)?;
        cache.recurrent_state = Some(state_out);

        if let Some(slot) = trace_out {
            *slot = Some(DeltaNetVerifyTrace {
                prev_state: state_in,
                prev_conv_state: conv_state,
                conv_qkv_src,
                conv_dim: self.conv_dim,
                conv_keep: keep,
                q: q_norm,
                k: k_norm,
                v,
                g,
                beta,
                ple: None,
            });
        }

        let gated = if let Some((ref all, z_off)) = fused_all {
            self.norm.forward_strided(&out, all, z_off)?
        } else if let Some(ref z) = z_sep {
            self.norm.forward(&out, z)?
        } else {
            return Err(ModelError::InvalidInput("missing GDN gate z".to_owned()));
        }
        .reshape(&[b, s, -1])?;
        self.out_proj.forward(&gated)
    }

    /// Re-quantizes this Gated DeltaNet's dense linear projections in place to `(target_bits, 64)`.
    ///
    /// # Errors
    ///
    /// Propagates MLX quantization errors.
    pub fn compress_dense_layers(&mut self, target_bits: i32) -> Result<usize> {
        let mut count = 0_usize;
        match &mut self.in_proj {
            GdnInProj::Fused { proj, .. } => {
                if proj.requantize_in_place(target_bits, 64)? {
                    count += 1;
                }
            }
            GdnInProj::Separate { qkv, z, b, a } => {
                for l in [qkv, z, b, a] {
                    if l.requantize_in_place(target_bits, 64)? {
                        count += 1;
                    }
                }
            }
        }
        if self.out_proj.requantize_in_place(target_bits, 64)? {
            count += 1;
        }
        Ok(count)
    }
}

/// QSA compressed key-block indexer selecting per-query top-k key positions.
#[derive(Debug)]
pub struct QsaIndexer {
    n_heads: i32,
    head_dim: i32,
    token_budget: i32,
    compress_ratio: i32,
    block_topk: i32,
    rotary_dim: i32,
    rope_theta: f32,
    index_qk_proj: Option<LinearLayer>,
    q_layernorm: RmsNorm,
    k_layernorm: RmsNorm,
}

impl QsaIndexer {
    /// Loads a `QsaIndexer` at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required tensor is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        if cfg.indexer_compress_ratio <= 0 {
            return Err(ModelError::InvalidInput(format!(
                "invalid indexer_compress_ratio={}: must be positive",
                cfg.indexer_compress_ratio
            )));
        }
        let block_topk = cfg
            .indexer_budget
            .checked_div(cfg.indexer_compress_ratio)
            .ok_or_else(|| {
                ModelError::InvalidInput("indexer block_topk division overflow".to_owned())
            })?;
        let index_qk_proj =
            LinearLayer::load(weights, &format!("{prefix}.index_qk_proj"), quant_cfg)?;
        let q_layernorm = RmsNorm::load(
            weights,
            &format!("{prefix}.q_layernorm"),
            None,
            cfg.rms_norm_eps,
        )?;
        let k_layernorm = RmsNorm::load(
            weights,
            &format!("{prefix}.k_layernorm"),
            None,
            cfg.rms_norm_eps,
        )?;
        Ok(Self {
            n_heads: cfg.indexer_n_heads,
            head_dim: cfg.indexer_head_dim,
            token_budget: cfg.indexer_budget,
            compress_ratio: cfg.indexer_compress_ratio,
            block_topk,
            rotary_dim: cfg.rotary_dim(),
            rope_theta: cfg.rope_parameters.rope_theta,
            index_qk_proj: Some(index_qk_proj),
            q_layernorm,
            k_layernorm,
        })
    }

    fn take_qk_proj(&mut self) -> Option<LinearLayer> {
        self.index_qk_proj.take()
    }

    /// Updates the compact [`IndexerCache`] using pre-projected `qk`
    /// (`[B, S, (n_heads + 1) * head_dim]`) and returns `Some((tok_indices, valid_mask))` when
    /// `kv_len > token_budget`.
    ///
    /// Uses packed contiguous `block_keys` (zero `take_axis` copy, 87.5% less RAM) and native
    /// `bf16` M5 NAX matmul with a single-pass decode fast path when `S <= 16`.
    ///
    /// # Errors
    ///
    /// Propagates MLX errors.
    pub fn forward_from_qk(
        &self,
        qk: &Array,
        cache: &mut IndexerCache,
    ) -> Result<Option<(Array, Array)>> {
        let shape = qk.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
        let r = self.compress_ratio;
        let offset = cache.offset();

        let split = self
            .n_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| ModelError::InvalidInput("indexer qk split dim overflow".to_owned()))?;
        let q = qk
            .try_index((.., .., ..split))?
            .reshape(&[b, s, self.n_heads, self.head_dim])?;
        let raw_k = qk
            .try_index((.., .., split..))?
            .reshape(&[b, s, self.head_dim])?;

        #[allow(clippy::cast_precision_loss)]
        let r_scale = r as f32;
        let block_keys_opt =
            cache.update_and_fetch_blocks(&raw_k, r, |pooled, prev_n_blocks| {
                let normed = self.k_layernorm.forward(pooled)?;
                Ok(fast::rope(
                    &normed,
                    self.rotary_dim,
                    false,
                    self.rope_theta,
                    r_scale,
                    prev_n_blocks,
                    None,
                )?)
            })?;
        let kv_len = cache.offset();

        if kv_len <= self.token_budget {
            return Ok(None);
        }

        let Some(block_keys) = block_keys_opt else {
            return Ok(None);
        };
        let n_blocks = cache.n_blocks();

        // Fold `inv_sqrt_d` once into `q` (in native bf16 for M5 NAX tensor cores) instead of
        // scaling the full `[B, S, n_blocks]` score matrix on every window.
        let q_dtype = q.dtype();
        let inv_sqrt_d =
            Array::from_f32((self.head_dim as f32).sqrt().recip()).as_dtype(q_dtype)?;
        let q = self
            .q_layernorm
            .forward(&q)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q = fast::rope(
            &q,
            self.rotary_dim,
            false,
            self.rope_theta,
            1.0,
            offset,
            None,
        )?
        .multiply(&inv_sqrt_d)?;

        let q_start = offset
            .checked_add(1)
            .ok_or_else(|| ModelError::InvalidInput("indexer query offset overflow".to_owned()))?;
        let q_end = q_start
            .checked_add(s)
            .ok_or_else(|| ModelError::InvalidInput("indexer query range overflow".to_owned()))?;
        let q_arange = ops::arange::<i32, i32>(q_start, q_end, 1)?;
        let n_complete = q_arange
            .floor_divide(Array::from_int(r))?
            .reshape(&[1, s])?;
        let n_complete = ops::broadcast_to(&n_complete, &[b, s])?;
        let all_visible = n_blocks
            .checked_mul(r)
            .is_some_and(|total_tokens| q_start >= total_tokens);

        let k = self.block_topk.min(n_blocks);
        let zero_in = Array::from_f32(0.0).as_dtype(q_dtype)?;
        let neg_inf = Array::from_f32(f32::NEG_INFINITY);

        // Single-pass decode / MTP fast path (`S <= 16` and all completed blocks visible):
        // Native bf16 NAX matmul directly over contiguous `block_keys` + single argpartition
        // without `cols_1d`, `broadcast_to`, or `take_along_axis`.
        let (picked_ids, picked_ok_opt) = if s <= 16 && all_visible {
            let kb = block_keys
                .reshape(&[b, 1, n_blocks, self.head_dim])?
                .swap_axes(-1, -2)?;
            let scores = ops::maximum(&ops::matmul(&q, &kb)?, &zero_in)?
                .sum_axis(1, false)?
                .as_dtype(Dtype::Float32)?;
            let top = ops::argpartition_axis(&scores.negative()?, k.saturating_sub(1), -1)?
                .try_index((.., .., ..k))?;
            (top, None)
        } else {
            let step = if s <= 16 {
                n_blocks
            } else {
                TOPK_KEY_BLOCK.max(k)
            };
            let materialize_windows = s > 16 && n_blocks > step;
            let mut best: Option<Array> = None;
            let mut ids: Option<Array> = None;

            let mut s0 = 0_i32;
            while s0 < n_blocks {
                let s1 = s0.saturating_add(step).min(n_blocks);
                let kb = block_keys
                    .try_index((.., s0..s1, ..))?
                    .reshape(&[b, 1, s1.saturating_sub(s0), self.head_dim])?
                    .swap_axes(-1, -2)?;
                let mut scores = ops::maximum(&ops::matmul(&q, &kb)?, &zero_in)?
                    .sum_axis(1, false)?
                    .as_dtype(Dtype::Float32)?;

                let cols_1d = ops::arange::<i32, i32>(s0, s1, 1)?;
                if !all_visible {
                    let nc_exp = n_complete.reshape(&[b, s, 1])?;
                    let visible = cols_1d.lt(&nc_exp)?;
                    scores = ops::select(&visible, &scores, &neg_inf)?;
                }
                let cols = ops::broadcast_to(&cols_1d, scores.shape())?;

                let (cat_scores, cat_cols) = match (&best, &ids) {
                    (Some(prev_b), Some(prev_i)) => (
                        ops::concatenate(&[prev_b, &scores], -1)?,
                        ops::concatenate(&[prev_i, &cols], -1)?,
                    ),
                    _ => (scores, cols),
                };
                let top = ops::argpartition_axis(&cat_scores.negative()?, k.saturating_sub(1), -1)?
                    .try_index((.., .., ..k))?;
                let next_b = take_along_axis(&cat_scores, &top, -1)?;
                let next_i = take_along_axis(&cat_cols, &top, -1)?;
                // Materialize each window's compact `[1, S, 512]` top-k state during long prefill
                // so MLX immediately frees the `[1, 4, S, 4096]` score matrices instead of
                // accumulating 13-26 GB across all 11 QSA+MTP layers until end-of-chunk eval.
                if materialize_windows {
                    transforms::eval([&next_b, &next_i])?;
                }
                best = Some(next_b);
                ids = Some(next_i);
                s0 = s1;
            }

            let (Some(best_scores), Some(p_ids)) = (best, ids) else {
                return Ok(None);
            };
            let picked_ok = best_scores.gt(&neg_inf)?;
            (p_ids, Some(picked_ok))
        };

        let tail_id = n_complete.reshape(&[b, s, 1])?;
        let all_ids = ops::concatenate(&[&picked_ids, &tail_id], -1)?;
        let r_range = ops::arange::<i32, i32>(0, r, 1)?;
        let k_plus_1 = k
            .checked_add(1)
            .ok_or_else(|| ModelError::InvalidInput("indexer topk + 1 overflow".to_owned()))?;
        let sel_k = k_plus_1.checked_mul(r).ok_or_else(|| {
            ModelError::InvalidInput("indexer selected token count overflow".to_owned())
        })?;
        let tok = all_ids
            .reshape(&[b, s, k_plus_1, 1])?
            .multiply(Array::from_int(r))?
            .add(&r_range)?
            .reshape(&[b, s, sel_k])?;

        let q_pos =
            ops::arange::<i32, i32>(kv_len.saturating_sub(s), kv_len, 1)?.reshape(&[1, s, 1])?;
        let valid = if let Some(picked_ok) = picked_ok_opt {
            let tail_ok = ops::ones::<bool>(&[b, s, 1])?;
            let all_picked = ops::concatenate(&[&picked_ok, &tail_ok], -1)?;
            let repeated = ops::repeat_axis::<i32>(&all_picked, r, -1)?;
            repeated.logical_and(&tok.le(&q_pos)?)?
        } else {
            tok.le(&q_pos)?
        };
        let clamped_tok = ops::minimum(&tok, Array::from_int(kv_len - 1))?;

        Ok(Some((clamped_tok, valid)))
    }
}

/// Fused 4-way input projection for `QsaAttention` (`q_proj + k_proj + v_proj + index_qk_proj`)
/// eliminating 33 matmul launches per forward pass across 10 QSA + 1 MTP layers.
#[derive(Debug)]
enum QsaInProj {
    Fused {
        proj: LinearLayer,
        splits: [i32; 3],
    },
    Separate {
        q_proj: LinearLayer,
        k_proj: LinearLayer,
        v_proj: LinearLayer,
    },
}

/// QSA (Qwen Sparse Attention) layer (10 of 40 layers) with Metal 4 `tensor_ops` sparse prefill.
#[derive(Debug)]
pub struct QsaAttention {
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    rope_theta: f32,
    scale: f32,
    sparse_variant: SparseAttnVariant,
    in_proj: QsaInProj,
    o_proj: LinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    indexer: QsaIndexer,
}

impl QsaAttention {
    /// Loads a `QsaAttention` layer at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required tensor is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let q_proj = LinearLayer::load(weights, &format!("{prefix}.q_proj"), quant_cfg)?;
        let k_proj = LinearLayer::load(weights, &format!("{prefix}.k_proj"), quant_cfg)?;
        let v_proj = LinearLayer::load(weights, &format!("{prefix}.v_proj"), quant_cfg)?;
        let o_proj = LinearLayer::load(weights, &format!("{prefix}.o_proj"), quant_cfg)?;
        let q_norm = RmsNorm::load(weights, &format!("{prefix}.q_norm"), None, cfg.rms_norm_eps)?;
        let k_norm = RmsNorm::load(weights, &format!("{prefix}.k_norm"), None, cfg.rms_norm_eps)?;
        let mut indexer = QsaIndexer::load(weights, &format!("{prefix}.indexer"), cfg, quant_cfg)?;

        let in_proj = if let Some(idx_proj) = indexer.index_qk_proj.as_ref()
            && let Some(proj) =
                LinearLayer::try_concat_rows(&[&q_proj, &k_proj, &v_proj, idx_proj])?
        {
            let d0 = q_proj.out_dim();
            let d1 = d0 + k_proj.out_dim();
            let d2 = d1 + v_proj.out_dim();
            let _ = indexer.take_qk_proj();
            QsaInProj::Fused {
                proj,
                splits: [d0, d1, d2],
            }
        } else {
            QsaInProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            }
        };

        Ok(Self {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rotary_dim: cfg.rotary_dim(),
            rope_theta: cfg.rope_parameters.rope_theta,
            scale: (cfg.head_dim as f32).sqrt().recip(),
            sparse_variant: SparseAttnVariant::default_for_host(),
            in_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer,
        })
    }

    /// Runs QSA attention and updates both `kv_cache` and `idx_cache`.
    ///
    /// When `trace_out` is `Some`, records the pre-verify cache offset for O(1) rollback.
    ///
    /// # Errors
    ///
    /// Propagates MLX or Metal kernel errors.
    pub fn forward(
        &self,
        x: &Array,
        kv_cache: &mut ChunkedKvCache,
        idx_cache: &mut IndexerCache,
        trace_out: Option<&mut Option<LayerVerifyTrace>>,
    ) -> Result<Array> {
        let shape = x.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
        let offset = kv_cache.offset();
        if let Some(slot) = trace_out {
            *slot = Some(LayerVerifyTrace::Qsa {
                prev_offset: offset,
            });
        }

        let single_offset = [offset];
        let batch_offsets: Vec<i32>;
        let offsets: &[i32] = if b == 1 {
            &single_offset
        } else {
            batch_offsets = vec![offset; usize::try_from(b).unwrap_or(1)];
            &batch_offsets
        };

        let (q, k, v_raw, idx_qk, fused_all, gate_sep) = match &self.in_proj {
            QsaInProj::Fused { proj, splits } => {
                let all = proj.forward(x)?;
                // Zero-copy Q/K RMSNorm + RoPE + gate strided read directly from `all`
                // (`clade:DES-397` Phase 1).
                let (q, k) = qk_norm_rope_qsa_fused(
                    &all,
                    splits[0],
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    self.q_norm.weight(),
                    self.k_norm.weight(),
                    offsets,
                    self.rotary_dim,
                    self.rope_theta,
                    self.q_norm.eps(),
                )?;
                let v_raw = all.try_index((.., .., splits[1]..splits[2]))?;
                let idx_qk = all.try_index((.., .., splits[2]..))?;
                (q, k, v_raw, idx_qk, Some(all), None)
            }
            QsaInProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let Some(ref idx_proj) = self.indexer.index_qk_proj else {
                    return Err(ModelError::InvalidInput(
                        "missing QSA indexer projection".to_owned(),
                    ));
                };
                let q_and_gate =
                    q_proj
                        .forward(x)?
                        .reshape(&[b, s, self.n_heads, 2 * self.head_dim])?;
                let parts = q_and_gate.split_equal(2, -1)?;
                let (Some(q_raw), Some(gate_raw)) = (parts.first(), parts.get(1)) else {
                    return Err(ModelError::InvalidInput("q_proj split failed".to_owned()));
                };
                let gate = gate_raw.reshape(&[b, s, self.n_heads * self.head_dim])?;
                let k_reshaped =
                    k_proj
                        .forward(x)?
                        .reshape(&[b, s, self.n_kv_heads, self.head_dim])?;
                let (q, k) = qk_norm_rope(
                    q_raw,
                    &k_reshaped,
                    self.q_norm.weight(),
                    self.k_norm.weight(),
                    offsets,
                    self.rotary_dim,
                    self.rope_theta,
                    self.q_norm.eps(),
                )?;
                (
                    q,
                    k,
                    v_proj.forward(x)?,
                    idx_proj.forward(x)?,
                    None,
                    Some(gate),
                )
            }
        };
        let v = v_raw
            .reshape(&[b, s, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let (k_full, v_full) = kv_cache.update_and_fetch(&k, &v)?;
        let selection = self.indexer.forward_from_qk(&idx_qk, idx_cache)?;

        let out = if let Some((tok, valid)) = selection {
            self.sparse_attention(&q, kv_cache, &k_full, &v_full, &tok, &valid)?
        } else if s > 1 {
            scaled_dot_product_attention(
                &q,
                &k_full,
                &v_full,
                self.scale,
                ScaledDotProductAttentionMask::Causal,
                None,
            )?
        } else {
            scaled_dot_product_attention(&q, &k_full, &v_full, self.scale, None, None)?
        };

        let out =
            out.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, s, self.n_heads * self.head_dim])?;
        let gated = if let Some(ref all) = fused_all {
            mul_sigmoid_qsa_strided(&out, all, self.n_heads, self.head_dim)?
        } else if let Some(ref gate) = gate_sep {
            mul_sigmoid(&out, gate)?
        } else {
            return Err(ModelError::InvalidInput("missing QSA gate".to_owned()));
        };
        self.o_proj.forward(&gated)
    }

    /// Runs a single decode step (`S == 1`) across `B` heterogeneous requests whose individual KV
    /// and indexer caches may sit at completely different sequence offsets (`clade:REV-57` P5).
    ///
    /// All heavy linear projections (`in_proj`, `mul_sigmoid`, `o_proj`) and fused `qk_norm_rope`
    /// (with per-slot heterogeneous KV offsets) run batched across `[B, 1, D]`, sharing 100% of
    /// weight memory bandwidth; only the lightweight per-request cache update + sparse SDPA runs
    /// per slot without any KV padding.
    ///
    /// # Errors
    ///
    /// Propagates MLX or Metal kernel errors.
    pub fn forward_heterogeneous_batch(
        &self,
        x: &Array,
        caches: &mut [&mut LayerCache],
    ) -> Result<Array> {
        let shape = x.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
        if s != 1 || usize::try_from(b).unwrap_or(0) != caches.len() {
            return Err(ModelError::InvalidInput(format!(
                "forward_heterogeneous_batch requires s=1 and caches.len()==B; got \
                 shape={shape:?} caches={}",
                caches.len()
            )));
        }

        let mut offsets = Vec::with_capacity(caches.len());
        for slot in caches.iter() {
            let LayerCache::Qsa { kv, .. } = slot else {
                return Err(ModelError::InvalidInput(
                    "QSA layer requires Qsa cache slot".to_owned(),
                ));
            };
            offsets.push(kv.offset());
        }

        let (q_all, k_all, v_raw, idx_qk, fused_all, gate_sep) = match &self.in_proj {
            QsaInProj::Fused { proj, splits } => {
                let all = proj.forward(x)?;
                let (q_all, k_all) = qk_norm_rope_qsa_fused(
                    &all,
                    splits[0],
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    self.q_norm.weight(),
                    self.k_norm.weight(),
                    &offsets,
                    self.rotary_dim,
                    self.rope_theta,
                    self.q_norm.eps(),
                )?;
                let v_raw = all.try_index((.., .., splits[1]..splits[2]))?;
                let idx_qk = all.try_index((.., .., splits[2]..))?;
                (q_all, k_all, v_raw, idx_qk, Some(all), None)
            }
            QsaInProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let Some(ref idx_proj) = self.indexer.index_qk_proj else {
                    return Err(ModelError::InvalidInput(
                        "missing QSA indexer projection".to_owned(),
                    ));
                };
                let q_and_gate =
                    q_proj
                        .forward(x)?
                        .reshape(&[b, 1, self.n_heads, 2 * self.head_dim])?;
                let parts = q_and_gate.split_equal(2, -1)?;
                let (Some(q_raw), Some(gate_raw)) = (parts.first(), parts.get(1)) else {
                    return Err(ModelError::InvalidInput("q_proj split failed".to_owned()));
                };
                let gate = gate_raw.reshape(&[b, 1, self.n_heads * self.head_dim])?;
                let k_reshaped =
                    k_proj
                        .forward(x)?
                        .reshape(&[b, 1, self.n_kv_heads, self.head_dim])?;
                let (q_all, k_all) = qk_norm_rope(
                    q_raw,
                    &k_reshaped,
                    self.q_norm.weight(),
                    self.k_norm.weight(),
                    &offsets,
                    self.rotary_dim,
                    self.rope_theta,
                    self.q_norm.eps(),
                )?;
                (
                    q_all,
                    k_all,
                    v_proj.forward(x)?,
                    idx_proj.forward(x)?,
                    None,
                    Some(gate),
                )
            }
        };
        let v_all = v_raw
            .reshape(&[b, 1, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let mut per_req_out = Vec::with_capacity(caches.len());
        for (i, slot) in caches.iter_mut().enumerate() {
            let LayerCache::Qsa { kv, indexer } = slot else {
                return Err(ModelError::InvalidInput(
                    "QSA layer requires Qsa cache slot".to_owned(),
                ));
            };
            let idx = i32::try_from(i).unwrap_or(0);
            let qi = q_all.try_index((idx..(idx + 1), .., .., ..))?;
            let ki = k_all.try_index((idx..(idx + 1), .., .., ..))?;
            let vi = v_all.try_index((idx..(idx + 1), .., .., ..))?;
            let (k_full, v_full) = kv.update_and_fetch(&ki, &vi)?;
            let idx_qk_i = idx_qk.try_index((idx..(idx + 1), .., ..))?;
            let selection = self.indexer.forward_from_qk(&idx_qk_i, indexer)?;
            let oi = if let Some((tok, valid)) = selection {
                self.sparse_attention(&qi, kv, &k_full, &v_full, &tok, &valid)?
            } else {
                scaled_dot_product_attention(&qi, &k_full, &v_full, self.scale, None, None)?
            };
            per_req_out.push(oi);
        }

        let refs: Vec<&Array> = per_req_out.iter().collect();
        let out = ops::concatenate(&refs, 0)?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, 1, self.n_heads * self.head_dim])?;
        let gated = if let Some(ref all) = fused_all {
            mul_sigmoid_qsa_strided(&out, all, self.n_heads, self.head_dim)?
        } else if let Some(ref gate) = gate_sep {
            mul_sigmoid(&out, gate)?
        } else {
            return Err(ModelError::InvalidInput("missing QSA gate".to_owned()));
        };
        self.o_proj.forward(&gated)
    }

    fn sparse_attention(
        &self,
        q: &Array,
        kv_cache: &ChunkedKvCache,
        k_view: &Array,
        v_view: &Array,
        tok: &Array,
        valid: &Array,
    ) -> Result<Array> {
        let q_shape = q.shape();
        let (b, h, s, d) = (
            *q_shape.first().unwrap_or(&1),
            *q_shape.get(1).unwrap_or(&self.n_heads),
            *q_shape.get(2).unwrap_or(&1),
            *q_shape.get(3).unwrap_or(&self.head_dim),
        );

        // Single-sequence (`B == 1`, both `S == 1` decode and `S > 1` verify/prefill):
        // dispatch our Metal 4 `tensor_ops` zero-copy fused indexed kernel (4.0x faster than
        // gather+SDPA even at `S == 1`, eliminating 42 MB/step of KV gather copies per
        // `clade:DES-397`).
        if b == 1 {
            let k_buf = kv_cache.keys_buffer().unwrap_or(k_view);
            let v_buf = kv_cache.values_buffer().unwrap_or(v_view);
            let idx = ops::select(valid, tok, Array::from_int(-1))?.try_index((0, .., ..))?;
            let q_3d = q.try_index((0, .., .., ..))?;
            let k_3d = k_buf.try_index((0, .., .., ..))?;
            let v_3d = v_buf.try_index((0, .., .., ..))?;
            if let Some(out_3d) =
                qsa_indexed_attention(&q_3d, &k_3d, &v_3d, &idx, self.scale, self.sparse_variant)?
            {
                return Ok(out_3d.reshape(&[1, h, s, d])?);
            }
        }

        // Decode (`S == 1`) or multi-query fallback: flat gather over selected key rows + MLX SDPA.
        let k_buf = kv_cache.keys_buffer().unwrap_or(k_view);
        let v_buf = kv_cache.values_buffer().unwrap_or(v_view);
        let t_cap = *k_buf.shape().get(2).unwrap_or(&1);
        let first = ops::arange::<i32, i32>(0, b * self.n_kv_heads * t_cap, t_cap)?.reshape(&[
            b,
            self.n_kv_heads,
            1,
        ])?;
        let k_flat = k_buf.reshape(&[-1, d])?;
        let v_flat = v_buf.reshape(&[-1, d])?;
        if s == 1 {
            let tok_1 = tok.try_index((.., ..1, ..))?;
            let rows = first.add(&tok_1)?;
            let k_sel = k_flat.take_axis(&rows, 0)?;
            let v_sel = v_flat.take_axis(&rows, 0)?;
            let valid_4d = valid.reshape(&[b, 1, 1, -1])?;
            return Ok(scaled_dot_product_attention(
                q,
                &k_sel,
                &v_sel,
                self.scale,
                ScaledDotProductAttentionMask::Array(&valid_4d),
                None,
            )?);
        }

        // Exact per-query fallback when `s > 1` (e.g. non-bf16 or b > 1 where the fused QSA
        // kernel is unavailable): each query `qi` attends strictly to its own `tok[:, qi, :]`.
        let mut per_q = Vec::with_capacity(usize::try_from(s).unwrap_or(0));
        for qi in 0..s {
            let q_i = q.try_index((.., .., qi..(qi + 1), ..))?;
            let tok_i = tok.try_index((.., qi..(qi + 1), ..))?;
            let rows_i = first.add(&tok_i)?;
            let k_sel = k_flat.take_axis(&rows_i, 0)?;
            let v_sel = v_flat.take_axis(&rows_i, 0)?;
            let valid_i = valid
                .try_index((.., qi..(qi + 1), ..))?
                .reshape(&[b, 1, 1, -1])?;
            per_q.push(scaled_dot_product_attention(
                &q_i,
                &k_sel,
                &v_sel,
                self.scale,
                ScaledDotProductAttentionMask::Array(&valid_i),
                None,
            )?);
        }
        let refs: Vec<&Array> = per_q.iter().collect();
        Ok(ops::concatenate(&refs, 2)?)
    }

    /// Re-quantizes this QSA attention block's dense linear projections in place to
    /// `(target_bits, 64)`.
    ///
    /// # Errors
    ///
    /// Propagates MLX quantization errors.
    pub fn compress_dense_layers(&mut self, target_bits: i32) -> Result<usize> {
        let mut count = 0_usize;
        match &mut self.in_proj {
            QsaInProj::Fused { proj, .. } => {
                if proj.requantize_in_place(target_bits, 64)? {
                    count += 1;
                }
            }
            QsaInProj::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                for l in [q_proj, k_proj, v_proj] {
                    if l.requantize_in_place(target_bits, 64)? {
                        count += 1;
                    }
                }
                if let Some(ref mut idx_proj) = self.indexer.index_qk_proj
                    && idx_proj.requantize_in_place(target_bits, 64)?
                {
                    count += 1;
                }
            }
        }
        if self.o_proj.requantize_in_place(target_bits, 64)? {
            count += 1;
        }
        Ok(count)
    }
}

/// Per-Layer N-gram Embedding (PLE) hash table bank (16 prime-sized quantized tables).
#[derive(Debug)]
pub struct NGramEmbedding {
    ngram_size: i32,
    heads_per_ngram: i32,
    eos_token_id: i32,
    mults_arr: Array,
    sizes_arr: Array,
    tables: Vec<EmbeddingLayer>,
}

impl NGramEmbedding {
    /// Loads the 16 per-head n-gram embedding tables at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any table weight is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
        ple_layer_index: usize,
    ) -> Result<Self> {
        let layout = NgramLayout::build(
            usize::try_from(cfg.vocab_size).unwrap_or(0),
            cfg.ngram_size,
            cfg.heads_per_ngram,
            cfg.ngram_vocab_size_base,
            cfg.seed,
            ple_layer_index,
        );
        let mut tables = Vec::with_capacity(layout.ngram_heads);
        for h in 0..layout.ngram_heads {
            let table_prefix = format!("{prefix}.ngram_embedding.{h}");
            tables.push(EmbeddingLayer::load(weights, &table_prefix, quant_cfg)?);
        }
        let mults_arr = Array::from_slice(
            &layout.multipliers,
            &[i32::try_from(layout.multipliers.len()).unwrap_or(1)],
        );
        let sizes_arr = Array::from_slice(
            &layout.head_vocab_sizes,
            &[i32::try_from(layout.head_vocab_sizes.len()).unwrap_or(1)],
        );
        Ok(Self {
            ngram_size: i32::try_from(cfg.ngram_size).unwrap_or(3),
            heads_per_ngram: i32::try_from(cfg.heads_per_ngram).unwrap_or(8),
            eos_token_id: i32::try_from(cfg.eos_token_id.primary()).unwrap_or(0),
            mults_arr,
            sizes_arr,
            tables,
        })
    }

    /// Computes exact 64-bit `splitmix64` n-gram row hashes directly on Metal GPU (zero CPU
    /// syncs) and gathers + dequantizes only the active rows across all 16 prime tables.
    ///
    /// When `trace_history` is `Some`, records `(history, prev_len)` for O(1) rollback.
    ///
    /// # Errors
    ///
    /// Propagates Metal kernel or MLX indexing/dequantization errors.
    pub fn forward(
        &self,
        ids: &Array,
        cache: &mut DeltaNetLayerCache,
        trace_history: Option<&mut Option<(Array, i32)>>,
    ) -> Result<Array> {
        let prev_len = self.ngram_size.saturating_sub(1).max(0);
        let ids_i32 = ids.as_dtype(Dtype::Int32)?;
        let batch = *ids_i32.shape().first().unwrap_or(&1);
        let prev = match &cache.ple_ngram_tail {
            Some(tail) => tail.clone(),
            None => ops::full::<i32>(&[batch, prev_len], Array::from_int(self.eos_token_id))?,
        };
        let history = ops::concatenate(&[&prev, &ids_i32], 1)?;
        let hist_len = *history.shape().get(1).unwrap_or(&prev_len);
        cache.ple_ngram_tail = Some(
            history
                .try_index((.., hist_len.saturating_sub(prev_len)..hist_len))?
                .contiguous()?,
        );

        let rows = ple_ngram_hash(
            &history,
            &self.mults_arr,
            &self.sizes_arr,
            i64::from(self.eos_token_id),
            self.ngram_size,
            self.heads_per_ngram,
        )?;
        if let Some(slot) = trace_history {
            *slot = Some((history, prev_len));
        }

        let mut head_embs = Vec::with_capacity(self.tables.len());
        for (h, table) in self.tables.iter().enumerate() {
            let h_i32 = i32::try_from(h).unwrap_or(0);
            let idx = rows.try_index((h_i32, .., ..))?;
            head_embs.push(table.forward(&idx)?);
        }
        let refs: Vec<&Array> = head_embs.iter().collect();
        Ok(ops::concatenate(&refs, -1)?)
    }
}

/// Layer 2 Per-Layer Embedding (PLE) memory injection block with dilated short convolution.
#[derive(Debug)]
pub struct PleLayer {
    d: i32,
    hc: i32,
    dilation: i32,
    short_conv_state_len: i32,
    ple_embedding: NGramEmbedding,
    key_proj: LinearLayer,
    value_proj: LinearLayer,
    norm_key: RmsNorm,
    norm_query: RmsNorm,
    norm_conv: RmsNorm,
    conv1d_weight: Array,
}

impl PleLayer {
    /// Loads a `PleLayer` at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required tensor is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
        ple_layer_index: usize,
    ) -> Result<Self> {
        let ple_embedding = NGramEmbedding::load(
            weights,
            &format!("{prefix}.ple_embedding"),
            cfg,
            quant_cfg,
            ple_layer_index,
        )?;
        let key_proj = LinearLayer::load(weights, &format!("{prefix}.key_proj"), quant_cfg)?;
        let value_proj = LinearLayer::load(weights, &format!("{prefix}.value_proj"), quant_cfg)?;
        let norm_key = RmsNorm::load(
            weights,
            &format!("{prefix}.norm_key"),
            Some(cfg.hidden_size),
            cfg.rms_norm_eps,
        )?;
        let norm_query = RmsNorm::load(
            weights,
            &format!("{prefix}.norm_query"),
            Some(cfg.hidden_size),
            cfg.rms_norm_eps,
        )?;
        let norm_conv = RmsNorm::load(
            weights,
            &format!("{prefix}.norm_conv"),
            Some(cfg.hidden_size),
            cfg.rms_norm_eps,
        )?;
        let conv1d_weight = take_weight(weights, &format!("{prefix}.conv1d.weight"))?;
        let dilation = i32::try_from(cfg.ngram_size).unwrap_or(3);
        let k = i32::try_from(cfg.ple_conv_kernel_size).unwrap_or(4);

        Ok(Self {
            d: cfg.hidden_size,
            hc: cfg.hc_count,
            dilation,
            short_conv_state_len: (k - 1) * dilation,
            ple_embedding,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
        })
    }

    /// Computes PLE additive residual over the 4-stream hidden tensor `hidden` (`[1, S, hc*d]`).
    ///
    /// When `trace_out` is `Some`, records O(1) rollback slices for short-conv and n-gram history.
    ///
    /// # Errors
    ///
    /// Propagates MLX errors.
    pub fn forward(
        &self,
        hidden: &Array,
        ids: &Array,
        cache: &mut DeltaNetLayerCache,
        trace_out: Option<&mut Option<PleVerifyTrace>>,
    ) -> Result<Array> {
        let b = *ids.shape().first().unwrap_or(&1);
        let s = *ids.shape().get(1).unwrap_or(&1);
        let mut ngram_trace = None;
        let emb =
            self.ple_embedding
                .forward(ids, cache, trace_out.as_ref().map(|_| &mut ngram_trace))?;

        let key = self
            .norm_key
            .forward(&self.key_proj.forward(&emb)?)?
            .reshape(&[b, s, self.hc, self.d])?;
        let value = self.value_proj.forward(&emb)?.reshape(&[b, s, 1, self.d])?;
        let query = self
            .norm_query
            .forward(hidden)?
            .reshape(&[b, s, self.hc, self.d])?;

        let inv_sqrt_d = Array::from_f32((self.d as f32).sqrt().recip()).as_dtype(key.dtype())?;
        let gate = key
            .multiply(&query)?
            .sum_axis(-1, true)?
            .multiply(&inv_sqrt_d)?;
        let eps_arr = Array::from_f32(1e-6).as_dtype(gate.dtype())?;
        let gate = ops::maximum(&ops::abs(&gate)?, &eps_arr)?
            .sqrt()?
            .multiply(&ops::sign(&gate)?)?;
        let hc_d = self.hc.checked_mul(self.d).ok_or_else(|| {
            ModelError::InvalidInput("PLE hidden dimension hc * d overflow".to_owned())
        })?;
        let gated = ops::sigmoid(&gate)?
            .multiply(&value)?
            .reshape(&[b, s, hc_d])?;

        let conv_in = self.norm_conv.forward(&gated)?;
        let n = self.short_conv_state_len;
        let state = match &cache.ple_conv_state {
            Some(st) => st.clone(),
            None => ops::zeros_dtype(&[b, n, hc_d], gated.dtype())?,
        };
        let full = ops::concatenate(&[&state, &conv_in], 1)?;
        let full_len = *full.shape().get(1).unwrap_or(&n);
        cache.ple_conv_state = Some(
            full.try_index((.., full_len.saturating_sub(n)..full_len, ..))?
                .contiguous()?,
        );
        let short_conv = nn::silu(&ops::conv1d(
            &full,
            &self.conv1d_weight,
            1,
            0,
            self.dilation,
            hc_d,
        )?)?;

        if let (Some(slot), Some((ngram_history, ngram_keep))) = (trace_out, ngram_trace) {
            *slot = Some(PleVerifyTrace {
                conv_full: full,
                conv_keep: n,
                ngram_history,
                ngram_keep,
            });
        }

        Ok(gated.add(&short_conv)?)
    }
}

#[derive(Debug)]
enum SharedGateUp {
    Fused(LinearLayer),
    Separate {
        gate_proj: LinearLayer,
        up_proj: LinearLayer,
    },
}

/// Shared SwiGLU MLP block (`down_proj(silu(gate_proj(x)) * up_proj(x))`).
#[derive(Debug)]
struct SharedMlp {
    gate_up: SharedGateUp,
    down_proj: LinearLayer,
}

impl SharedMlp {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let gate_proj = LinearLayer::load(weights, &format!("{prefix}.gate_proj"), quant_cfg)?;
        let up_proj = LinearLayer::load(weights, &format!("{prefix}.up_proj"), quant_cfg)?;
        let gate_up = if let Some(fused) = LinearLayer::try_concat_rows(&[&gate_proj, &up_proj])? {
            SharedGateUp::Fused(fused)
        } else {
            SharedGateUp::Separate { gate_proj, up_proj }
        };
        Ok(Self {
            gate_up,
            down_proj: LinearLayer::load(weights, &format!("{prefix}.down_proj"), quant_cfg)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let act = match &self.gate_up {
            SharedGateUp::Fused(gu) => swiglu_split_last(&gu.forward(x)?)?,
            SharedGateUp::Separate { gate_proj, up_proj } => {
                let g = gate_proj.forward(x)?;
                let u = up_proj.forward(x)?;
                swiglu_fused(&g, &u)?
            }
        };
        self.down_proj.forward(&act)
    }

    fn compress_dense_layers(&mut self, target_bits: i32) -> Result<usize> {
        let mut count = 0_usize;
        match &mut self.gate_up {
            SharedGateUp::Fused(gu) => {
                if gu.requantize_in_place(target_bits, 64)? {
                    count += 1;
                }
            }
            SharedGateUp::Separate { gate_proj, up_proj } => {
                if gate_proj.requantize_in_place(target_bits, 64)? {
                    count += 1;
                }
                if up_proj.requantize_in_place(target_bits, 64)? {
                    count += 1;
                }
            }
        }
        if self.down_proj.requantize_in_place(target_bits, 64)? {
            count += 1;
        }
        Ok(count)
    }
}

/// Sparse Mixture-of-Experts block (256 routed experts top-8 + 1 sigmoid-gated shared expert).
#[derive(Debug)]
pub struct SparseMoeBlock {
    top_k: i32,
    gate: LinearLayer,
    switch_gate: SwitchLinear,
    switch_up: SwitchLinear,
    switch_down: SwitchLinear,
    shared_expert: SharedMlp,
    shared_expert_gate: LinearLayer,
}

impl SparseMoeBlock {
    /// Loads a `SparseMoeBlock` at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if any required tensor is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        // Keep MoE switch_gate / switch_up separate rather than concatenating 12+ GB of routed
        // experts into a duplicated buffer during load, which would peak above 48 GiB wired RAM
        // on 64 GB Macs.
        Ok(Self {
            top_k: cfg.num_experts_per_tok,
            gate: LinearLayer::load(weights, &format!("{prefix}.gate"), quant_cfg)?,
            switch_gate: SwitchLinear::load(
                weights,
                &format!("{prefix}.switch_mlp.gate_proj"),
                quant_cfg,
            )?,
            switch_up: SwitchLinear::load(
                weights,
                &format!("{prefix}.switch_mlp.up_proj"),
                quant_cfg,
            )?,
            switch_down: SwitchLinear::load(
                weights,
                &format!("{prefix}.switch_mlp.down_proj"),
                quant_cfg,
            )?,
            shared_expert: SharedMlp::load(weights, &format!("{prefix}.shared_expert"), quant_cfg)?,
            shared_expert_gate: LinearLayer::load(
                weights,
                &format!("{prefix}.shared_expert_gate"),
                quant_cfg,
            )?,
        })
    }

    fn switch_swiglu(&self, x: &Array, indices: &Array, sorted: bool) -> Result<Array> {
        let g = self.switch_gate.forward(x, indices, sorted)?;
        let u = self.switch_up.forward(x, indices, sorted)?;
        Ok(swiglu_fused(&g, &u)?)
    }

    /// Eagerly materializes routed expert weights (`switch_gate`, `switch_up`, `switch_down`)
    /// from lazy safetensors `pread` handles (`clade:REV-57` P2).
    ///
    /// # Errors
    ///
    /// Propagates MLX evaluation errors.
    pub fn eval_weights(&self) -> Result<()> {
        self.switch_gate.eval_weights()?;
        self.switch_up.eval_weights()?;
        self.switch_down.eval_weights()?;
        Ok(())
    }

    /// Runs MoE routing + sorted/unsorted SwitchGLU + gated shared expert.
    ///
    /// # Errors
    ///
    /// Propagates MLX errors.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let (b, s, d) = (
            *shape.first().unwrap_or(&1),
            *shape.get(1).unwrap_or(&1),
            *shape.get(2).unwrap_or(&1),
        );

        let logits = self.gate.forward(&x.as_dtype(Dtype::Float32)?)?;
        let e_dim = *logits.shape().last().unwrap_or(&0);
        let (idx, weights) = if e_dim > 0 && e_dim % 32 == 0 && e_dim <= 512 && self.top_k <= 16 {
            moe_router_topk8(&logits, self.top_k)?
        } else {
            let idx = ops::argpartition_axis(&logits.negative()?, self.top_k - 1, -1)?
                .try_index((.., .., ..self.top_k))?;
            let top_logits = take_along_axis(&logits, &idx, -1)?;
            let weights = ops::softmax_axis(&top_logits, -1, false)?;
            (idx, weights)
        };

        let num_tokens = b * s;
        let routed = if num_tokens * self.top_k >= 64 {
            // Prefill path: sort by expert ID to unlock the 15.7x-20.5x faster sorted gather_qmm
            // NAX kernel.
            let x_flat = x.reshape(&[num_tokens, 1, d])?;
            let idx_flat = idx.reshape(&[num_tokens * self.top_k])?;
            let order = ops::argsort(&idx_flat)?;
            let inv_order = ops::argsort(&order)?;
            let tok_order = order.floor_divide(Array::from_int(self.top_k))?;
            let x_sorted =
                x_flat
                    .take_axis(&tok_order, 0)?
                    .reshape(&[num_tokens * self.top_k, 1, 1, d])?;
            let idx_sorted = idx_flat
                .take_axis(&order, 0)?
                .reshape(&[num_tokens * self.top_k, 1])?;

            let act = self.switch_swiglu(&x_sorted, &idx_sorted, true)?;
            let down = self
                .switch_down
                .forward(&act, &idx_sorted, true)?
                .reshape(&[num_tokens * self.top_k, d])?;
            down.take_axis(&inv_order, 0)?
                .reshape(&[b, s, self.top_k, d])?
        } else {
            // Decode path: direct unsorted gather_qmm.
            let x_exp = x.reshape(&[b, s, 1, 1, d])?;
            let act = self.switch_swiglu(&x_exp, &idx, false)?;
            self.switch_down
                .forward(&act, &idx, false)?
                .reshape(&[b, s, self.top_k, d])?
        };

        let shared_gate_logit = self.shared_expert_gate.forward(x)?;
        let shared_out = self.shared_expert.forward(x)?;
        Ok(moe_combine_shared(
            &routed,
            &weights,
            &shared_out,
            &shared_gate_logit,
        )?)
    }

    /// Re-quantizes the MoE block's dense shared expert projections in place (leaving routed
    /// 4-bit experts and router gate untouched).
    ///
    /// # Errors
    ///
    /// Propagates MLX quantization errors.
    pub fn compress_dense_layers(&mut self, target_bits: i32) -> Result<usize> {
        let mut count = self.shared_expert.compress_dense_layers(target_bits)?;
        if self
            .shared_expert_gate
            .requantize_in_place(target_bits, 64)?
        {
            count += 1;
        }
        Ok(count)
    }
}

/// Static token-mixer enum avoiding `dyn Trait` overhead in the 40-layer hot loop.
#[derive(Debug)]
pub enum LayerMixer {
    /// Gated DeltaNet recurrent attention.
    Linear(Box<GatedDeltaNet>),
    /// QSA sparse full attention.
    Full(Box<QsaAttention>),
}

/// One complete Qwen4 decoder layer.
#[derive(Debug)]
pub struct DecoderLayer {
    mixer: LayerMixer,
    mlp: SparseMoeBlock,
    ple: Option<Box<PleLayer>>,
    attn_hc: GatedResidual,
    mlp_hc: GatedResidual,
}

impl DecoderLayer {
    /// Loads decoder layer `layer_idx` (`0..num_hidden_layers`) from `model.layers.{layer_idx}`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] if any required weight is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        layer_idx: usize,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let prefix = format!("model.layers.{layer_idx}");
        Self::load_at_prefix(weights, &prefix, layer_idx, cfg, quant_cfg)
    }

    /// Loads a decoder layer at an explicit weight `prefix` (e.g. `model.layers.{i}` or
    /// `mtp.layers.0`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] if any required weight is missing.
    pub fn load_at_prefix(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        layer_idx: usize,
        cfg: &TextConfig,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let mixer = match cfg.layer_kind(layer_idx)? {
            LayerKind::LinearAttention => LayerMixer::Linear(Box::new(GatedDeltaNet::load(
                weights,
                &format!("{prefix}.linear_attn"),
                cfg,
                quant_cfg,
            )?)),
            LayerKind::FullAttention => LayerMixer::Full(Box::new(QsaAttention::load(
                weights,
                &format!("{prefix}.self_attn"),
                cfg,
                quant_cfg,
            )?)),
        };
        let mlp = SparseMoeBlock::load(weights, &format!("{prefix}.mlp"), cfg, quant_cfg)?;
        let ple = match cfg.ple_index_for_layer(layer_idx) {
            Some(ple_idx) => Some(Box::new(PleLayer::load(
                weights,
                &format!("{prefix}.ple"),
                cfg,
                quant_cfg,
                ple_idx,
            )?)),
            None => None,
        };
        let attn_hc = GatedResidual::load(
            weights,
            &format!("{prefix}.attn_hyper_connection"),
            cfg,
            quant_cfg,
            true,
        )?;
        let mlp_hc = GatedResidual::load(
            weights,
            &format!("{prefix}.mlp_hyper_connection"),
            cfg,
            quant_cfg,
            true,
        )?;

        Ok(Self {
            mixer,
            mlp,
            ple,
            attn_hc,
            mlp_hc,
        })
    }

    /// Eagerly materializes heavy layer weights (routed MoE experts + PLE tables) from lazy
    /// safetensors `pread` handles so the first HTTP request sees zero cold disk-read latency.
    ///
    /// # Errors
    ///
    /// Propagates MLX evaluation errors.
    pub fn eval_weights(&self) -> Result<()> {
        self.mlp.eval_weights()?;
        if let Some(ref ple) = self.ple {
            for table in &ple.ple_embedding.tables {
                table.eval_weights()?;
            }
        }
        Ok(())
    }

    /// Re-quantizes this layer's >`target_bits` dense projections (mixer, Hyper-Connections, and
    /// MoE shared expert) in place to `(target_bits, 64)` (`clade:DES-397` Phase 3/4).
    ///
    /// # Errors
    ///
    /// Propagates MLX quantization errors.
    pub fn compress_dense_layers(&mut self, target_bits: i32) -> Result<usize> {
        let mut count = 0_usize;
        match &mut self.mixer {
            LayerMixer::Linear(gdn) => count += gdn.compress_dense_layers(target_bits)?,
            LayerMixer::Full(qsa) => count += qsa.compress_dense_layers(target_bits)?,
        }
        count += self.mlp.compress_dense_layers(target_bits)?;
        count += self.attn_hc.compress_dense_layers(target_bits)?;
        count += self.mlp_hc.compress_dense_layers(target_bits)?;
        Ok(count)
    }

    /// Runs one Qwen4 decoder layer over the 4-stream residual state `h` with a deferred residual
    /// write `(prev_x, prev_inject)` from the preceding block, returning `(h,
    /// next_deferred_write)`.
    ///
    /// Fuses both `prev_mlp_inject + attn_hc.norm` and `attn_inject + mlp_hc.norm` via
    /// [`hc_inject_and_norm`], cutting 80 launches and 80 global-memory round-trips per pass.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on mismatched cache variant or MLX errors.
    pub fn forward_deferred(
        &self,
        mut h: Array,
        pending: Option<(Array, Array)>,
        ids: &Array,
        cache: &mut LayerCache,
        mut trace_out: Option<&mut Option<LayerVerifyTrace>>,
    ) -> Result<(Array, Option<(Array, Array)>)> {
        let mut ple_trace = None;
        let (x, attn_inject) = if let Some(ref ple) = self.ple {
            if let Some((ref px, ref pinj)) = pending {
                h = inject_residual(&h, px, pinj)?;
            }
            let LayerCache::DeltaNet(dn_cache) = cache else {
                return Err(ModelError::InvalidInput(
                    "PLE layer requires DeltaNet cache slot".to_owned(),
                ));
            };
            let ple_out = ple.forward(
                &h,
                ids,
                dn_cache,
                trace_out.as_ref().map(|_| &mut ple_trace),
            )?;
            h = h.add(&ple_out)?;
            self.attn_hc.forward(&h)?
        } else if let Some((ref px, ref pinj)) = pending {
            let (h_new, x_attn, inj) = self.attn_hc.forward_with_inject(&h, px, pinj)?;
            h = h_new;
            (x_attn, inj)
        } else {
            self.attn_hc.forward(&h)?
        };

        let mixed = match (&self.mixer, cache) {
            (LayerMixer::Linear(gdn), LayerCache::DeltaNet(dn_cache)) => {
                let mut dn_trace = None;
                let out = gdn.forward(&x, dn_cache, trace_out.as_ref().map(|_| &mut dn_trace))?;
                if let (Some(slot), Some(mut t)) = (trace_out.take(), dn_trace) {
                    t.ple = ple_trace;
                    *slot = Some(LayerVerifyTrace::DeltaNet(Box::new(t)));
                }
                out
            }
            (LayerMixer::Full(qsa), LayerCache::Qsa { kv, indexer }) => {
                qsa.forward(&x, kv, indexer, trace_out)?
            }
            _ => {
                return Err(ModelError::InvalidInput(
                    "decoder layer mixer does not match cache slot type".to_owned(),
                ));
            }
        };

        let (x_mlp, mlp_inject) = if let Some(ref inj) = attn_inject {
            let (h_new, xm, minj) = self.mlp_hc.forward_with_inject(&h, &mixed, inj)?;
            h = h_new;
            (xm, minj)
        } else {
            self.mlp_hc.forward(&h)?
        };
        let mlp_out = self.mlp.forward(&x_mlp)?;
        let next_pending = mlp_inject.map(|inj| (mlp_out, inj));
        Ok((h, next_pending))
    }

    /// Runs one Qwen4 decoder layer across `B` heterogeneous concurrent requests (`S == 1`)
    /// sharing 100% of MoE, HC, DeltaNet, PLE, and QSA projection weights (`clade:REV-57` P5).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on mismatched cache variant or MLX errors.
    pub fn forward_deferred_batched(
        &self,
        mut h: Array,
        pending: Option<(Array, Array)>,
        ids: &Array,
        caches: &mut [&mut LayerCache],
    ) -> Result<(Array, Option<(Array, Array)>)> {
        match &self.mixer {
            LayerMixer::Linear(_) => {
                // Gather fixed-size DeltaNet (and optional Layer 2 PLE) states across all B slots.
                let mut conv_parts = Vec::with_capacity(caches.len());
                let mut rec_parts = Vec::with_capacity(caches.len());
                let mut ple_conv_parts = Vec::with_capacity(caches.len());
                let mut ple_tail_parts = Vec::with_capacity(caches.len());
                for slot in caches.iter() {
                    let LayerCache::DeltaNet(dn) = slot else {
                        return Err(ModelError::InvalidInput(
                            "DeltaNet layer requires DeltaNet cache slot".to_owned(),
                        ));
                    };
                    let Some(ref cs) = dn.conv_state else {
                        return Err(ModelError::InvalidInput(
                            "batched decode requires prefilled DeltaNet conv_state".to_owned(),
                        ));
                    };
                    let Some(ref rs) = dn.recurrent_state else {
                        return Err(ModelError::InvalidInput(
                            "batched decode requires prefilled DeltaNet recurrent_state".to_owned(),
                        ));
                    };
                    conv_parts.push(cs);
                    rec_parts.push(rs);
                    if self.ple.is_some() {
                        if let Some(ref pcs) = dn.ple_conv_state {
                            ple_conv_parts.push(pcs);
                        }
                        if let Some(ref pnt) = dn.ple_ngram_tail {
                            ple_tail_parts.push(pnt);
                        }
                    }
                }
                let mut batched = LayerCache::DeltaNet(DeltaNetLayerCache {
                    conv_state: Some(ops::concatenate(&conv_parts, 0)?),
                    recurrent_state: Some(ops::concatenate(&rec_parts, 0)?),
                    ple_conv_state: if self.ple.is_some() && ple_conv_parts.len() == caches.len() {
                        Some(ops::concatenate(&ple_conv_parts, 0)?)
                    } else {
                        None
                    },
                    ple_ngram_tail: if self.ple.is_some() && ple_tail_parts.len() == caches.len() {
                        Some(ops::concatenate(&ple_tail_parts, 0)?)
                    } else {
                        None
                    },
                });
                let out = self.forward_deferred(h, pending, ids, &mut batched, None)?;
                let LayerCache::DeltaNet(updated) = batched else {
                    return Err(ModelError::InvalidInput(
                        "unexpected cache variant".to_owned(),
                    ));
                };
                // Axis-0 slices of row-contiguous [B, ...] buffers are already row-contiguous
                // zero-copy views; avoiding `.contiguous()` saves 60*B GPU copy launches/step.
                for (i, slot) in caches.iter_mut().enumerate() {
                    let LayerCache::DeltaNet(dn) = slot else {
                        continue;
                    };
                    let idx = i32::try_from(i).unwrap_or(0);
                    if let Some(ref cs) = updated.conv_state {
                        dn.conv_state = Some(cs.try_index((idx..(idx + 1), .., ..))?);
                    }
                    if let Some(ref rs) = updated.recurrent_state {
                        dn.recurrent_state = Some(rs.try_index((idx..(idx + 1), .., .., ..))?);
                    }
                    if let Some(ref pcs) = updated.ple_conv_state {
                        dn.ple_conv_state = Some(pcs.try_index((idx..(idx + 1), .., ..))?);
                    }
                    if let Some(ref pnt) = updated.ple_ngram_tail {
                        dn.ple_ngram_tail = Some(pnt.try_index((idx..(idx + 1), ..))?);
                    }
                }
                Ok(out)
            }
            LayerMixer::Full(qsa) => {
                let (x, attn_inject) = if let Some((ref px, ref pinj)) = pending {
                    let (h_new, x_attn, inj) = self.attn_hc.forward_with_inject(&h, px, pinj)?;
                    h = h_new;
                    (x_attn, inj)
                } else {
                    self.attn_hc.forward(&h)?
                };
                let mixed = qsa.forward_heterogeneous_batch(&x, caches)?;
                let (x_mlp, mlp_inject) = if let Some(ref inj) = attn_inject {
                    let (h_new, xm, minj) = self.mlp_hc.forward_with_inject(&h, &mixed, inj)?;
                    h = h_new;
                    (xm, minj)
                } else {
                    self.mlp_hc.forward(&h)?
                };
                let mlp_out = self.mlp.forward(&x_mlp)?;
                let next_pending = mlp_inject.map(|inj| (mlp_out, inj));
                Ok((h, next_pending))
            }
        }
    }

    /// Runs one Qwen4 decoder layer over the 4-stream residual state `h` (materializing the final
    /// MLP residual write before returning).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on mismatched cache variant or MLX errors.
    pub fn forward(
        &self,
        h: Array,
        ids: &Array,
        cache: &mut LayerCache,
        trace_out: Option<&mut Option<LayerVerifyTrace>>,
    ) -> Result<Array> {
        let (mut h, pending) = self.forward_deferred(h, None, ids, cache, trace_out)?;
        if let Some((ref px, ref pinj)) = pending {
            h = inject_residual(&h, px, pinj)?;
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use qwen4_rs_loader::{EosTokenIds, RopeParameters, TextConfig};

    use super::{GatedDeltaNet, QsaIndexer};
    use crate::ModelError;

    fn sample_text_config() -> TextConfig {
        TextConfig {
            hidden_size: 2048,
            num_hidden_layers: 4,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
            rope_parameters: RopeParameters {
                rope_theta: 10_000_000.0,
                partial_rotary_factor: 0.25,
            },
            eos_token_id: EosTokenIds::Single(248_044),
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            hc_count: 4,
            hc_lowrank: 256,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 10_000_000,
            ple_embed_dim: 2048,
            ple_layer_ids: vec![2],
            ple_conv_kernel_size: 4,
            seed: 1234,
            layer_types: Vec::new(),
            full_attention_interval: 4,
            output_gate_type: None,
            hidden_act: "silu".to_owned(),
            tie_word_embeddings: false,
        }
    }

    #[test]
    fn test_should_reject_non_positive_compress_ratio_in_qsa_indexer_load() {
        let mut weights = HashMap::new();
        let mut cfg = sample_text_config();
        cfg.indexer_compress_ratio = 0;
        assert!(matches!(
            QsaIndexer::load(&mut weights, "indexer", &cfg, None),
            Err(ModelError::InvalidInput(_))
        ));

        cfg.indexer_compress_ratio = -4;
        assert!(matches!(
            QsaIndexer::load(&mut weights, "indexer", &cfg, None),
            Err(ModelError::InvalidInput(_))
        ));
    }

    #[test]
    fn test_should_reject_dimension_overflow_in_gated_delta_net_load() {
        let mut weights = HashMap::new();
        let mut cfg = sample_text_config();
        cfg.linear_key_head_dim = i32::MAX;
        cfg.linear_num_key_heads = 2;
        assert!(matches!(
            GatedDeltaNet::load(&mut weights, "linear_attn", &cfg, None),
            Err(ModelError::InvalidInput(_))
        ));
    }
}
