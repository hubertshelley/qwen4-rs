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
};
use qwen4_rs_kernels::{
    SparseAttnVariant, gated_delta_step, ple_ngram_hash, qsa_indexed_attention,
};
use qwen4_rs_loader::{LayerKind, NgramLayout, QuantizationConfig, TextConfig};

use crate::{
    cache::{ChunkedKvCache, DeltaNetLayerCache, LayerCache},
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

    /// Mixes the 4 streams into `(mixed [B, S, d], optional inject [B, S, hc])`.
    ///
    /// # Errors
    ///
    /// Propagates MLX errors.
    pub fn forward(&self, hyper: &Array) -> Result<(Array, Option<Array>)> {
        let shape = hyper.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
        let hc_scale = Array::from_f32((self.hc as f32).recip()).as_dtype(hyper.dtype())?;

        let normed = self.hc_norm.forward(hyper)?;
        let down = self.input_mix_weight_down.forward(&normed)?;

        let low = down.try_index((.., .., ..self.lowrank))?;
        let w = nn::silu(&low.multiply(&hc_scale)?)?;
        let w = ops::sigmoid(&self.input_mix_weight_up.forward(&w)?)?
            .reshape(&[b, s, self.hc, self.d])?;
        let normed_4 = normed.reshape(&[b, s, self.hc, self.d])?;
        let mixed = w.multiply(&normed_4)?.mean_axis(-2, false)?;

        if !self.use_combine {
            return Ok((mixed, None));
        }
        let inj_raw = down.try_index((.., .., self.lowrank..))?;
        let two = Array::from_f32(2.0).as_dtype(inj_raw.dtype())?;
        let inject = ops::sigmoid(&inj_raw.multiply(&hc_scale)?)?.multiply(&two)?;
        Ok((mixed, Some(inject)))
    }
}

/// Adds `x` (`[B, S, d]`) back into every Hyper-Connection stream scaled by `inject` (`[B, S,
/// hc]`).
fn inject_residual(hyper: &Array, x: &Array, inject: &Array) -> Result<Array> {
    let shape = x.shape();
    let (b, s, d) = (
        *shape.first().unwrap_or(&1),
        *shape.get(1).unwrap_or(&1),
        *shape.get(2).unwrap_or(&1),
    );
    let hc = *inject.shape().get(2).unwrap_or(&1);
    let x_exp = x.reshape(&[b, s, 1, d])?;
    let inj_exp = inject.reshape(&[b, s, hc, 1])?;
    let scaled = x_exp.multiply(&inj_exp)?.reshape(&[b, s, hc * d])?;
    Ok(hyper.add(&scaled)?)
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
    in_proj_qkv: LinearLayer,
    in_proj_z: LinearLayer,
    in_proj_b: LinearLayer,
    in_proj_a: LinearLayer,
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
        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let value_dim = cfg.linear_value_head_dim * cfg.linear_num_value_heads;
        let conv_dim = key_dim * 2 + value_dim;

        let conv1d_weight = take_weight(weights, &format!("{prefix}.conv1d.weight"))?;
        let in_proj_qkv = LinearLayer::load(weights, &format!("{prefix}.in_proj_qkv"), quant_cfg)?;
        let in_proj_z = LinearLayer::load(weights, &format!("{prefix}.in_proj_z"), quant_cfg)?;
        let in_proj_b = LinearLayer::load(weights, &format!("{prefix}.in_proj_b"), quant_cfg)?;
        let in_proj_a = LinearLayer::load(weights, &format!("{prefix}.in_proj_a"), quant_cfg)?;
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
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            dt_bias,
            a_log,
            norm,
            out_proj,
        })
    }

    /// Runs Gated DeltaNet forward + updates `cache` in-place via fused `gated_delta_step.metal`.
    ///
    /// # Errors
    ///
    /// Propagates MLX or Metal kernel errors.
    pub fn forward(&self, x: &Array, cache: &mut DeltaNetLayerCache) -> Result<Array> {
        let shape = x.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));

        let mixed_qkv = self.in_proj_qkv.forward(x)?;
        let z = self
            .in_proj_z
            .forward(x)?
            .reshape(&[b, s, self.n_v, self.dv])?;
        let b_proj = self.in_proj_b.forward(x)?;
        let a_proj = self.in_proj_a.forward(x)?;

        let keep = self.conv_kernel_size - 1;
        let conv_state = match &cache.conv_state {
            Some(st) => st.clone(),
            None => ops::zeros_dtype(&[b, keep, self.conv_dim], x.dtype())?,
        };
        let conv_input = ops::concatenate(&[&conv_state, &mixed_qkv], 1)?;
        let total_len = *conv_input.shape().get(1).unwrap_or(&keep);
        cache.conv_state = Some(
            conv_input
                .try_index((.., (total_len - keep)..total_len, ..))?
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

        let parts = conv_out.split_at_indices(&[self.key_dim, 2 * self.key_dim], -1)?;
        let (Some(q_raw), Some(k_raw), Some(v_raw)) = (parts.first(), parts.get(1), parts.get(2))
        else {
            return Err(ModelError::InvalidInput(
                "conv_out split failed to yield q, k, v".to_owned(),
            ));
        };
        let q = q_raw.reshape(&[b, s, self.n_k, self.dk])?;
        let k = k_raw.reshape(&[b, s, self.n_k, self.dk])?;
        let v = v_raw.reshape(&[b, s, self.n_v, self.dv])?;

        // L2-normalize q/k and fold `dk^-0.5` readout scale into q (matches `normalize_qk`).
        let inv_scale = (self.dk as f32).sqrt().recip();
        let inv_scale_sq = inv_scale * inv_scale;
        let rms_eps = 1e-6_f32 * inv_scale_sq;
        let q_norm = fast::rms_norm(&q, None, rms_eps)?
            .multiply(&Array::from_f32(inv_scale_sq).as_dtype(q.dtype())?)?;
        let k_norm = fast::rms_norm(&k, None, rms_eps)?
            .multiply(&Array::from_f32(inv_scale).as_dtype(k.dtype())?)?;

        // Compute scalar decay `g` and step size `beta` in float32 (matching MLX 0.32.5 #4760).
        let beta = ops::sigmoid(&b_proj.as_dtype(Dtype::Float32)?)?;
        let a_exp = self.a_log.as_dtype(Dtype::Float32)?.exp()?;
        let sp = nn::softplus(
            &a_proj
                .as_dtype(Dtype::Float32)?
                .add(&self.dt_bias.as_dtype(Dtype::Float32)?)?,
        )?;
        let g = a_exp.negative()?.multiply(&sp)?.exp()?;

        let state_in = match &cache.recurrent_state {
            Some(st) => st.clone(),
            None => ops::zeros_dtype(&[b, self.n_v, self.dv, self.dk], Dtype::Float32)?,
        };

        let (out, state_out) = gated_delta_step(&q_norm, &k_norm, &v, &g, &beta, &state_in, None)?;
        cache.recurrent_state = Some(state_out);

        let gated = self.norm.forward(&out, &z)?.reshape(&[b, s, -1])?;
        self.out_proj.forward(&gated)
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
    index_qk_proj: LinearLayer,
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
            block_topk: cfg.indexer_budget / cfg.indexer_compress_ratio,
            rotary_dim: cfg.rotary_dim(),
            rope_theta: cfg.rope_parameters.rope_theta,
            index_qk_proj,
            q_layernorm,
            k_layernorm,
        })
    }

    fn update_cache(&self, raw_k: &Array, cache: &mut ChunkedKvCache) -> Result<Array> {
        let shape = raw_k.shape();
        let (b, s, d) = (
            *shape.first().unwrap_or(&1),
            *shape.get(1).unwrap_or(&1),
            *shape.get(2).unwrap_or(&self.head_dim),
        );
        let r = self.compress_ratio;

        let raw_k_4d = raw_k.reshape(&[b, 1, s, d])?;
        let (keys_4d, _) = cache.update_and_fetch(&raw_k_4d, &raw_k_4d)?;
        let keys = keys_4d.try_index((.., 0, .., ..))?;
        let n = *keys.shape().get(1).unwrap_or(&s);

        let start = n - s - (r - 1);
        let mut rows = keys.try_index((.., start.max(0).., ..))?;
        if start < 0 {
            let pad_left = -start;
            let zero_pad = ops::zeros_dtype(&[b, pad_left, d], keys.dtype())?;
            rows = ops::concatenate(&[&zero_pad, &rows], 1)?;
        }
        let rows = rows.contiguous()?;
        let m = *rows.shape().get(1).unwrap_or(&s);
        let strides = [
            i64::from(m) * i64::from(d),
            i64::from(d),
            i64::from(d),
            1_i64,
        ];
        let windows = ops::as_strided(&rows, &[b, s, r, d], strides.as_slice(), None)?;
        let pooled = windows
            .as_dtype(Dtype::Float32)?
            .mean_axis(2, false)?
            .as_dtype(keys.dtype())?;
        let normed = self.k_layernorm.forward(&pooled)?;
        let block_keys = fast::rope(
            &normed,
            self.rotary_dim,
            false,
            self.rope_theta,
            1.0,
            start,
            None,
        )?;
        let block_keys_4d = block_keys.reshape(&[b, 1, s, d])?;
        cache.write_values_range(n - s, n, &block_keys_4d);
        Ok(keys)
    }

    /// Updates `idx_cache` and returns `Some((tok_indices, valid_mask))` (`[B, S, (k+1)*r]`)
    /// when `kv_len > token_budget`, or `None` when full causal attention fits inside budget.
    ///
    /// # Errors
    ///
    /// Propagates MLX errors.
    pub fn forward(&self, x: &Array, cache: &mut ChunkedKvCache) -> Result<Option<(Array, Array)>> {
        let shape = x.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
        let r = self.compress_ratio;
        let offset = cache.offset();

        let qk = self.index_qk_proj.forward(x)?;
        let split = self.n_heads * self.head_dim;
        let q = qk
            .try_index((.., .., ..split))?
            .reshape(&[b, s, self.n_heads, self.head_dim])?;
        let raw_k = qk
            .try_index((.., .., split..))?
            .reshape(&[b, s, self.head_dim])?;

        let keys = self.update_cache(&raw_k, cache)?;
        let kv_len = *keys.shape().get(1).unwrap_or(&s);

        if kv_len <= self.token_budget {
            return Ok(None);
        }

        let n_blocks = kv_len / r;
        let Some(v_buf) = cache.values_buffer() else {
            return Ok(None);
        };
        // Read pooled block keys at rows r-1, 2r-1, ..., n_blocks*r - 1.
        let mut block_idx = Vec::with_capacity(usize::try_from(n_blocks).unwrap_or(0));
        for blk in 0..n_blocks {
            block_idx.push((blk + 1) * r - 1);
        }
        let block_idx_arr = Array::from_slice(&block_idx, &[n_blocks]);
        let block_keys = v_buf
            .try_index((.., 0, .., ..))?
            .take_axis(&block_idx_arr, 1)?;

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
        .as_dtype(Dtype::Float32)?;

        let q_arange = ops::arange::<i32, i32>(offset + 1, offset + 1 + s, 1)?;
        let n_complete = q_arange
            .floor_divide(Array::from_int(r))?
            .reshape(&[1, s])?;
        let n_complete = ops::broadcast_to(&n_complete, &[b, s])?;
        let all_visible = offset + 1 >= n_blocks * r;

        let k = self.block_topk.min(n_blocks);
        let step = if s <= 16 {
            n_blocks
        } else {
            TOPK_KEY_BLOCK.max(k)
        };
        let inv_sqrt_d = Array::from_f32((self.head_dim as f32).sqrt().recip());
        let zero_f32 = Array::from_f32(0.0);
        let neg_inf = Array::from_f32(f32::NEG_INFINITY);

        let mut best: Option<Array> = None;
        let mut ids: Option<Array> = None;

        let mut s0 = 0_i32;
        while s0 < n_blocks {
            let s1 = (s0 + step).min(n_blocks);
            let kb = block_keys
                .try_index((.., s0..s1, ..))?
                .as_dtype(Dtype::Float32)?
                .reshape(&[b, 1, s1 - s0, self.head_dim])?
                .swap_axes(-1, -2)?;
            let mut scores = ops::matmul(&q, &kb)?;
            scores = ops::maximum(&scores, &zero_f32)?
                .sum_axis(1, false)?
                .multiply(&inv_sqrt_d)?;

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
            let top = ops::argpartition_axis(&cat_scores.negative()?, k - 1, -1)?.try_index((
                ..,
                ..,
                ..k,
            ))?;
            best = Some(take_along_axis(&cat_scores, &top, -1)?);
            ids = Some(take_along_axis(&cat_cols, &top, -1)?);
            s0 = s1;
        }

        let (Some(best_scores), Some(picked_ids)) = (best, ids) else {
            return Ok(None);
        };
        let tail_id = n_complete.reshape(&[b, s, 1])?;
        let all_ids = ops::concatenate(&[&picked_ids, &tail_id], -1)?;
        let r_range = ops::arange::<i32, i32>(0, r, 1)?;
        let tok = all_ids
            .reshape(&[b, s, k + 1, 1])?
            .multiply(Array::from_int(r))?
            .add(&r_range)?
            .reshape(&[b, s, (k + 1) * r])?;

        let picked_ok = best_scores.gt(&neg_inf)?;
        let tail_ok = ops::ones::<bool>(&[b, s, 1])?;
        let all_picked = ops::concatenate(&[&picked_ok, &tail_ok], -1)?;
        let repeated = ops::repeat_axis::<i32>(&all_picked, r, -1)?;
        let q_pos = ops::arange::<i32, i32>(kv_len - s, kv_len, 1)?.reshape(&[1, s, 1])?;
        let valid = repeated.logical_and(&tok.le(&q_pos)?)?;
        let clamped_tok = ops::minimum(&tok, Array::from_int(kv_len - 1))?;

        Ok(Some((clamped_tok, valid)))
    }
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
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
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
        let indexer = QsaIndexer::load(weights, &format!("{prefix}.indexer"), cfg, quant_cfg)?;

        Ok(Self {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rotary_dim: cfg.rotary_dim(),
            rope_theta: cfg.rope_parameters.rope_theta,
            scale: (cfg.head_dim as f32).sqrt().recip(),
            sparse_variant: SparseAttnVariant::default_for_host(),
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer,
        })
    }

    /// Runs QSA attention and updates both `kv_cache` and `idx_cache`.
    ///
    /// # Errors
    ///
    /// Propagates MLX or Metal kernel errors.
    pub fn forward(
        &self,
        x: &Array,
        kv_cache: &mut ChunkedKvCache,
        idx_cache: &mut ChunkedKvCache,
    ) -> Result<Array> {
        let shape = x.shape();
        let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
        let offset = kv_cache.offset();

        let q_and_gate =
            self.q_proj
                .forward(x)?
                .reshape(&[b, s, self.n_heads, 2 * self.head_dim])?;
        let parts = q_and_gate.split_equal(2, -1)?;
        let (Some(q_raw), Some(gate_raw)) = (parts.first(), parts.get(1)) else {
            return Err(ModelError::InvalidInput("q_proj split failed".to_owned()));
        };
        let gate = gate_raw.reshape(&[b, s, self.n_heads * self.head_dim])?;

        let q = self.q_norm.forward(q_raw)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_norm
            .forward(
                &self
                    .k_proj
                    .forward(x)?
                    .reshape(&[b, s, self.n_kv_heads, self.head_dim])?,
            )?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, s, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let q = fast::rope(
            &q,
            self.rotary_dim,
            false,
            self.rope_theta,
            1.0,
            offset,
            None,
        )?;
        let k = fast::rope(
            &k,
            self.rotary_dim,
            false,
            self.rope_theta,
            1.0,
            offset,
            None,
        )?;

        let (k_full, v_full) = kv_cache.update_and_fetch(&k, &v)?;
        let selection = self.indexer.forward(x, idx_cache)?;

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
        let gated = out.multiply(&ops::sigmoid(&gate)?)?;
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

        // Prefill (`S > 1`, `B == 1`): dispatch our Metal 4 `tensor_ops` fused indexed kernel.
        if s > 1 && b == 1 {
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

        // Decode (`S == 1`) or fallback: flat gather over selected key rows + MLX SDPA.
        let k_buf = kv_cache.keys_buffer().unwrap_or(k_view);
        let v_buf = kv_cache.values_buffer().unwrap_or(v_view);
        let t_cap = *k_buf.shape().get(2).unwrap_or(&1);
        let first = ops::arange::<i32, i32>(0, b * self.n_kv_heads * t_cap, t_cap)?.reshape(&[
            b,
            self.n_kv_heads,
            1,
        ])?;
        let tok_1 = tok.try_index((.., ..1, ..))?;
        let rows = first.add(&tok_1)?;
        let k_sel = k_buf.reshape(&[-1, d])?.take_axis(&rows, 0)?;
        let v_sel = v_buf.reshape(&[-1, d])?.take_axis(&rows, 0)?;
        let valid_4d = valid.reshape(&[b, 1, s, -1])?;
        Ok(scaled_dot_product_attention(
            q,
            &k_sel,
            &v_sel,
            self.scale,
            ScaledDotProductAttentionMask::Array(&valid_4d),
            None,
        )?)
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
    /// # Errors
    ///
    /// Propagates Metal kernel or MLX indexing/dequantization errors.
    pub fn forward(&self, ids: &Array, cache: &mut DeltaNetLayerCache) -> Result<Array> {
        let prev_len = self.ngram_size - 1;
        let ids_i32 = ids.as_dtype(Dtype::Int32)?;
        let prev = match &cache.ple_ngram_tail {
            Some(tail) => tail.clone(),
            None => ops::full::<i32>(&[1, prev_len], Array::from_int(self.eos_token_id))?,
        };
        let history = ops::concatenate(&[&prev, &ids_i32], 1)?;
        let hist_len = *history.shape().get(1).unwrap_or(&prev_len);
        cache.ple_ngram_tail = Some(
            history
                .try_index((.., (hist_len - prev_len)..hist_len))?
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
    /// # Errors
    ///
    /// Propagates MLX errors.
    pub fn forward(
        &self,
        hidden: &Array,
        ids: &Array,
        cache: &mut DeltaNetLayerCache,
    ) -> Result<Array> {
        let s = *ids.shape().get(1).unwrap_or(&1);
        let emb = self.ple_embedding.forward(ids, cache)?;

        let key = self
            .norm_key
            .forward(&self.key_proj.forward(&emb)?)?
            .reshape(&[1, s, self.hc, self.d])?;
        let value = self.value_proj.forward(&emb)?.reshape(&[1, s, 1, self.d])?;
        let query = self
            .norm_query
            .forward(hidden)?
            .reshape(&[1, s, self.hc, self.d])?;

        let inv_sqrt_d = Array::from_f32((self.d as f32).sqrt().recip()).as_dtype(key.dtype())?;
        let gate = key
            .multiply(&query)?
            .sum_axis(-1, true)?
            .multiply(&inv_sqrt_d)?;
        let eps_arr = Array::from_f32(1e-6).as_dtype(gate.dtype())?;
        let gate = ops::maximum(&ops::abs(&gate)?, &eps_arr)?
            .sqrt()?
            .multiply(&ops::sign(&gate)?)?;
        let gated = ops::sigmoid(&gate)?
            .multiply(&value)?
            .reshape(&[1, s, self.hc * self.d])?;

        let conv_in = self.norm_conv.forward(&gated)?;
        let n = self.short_conv_state_len;
        let state = match &cache.ple_conv_state {
            Some(st) => st.clone(),
            None => ops::zeros_dtype(&[1, n, self.hc * self.d], gated.dtype())?,
        };
        let full = ops::concatenate(&[&state, &conv_in], 1)?;
        let full_len = *full.shape().get(1).unwrap_or(&n);
        cache.ple_conv_state = Some(
            full.try_index((.., (full_len - n)..full_len, ..))?
                .contiguous()?,
        );
        let short_conv = nn::silu(&ops::conv1d(
            &full,
            &self.conv1d_weight,
            1,
            0,
            self.dilation,
            self.hc * self.d,
        )?)?;

        Ok(gated.add(&short_conv)?)
    }
}

/// Shared SwiGLU MLP block (`down_proj(silu(gate_proj(x)) * up_proj(x))`).
#[derive(Debug)]
struct SharedMlp {
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
}

impl SharedMlp {
    fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: LinearLayer::load(weights, &format!("{prefix}.gate_proj"), quant_cfg)?,
            up_proj: LinearLayer::load(weights, &format!("{prefix}.up_proj"), quant_cfg)?,
            down_proj: LinearLayer::load(weights, &format!("{prefix}.down_proj"), quant_cfg)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let g = nn::silu(&self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        self.down_proj.forward(&g.multiply(&u)?)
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
        let idx = ops::argpartition_axis(&logits.negative()?, self.top_k - 1, -1)?.try_index((
            ..,
            ..,
            ..self.top_k,
        ))?;
        let top_logits = take_along_axis(&logits, &idx, -1)?;
        let weights = ops::softmax_axis(&top_logits, -1, false)?;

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

            let g = nn::silu(&self.switch_gate.forward(&x_sorted, &idx_sorted, true)?)?;
            let u = self.switch_up.forward(&x_sorted, &idx_sorted, true)?;
            let down = self
                .switch_down
                .forward(&g.multiply(&u)?, &idx_sorted, true)?
                .reshape(&[num_tokens * self.top_k, d])?;
            down.take_axis(&inv_order, 0)?
                .reshape(&[b, s, self.top_k, d])?
        } else {
            // Decode path: direct unsorted gather_qmm.
            let x_exp = x.reshape(&[b, s, 1, 1, d])?;
            let g = nn::silu(&self.switch_gate.forward(&x_exp, &idx, false)?)?;
            let u = self.switch_up.forward(&x_exp, &idx, false)?;
            self.switch_down
                .forward(&g.multiply(&u)?, &idx, false)?
                .reshape(&[b, s, self.top_k, d])?
        };

        let w_exp = weights.reshape(&[b, s, self.top_k, 1])?;
        let out = routed
            .multiply(&w_exp)?
            .sum_axis(-2, false)?
            .as_dtype(x.dtype())?;
        let shared_gate = ops::sigmoid(&self.shared_expert_gate.forward(x)?)?;
        let shared_out = self.shared_expert.forward(x)?;
        Ok(out.add(&shared_gate.multiply(&shared_out)?)?)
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
    /// Loads decoder layer `layer_idx` (`0..num_hidden_layers`).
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

    /// Runs one Qwen4 decoder layer over the 4-stream residual state `h`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on mismatched cache variant or MLX errors.
    pub fn forward(&self, mut h: Array, ids: &Array, cache: &mut LayerCache) -> Result<Array> {
        if let Some(ref ple) = self.ple {
            let LayerCache::DeltaNet(dn_cache) = cache else {
                return Err(ModelError::InvalidInput(
                    "PLE layer requires DeltaNet cache slot".to_owned(),
                ));
            };
            let ple_out = ple.forward(&h, ids, dn_cache)?;
            h = h.add(&ple_out)?;
        }

        let (x, attn_inject) = self.attn_hc.forward(&h)?;
        let mixed = match (&self.mixer, cache) {
            (LayerMixer::Linear(gdn), LayerCache::DeltaNet(dn_cache)) => {
                gdn.forward(&x, dn_cache)?
            }
            (LayerMixer::Full(qsa), LayerCache::Qsa { kv, indexer }) => {
                qsa.forward(&x, kv, indexer)?
            }
            _ => {
                return Err(ModelError::InvalidInput(
                    "decoder layer mixer does not match cache slot type".to_owned(),
                ));
            }
        };
        if let Some(ref inj) = attn_inject {
            h = inject_residual(&h, &mixed, inj)?;
        }

        let (x, mlp_inject) = self.mlp_hc.forward(&h)?;
        let mlp_out = self.mlp.forward(&x)?;
        if let Some(ref inj) = mlp_inject {
            h = inject_residual(&h, &mlp_out, inj)?;
        }
        Ok(h)
    }
}
