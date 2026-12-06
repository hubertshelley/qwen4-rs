//! Qwen4 checkpoint sanitizer matching `ml-explore/mlx-lm` `qwen4_exp/checkpoint.py`.
//!
//! Handles all 6 critical format normalizations:
//! 1. Prefix stripping (`model.language_model.*`, `language_model.*`, dropping `visual.*`/`mtp.*`).
//! 2. Exact `1 + w` norm folding on the 8 `_FOLD_ONE` suffixes (NEVER folding `linear_attn.norm`).
//! 3. Merging separate `input_mix_weight_down` + `block_inject_weight` (with `scales`/`biases`).
//! 4. Splitting HF stacked MoE `experts.gate_up_proj` / `down_proj` into `switch_mlp.*`.
//! 5. Transposing PyTorch `conv1d.weight` `(C, 1, K)` -> MLX `(C, K, 1)`.
//! 6. Re-slicing PLE equal-row shards (`shard_i`/`shards.i`) into per-head prime tables
//!    (synchronizing `weight`/`scales`/`biases`) and validating `splitmix64` hash constants.

use std::collections::HashMap;

use mlx_rs::{Array, Dtype, ops, ops::indexing::TryIndexOp, transforms};

use crate::{
    config::TextConfig,
    error::{LoaderError, Result},
    ngram::NgramLayout,
};

/// Norms stored as `w` representing `1 + w` in HF / `mlx-vlm` raw checkpoints.
/// Note: `linear_attn.norm.weight` (`RMSNormGated`) is intentionally NOT in this list.
const FOLD_ONE_SUFFIXES: [&str; 10] = [
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
];

const NGRAM_CONSTANT_SUFFIXES: [&str; 3] = [
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
];

/// Options controlling checkpoint sanitization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SanitizeOptions {
    /// Keep `mtp.*` / `model.mtp.*` draft-head weights instead of dropping them.
    pub include_mtp: bool,
}

/// Sanitizes raw checkpoint weights from HF, `mlx-vlm`, or `mlx-lm` formats into the canonical
/// `qwen4-rs` tensor naming and layout.
///
/// # Errors
///
/// Returns [`LoaderError::NgramHashMismatch`] if embedded PLE hash constants disagree with
/// `config`, or [`LoaderError::Mlx`] on tensor reshape/slice failures.
pub fn sanitize_weights(
    config: &TextConfig,
    weights: HashMap<String, Array>,
    options: SanitizeOptions,
) -> Result<HashMap<String, Array>> {
    // Detect HF / mlx-vlm checkpoints that store offset norms `w` instead of `1 + w`.
    let fold_one = weights.keys().any(|k| {
        k.starts_with("model.language_model.")
            || (k.starts_with("language_model.") && k.contains(".ngram_embedding.shards."))
    });

    let mut out = HashMap::with_capacity(weights.len());

    for (raw_key, mut value) in weights {
        if !options.include_mtp
            && (raw_key.starts_with("mtp.") || raw_key.starts_with("model.mtp."))
        {
            continue;
        }
        if raw_key.starts_with("model.visual.")
            || raw_key.starts_with("visual.")
            || raw_key.starts_with("vision_tower.")
        {
            continue;
        }

        let mut key = if let Some(rest) = raw_key.strip_prefix("model.language_model.") {
            format!("model.{rest}")
        } else if let Some(rest) = raw_key.strip_prefix("language_model.") {
            rest.to_owned()
        } else if let Some(rest) = raw_key.strip_prefix("model.mtp.") {
            format!("mtp.{rest}")
        } else {
            raw_key
        };

        // Validate and drop embedded PLE n-gram hash constants and unity weight_scale metadata.
        if NGRAM_CONSTANT_SUFFIXES
            .iter()
            .any(|suffix| key.ends_with(suffix))
            || key.ends_with(".ngram_embedding.weight_scale")
        {
            if !key.ends_with(".ngram_embedding.weight_scale") {
                verify_ngram_constant(config, &key, &value)?;
            }
            continue;
        }

        // Canonicalize `.ngram_embedding.shard_<N>.` -> `.ngram_embedding.shards.<N>.`
        key = normalize_ngram_shard_key(&key);

        // Split HF stacked MoE expert projections `(E, 2*inter, hidden)` -> gate & up.
        if let Some(base) = key.strip_suffix("experts.gate_up_proj") {
            let shape = value.shape();
            let Some(&two_inter) = shape.get(shape.len().saturating_sub(2)) else {
                return Err(LoaderError::InvalidConfig(format!(
                    "unexpected gate_up_proj rank for `{key}`: {shape:?}"
                )));
            };
            let mid = two_inter / 2;
            let gate = value.try_index((.., ..mid, ..))?;
            let up = value.try_index((.., mid.., ..))?;
            out.insert(format!("{base}switch_mlp.gate_proj.weight"), gate);
            out.insert(format!("{base}switch_mlp.up_proj.weight"), up);
            continue;
        }
        if let Some(base) = key.strip_suffix("experts.down_proj") {
            out.insert(format!("{base}switch_mlp.down_proj.weight"), value);
            continue;
        }

        // PyTorch Conv1d `(C, 1, K)` -> MLX `(C, K, 1)`.
        if key.ends_with("conv1d.weight")
            && value.ndim() == 3
            && value.shape().get(1).copied() == Some(1)
        {
            value = value.transpose_axes(&[0, 2, 1])?;
        }

        if fold_one && FOLD_ONE_SUFFIXES.iter().any(|s| key.ends_with(s)) {
            let one = Array::from_f32(1.0).as_dtype(value.dtype())?;
            value = value.add(&one)?;
        }

        out.insert(key, value);
    }

    // Merge separate `block_inject_weight` into `input_mix_weight_down` along axis -2.
    merge_block_inject_linears(&mut out)?;

    // Re-slice equal-row PLE shards (`shards.{i}`) into per-head prime-sized tables (`{h}`).
    split_ple_ngram_shards(config, &mut out)?;

    Ok(out)
}

fn normalize_ngram_shard_key(key: &str) -> String {
    const MARKER: &str = ".ngram_embedding.shard_";
    let Some(pos) = key.find(MARKER) else {
        return key.to_owned();
    };
    let after = &key[pos + MARKER.len()..];
    let Some(dot) = after.find('.') else {
        return key.to_owned();
    };
    let digits = &after[..dot];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return key.to_owned();
    }
    format!(
        "{}.ngram_embedding.shards.{digits}{}",
        &key[..pos],
        &after[dot..]
    )
}

fn parse_layer_index(key: &str) -> Option<usize> {
    let (_, after) = key.split_once(".layers.")?;
    let (idx_str, _) = after.split_once('.')?;
    idx_str.parse::<usize>().ok()
}

fn verify_ngram_constant(config: &TextConfig, key: &str, value: &Array) -> Result<()> {
    let layer_idx = parse_layer_index(key).ok_or_else(|| LoaderError::NgramHashMismatch {
        key: key.to_owned(),
        details: "unable to parse layer index from key".to_owned(),
    })?;
    let ple_index =
        config
            .ple_index_for_layer(layer_idx)
            .ok_or_else(|| LoaderError::NgramHashMismatch {
                key: key.to_owned(),
                details: format!("layer {layer_idx} is not listed in ple_layer_ids"),
            })?;
    let layout = NgramLayout::build(
        usize::try_from(config.vocab_size).unwrap_or(0),
        config.ngram_size,
        config.heads_per_ngram,
        config.ngram_vocab_size_base,
        config.seed,
        ple_index,
    );

    let suffix = key.rsplit('.').next().unwrap_or("");
    let expected: &[i64] = match suffix {
        "layer_multipliers" => &layout.multipliers,
        "ngram_heads_vocab_sizes" => &layout.head_vocab_sizes,
        "ngram_heads_offsets" => &layout.head_offsets,
        _ => return Ok(()),
    };

    let actual_arr = value.as_dtype(Dtype::Int64)?;
    transforms::eval([&actual_arr])?;
    let actual = actual_arr.as_slice::<i64>();
    if actual != expected {
        return Err(LoaderError::NgramHashMismatch {
            key: key.to_owned(),
            details: format!("expected {expected:?}, checkpoint holds {actual:?}"),
        });
    }
    Ok(())
}

fn merge_block_inject_linears(weights: &mut HashMap<String, Array>) -> Result<()> {
    let prefixes: Vec<String> = weights
        .keys()
        .filter_map(|k| k.strip_suffix("block_inject_weight.weight"))
        .map(str::to_owned)
        .collect();

    for prefix in prefixes {
        let down_prefix = format!("{prefix}input_mix_weight_down");
        let inject_prefix = format!("{prefix}block_inject_weight");
        for part in ["weight", "scales", "biases"] {
            let down_key = format!("{down_prefix}.{part}");
            let inject_key = format!("{inject_prefix}.{part}");
            if weights.contains_key(&down_key) && weights.contains_key(&inject_key) {
                let Some(down_arr) = weights.remove(&down_key) else {
                    continue;
                };
                let Some(inject_arr) = weights.remove(&inject_key) else {
                    continue;
                };
                let merged = ops::concatenate(&[&down_arr, &inject_arr], -2)?;
                weights.insert(down_key, merged);
            }
        }
    }
    Ok(())
}

fn split_ple_ngram_shards(config: &TextConfig, weights: &mut HashMap<String, Array>) -> Result<()> {
    let prefixes: Vec<String> = weights
        .keys()
        .filter_map(|k| k.strip_suffix("shards.0.weight"))
        .map(str::to_owned)
        .collect();

    for prefix in prefixes {
        let layer_idx = parse_layer_index(&prefix).ok_or_else(|| {
            LoaderError::InvalidConfig(format!("cannot parse PLE layer index from `{prefix}`"))
        })?;
        let ple_index = config.ple_index_for_layer(layer_idx).ok_or_else(|| {
            LoaderError::InvalidConfig(format!(
                "PLE shards found at layer {layer_idx}, which is not in ple_layer_ids"
            ))
        })?;
        let layout = NgramLayout::build(
            usize::try_from(config.vocab_size).unwrap_or(0),
            config.ngram_size,
            config.heads_per_ngram,
            config.ngram_vocab_size_base,
            config.seed,
            ple_index,
        );

        let num_shards = (0..)
            .take_while(|i| weights.contains_key(&format!("{prefix}shards.{i}.weight")))
            .count();

        for part in ["weight", "scales", "biases"] {
            if !weights.contains_key(&format!("{prefix}shards.0.{part}")) {
                continue;
            }
            let mut shards = Vec::with_capacity(num_shards);
            for i in 0..num_shards {
                let shard_key = format!("{prefix}shards.{i}.{part}");
                let Some(arr) = weights.remove(&shard_key) else {
                    return Err(LoaderError::MissingWeight(shard_key));
                };
                shards.push(arr);
            }
            let tables = split_rows_across_shards(&shards, &layout.head_vocab_sizes)?;
            for (h, table) in tables.into_iter().enumerate() {
                weights.insert(format!("{prefix}{h}.{part}"), table);
            }
        }
    }
    Ok(())
}

fn split_rows_across_shards(shards: &[Array], sizes: &[i64]) -> Result<Vec<Array>> {
    let Some(first_shard) = shards.first() else {
        return Ok(Vec::new());
    };
    let rows_per_shard = i64::from(first_shard.shape().first().copied().unwrap_or(0));
    if rows_per_shard <= 0 {
        return Err(LoaderError::InvalidConfig(
            "PLE shard has zero rows".to_owned(),
        ));
    }

    let mut tables = Vec::with_capacity(sizes.len());
    let mut start: i64 = 0;

    for &size in sizes {
        let end = start + size;
        let first = usize::try_from(start / rows_per_shard).unwrap_or(0);
        let last = usize::try_from((end - 1) / rows_per_shard).unwrap_or(0);
        let mut pieces = Vec::with_capacity(last.saturating_sub(first) + 1);
        for shard_idx in first..=last {
            let Some(shard) = shards.get(shard_idx) else {
                return Err(LoaderError::InvalidConfig(format!(
                    "PLE shard index {shard_idx} out of bounds (have {} shards)",
                    shards.len()
                )));
            };
            let shard_base = i64::try_from(shard_idx).unwrap_or(0) * rows_per_shard;
            let lo = i32::try_from((start - shard_base).max(0)).unwrap_or(0);
            let hi = i32::try_from((end - shard_base).min(rows_per_shard)).unwrap_or(0);
            pieces.push(shard.try_index((lo..hi, ..))?);
        }
        let table = if pieces.len() == 1 {
            pieces.remove(0)
        } else {
            let refs: Vec<&Array> = pieces.iter().collect();
            ops::concatenate(&refs, 0)?
        };
        tables.push(table);
        start = end;
    }

    Ok(tables)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use anyhow::Result;
    use mlx_rs::{Array, transforms};

    use super::{SanitizeOptions, sanitize_weights};
    use crate::{config::TextConfig, error::LoaderError, ngram::NgramLayout};

    fn tiny_text_config() -> TextConfig {
        serde_json::from_str(
            r#"{
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 100,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
                "eos_token_id": 1,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 8,
                "shared_expert_intermediate_size": 8,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "hc_count": 4,
                "hc_lowrank": 8,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 8,
                "indexer_budget": 16,
                "indexer_compress_ratio": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 10,
                "ple_embed_dim": 16,
                "ple_layer_ids": [2]
            }"#,
        )
        .expect("tiny config")
    }

    #[test]
    fn test_should_fold_norms_merge_block_inject_and_transpose_conv1d() -> Result<()> {
        let cfg = tiny_text_config();
        let mut weights = HashMap::new();
        // Trigger HF prefix (`model.language_model.`) -> fold_one = true.
        weights.insert(
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight".to_owned(),
            Array::from_slice(&[0.5_f32, -0.25], &[2]),
        );
        // `linear_attn.norm.weight` must NOT be folded!
        weights.insert(
            "model.language_model.layers.0.linear_attn.norm.weight".to_owned(),
            Array::from_slice(&[0.5_f32, 0.75], &[2]),
        );
        // Separate input_mix_weight_down + block_inject_weight (with scales/biases).
        weights.insert(
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"
                .to_owned(),
            Array::from_slice(&[1_u32; 8], &[2, 4]),
        );
        weights.insert(
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"
                .to_owned(),
            Array::from_slice(&[2_u32; 4], &[1, 4]),
        );
        weights.insert(
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.scales"
                .to_owned(),
            Array::from_slice(&[0.1_f32; 2], &[2, 1]),
        );
        weights.insert(
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.scales"
                .to_owned(),
            Array::from_slice(&[0.2_f32; 1], &[1, 1]),
        );
        // PyTorch Conv1d (C=2, 1, K=4) -> MLX (C=2, K=4, 1).
        weights.insert(
            "model.language_model.layers.0.linear_attn.conv1d.weight".to_owned(),
            Array::from_slice(&[1.0_f32; 8], &[2, 1, 4]),
        );
        // Vision & MTP weights dropped by default.
        weights.insert("model.visual.patch.weight".to_owned(), Array::from_f32(1.0));
        weights.insert("mtp.head.weight".to_owned(), Array::from_f32(1.0));

        let sanitized = sanitize_weights(&cfg, weights, SanitizeOptions::default())?;

        assert!(!sanitized.contains_key("model.visual.patch.weight"));
        assert!(!sanitized.contains_key("mtp.head.weight"));

        let hc_norm = &sanitized["model.layers.0.attn_hyper_connection.hc_norm.weight"];
        let lin_norm = &sanitized["model.layers.0.linear_attn.norm.weight"];
        let merged_w =
            &sanitized["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"];
        let merged_s =
            &sanitized["model.layers.0.attn_hyper_connection.input_mix_weight_down.scales"];
        let conv = &sanitized["model.layers.0.linear_attn.conv1d.weight"];
        transforms::eval([hc_norm, lin_norm, merged_w, merged_s, conv])?;

        assert_eq!(hc_norm.as_slice::<f32>(), &[1.5, 0.75]);
        assert_eq!(lin_norm.as_slice::<f32>(), &[0.5, 0.75]);
        assert_eq!(merged_w.shape(), &[3, 4]);
        assert_eq!(merged_s.shape(), &[3, 1]);
        assert_eq!(conv.shape(), &[2, 4, 1]);
        Ok(())
    }

    #[test]
    fn test_should_reslice_ple_shards_and_reject_mismatched_ngram_constants() -> Result<()> {
        let cfg = tiny_text_config();
        let layout = NgramLayout::build(100, 3, 2, 10, 1234, 0);
        // 4 heads with prime sizes: 11, 13, 17, 19 -> total = 60 rows, split into 2 equal shards of
        // 30 rows.
        assert_eq!(layout.head_vocab_sizes, vec![11, 13, 17, 19]);

        let mut weights = HashMap::new();
        weights.insert(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight".to_owned(),
            Array::from_slice(&[1_u32; 30 * 4], &[30, 4]),
        );
        weights.insert(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight".to_owned(),
            Array::from_slice(&[2_u32; 30 * 4], &[30, 4]),
        );
        weights.insert(
            "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes".to_owned(),
            Array::from_slice(&layout.head_vocab_sizes, &[4]),
        );

        let sanitized = sanitize_weights(&cfg, weights, SanitizeOptions::default())?;
        assert_eq!(
            sanitized["model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"].shape(),
            &[11, 4]
        );
        assert_eq!(
            sanitized["model.layers.1.ple.ple_embedding.ngram_embedding.1.weight"].shape(),
            &[13, 4]
        );
        assert_eq!(
            sanitized["model.layers.1.ple.ple_embedding.ngram_embedding.2.weight"].shape(),
            &[17, 4]
        );
        assert_eq!(
            sanitized["model.layers.1.ple.ple_embedding.ngram_embedding.3.weight"].shape(),
            &[19, 4]
        );

        // Wrong constant must fail loudly with NgramHashMismatch.
        let mut bad = HashMap::new();
        bad.insert(
            "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes".to_owned(),
            Array::from_slice(&[11_i64, 13, 17, 999], &[4]),
        );
        let err = sanitize_weights(&cfg, bad, SanitizeOptions::default())
            .expect_err("must reject mismatched hash constant");
        assert!(matches!(err, LoaderError::NgramHashMismatch { .. }));
        Ok(())
    }
}
