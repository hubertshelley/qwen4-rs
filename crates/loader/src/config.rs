//! Typed `config.json` schema for `Qwen4-35B-A3B` (`qwen4_moe`) and mixed-precision quantization.
//!
//! Synchronously parses local model configuration during startup on the dedicated inference
//! thread (never on a Tokio worker).
#![allow(clippy::disallowed_methods)]

use std::{collections::HashMap, path::Path};

use mlx_rs::ops::QuantizationMode;
use serde::{Deserialize, Serialize};

use crate::error::{LoaderError, Result};

/// Quantization parameters for a single linear or embedding module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModuleQuantSpec {
    /// Packing mode (`affine`, `mxfp4`, `mxfp8`, `nvfp4`).
    pub mode: QuantModeName,
    /// Number of elements sharing a quantization scale.
    pub group_size: i32,
    /// Bits per packed element.
    pub bits: i32,
}

impl ModuleQuantSpec {
    /// Converts to the `mlx_rs::ops::QuantizationMode` enum.
    #[must_use]
    pub const fn mlx_mode(self) -> QuantizationMode {
        self.mode.to_mlx()
    }
}

/// String-deserializable MLX quantization mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantModeName {
    /// Affine integer quantization with scale + bias.
    #[default]
    Affine,
    /// Microscaling FP4 (E2M1 + E8M0).
    Mxfp4,
    /// Microscaling FP8 (E4M3 + E8M0).
    Mxfp8,
    /// NVFP4 (E2M1 + E4M3).
    Nvfp4,
}

impl QuantModeName {
    /// Converts to `mlx_rs::ops::QuantizationMode`.
    #[must_use]
    pub const fn to_mlx(self) -> QuantizationMode {
        match self {
            Self::Affine => QuantizationMode::Affine,
            Self::Mxfp4 => QuantizationMode::Mxfp4,
            Self::Mxfp8 => QuantizationMode::Mxfp8,
            Self::Nvfp4 => QuantizationMode::Nvfp4,
        }
    }
}

/// Quantization section in MLX `config.json` supporting both global defaults and per-module
/// overrides (used by mixed-precision checkpoints such as `oQ4e-mtp` / `oQ6e-mtp`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct QuantizationConfig {
    /// Global default group size.
    #[serde(default = "default_group_size")]
    pub group_size: i32,
    /// Global default bit width.
    #[serde(default = "default_bits")]
    pub bits: i32,
    /// Global default quantization mode.
    #[serde(default)]
    pub mode: QuantModeName,
    /// Optional per-module overrides keyed by module path (e.g.
    /// `"model.layers.0.attn_hyper_connection.input_mix_weight_down": {"bits": 8, "group_size":
    /// 64}`).
    #[serde(flatten)]
    pub overrides: HashMap<String, serde_json::Value>,
}

const fn default_group_size() -> i32 {
    64
}

const fn default_bits() -> i32 {
    4
}

#[derive(Debug, Deserialize)]
struct OverrideEntry {
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: Option<QuantModeName>,
}

impl QuantizationConfig {
    /// Returns the global default quantization specification.
    #[must_use]
    pub const fn default_spec(&self) -> ModuleQuantSpec {
        ModuleQuantSpec {
            mode: self.mode,
            group_size: self.group_size,
            bits: self.bits,
        }
    }

    /// Resolves the effective quantization specification for a given sanitized module path
    /// (e.g. `"model.layers.0.attn_hyper_connection.input_mix_weight_down"`).
    ///
    /// Checks exact key, stripped `"model."` prefix, and `"language_model."` prefix to handle
    /// all community checkpoint naming conventions.
    #[must_use]
    pub fn spec_for_module(&self, module_path: &str) -> ModuleQuantSpec {
        let base = self.default_spec();
        let mut candidates = vec![
            module_path.to_owned(),
            module_path
                .strip_prefix("model.")
                .unwrap_or(module_path)
                .to_owned(),
            format!("language_model.{module_path}"),
        ];
        // Community checkpoints (e.g. oQ4e-mtp) store PLE overrides under
        // `.ngram_embedding.shards.0` before sanitization re-slices shards into per-head
        // `.ngram_embedding.{h}` tables.
        if let Some((prefix, tail)) = module_path.rsplit_once(".ngram_embedding.")
            && tail.bytes().all(|b| b.is_ascii_digit())
        {
            candidates.push(format!("{prefix}.ngram_embedding.shards.0"));
            candidates.push(format!("language_model.{prefix}.ngram_embedding.shards.0"));
        }
        for key in &candidates {
            if let Some(val) = self.overrides.get(key)
                && let Ok(entry) = serde_json::from_value::<OverrideEntry>(val.clone())
            {
                return ModuleQuantSpec {
                    mode: entry.mode.unwrap_or(base.mode),
                    group_size: entry.group_size.unwrap_or(base.group_size),
                    bits: entry.bits.unwrap_or(base.bits),
                };
            }
        }
        base
    }
}

/// EOS token ID field in HuggingFace configs (either a single integer or a list of integers).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    /// Single EOS token ID.
    Single(u32),
    /// Multiple EOS token IDs.
    Multiple(Vec<u32>),
}

impl EosTokenIds {
    /// Returns the primary EOS token ID (first entry when a list).
    #[must_use]
    pub fn primary(&self) -> u32 {
        match self {
            Self::Single(id) => *id,
            Self::Multiple(ids) => ids.first().copied().unwrap_or(0),
        }
    }

    /// Returns all configured EOS token IDs.
    #[must_use]
    pub fn all(&self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

/// RoPE parameters sub-object inside `text_config`.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    /// RoPE base frequency (`rope_theta`, e.g. `10_000_000.0`).
    pub rope_theta: f32,
    /// Fraction of `head_dim` rotated by RoPE (e.g. `0.25` -> 64 dims out of 256).
    #[serde(default = "default_one_f32")]
    pub partial_rotary_factor: f32,
}

const fn default_one_f32() -> f32 {
    1.0
}

const fn default_ple_conv_kernel_size() -> usize {
    4
}

const fn default_seed() -> u64 {
    1234
}

const fn default_full_attention_interval() -> usize {
    4
}

fn default_hidden_act() -> String {
    "silu".to_owned()
}

/// Layer kind for a single Qwen4 decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet recurrent linear attention layer (30 of 40 layers).
    LinearAttention,
    /// Qwen Sparse Attention (QSA) indexed full-attention layer (10 of 40 layers).
    FullAttention,
}

/// Text decoder configuration (`text_config`) for `Qwen4-35B-A3B`.
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    /// Model hidden dimension (`2048`).
    pub hidden_size: i32,
    /// Total number of decoder layers (`40`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads in QSA layers (`16`).
    pub num_attention_heads: i32,
    /// Number of key/value heads in QSA layers (`2`).
    pub num_key_value_heads: i32,
    /// Per-head dimension in QSA layers (`256`).
    pub head_dim: i32,
    /// Token vocabulary size (`248320`).
    pub vocab_size: i32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// RoPE parameters.
    pub rope_parameters: RopeParameters,
    /// EOS token ID(s).
    pub eos_token_id: EosTokenIds,
    /// Total routed MoE experts (`256`).
    pub num_experts: i32,
    /// Activated routed experts per token (`8`).
    pub num_experts_per_tok: i32,
    /// Routed expert FFN intermediate dimension (`512`).
    pub moe_intermediate_size: i32,
    /// Shared expert FFN intermediate dimension (`512`).
    pub shared_expert_intermediate_size: i32,
    /// Gated DeltaNet key head count (`16`).
    pub linear_num_key_heads: i32,
    /// Gated DeltaNet value head count (`32`).
    pub linear_num_value_heads: i32,
    /// Gated DeltaNet key head dim (`128`).
    pub linear_key_head_dim: i32,
    /// Gated DeltaNet value head dim (`128`).
    pub linear_value_head_dim: i32,
    /// Gated DeltaNet causal depthwise Conv1d kernel size (`4`).
    pub linear_conv_kernel_dim: i32,
    /// Hyper-Connections stream count (`4`).
    pub hc_count: i32,
    /// Hyper-Connections low-rank bottleneck dimension (`256`).
    pub hc_lowrank: i32,
    /// QSA indexer query head count (`4`).
    pub indexer_n_heads: i32,
    /// QSA indexer key head count (`1`).
    pub indexer_kv_heads: i32,
    /// QSA indexer head dim (`128`).
    pub indexer_head_dim: i32,
    /// QSA sparse token budget (`2048`).
    pub indexer_budget: i32,
    /// QSA key block compression ratio (`4`).
    pub indexer_compress_ratio: i32,
    /// PLE n-gram order (`3` -> 2-gram and 3-gram heads).
    pub ngram_size: usize,
    /// Number of hash heads per n-gram order (`8` -> 16 total heads).
    pub heads_per_ngram: usize,
    /// Base prime search offset for PLE head vocab sizes (`10_000_000`).
    pub ngram_vocab_size_base: u64,
    /// PLE concatenated embedding dimension (`2048`).
    pub ple_embed_dim: i32,
    /// 1-indexed decoder layer IDs that carry a PLE block (e.g. `[2]` -> 0-indexed layer `1`).
    pub ple_layer_ids: Vec<usize>,
    /// PLE dilated depthwise Conv1d kernel size (`4`).
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: usize,
    /// Seed for `splitmix64` n-gram multipliers (defaults to `1234`).
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Explicit per-layer type strings (`"linear_attention"`, `"full_attention"`,
    /// `"indexed_attention"`).
    #[serde(default)]
    pub layer_types: Vec<String>,
    /// Fallback interval when `layer_types` is omitted (`4`).
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: usize,
    /// Gated DeltaNet output gate activation (`"sigmoid"` or `"silu"`).
    #[serde(default)]
    pub output_gate_type: Option<String>,
    /// Default activation function (`"silu"`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Whether `lm_head` shares weights with `embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl TextConfig {
    /// Returns the effective Gated DeltaNet output gate activation (`"sigmoid"` or `"silu"`).
    #[must_use]
    pub fn resolved_output_gate(&self) -> &str {
        self.output_gate_type
            .as_deref()
            .unwrap_or(self.hidden_act.as_str())
    }

    /// Number of rotated dimensions in QSA attention & indexer RoPE (`head_dim *
    /// partial_rotary_factor`).
    #[must_use]
    pub fn rotary_dim(&self) -> i32 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let dims = (self.head_dim as f32 * self.rope_parameters.partial_rotary_factor) as i32;
        dims
    }

    /// Resolves the [`LayerKind`] for 0-indexed `layer_idx`.
    ///
    /// # Errors
    ///
    /// Returns [`LoaderError::InvalidConfig`] on unknown layer type strings or out-of-range index.
    pub fn layer_kind(&self, layer_idx: usize) -> Result<LayerKind> {
        if layer_idx >= self.num_hidden_layers {
            return Err(LoaderError::InvalidConfig(format!(
                "layer_idx {layer_idx} out of range (num_hidden_layers={})",
                self.num_hidden_layers
            )));
        }
        if self.layer_types.is_empty() {
            let k = self.full_attention_interval.max(1);
            return Ok(
                if layer_idx
                    .checked_add(1)
                    .is_some_and(|n| n.is_multiple_of(k))
                {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                },
            );
        }
        let Some(ty) = self.layer_types.get(layer_idx) else {
            return Err(LoaderError::InvalidConfig(format!(
                "layer_types length {} does not match num_hidden_layers {}",
                self.layer_types.len(),
                self.num_hidden_layers
            )));
        };
        match ty.as_str() {
            "linear_attention" => Ok(LayerKind::LinearAttention),
            "full_attention" | "indexed_attention" => Ok(LayerKind::FullAttention),
            other => Err(LoaderError::InvalidConfig(format!(
                "unsupported layer_types[{layer_idx}] = `{other}`"
            ))),
        }
    }

    /// Returns the 0-based `ple_layer_index` if 0-indexed `layer_idx` hosts a PLE module.
    ///
    /// Note: `ple_layer_ids` in `config.json` is **1-indexed** (`[2]` maps to `layer_idx = 1`).
    #[must_use]
    pub fn ple_index_for_layer(&self, layer_idx: usize) -> Option<usize> {
        let one_based = layer_idx.checked_add(1)?;
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }

    /// Validates structural invariants of the text configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LoaderError::InvalidConfig`] if any core dimension is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size <= 0 || self.num_hidden_layers == 0 || self.vocab_size <= 0 {
            return Err(LoaderError::InvalidConfig(
                "hidden_size, num_hidden_layers, and vocab_size must be positive".to_owned(),
            ));
        }
        if !self.layer_types.is_empty() && self.layer_types.len() != self.num_hidden_layers {
            return Err(LoaderError::InvalidConfig(format!(
                "layer_types length {} != num_hidden_layers {}",
                self.layer_types.len(),
                self.num_hidden_layers
            )));
        }
        for i in 0..self.num_hidden_layers {
            let _ = self.layer_kind(i)?;
        }
        if self.hc_count <= 0 || self.hc_lowrank <= 0 {
            return Err(LoaderError::InvalidConfig(
                "hc_count and hc_lowrank must be positive".to_owned(),
            ));
        }
        if self.linear_key_head_dim <= 0 || self.linear_key_head_dim % 32 != 0 {
            return Err(LoaderError::InvalidConfig(format!(
                "linear_key_head_dim ({}) must be a positive multiple of 32",
                self.linear_key_head_dim
            )));
        }
        if self.indexer_compress_ratio <= 0
            || self.indexer_budget % self.indexer_compress_ratio != 0
        {
            return Err(LoaderError::InvalidConfig(
                "indexer_budget must be divisible by positive indexer_compress_ratio".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Top-level `config.json` structure for Qwen4 checkpoints.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Config {
    /// Model type string (e.g. `"qwen4_moe"`).
    pub model_type: String,
    /// Nested text decoder configuration.
    pub text_config: TextConfig,
    /// Top-level EOS token IDs (may list more stop tokens than `text_config.eos_token_id`).
    #[serde(default)]
    pub eos_token_id: Option<EosTokenIds>,
    /// MLX quantization metadata (`quantization`).
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    /// Alternate MLX quantization metadata field (`quantization_config`).
    #[serde(default)]
    pub quantization_config: Option<QuantizationConfig>,
}

impl Qwen4Config {
    /// Parses and validates `config.json` from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`LoaderError::Io`], [`LoaderError::Json`], or [`LoaderError::InvalidConfig`].
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path).map_err(|source| LoaderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let cfg: Self = serde_json::from_str(&content).map_err(|source| LoaderError::Json {
            path: path.to_path_buf(),
            source,
        })?;
        cfg.text_config.validate()?;
        Ok(cfg)
    }

    /// Returns the active [`QuantizationConfig`] if the checkpoint is quantized.
    #[must_use]
    pub fn quantization(&self) -> Option<&QuantizationConfig> {
        self.quantization
            .as_ref()
            .or(self.quantization_config.as_ref())
    }

    /// Returns all stop/EOS token IDs merged from top-level and `text_config`.
    #[must_use]
    pub fn all_eos_token_ids(&self) -> Vec<u32> {
        let mut ids = self.text_config.eos_token_id.all();
        if let Some(ref top) = self.eos_token_id {
            for id in top.all() {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::{LayerKind, QuantModeName, Qwen4Config};

    #[test]
    fn test_should_parse_real_qwen4_4bit_text_config_and_per_module_overrides() {
        let json = r#"{
            "model_type": "qwen4_moe",
            "eos_token_id": [248046, 248044],
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "model.layers.0.attn_hyper_connection.input_mix_weight_down": {
                    "group_size": 64,
                    "bits": 8
                }
            },
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25 },
                "eos_token_id": 248044,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ngram_vocab_size_base": 10000000,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
                "output_gate_type": "sigmoid"
            }
        }"#;

        let cfg: Qwen4Config = serde_json::from_str(json).expect("valid config json");
        assert!(cfg.text_config.validate().is_ok());
        assert_eq!(cfg.text_config.rotary_dim(), 64);
        assert_eq!(cfg.text_config.ple_index_for_layer(0), None);
        assert_eq!(cfg.text_config.ple_index_for_layer(1), Some(0));
        assert_eq!(cfg.text_config.ple_index_for_layer(2), None);
        assert_eq!(cfg.text_config.ple_index_for_layer(usize::MAX), None);
        assert_eq!(
            cfg.text_config.layer_kind(3).expect("layer 3"),
            LayerKind::FullAttention
        );
        let mut fallback_cfg = cfg.text_config.clone();
        fallback_cfg.layer_types.clear();
        assert!(fallback_cfg.layer_kind(usize::MAX).is_err());
        assert_eq!(cfg.all_eos_token_ids(), vec![248_044, 248_046]);

        let q = cfg.quantization().expect("quant config");
        let hc_spec =
            q.spec_for_module("model.layers.0.attn_hyper_connection.input_mix_weight_down");
        assert_eq!(hc_spec.bits, 8);
        assert_eq!(hc_spec.mode, QuantModeName::Affine);
        let default_spec = q.spec_for_module("model.layers.0.linear_attn.in_proj_qkv");
        assert_eq!(default_spec.bits, 4);
    }
}
