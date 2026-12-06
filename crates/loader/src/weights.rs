//! Multi-shard safetensors checkpoint loader for Qwen4 models.
//!
//! Runs synchronously on the dedicated OS inference thread during model load (never on a
//! Tokio async worker).
#![allow(clippy::disallowed_methods)]

use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

use mlx_rs::Array;
use serde::Deserialize;

use crate::{
    config::Qwen4Config,
    error::{LoaderError, Result},
    sanitize::{SanitizeOptions, sanitize_weights},
};

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Fully loaded and sanitized Qwen4 checkpoint ready for model instantiation.
#[derive(Debug)]
#[non_exhaustive]
pub struct LoadedCheckpoint {
    /// Parsed `config.json`.
    pub config: Qwen4Config,
    /// Canonicalized MLX weight tensors keyed by module path.
    pub weights: HashMap<String, Array>,
}

/// Loads `config.json` and all safetensors shards from `model_dir`, applying Qwen4 checkpoint
/// sanitization.
///
/// # Errors
///
/// Returns [`LoaderError`] if `config.json` or any safetensors shard is missing, unreadable,
/// malformed, or fails PLE hash-constant validation.
pub fn load_checkpoint(model_dir: &Path, options: SanitizeOptions) -> Result<LoadedCheckpoint> {
    let config_path = model_dir.join("config.json");
    let config = Qwen4Config::from_file(&config_path)?;

    let shard_files = discover_safetensor_shards(model_dir)?;
    tracing::info!(
        dir = %model_dir.display(),
        shards = shard_files.len(),
        model_type = %config.model_type,
        layers = config.text_config.num_hidden_layers,
        "loading Qwen4 safetensors checkpoint"
    );

    let mut raw_weights = HashMap::new();
    for shard_path in &shard_files {
        let shard_map =
            Array::load_safetensors(shard_path).map_err(|source| LoaderError::Safetensors {
                path: shard_path.clone(),
                source,
            })?;
        raw_weights.extend(shard_map);
    }

    let weights = sanitize_weights(&config.text_config, raw_weights, options)?;
    tracing::info!(
        tensors = weights.len(),
        "sanitized Qwen4 checkpoint weights"
    );

    Ok(LoadedCheckpoint { config, weights })
}

fn discover_safetensor_shards(model_dir: &Path) -> Result<Vec<std::path::PathBuf>> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let content = std::fs::read_to_string(&index_path).map_err(|source| LoaderError::Io {
            path: index_path.clone(),
            source,
        })?;
        let index: SafetensorsIndex =
            serde_json::from_str(&content).map_err(|source| LoaderError::Json {
                path: index_path,
                source,
            })?;
        let unique: BTreeSet<String> = index.weight_map.into_values().collect();
        return Ok(unique
            .into_iter()
            .map(|name| model_dir.join(name))
            .collect());
    }

    let single = model_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }

    Err(LoaderError::Io {
        path: single,
        source: std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "neither model.safetensors.index.json nor model.safetensors found in model directory",
        ),
    })
}
