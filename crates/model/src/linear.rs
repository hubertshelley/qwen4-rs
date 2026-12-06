//! Quantized-or-dense linear, embedding, MoE switch-linear, and RMSNorm building blocks.

use std::collections::HashMap;

use mlx_rs::{
    Array, Dtype, fast, nn, ops,
    ops::{
        DequantizeOptions, GatherQmmOptions, QuantizedMatmulOptions, dequantize, gather_qmm,
        matmul, quantized_matmul,
    },
};
use qwen4_rs_loader::{ModuleQuantSpec, QuantizationConfig};

use crate::error::{ModelError, Result};

/// Helper to remove a required tensor from the sanitized weight map.
pub(crate) fn take_weight(weights: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
    weights
        .remove(key)
        .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))
}

/// A dense (`bf16`/`fp16`/`fp32`) or MLX-quantized linear projection (`y = x @ W^T`).
#[derive(Debug)]
pub enum LinearLayer {
    /// Unquantized weight `[out_dim, in_dim]`.
    Dense {
        /// Weight matrix `[out_dim, in_dim]`.
        weight: Array,
    },
    /// Quantized packed weight `[out_dim, packed_in]` + `scales` + optional `biases`.
    Quantized {
        /// Packed quantized weights.
        weight: Array,
        /// Per-group scales.
        scales: Array,
        /// Per-group biases (present for `Affine`, `None` for `Mxfp4`/`Mxfp8`/`Nvfp4`).
        biases: Option<Array>,
        /// Per-module quantization parameters.
        spec: ModuleQuantSpec,
    },
}

impl LinearLayer {
    /// Loads a linear module from `weights` at prefix `prefix` (e.g.
    /// `"model.layers.0.linear_attn.out_proj"`).
    ///
    /// Automatically detects quantized vs dense form via presence of `{prefix}.scales` and
    /// resolves per-module quantization overrides from `quant_cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if `{prefix}.weight` is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let weight = take_weight(weights, &format!("{prefix}.weight"))?;
        let scales_key = format!("{prefix}.scales");
        if let Some(scales) = weights.remove(&scales_key) {
            let biases = weights.remove(&format!("{prefix}.biases"));
            let spec = quant_cfg.map_or_else(
                || QuantizationConfig::default().default_spec(),
                |q| q.spec_for_module(prefix),
            );
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                spec,
            })
        } else {
            Ok(Self::Dense { weight })
        }
    }

    /// Computes `x @ W^T` for arbitrary leading batch dimensions.
    ///
    /// # Errors
    ///
    /// Propagates MLX matmul or quantized matmul errors.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight } => {
                let wt = weight.transpose()?;
                Ok(matmul(x, &wt)?)
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                spec,
            } => Ok(quantized_matmul(
                x,
                weight,
                scales,
                biases.as_ref(),
                QuantizedMatmulOptions {
                    mode: spec.mlx_mode(),
                    group_size: Some(spec.group_size),
                    bits: Some(spec.bits),
                    transpose: true,
                },
            )?),
        }
    }
}

/// A dense or quantized embedding lookup table supporting both `forward(indices)` and
/// `as_linear(x)` (when word embeddings are tied).
#[derive(Debug)]
pub enum EmbeddingLayer {
    /// Unquantized table `[vocab, dim]`.
    Dense {
        /// Embedding matrix `[vocab, dim]`.
        weight: Array,
    },
    /// Quantized table `[vocab, packed_dim]` + `scales` + optional `biases`.
    Quantized {
        /// Packed quantized weights.
        weight: Array,
        /// Per-group scales.
        scales: Array,
        /// Per-group biases.
        biases: Option<Array>,
        /// Per-module quantization parameters.
        spec: ModuleQuantSpec,
    },
}

impl EmbeddingLayer {
    /// Loads an embedding table at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if `{prefix}.weight` is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let weight = take_weight(weights, &format!("{prefix}.weight"))?;
        let scales_key = format!("{prefix}.scales");
        if let Some(scales) = weights.remove(&scales_key) {
            let biases = weights.remove(&format!("{prefix}.biases"));
            let spec = quant_cfg.map_or_else(
                || QuantizationConfig::default().default_spec(),
                |q| q.spec_for_module(prefix),
            );
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                spec,
            })
        } else {
            Ok(Self::Dense { weight })
        }
    }

    /// Looks up rows by integer index tensor `indices` (`[...]`) -> `[..., dim]`.
    ///
    /// For quantized tables, only the requested rows are gathered before dequantizing,
    /// keeping memory O(selected tokens) even for 10M-row PLE tables.
    ///
    /// # Errors
    ///
    /// Propagates MLX indexing or dequantization errors.
    pub fn forward(&self, indices: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight } => Ok(weight.take_axis(indices, 0)?),
            Self::Quantized {
                weight,
                scales,
                biases,
                spec,
            } => {
                let w = weight.take_axis(indices, 0)?;
                let s = scales.take_axis(indices, 0)?;
                let b = match biases {
                    Some(bias) => Some(bias.take_axis(indices, 0)?),
                    None => None,
                };
                Ok(dequantize(
                    &w,
                    &s,
                    b.as_ref(),
                    DequantizeOptions {
                        mode: spec.mlx_mode(),
                        group_size: Some(spec.group_size),
                        bits: Some(spec.bits),
                    },
                )?)
            }
        }
    }

    /// Uses the embedding table as a tied output linear projection (`x @ E^T`).
    ///
    /// # Errors
    ///
    /// Propagates MLX matmul or quantized matmul errors.
    pub fn as_linear(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight } => Ok(matmul(x, &weight.transpose()?)?),
            Self::Quantized {
                weight,
                scales,
                biases,
                spec,
            } => Ok(quantized_matmul(
                x,
                weight,
                scales,
                biases.as_ref(),
                QuantizedMatmulOptions {
                    mode: spec.mlx_mode(),
                    group_size: Some(spec.group_size),
                    bits: Some(spec.bits),
                    transpose: true,
                },
            )?),
        }
    }
}

/// Expert-batched linear layer for Mixture-of-Experts (`SwitchGLU`), backed by `gather_qmm`.
#[derive(Debug)]
pub enum SwitchLinear {
    /// Unquantized expert weights `[E, out_dim, in_dim]`.
    Dense {
        /// Expert weight tensor.
        weight: Array,
    },
    /// Quantized expert weights `[E, out_dim, packed_in]` + `scales` + optional `biases`.
    Quantized {
        /// Packed quantized weights.
        weight: Array,
        /// Per-group scales.
        scales: Array,
        /// Per-group biases.
        biases: Option<Array>,
        /// Per-module quantization parameters.
        spec: ModuleQuantSpec,
    },
}

impl SwitchLinear {
    /// Loads a switch-linear expert weight tensor at `prefix`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if `{prefix}.weight` is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        quant_cfg: Option<&QuantizationConfig>,
    ) -> Result<Self> {
        let weight = take_weight(weights, &format!("{prefix}.weight"))?;
        let scales_key = format!("{prefix}.scales");
        if let Some(scales) = weights.remove(&scales_key) {
            let biases = weights.remove(&format!("{prefix}.biases"));
            let spec = quant_cfg.map_or_else(
                || QuantizationConfig::default().default_spec(),
                |q| q.spec_for_module(prefix),
            );
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                spec,
            })
        } else {
            Ok(Self::Dense { weight })
        }
    }

    /// Runs gathered matrix multiplication `x @ W[indices]^T`.
    ///
    /// # Errors
    ///
    /// Propagates MLX `gather_qmm` or `gather_mm` errors.
    pub fn forward(&self, x: &Array, indices: &Array, sorted_indices: bool) -> Result<Array> {
        match self {
            Self::Dense { weight } => {
                let wt = weight.swap_axes(-1, -2)?;
                Ok(ops::gather_mm(x, &wt, None, Some(indices), sorted_indices)?)
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                spec,
            } => Ok(gather_qmm(
                x,
                weight,
                scales,
                biases.as_ref(),
                GatherQmmOptions {
                    mode: spec.mlx_mode(),
                    group_size: Some(spec.group_size),
                    bits: Some(spec.bits),
                    transpose: true,
                    lhs_indices: None,
                    rhs_indices: Some(indices),
                    sorted_indices,
                },
            )?),
        }
    }
}

/// RMSNorm supporting optional per-group normalization (`group_size`) for 4-stream
/// Hyper-Connections and PLE tensors.
#[derive(Debug)]
pub struct RmsNorm {
    weight: Array,
    eps: f32,
    group_size: Option<i32>,
}

impl RmsNorm {
    /// Loads `{prefix}.weight` (expecting `1 + w` already folded by sanitizer).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if `{prefix}.weight` is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        group_size: Option<i32>,
        eps: f32,
    ) -> Result<Self> {
        let weight = take_weight(weights, &format!("{prefix}.weight"))?;
        Ok(Self {
            weight,
            eps,
            group_size,
        })
    }

    /// Applies RMSNorm (or grouped RMSNorm when `group_size` is `Some`).
    ///
    /// # Errors
    ///
    /// Propagates MLX `fast::rms_norm` or reshape errors.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let Some(gs) = self.group_size else {
            return Ok(fast::rms_norm(x, Some(&self.weight), self.eps)?);
        };
        let orig_shape = x.shape().to_vec();
        let mut grouped_shape = orig_shape[..orig_shape.len().saturating_sub(1)].to_vec();
        grouped_shape.push(-1);
        grouped_shape.push(gs);
        let normed =
            fast::rms_norm(&x.reshape(&grouped_shape)?, None, self.eps)?.reshape(&orig_shape)?;
        Ok(normed.multiply(&self.weight)?)
    }
}

/// Gated RMSNorm used at the output of Gated DeltaNet (`norm(x) * act(gate)`).
#[derive(Debug)]
pub struct RmsNormGated {
    weight: Array,
    eps: f32,
    use_sigmoid: bool,
}

impl RmsNormGated {
    /// Loads `{prefix}.weight` (stored un-folded as raw `w`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingWeight`] if `{prefix}.weight` is missing.
    pub fn load(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        activation: &str,
        eps: f32,
    ) -> Result<Self> {
        let weight = take_weight(weights, &format!("{prefix}.weight"))?;
        Ok(Self {
            weight,
            eps,
            use_sigmoid: activation == "sigmoid",
        })
    }

    /// Computes `rms_norm(x, weight) * act(gate.float32)` cast back to `x.dtype()`.
    ///
    /// # Errors
    ///
    /// Propagates MLX errors.
    pub fn forward(&self, x: &Array, gate: &Array) -> Result<Array> {
        let out = fast::rms_norm(x, Some(&self.weight), self.eps)?;
        let g_f32 = gate.as_dtype(Dtype::Float32)?;
        let act_g = if self.use_sigmoid {
            ops::sigmoid(&g_f32)?
        } else {
            nn::silu(&g_f32)?
        };
        Ok(out.multiply(&act_g)?.as_dtype(x.dtype())?)
    }
}
