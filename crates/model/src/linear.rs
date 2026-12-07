//! Quantized-or-dense linear, embedding, MoE switch-linear, and RMSNorm building blocks.

use std::collections::HashMap;

use mlx_rs::{
    Array, fast, ops,
    ops::{
        DequantizeOptions, GatherQmmOptions, QuantizationMode, QuantizeOptions,
        QuantizedMatmulOptions, dequantize, gather_qmm, indexing::TryIndexOp, matmul, quantize,
        quantized_matmul,
    },
    transforms,
};
use qwen4_rs_kernels::{hc_grouped_rms_norm, rms_norm_gated, rms_norm_gated_strided};
use qwen4_rs_loader::{ModuleQuantSpec, QuantModeName, QuantizationConfig};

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

    /// Returns the output feature dimension (`weight.shape()[0]`).
    #[must_use]
    pub fn out_dim(&self) -> i32 {
        match self {
            Self::Dense { weight } | Self::Quantized { weight, .. } => {
                *weight.shape().first().unwrap_or(&0)
            }
        }
    }

    /// Concatenates multiple same-input projections along their output-row axis (`axis = 0`)
    /// when all layers share identical quantization parameters, materializing immediately so the
    /// caller can drop the source layers without holding duplicate weights in memory.
    ///
    /// Returns `Ok(None)` if layers have heterogeneous dense/quantized forms or differing specs.
    ///
    /// # Errors
    ///
    /// Propagates MLX concatenation or evaluation errors.
    pub fn try_concat_rows(layers: &[&Self]) -> Result<Option<Self>> {
        let Some(&first) = layers.first() else {
            return Ok(None);
        };
        if layers.len() < 2 {
            return Ok(None);
        }
        match first {
            Self::Dense { .. } => {
                let mut ws = Vec::with_capacity(layers.len());
                for layer in layers {
                    let Self::Dense { weight } = layer else {
                        return Ok(None);
                    };
                    ws.push(weight);
                }
                let weight = ops::concatenate(&ws, 0)?;
                transforms::eval([&weight])?;
                Ok(Some(Self::Dense { weight }))
            }
            Self::Quantized {
                spec,
                biases: first_biases,
                ..
            } => {
                let has_bias = first_biases.is_some();
                let mut ws = Vec::with_capacity(layers.len());
                let mut ss = Vec::with_capacity(layers.len());
                let mut bs = Vec::with_capacity(layers.len());
                for layer in layers {
                    let Self::Quantized {
                        weight,
                        scales,
                        biases,
                        spec: s,
                    } = layer
                    else {
                        return Ok(None);
                    };
                    if s != spec || biases.is_some() != has_bias {
                        return Ok(None);
                    }
                    ws.push(weight);
                    ss.push(scales);
                    if let Some(b) = biases {
                        bs.push(b);
                    }
                }
                let weight = ops::concatenate(&ws, 0)?;
                let scales = ops::concatenate(&ss, 0)?;
                let biases = if has_bias {
                    let b = ops::concatenate(&bs, 0)?;
                    transforms::eval([&weight, &scales, &b])?;
                    Some(b)
                } else {
                    transforms::eval([&weight, &scales])?;
                    None
                };
                Ok(Some(Self::Quantized {
                    weight,
                    scales,
                    biases,
                    spec: *spec,
                }))
            }
        }
    }

    /// Builds a lower-bit affine quantized draft copy (e.g. 3-bit g64) when `self` is quantized
    /// at strictly higher precision (`spec.bits > target_bits`), cutting MTP draft `lm_head`
    /// bandwidth in half while leaving main-model verification on the original weights.
    ///
    /// # Errors
    ///
    /// Propagates MLX dequantize/quantize/eval errors.
    pub fn to_coarse_draft_copy(&self, target_bits: i32, group_size: i32) -> Result<Option<Self>> {
        let Self::Quantized {
            weight,
            scales,
            biases,
            spec,
        } = self
        else {
            return Ok(None);
        };
        if spec.bits <= target_bits {
            return Ok(None);
        }
        let dense = dequantize(
            weight,
            scales,
            biases.as_ref(),
            DequantizeOptions {
                mode: spec.mlx_mode(),
                group_size: Some(spec.group_size),
                bits: Some(spec.bits),
            },
        )?;
        let (wq, sc, bi) = quantize(
            &dense,
            QuantizeOptions {
                group_size: Some(group_size),
                bits: Some(target_bits),
                mode: QuantizationMode::Affine,
            },
        )?;
        if let Some(ref b) = bi {
            transforms::eval([&wq, &sc, b])?;
        } else {
            transforms::eval([&wq, &sc])?;
        }
        Ok(Some(Self::Quantized {
            weight: wq,
            scales: sc,
            biases: bi,
            spec: ModuleQuantSpec {
                bits: target_bits,
                group_size,
                mode: QuantModeName::Affine,
            },
        }))
    }

    /// Returns a zero-copy prefix row view `[0..max_rows]` of this linear projection when
    /// `0 < max_rows < self.out_dim()`, used for lossless greedy MTP vocabulary shortlisting
    /// (`clade:DES-397` Phase 3, zero additional GPU memory).
    ///
    /// # Errors
    ///
    /// Propagates MLX indexing errors.
    pub fn slice_rows(&self, max_rows: i32) -> Result<Option<Self>> {
        if max_rows <= 0 || max_rows >= self.out_dim() {
            return Ok(None);
        }
        match self {
            Self::Dense { weight } => Ok(Some(Self::Dense {
                weight: weight.try_index((..max_rows, ..))?,
            })),
            Self::Quantized {
                weight,
                scales,
                biases,
                spec,
            } => {
                let w = weight.try_index((..max_rows, ..))?;
                let s = scales.try_index((..max_rows, ..))?;
                let b = match biases {
                    Some(bias) => Some(bias.try_index((..max_rows, ..))?),
                    None => None,
                };
                Ok(Some(Self::Quantized {
                    weight: w,
                    scales: s,
                    biases: b,
                    spec: *spec,
                }))
            }
        }
    }

    /// Re-quantizes `self` in place to `(target_bits, group_size, Affine)` when `self` is
    /// currently quantized at strictly higher precision (`spec.bits > target_bits`), dropping the
    /// old higher-bit weight immediately (`clade:DES-397` Phase 3/4).
    ///
    /// Returns `Ok(true)` if the layer was re-quantized, `Ok(false)` if left unchanged.
    ///
    /// # Errors
    ///
    /// Propagates MLX dequantize/quantize/eval errors.
    pub fn requantize_in_place(&mut self, target_bits: i32, group_size: i32) -> Result<bool> {
        let Some(coarse) = self.to_coarse_draft_copy(target_bits, group_size)? else {
            return Ok(false);
        };
        *self = coarse;
        Ok(true)
    }

    /// Forces eager materialization of this layer's weight tensors from lazy safetensors `pread`
    /// handles (`clade:REV-57` P2).
    ///
    /// # Errors
    ///
    /// Propagates MLX evaluation errors.
    pub fn eval_weights(&self) -> Result<()> {
        match self {
            Self::Dense { weight } => transforms::eval([weight])?,
            Self::Quantized {
                weight,
                scales,
                biases: Some(b),
                ..
            } => transforms::eval([weight, scales, b])?,
            Self::Quantized {
                weight,
                scales,
                biases: None,
                ..
            } => transforms::eval([weight, scales])?,
        }
        Ok(())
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

    /// Forces eager materialization of this embedding table's tensors from lazy safetensors `pread`
    /// handles (`clade:REV-57` P2).
    ///
    /// # Errors
    ///
    /// Propagates MLX evaluation errors.
    pub fn eval_weights(&self) -> Result<()> {
        match self {
            Self::Dense { weight } => transforms::eval([weight])?,
            Self::Quantized {
                weight,
                scales,
                biases: Some(b),
                ..
            } => transforms::eval([weight, scales, b])?,
            Self::Quantized {
                weight,
                scales,
                biases: None,
                ..
            } => transforms::eval([weight, scales])?,
        }
        Ok(())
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

    /// Forces eager materialization of all routed expert weight tensors from lazy safetensors
    /// `pread` handles (`clade:REV-57` P2).
    ///
    /// # Errors
    ///
    /// Propagates MLX evaluation errors.
    pub fn eval_weights(&self) -> Result<()> {
        match self {
            Self::Dense { weight } => transforms::eval([weight])?,
            Self::Quantized {
                weight,
                scales,
                biases: Some(b),
                ..
            } => transforms::eval([weight, scales, b])?,
            Self::Quantized {
                weight,
                scales,
                biases: None,
                ..
            } => transforms::eval([weight, scales])?,
        }
        Ok(())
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
    /// Returns the underlying weight tensor.
    #[must_use]
    pub(crate) const fn weight(&self) -> &Array {
        &self.weight
    }

    /// Returns the normalization epsilon.
    #[must_use]
    pub(crate) const fn eps(&self) -> f32 {
        self.eps
    }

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
        let hc = *self.weight.shape().first().unwrap_or(&gs) / gs;
        Ok(hc_grouped_rms_norm(x, &self.weight, hc, gs, self.eps)?)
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
        Ok(rms_norm_gated(
            x,
            gate,
            &self.weight,
            self.use_sigmoid,
            self.eps,
        )?)
    }

    /// Computes `rms_norm(x, weight) * act(gate.float32)` reading `gate` directly from a fused
    /// `[B, S, IN_STRIDE]` projection buffer at `gate_off` without intermediate copy.
    ///
    /// # Errors
    ///
    /// Propagates MLX or Metal kernel errors.
    pub fn forward_strided(&self, x: &Array, proj_all: &Array, gate_off: i32) -> Result<Array> {
        Ok(rms_norm_gated_strided(
            x,
            proj_all,
            gate_off,
            &self.weight,
            self.use_sigmoid,
            self.eps,
        )?)
    }
}
