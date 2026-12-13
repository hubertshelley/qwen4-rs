//! Direct-`pread` safetensors loader (single-file, sharded, and LoRA adapters) backed by
//! [`tensa_core::SafetensorsRepo`] targeting unified-memory [`MetalBuffer`] allocations with zero
//! intermediate full-tensor copies.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use tensa_core::{SafetensorsRepo, ShardTensorMeta};

use crate::{
    MetalError,
    context::{MetalBuffer, MetalContext, MetalResidencySet},
};

/// Metadata for a tensor stored in one of the opened `.safetensors` files.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Safetensors dtype tag (e.g. `"BF16"`, `"F32"`, `"F16"`, `"U32"`, `"I32"`).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Raw byte length of the tensor payload.
    pub byte_len: usize,
}

impl From<&ShardTensorMeta> for TensorInfo {
    fn from(meta: &ShardTensorMeta) -> Self {
        Self {
            dtype: meta.dtype_str().to_owned(),
            shape: meta.shape.clone(),
            byte_len: meta.len_bytes,
        }
    }
}

/// Direct-`pread` safetensors reader supporting single-file and multi-shard checkpoints via
/// [`tensa_core::SafetensorsRepo`].
#[derive(Debug)]
pub struct SafetensorsReader {
    repo: SafetensorsRepo,
    infos: HashMap<String, TensorInfo>,
}

impl SafetensorsReader {
    /// Opens one or more `.safetensors` shard files and parses their JSON headers.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any file cannot be opened or has a malformed header.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self, MetalError> {
        let repo = SafetensorsRepo::open_files(paths)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        let mut infos = HashMap::with_capacity(repo.len());
        for name in repo.tensor_names() {
            if let Some(meta) = repo.meta(name) {
                infos.insert(name.to_owned(), TensorInfo::from(meta));
            }
        }
        Ok(Self { repo, infos })
    }

    /// Opens a single `.safetensors` file (e.g. a LoRA checkpoint).
    ///
    /// # Errors
    /// Returns [`MetalError`] if the file cannot be read or parsed.
    pub fn open_file(path: &Path) -> Result<Self, MetalError> {
        Self::open_files(&[path.to_path_buf()])
    }

    /// Total number of tensors indexed across all shard files.
    #[must_use]
    pub fn len(&self) -> usize {
        self.repo.len()
    }

    /// Whether no tensors are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.repo.is_empty()
    }

    /// Returns whether tensor `name` exists.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.repo.contains(name)
    }

    /// Returns metadata for tensor `name` if present.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.infos.get(name)
    }

    /// Iterates over all tensor names.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.repo.tensor_names()
    }

    /// Reads raw bytes for tensor `name` into a newly allocated `Vec<u8>`.
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] if `name` is missing, or [`MetalError::Io`] on read
    /// failure.
    pub fn read_raw_bytes(&self, name: &str) -> Result<(Vec<u8>, TensorInfo), MetalError> {
        let (meta, buf) = self
            .repo
            .read_vec(name)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        Ok((buf, TensorInfo::from(meta)))
    }

    /// Directly `pread`s tensor `name` into a unified-memory [`MetalBuffer`] without any extra
    /// host copy, registering it in `residency` when supplied.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, I/O error, or allocation failure.
    pub fn load_raw_buffer(
        &self,
        name: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<(MetalBuffer, TensorInfo), MetalError> {
        let meta = self
            .repo
            .meta(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        let info = TensorInfo::from(meta);
        let mut buf = ctx.alloc_buffer(info.byte_len)?;
        if info.byte_len > 0 {
            self.repo
                .read_into(name, &mut buf.as_mut_bytes()?[..info.byte_len])
                .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        }
        if let Some(res) = residency {
            res.add_buffer(&buf);
        }
        Ok((buf, info))
    }

    /// Loads tensor `name` into a `BF16` [`MetalBuffer`], converting from `F32`/`F16` if needed.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, unsupported dtype, I/O, or allocation error.
    pub fn load_bf16_buffer(
        &self,
        name: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<(MetalBuffer, Vec<usize>), MetalError> {
        let info = self
            .infos
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?
            .clone();
        if info.dtype == "BF16" {
            let (buf, info) = self.load_raw_buffer(name, ctx, residency)?;
            return Ok((buf, info.shape));
        }

        let (raw, info) = self.read_raw_bytes(name)?;
        let bf16_vals: Vec<bf16> = match info.dtype.as_str() {
            "F32" => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' F32 payload length {} not divisible by 4",
                        raw.len()
                    )));
                }
                chunks
                    .iter()
                    .map(|c| bf16::from_f32(f32::from_le_bytes(*c)))
                    .collect()
            }
            "F16" => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' F16 payload length {} not divisible by 2",
                        raw.len()
                    )));
                }
                chunks
                    .iter()
                    .map(|c| bf16::from_f32(f16::from_le_bytes(*c).to_f32()))
                    .collect()
            }
            other => {
                return Err(MetalError::Safetensors(format!(
                    "tensor '{name}' has unsupported dtype '{other}' for BF16 load"
                )));
            }
        };
        let buf = ctx.buffer_from_slice(&bf16_vals)?;
        if let Some(res) = residency {
            res.add_buffer(&buf);
        }
        Ok((buf, info.shape))
    }

    /// Loads tensor `name` into an `F32` [`MetalBuffer`], converting from `BF16`/`F16` if needed.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, unsupported dtype, I/O, or allocation error.
    pub fn load_f32_buffer(
        &self,
        name: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<(MetalBuffer, Vec<usize>), MetalError> {
        let info = self
            .infos
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?
            .clone();
        if info.dtype == "F32" {
            let (buf, info) = self.load_raw_buffer(name, ctx, residency)?;
            return Ok((buf, info.shape));
        }
        let (vals, shape) = self.load_f32_vec(name)?;
        let buf = ctx.buffer_from_slice(&vals)?;
        if let Some(res) = residency {
            res.add_buffer(&buf);
        }
        Ok((buf, shape))
    }

    /// Loads tensor `name` as a host `Vec<f32>` (converting `BF16`/`F16` if necessary).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key or unsupported dtype.
    pub fn load_f32_vec(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), MetalError> {
        let (raw, info) = self.read_raw_bytes(name)?;
        let vals: Vec<f32> = match info.dtype.as_str() {
            "F32" => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' F32 payload length {} not divisible by 4",
                        raw.len()
                    )));
                }
                chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
            }
            "BF16" => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' BF16 payload length {} not divisible by 2",
                        raw.len()
                    )));
                }
                chunks
                    .iter()
                    .map(|c| bf16::from_le_bytes(*c).to_f32())
                    .collect()
            }
            "F16" => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' F16 payload length {} not divisible by 2",
                        raw.len()
                    )));
                }
                chunks
                    .iter()
                    .map(|c| f16::from_le_bytes(*c).to_f32())
                    .collect()
            }
            other => {
                return Err(MetalError::Safetensors(format!(
                    "tensor '{name}' has unsupported dtype '{other}' for F32 vec load"
                )));
            }
        };
        Ok((vals, info.shape))
    }

    /// Loads tensor `name` as a host `Vec<i32>` (`I32` or `I64` safetensors dtype).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, unsupported dtype, or integer overflow.
    pub fn load_i32_vec(&self, name: &str) -> Result<(Vec<i32>, Vec<usize>), MetalError> {
        let (raw, info) = self.read_raw_bytes(name)?;
        let vals: Vec<i32> = match info.dtype.as_str() {
            "I32" => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' I32 payload length {} not divisible by 4",
                        raw.len()
                    )));
                }
                chunks.iter().map(|c| i32::from_le_bytes(*c)).collect()
            }
            "I64" => {
                let (chunks, rem) = raw.as_chunks::<8>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' I64 payload length {} not divisible by 8",
                        raw.len()
                    )));
                }
                chunks
                    .iter()
                    .map(|c| {
                        let v = i64::from_le_bytes(*c);
                        i32::try_from(v).map_err(|_| {
                            MetalError::Safetensors(format!(
                                "tensor '{name}' I64 value {v} out of i32 range"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            other => {
                return Err(MetalError::Safetensors(format!(
                    "tensor '{name}' has unsupported dtype '{other}' for I32 vec load"
                )));
            }
        };
        Ok((vals, info.shape))
    }
}

/// Optional additive low-rank LoRA adapter (`x @ A^T @ B^T * scale`) stored in BF16 on GPU.
#[derive(Debug)]
pub struct LoraWeights {
    /// Down-projection weight `[rank, in_features]` in BF16.
    pub lora_a: MetalBuffer,
    /// Up-projection weight `[out_features, rank]` in BF16.
    pub lora_b: MetalBuffer,
    /// Adapter rank `r`.
    pub rank: usize,
    /// Input feature dimension.
    pub in_features: usize,
    /// Output feature dimension.
    pub out_features: usize,
    /// Scaling factor (`alpha / rank`).
    pub scale: f32,
}

/// Storage format for a dense BF16 or MLX affine-quantized linear weight matrix `[out_dim,
/// in_dim]`.
#[derive(Debug)]
pub enum LinearWeight {
    /// Dense BF16 matrix `[out_dim, in_dim]` (row-major).
    Bf16 {
        /// Weight matrix `[out_dim, in_dim]` in BF16.
        weight: MetalBuffer,
        /// Optional bias `[out_dim]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features `K`.
        in_features: usize,
        /// Output features `N`.
        out_features: usize,
    },
    /// MLX affine-quantized weight matrix (`4`-bit or `8`-bit packed `U32`, BF16
    /// `scales`/`biases`).
    AffineQuantized {
        /// Packed `U32` weights `[out_dim, in_dim * bits / 32]` (viewed as `uchar*` in Metal).
        weight: MetalBuffer,
        /// Per-group BF16 scales `[out_dim, in_dim / group_size]`.
        scales: MetalBuffer,
        /// Per-group BF16 biases/zeros `[out_dim, in_dim / group_size]`.
        biases: MetalBuffer,
        /// Optional additive bias `[out_dim]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features `K`.
        in_features: usize,
        /// Output features `N`.
        out_features: usize,
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: usize,
        /// Bit width (`4` or `8`).
        bits: usize,
    },
}

impl LinearWeight {
    /// Input feature dimension `K`.
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_features, .. } | Self::AffineQuantized { in_features, .. } => {
                *in_features
            }
        }
    }

    /// Output feature dimension `N`.
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_features, .. } | Self::AffineQuantized { out_features, .. } => {
                *out_features
            }
        }
    }

    /// Loads a dense BF16 or MLX affine-quantized linear layer at `prefix` from `reader`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensors, shape mismatch, or unsupported quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        expect_bias: bool,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self, MetalError> {
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");
        let bias_key = format!("{prefix}.bias");

        let bias = if expect_bias || reader.contains(&bias_key) {
            let (b_buf, b_shape) =
                reader.load_bf16_buffer(&bias_key, ctx, residency.as_deref_mut())?;
            if b_shape != [out_features] {
                return Err(MetalError::Shape(format!(
                    "'{bias_key}' expected [{out_features}], got {b_shape:?}"
                )));
            }
            Some(b_buf)
        } else {
            None
        };

        if reader.contains(&scales_key) {
            let (w_buf, w_info) =
                reader.load_raw_buffer(&weight_key, ctx, residency.as_deref_mut())?;
            let (s_buf, s_shape) =
                reader.load_bf16_buffer(&scales_key, ctx, residency.as_deref_mut())?;
            let (z_buf, z_shape) =
                reader.load_bf16_buffer(&biases_key, ctx, residency.as_deref_mut())?;
            if w_info.dtype != "U32" {
                return Err(MetalError::Shape(format!(
                    "'{weight_key}' quantized weight must have dtype U32, got '{}'",
                    w_info.dtype
                )));
            }
            if s_shape != z_shape {
                return Err(MetalError::Shape(format!(
                    "'{prefix}' scales {s_shape:?} != biases {z_shape:?}"
                )));
            }
            if w_info.shape.len() != 2 || w_info.shape[0] != out_features {
                return Err(MetalError::Shape(format!(
                    "'{weight_key}' expected rows={out_features}, got {:?}",
                    w_info.shape
                )));
            }
            if s_shape.len() != 2 || s_shape[0] != out_features {
                return Err(MetalError::Shape(format!(
                    "'{scales_key}' expected rows={out_features}, got {s_shape:?}"
                )));
            }
            let (group_size, bits) = infer_quant_params(
                &weight_key,
                &w_info.shape,
                &s_shape,
                in_features,
                default_group_size,
                default_bits,
            )?;
            Ok(Self::AffineQuantized {
                weight: w_buf,
                scales: s_buf,
                biases: z_buf,
                bias,
                in_features,
                out_features,
                group_size,
                bits,
            })
        } else {
            let (w_buf, w_shape) = reader.load_bf16_buffer(&weight_key, ctx, residency)?;
            if w_shape != [out_features, in_features] {
                return Err(MetalError::Shape(format!(
                    "'{weight_key}' expected [{out_features}, {in_features}], got {w_shape:?}"
                )));
            }
            Ok(Self::Bf16 {
                weight: w_buf,
                bias,
                in_features,
                out_features,
            })
        }
    }
}

/// Storage format for a dense BF16 or MLX affine-quantized token embedding table.
#[derive(Debug)]
pub enum EmbeddingWeight {
    /// Dense BF16 table `[vocab_size, embed_dim]`.
    Bf16 {
        /// Embedding weights `[vocab_size, embed_dim]` in BF16.
        weight: MetalBuffer,
        /// Vocabulary size.
        vocab_size: usize,
        /// Embedding dimension.
        embed_dim: usize,
    },
    /// MLX affine-quantized embedding table (`4`-bit or `8`-bit).
    AffineQuantized {
        /// Packed `U32` weights `[vocab_size, embed_dim * bits / 32]`.
        weight: MetalBuffer,
        /// Per-group BF16 scales `[vocab_size, embed_dim / group_size]`.
        scales: MetalBuffer,
        /// Per-group BF16 biases `[vocab_size, embed_dim / group_size]`.
        biases: MetalBuffer,
        /// Vocabulary size.
        vocab_size: usize,
        /// Embedding dimension.
        embed_dim: usize,
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: usize,
        /// Bit width (`4` or `8`).
        bits: usize,
    },
}

impl EmbeddingWeight {
    /// Embedding dimension.
    #[must_use]
    pub const fn embed_dim(&self) -> usize {
        match self {
            Self::Bf16 { embed_dim, .. } | Self::AffineQuantized { embed_dim, .. } => *embed_dim,
        }
    }

    /// Loads a dense or MLX affine-quantized embedding table at `prefix` from `reader`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensors or incompatible shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        vocab_size: usize,
        embed_dim: usize,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self, MetalError> {
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");

        if reader.contains(&scales_key) {
            let (w_buf, w_info) =
                reader.load_raw_buffer(&weight_key, ctx, residency.as_deref_mut())?;
            let (s_buf, s_shape) =
                reader.load_bf16_buffer(&scales_key, ctx, residency.as_deref_mut())?;
            let (z_buf, z_shape) =
                reader.load_bf16_buffer(&biases_key, ctx, residency.as_deref_mut())?;
            if w_info.dtype != "U32" {
                return Err(MetalError::Shape(format!(
                    "'{weight_key}' quantized embedding must have dtype U32, got '{}'",
                    w_info.dtype
                )));
            }
            if s_shape != z_shape {
                return Err(MetalError::Shape(format!(
                    "'{prefix}' scales {s_shape:?} != biases {z_shape:?}"
                )));
            }
            if w_info.shape.len() != 2 || w_info.shape[0] != vocab_size {
                return Err(MetalError::Shape(format!(
                    "'{weight_key}' expected vocab_size={vocab_size}, got {:?}",
                    w_info.shape
                )));
            }
            if s_shape.len() != 2 || s_shape[0] != vocab_size {
                return Err(MetalError::Shape(format!(
                    "'{scales_key}' expected vocab_size={vocab_size}, got {s_shape:?}"
                )));
            }
            let (group_size, bits) = infer_quant_params(
                &weight_key,
                &w_info.shape,
                &s_shape,
                embed_dim,
                default_group_size,
                default_bits,
            )?;
            Ok(Self::AffineQuantized {
                weight: w_buf,
                scales: s_buf,
                biases: z_buf,
                vocab_size,
                embed_dim,
                group_size,
                bits,
            })
        } else {
            let (w_buf, w_shape) = reader.load_bf16_buffer(&weight_key, ctx, residency)?;
            if w_shape != [vocab_size, embed_dim] {
                return Err(MetalError::Shape(format!(
                    "'{weight_key}' expected [{vocab_size}, {embed_dim}], got {w_shape:?}"
                )));
            }
            Ok(Self::Bf16 {
                weight: w_buf,
                vocab_size,
                embed_dim,
            })
        }
    }
}

/// Infers `(group_size, bits)` for MLX affine-quantized `U32` tensors from `(weight, scales)`
/// shapes.
fn infer_quant_params(
    key: &str,
    weight_shape: &[usize],
    scales_shape: &[usize],
    in_features: usize,
    default_group_size: Option<usize>,
    default_bits: Option<usize>,
) -> Result<(usize, usize), MetalError> {
    if weight_shape.len() != 2 || scales_shape.len() != 2 {
        return Err(MetalError::Shape(format!(
            "'{key}' expected 2D quantized weight & scales, got {weight_shape:?} and \
             {scales_shape:?}"
        )));
    }
    let n_groups = scales_shape[1];
    let packed_cols = weight_shape[1];

    let group_size = if n_groups > 0 && in_features.is_multiple_of(n_groups) {
        in_features / n_groups
    } else if let Some(gs) = default_group_size {
        gs
    } else {
        return Err(MetalError::Shape(format!(
            "'{key}' cannot infer group_size for in_features={in_features}, n_groups={n_groups}"
        )));
    };

    let packed_bits = packed_cols.checked_mul(32).ok_or_else(|| {
        MetalError::Shape(format!("'{key}' packed_cols overflow ({packed_cols} * 32)"))
    })?;
    let bits = if in_features > 0 && packed_bits.is_multiple_of(in_features) {
        packed_bits / in_features
    } else if let Some(b) = default_bits {
        b
    } else {
        return Err(MetalError::Shape(format!(
            "'{key}' cannot infer bits for in_features={in_features}, packed_cols={packed_cols}"
        )));
    };

    if !matches!(bits, 4 | 8) {
        return Err(MetalError::Shape(format!(
            "'{key}' unsupported affine quantization bit width {bits} (supported: 4, 8)"
        )));
    }
    if !matches!(group_size, 32 | 64 | 128) || !in_features.is_multiple_of(group_size) {
        return Err(MetalError::Shape(format!(
            "'{key}' unsupported group_size {group_size} for in_features={in_features}"
        )));
    }
    if n_groups != in_features / group_size || packed_bits != in_features.saturating_mul(bits) {
        return Err(MetalError::Shape(format!(
            "'{key}' quantized layout mismatch: in_features={in_features} group_size={group_size} \
             bits={bits} scales={scales_shape:?} weight={weight_shape:?}"
        )));
    }
    Ok((group_size, bits))
}
