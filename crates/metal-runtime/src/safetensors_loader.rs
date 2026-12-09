//! Direct `pread` Safetensors checkpoint loader + GPU load-time affine requantization
//! (`clade:DES-398` Phase M0).
//!
//! - Parses only the lightweight JSON headers of multi-shard HuggingFace checkpoints (no full-file
//!   `mmap` virtual memory bloat) and reads each tensor via `FileExt::read_exact_at` (`pread`)
//!   directly into its final unified `StorageMode::Shared` GPU [`MetalBuffer`].
//! - Provides parallel multi-shard `pread` helpers for large sharded tables (e.g. 15 GB PLE) and
//!   on-GPU affine requantization (`8b -> 6b / 4b / 3b` `g64`) via `requantize.metal`.

use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use half::bf16;
use qwen4_rs_core::DenseBits;
use safetensors::Dtype as StDtype;
use serde::Deserialize;

use crate::{
    buffer::{BufferView, MetalBuffer, StorageMode},
    context::MetalContext,
    error::{MetalError, Result},
    quant::QuantWeightView,
};

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct RawTensorHeader {
    dtype: StDtype,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Metadata for one tensor stored inside a memory-mapped safetensors shard.
#[derive(Debug, Clone)]
pub struct ShardTensorMeta {
    /// Shard index inside [`SafetensorsRepo::shards`].
    pub shard_idx: usize,
    /// Safetensors dtype (`BF16`, `F16`, `F32`, `U32`, `I32`, etc.).
    pub dtype: StDtype,
    /// Tensor shape dimensions.
    pub shape: Vec<usize>,
    /// Absolute byte offset from the start of the shard file.
    pub file_offset: usize,
    /// Byte length of the tensor payload.
    pub len_bytes: usize,
}

/// Owned GPU affine-quantized linear weight (matching MLX bit packing).
#[derive(Debug)]
pub struct OwnedQuantWeight {
    /// Packed `u32` quantized weights `[out_dim, in_dim * bits / 32]`.
    pub w_q: MetalBuffer,
    /// Per-group BF16 scales `[out_dim, in_dim / group_size]`.
    pub scales: MetalBuffer,
    /// Per-group BF16 biases `[out_dim, in_dim / group_size]`.
    pub biases: MetalBuffer,
    /// Output rows `N`.
    pub out_dim: u32,
    /// Input columns `K`.
    pub in_dim: u32,
    /// Bit width (`3`, `4`, `6`, or `8`).
    pub bits: u32,
    /// Group size (`64` or `128`).
    pub group_size: u32,
}

impl OwnedQuantWeight {
    /// Borrows this owned weight as a zero-cost [`QuantWeightView`] for kernel dispatch.
    #[must_use]
    pub fn as_view(&self) -> QuantWeightView<'_> {
        QuantWeightView {
            w_q: self.w_q.view(),
            scales: self.scales.view(),
            biases: self.biases.view(),
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        }
    }

    /// Zero-copy prefix row view `[0..max_rows]` (e.g. 151,680 EN+Code+ZH draft shortlist).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if `max_rows == 0 || max_rows > self.out_dim`,
    /// `self.group_size == 0`, or the computed byte sizes overflow `usize`.
    pub fn slice_rows_view(&self, max_rows: u32) -> Result<QuantWeightView<'_>> {
        if max_rows == 0 || max_rows > self.out_dim {
            return Err(MetalError::InvalidArgs {
                kernel: "OwnedQuantWeight::slice_rows_view",
                reason: format!(
                    "max_rows={max_rows} out of bounds for out_dim={}",
                    self.out_dim
                ),
            });
        }
        let groups_per_row =
            self.in_dim
                .checked_div(self.group_size)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "OwnedQuantWeight::slice_rows_view",
                    reason: "group_size must be non-zero".to_owned(),
                })?;
        let w_bits = (max_rows as usize)
            .checked_mul(self.in_dim as usize)
            .and_then(|v| v.checked_mul(self.bits as usize))
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "OwnedQuantWeight::slice_rows_view",
                reason: format!(
                    "weight byte size overflow for max_rows={max_rows}, in_dim={}, bits={}",
                    self.in_dim, self.bits
                ),
            })?;
        let w_bytes = w_bits / 8;
        let sb_bytes = (max_rows as usize)
            .checked_mul(groups_per_row as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "OwnedQuantWeight::slice_rows_view",
                reason: format!(
                    "scale/bias byte size overflow for max_rows={max_rows}, in_dim={}, \
                     group_size={}",
                    self.in_dim, self.group_size
                ),
            })?;
        Ok(QuantWeightView {
            w_q: self.w_q.slice(0, w_bytes)?,
            scales: self.scales.slice(0, sb_bytes)?,
            biases: self.biases.slice(0, sb_bytes)?,
            out_dim: max_rows,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        })
    }

    /// Concatenates multiple affine quantized projections along axis 0 (`out_dim`) when all share
    /// identical `(in_dim, bits, group_size)`, producing one fused projection (e.g., GDN
    /// `qkv+z+b+a` or QSA `q+k+v+idx`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if `parts` is empty or specs differ.
    pub fn concat_rows(ctx: &MetalContext, parts: &[&Self]) -> Result<Self> {
        let Some(first) = parts.first() else {
            return Err(MetalError::InvalidArgs {
                kernel: "OwnedQuantWeight::concat_rows",
                reason: "parts must be non-empty".to_owned(),
            });
        };
        let (in_dim, bits, group_size) = (first.in_dim, first.bits, first.group_size);
        let mut total_out = 0_u32;
        let mut total_w_bytes = 0_usize;
        let mut total_sb_bytes = 0_usize;
        for p in parts {
            if p.in_dim != in_dim || p.bits != bits || p.group_size != group_size {
                return Err(MetalError::InvalidArgs {
                    kernel: "OwnedQuantWeight::concat_rows",
                    reason: format!(
                        "mismatched specs: ({}, {}, {}) vs ({in_dim}, {bits}, {group_size})",
                        p.in_dim, p.bits, p.group_size
                    ),
                });
            }
            total_out += p.out_dim;
            total_w_bytes += p.w_q.len_bytes();
            total_sb_bytes += p.scales.len_bytes();
        }

        let mut w_buf = ctx.alloc_buffer(total_w_bytes, StorageMode::Shared)?;
        let mut s_buf = ctx.alloc_buffer(total_sb_bytes, StorageMode::Shared)?;
        let mut b_buf = ctx.alloc_buffer(total_sb_bytes, StorageMode::Shared)?;

        let mut w_off = 0_usize;
        let mut sb_off = 0_usize;
        for p in parts {
            let wb = p.w_q.as_bytes()?;
            let sb = p.scales.as_bytes()?;
            let bb = p.biases.as_bytes()?;
            w_buf.as_mut_bytes()?[w_off..w_off + wb.len()].copy_from_slice(wb);
            s_buf.as_mut_bytes()?[sb_off..sb_off + sb.len()].copy_from_slice(sb);
            b_buf.as_mut_bytes()?[sb_off..sb_off + bb.len()].copy_from_slice(bb);
            w_off += wb.len();
            sb_off += sb.len();
        }

        Ok(Self {
            w_q: w_buf,
            scales: s_buf,
            biases: b_buf,
            out_dim: total_out,
            in_dim,
            bits,
            group_size,
        })
    }

    /// Re-quantizes `self` on the Apple M5 GPU into `(target_bits, 64)` when `self.bits >
    /// target_bits`, returning a brand-new compact [`OwnedQuantWeight`].
    ///
    /// # Errors
    ///
    /// Propagates Metal pipeline or dispatch errors.
    pub fn requantize_gpu(&self, ctx: &MetalContext, target_bits: u32) -> Result<Self> {
        self.requantize_rows_gpu(ctx, target_bits, self.out_dim)
    }

    /// Re-quantizes the leading `max_rows` rows of `self` on the Apple M5 GPU into
    /// `(target_bits, 64)` (`clade:RFC-69`, avoids allocating and quantizing discarded shortlist
    /// rows for `draft_lm_head`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if `max_rows == 0 || max_rows > self.out_dim` or
    /// propagates Metal pipeline/dispatch errors.
    pub fn requantize_rows_gpu(
        &self,
        ctx: &MetalContext,
        target_bits: u32,
        max_rows: u32,
    ) -> Result<Self> {
        if max_rows == 0 || max_rows > self.out_dim {
            return Err(MetalError::InvalidArgs {
                kernel: "requantize_affine_g64",
                reason: format!(
                    "max_rows={max_rows} out of bounds for out_dim={}",
                    self.out_dim
                ),
            });
        }
        if !matches!(target_bits, 3 | 4 | 6) {
            return Err(MetalError::InvalidArgs {
                kernel: "requantize_affine_g64",
                reason: format!("unsupported target_bits={target_bits} (expected 3, 4, or 6)"),
            });
        }
        if !self.in_dim.is_multiple_of(64) {
            return Err(MetalError::InvalidArgs {
                kernel: "requantize_affine_g64",
                reason: format!("in_dim={} must be a multiple of 64", self.in_dim),
            });
        }
        if self.group_size == 0 {
            return Err(MetalError::InvalidArgs {
                kernel: "requantize_affine_g64",
                reason: "source group_size must be positive".to_owned(),
            });
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RequantParams {
            n: u32,
            k: u32,
            src_bits: u32,
            src_g: u32,
            dst_bits: u32,
        }

        let dst_w_bytes = (max_rows as usize)
            .checked_mul(self.in_dim as usize)
            .and_then(|v| v.checked_mul(target_bits as usize))
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "requantize_affine_g64",
                reason: format!(
                    "weight byte size overflow: max_rows={max_rows}, in_dim={}, \
                     target_bits={target_bits}",
                    self.in_dim
                ),
            })?
            / 8;
        let dst_sb_bytes = (max_rows as usize)
            .checked_mul((self.in_dim / 64) as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "requantize_affine_g64",
                reason: format!(
                    "scales/biases byte size overflow: max_rows={max_rows}, in_dim={}",
                    self.in_dim
                ),
            })?;
        let dst_w = ctx.alloc_buffer(dst_w_bytes, StorageMode::Shared)?;
        let dst_s = ctx.alloc_buffer(dst_sb_bytes, StorageMode::Shared)?;
        let dst_b = ctx.alloc_buffer(dst_sb_bytes, StorageMode::Shared)?;

        let pipe = ctx.pipeline("requantize_affine_g64")?;
        let params = RequantParams {
            n: max_rows,
            k: self.in_dim,
            src_bits: self.bits,
            src_g: self.group_size,
            dst_bits: target_bits,
        };
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&pipe)?;
        batch.set_buffer(0, self.w_q.view())?;
        batch.set_buffer(1, self.scales.view())?;
        batch.set_buffer(2, self.biases.view())?;
        batch.set_buffer(3, dst_w.view())?;
        batch.set_buffer(4, dst_s.view())?;
        batch.set_buffer(5, dst_b.view())?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads(
            (32, (self.in_dim / 64) as usize, max_rows as usize),
            (32, 1, 1),
        )?;
        batch.commit_and_wait()?;

        Ok(Self {
            w_q: dst_w,
            scales: dst_s,
            biases: dst_b,
            out_dim: max_rows,
            in_dim: self.in_dim,
            bits: target_bits,
            group_size: 64,
        })
    }

    /// Re-quantizes a batch of weights in place inside **ONE concurrent Metal command buffer**
    /// (`clade:RFC-69`), eliminating hundreds of synchronous per-tensor GPU round-trips during
    /// model load!
    ///
    /// # Errors
    ///
    /// Propagates Metal pipeline, allocation, or dispatch errors.
    pub fn compress_batch_in_place(
        ctx: &MetalContext,
        weights: &mut [&mut Self],
        dense_bits: DenseBits,
    ) -> Result<usize> {
        let Some(target_bits_i32) = dense_bits.target_bits() else {
            return Ok(0);
        };
        let target_bits = u32::try_from(target_bits_i32).unwrap_or(0);
        if !matches!(target_bits, 3 | 4 | 6) {
            return Err(MetalError::InvalidArgs {
                kernel: "requantize_affine_g64",
                reason: format!("unsupported target_bits={target_bits}"),
            });
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RequantParams {
            n: u32,
            k: u32,
            src_bits: u32,
            src_g: u32,
            dst_bits: u32,
        }

        let pipe = ctx.pipeline("requantize_affine_g64")?;
        let mut staged: Vec<(usize, Self)> = Vec::new();
        let mut batch = ctx.begin_concurrent_batch(false)?;
        batch.set_pipeline(&pipe)?;

        for (idx, w) in weights.iter().enumerate() {
            if w.bits <= target_bits || !w.in_dim.is_multiple_of(64) {
                continue;
            }
            if w.group_size == 0 {
                return Err(MetalError::InvalidArgs {
                    kernel: "requantize_affine_g64",
                    reason: "source group_size must be positive".to_owned(),
                });
            }
            let dst_w_bytes = (w.out_dim as usize)
                .checked_mul(w.in_dim as usize)
                .and_then(|v| v.checked_mul(target_bits as usize))
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "requantize_affine_g64",
                    reason: format!(
                        "weight byte size overflow: out_dim={}, in_dim={}, \
                         target_bits={target_bits}",
                        w.out_dim, w.in_dim
                    ),
                })?
                / 8;
            let dst_sb_bytes = (w.out_dim as usize)
                .checked_mul((w.in_dim / 64) as usize)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "requantize_affine_g64",
                    reason: format!(
                        "scales/biases byte size overflow: out_dim={}, in_dim={}",
                        w.out_dim, w.in_dim
                    ),
                })?;
            let dst_w = ctx.alloc_buffer(dst_w_bytes, StorageMode::Shared)?;
            let dst_s = ctx.alloc_buffer(dst_sb_bytes, StorageMode::Shared)?;
            let dst_b = ctx.alloc_buffer(dst_sb_bytes, StorageMode::Shared)?;
            let params = RequantParams {
                n: w.out_dim,
                k: w.in_dim,
                src_bits: w.bits,
                src_g: w.group_size,
                dst_bits: target_bits,
            };
            batch.set_buffer(0, w.w_q.view())?;
            batch.set_buffer(1, w.scales.view())?;
            batch.set_buffer(2, w.biases.view())?;
            batch.set_buffer(3, dst_w.view())?;
            batch.set_buffer(4, dst_s.view())?;
            batch.set_buffer(5, dst_b.view())?;
            batch.set_bytes(6, &params)?;
            batch.dispatch_threads(
                (32, (w.in_dim / 64) as usize, w.out_dim as usize),
                (32, 1, 1),
            )?;
            staged.push((
                idx,
                Self {
                    w_q: dst_w,
                    scales: dst_s,
                    biases: dst_b,
                    out_dim: w.out_dim,
                    in_dim: w.in_dim,
                    bits: target_bits,
                    group_size: 64,
                },
            ));
        }

        if staged.is_empty() {
            return Ok(0);
        }
        batch.commit_and_wait()?;
        let count = staged.len();
        for (idx, new_w) in staged {
            *weights[idx] = new_w;
        }
        Ok(count)
    }

    /// Re-quantizes `self` in place when `dense_bits` requests a strictly lower bit-width.
    ///
    /// # Errors
    ///
    /// Propagates GPU requantization errors.
    pub fn maybe_compress_in_place(
        &mut self,
        ctx: &MetalContext,
        dense_bits: DenseBits,
    ) -> Result<bool> {
        let Some(target) = dense_bits.target_bits() else {
            return Ok(false);
        };
        let target_u32 = u32::try_from(target).unwrap_or(8);
        if self.bits <= target_u32 {
            return Ok(false);
        }
        *self = self.requantize_gpu(ctx, target_u32)?;
        Ok(true)
    }

    /// Compacts `self` to keep only the rows listed in `keep_orig_ids` (e.g., EN+ZH+Code output
    /// vocabulary pruning for `lm_head`, `clade:DES-399`), returning a new contiguous
    /// [`OwnedQuantWeight`] in unified GPU memory.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if `keep_orig_ids` is empty or any index is out of
    /// bounds (`>= self.out_dim`).
    pub fn compact_rows(&self, ctx: &MetalContext, keep_orig_ids: &[u32]) -> Result<Self> {
        const NAME: &str = "OwnedQuantWeight::compact_rows";
        if keep_orig_ids.is_empty() {
            return Err(MetalError::InvalidArgs {
                kernel: NAME,
                reason: "keep_orig_ids must be non-empty".to_owned(),
            });
        }
        if self.group_size == 0 {
            return Err(MetalError::InvalidArgs {
                kernel: NAME,
                reason: "group_size must be positive".to_owned(),
            });
        }
        let new_rows = keep_orig_ids.len();
        let w_row_bytes = (self.in_dim as usize)
            .checked_mul(self.bits as usize)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "weight row size overflow: in_dim={}, bits={}",
                    self.in_dim, self.bits
                ),
            })?
            / 8;
        let groups =
            self.in_dim
                .checked_div(self.group_size)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "group count overflow: in_dim={}, group_size={}",
                        self.in_dim, self.group_size
                    ),
                })? as usize;
        let sb_row_bytes = groups
            .checked_mul(2)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!("scales/biases row size overflow: groups={groups}"),
            })?;
        let total_w_bytes =
            new_rows
                .checked_mul(w_row_bytes)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "compacted weight size overflow: new_rows={new_rows}, \
                         w_row_bytes={w_row_bytes}"
                    ),
                })?;
        let total_sb_bytes =
            new_rows
                .checked_mul(sb_row_bytes)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "compacted scales/biases size overflow: new_rows={new_rows}, \
                         sb_row_bytes={sb_row_bytes}"
                    ),
                })?;

        let src_w = self.w_q.as_bytes()?;
        let src_s = self.scales.as_bytes()?;
        let src_b = self.biases.as_bytes()?;

        let mut dst_w = ctx.alloc_buffer(total_w_bytes, StorageMode::Shared)?;
        let mut dst_s = ctx.alloc_buffer(total_sb_bytes, StorageMode::Shared)?;
        let mut dst_b = ctx.alloc_buffer(total_sb_bytes, StorageMode::Shared)?;

        let dw = dst_w.as_mut_bytes()?;
        let ds = dst_s.as_mut_bytes()?;
        let db = dst_b.as_mut_bytes()?;

        for (dst_idx, &orig_id) in keep_orig_ids.iter().enumerate() {
            if orig_id >= self.out_dim {
                return Err(MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "orig_id={orig_id} out of bounds for out_dim={}",
                        self.out_dim
                    ),
                });
            }
            let r = orig_id as usize;
            let sw0 = r
                .checked_mul(w_row_bytes)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source weight row offset overflow for orig_id={orig_id}"),
                })?;
            let sw1 = sw0
                .checked_add(w_row_bytes)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source weight row end overflow for orig_id={orig_id}"),
                })?;
            let dw0 = dst_idx * w_row_bytes;
            let src_w_row = src_w.get(sw0..sw1).ok_or_else(|| MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "source weight buffer too small ({}B) for row {orig_id}",
                    src_w.len()
                ),
            })?;
            dw[dw0..dw0 + w_row_bytes].copy_from_slice(src_w_row);

            let ss0 = r
                .checked_mul(sb_row_bytes)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "source scales/biases row offset overflow for orig_id={orig_id}"
                    ),
                })?;
            let ss1 = ss0
                .checked_add(sb_row_bytes)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("source scales/biases row end overflow for orig_id={orig_id}"),
                })?;
            let ds0 = dst_idx * sb_row_bytes;
            let src_s_row = src_s.get(ss0..ss1).ok_or_else(|| MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "source scales buffer too small ({}B) for row {orig_id}",
                    src_s.len()
                ),
            })?;
            let src_b_row = src_b.get(ss0..ss1).ok_or_else(|| MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "source biases buffer too small ({}B) for row {orig_id}",
                    src_b.len()
                ),
            })?;
            ds[ds0..ds0 + sb_row_bytes].copy_from_slice(src_s_row);
            db[ds0..ds0 + sb_row_bytes].copy_from_slice(src_b_row);
        }

        Ok(Self {
            w_q: dst_w,
            scales: dst_s,
            biases: dst_b,
            out_dim: u32::try_from(new_rows).map_err(|_| MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!("new_rows={new_rows} exceeds u32::MAX"),
            })?,
            in_dim: self.in_dim,
            bits: self.bits,
            group_size: self.group_size,
        })
    }
}

/// Direct-`pread` multi-shard safetensors repository for zero-MLX Qwen4 checkpoint loading.
#[derive(Debug)]
pub struct SafetensorsRepo {
    #[allow(clippy::disallowed_types)]
    shards: Vec<File>,
    tensors: HashMap<String, ShardTensorMeta>,
}

impl SafetensorsRepo {
    /// Opens and parses the JSON headers of all `.safetensors` shards in `model_dir` (supporting
    /// both sharded `model.safetensors.index.json` and single-file `model.safetensors`).
    ///
    /// Reads only the small header bytes (`< 1 MiB` total) without mapping multi-GB files into
    /// virtual memory.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] on missing index/shards or corrupted safetensors headers.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn open(model_dir: &Path) -> Result<Self> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_paths: Vec<PathBuf> = if index_path.exists() {
            let text = std::fs::read_to_string(&index_path)?;
            let idx: SafetensorsIndex =
                serde_json::from_str(&text).map_err(|e| MetalError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("invalid index JSON: {e}"),
                })?;
            let unique: BTreeSet<String> = idx.weight_map.into_values().collect();
            unique
                .into_iter()
                .map(|name| model_dir.join(name))
                .collect()
        } else {
            let single = model_dir.join("model.safetensors");
            if !single.exists() {
                return Err(MetalError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("no safetensors files found in {}", model_dir.display()),
                });
            }
            vec![single]
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = HashMap::new();

        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let file = File::open(path)?;
            let mut len_buf = [0_u8; 8];
            file.read_exact_at(&mut len_buf, 0)?;
            let header_len = usize::try_from(u64::from_le_bytes(len_buf)).map_err(|_| {
                MetalError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("corrupt header length in {}", path.display()),
                }
            })?;
            if header_len == 0 || header_len > 64 * 1024 * 1024 {
                return Err(MetalError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("invalid header length {header_len} in {}", path.display()),
                });
            }
            let mut header_bytes = vec![0_u8; header_len];
            file.read_exact_at(&mut header_bytes, 8)?;
            let parsed: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
                .map_err(|e| MetalError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("failed to parse header JSON of {}: {e}", path.display()),
                })?;
            let data_base = 8 + header_len;
            for (name, val) in parsed {
                if name == "__metadata__" {
                    continue;
                }
                let entry: RawTensorHeader =
                    serde_json::from_value(val).map_err(|e| MetalError::InvalidArgs {
                        kernel: "SafetensorsRepo::open",
                        reason: format!("invalid tensor header `{name}`: {e}"),
                    })?;
                let [start, end] = entry.data_offsets;
                if end < start {
                    return Err(MetalError::InvalidArgs {
                        kernel: "SafetensorsRepo::open",
                        reason: format!("negative span for tensor `{name}`"),
                    });
                }
                tensors.insert(
                    name,
                    ShardTensorMeta {
                        shard_idx,
                        dtype: entry.dtype,
                        shape: entry.shape,
                        file_offset: data_base + start,
                        len_bytes: end - start,
                    },
                );
            }
            shards.push(file);
        }

        tracing::info!(
            dir = %model_dir.display(),
            shards = shards.len(),
            tensors = tensors.len(),
            "indexed safetensors checkpoint for direct-pread native Metal 4"
        );
        Ok(Self { shards, tensors })
    }

    /// Returns metadata for tensor `name`, if present.
    #[must_use]
    pub fn meta(&self, name: &str) -> Option<&ShardTensorMeta> {
        self.tensors.get(name)
    }

    /// Reads tensor `name` directly into caller-provided `dst` via `pread` (`read_exact_at`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `name` is missing, `dst.len() != meta.len_bytes`, or I/O fails.
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> Result<&ShardTensorMeta> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "SafetensorsRepo::read_into",
                reason: format!("missing tensor '{name}'"),
            })?;
        if dst.len() != meta.len_bytes {
            return Err(MetalError::InvalidArgs {
                kernel: "SafetensorsRepo::read_into",
                reason: format!(
                    "dst len {} != tensor '{}' len {}",
                    dst.len(),
                    name,
                    meta.len_bytes
                ),
            });
        }
        self.shards[meta.shard_idx].read_exact_at(dst, meta.file_offset as u64)?;
        Ok(meta)
    }

    /// Reads tensor `name` into an owned host `Vec<u8>` (used for small 1D norms/scalars).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `name` is missing or I/O fails.
    pub fn read_vec(&self, name: &str) -> Result<(&ShardTensorMeta, Vec<u8>)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "SafetensorsRepo::read_vec",
                reason: format!("missing tensor '{name}'"),
            })?;
        let mut buf = vec![0_u8; meta.len_bytes];
        self.shards[meta.shard_idx].read_exact_at(&mut buf, meta.file_offset as u64)?;
        Ok((meta, buf))
    }

    /// Loads tensor `name` via direct `pread` into a fresh unified `StorageMode::Shared` GPU
    /// [`MetalBuffer`] (zero intermediate copy, zero `mmap` duplication).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `name` is missing, allocation fails, or I/O fails.
    pub fn load_buffer(
        &self,
        ctx: &MetalContext,
        name: &str,
    ) -> Result<(ShardTensorMeta, MetalBuffer)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "SafetensorsRepo::load_buffer",
                reason: format!("missing tensor '{name}'"),
            })?;
        let mut buf = ctx.alloc_buffer(meta.len_bytes, StorageMode::Shared)?;
        if meta.len_bytes > 0 {
            self.shards[meta.shard_idx]
                .read_exact_at(buf.as_mut_bytes()?, meta.file_offset as u64)?;
        }
        Ok((meta.clone(), buf))
    }

    /// Allocates ONE contiguous GPU [`MetalBuffer`] and reads all `names` directly into their
    /// respective slices in parallel across up to 8 OS threads (zero intermediate copies!).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if any tensor is missing, allocation fails, or I/O fails.
    pub fn load_concat_parallel(
        &self,
        ctx: &MetalContext,
        names: &[String],
    ) -> Result<MetalBuffer> {
        type PreadSpan = (usize, u64, usize, usize);
        let mut spans: Vec<PreadSpan> = Vec::with_capacity(names.len());
        let mut total = 0_usize;
        for name in names {
            let meta = self
                .tensors
                .get(name)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "SafetensorsRepo::load_concat_parallel",
                    reason: format!("missing tensor '{name}'"),
                })?;
            spans.push((
                meta.shard_idx,
                meta.file_offset as u64,
                total,
                meta.len_bytes,
            ));
            total += meta.len_bytes;
        }
        let mut dst = ctx.alloc_buffer(total, StorageMode::Shared)?;
        if total == 0 {
            return Ok(dst);
        }
        let dst_bytes = dst.as_mut_bytes()?;
        let n_threads = 8_usize.min(spans.len().max(1));
        if n_threads <= 1 {
            for &(shard_idx, file_off, dst_off, len) in &spans {
                self.shards[shard_idx]
                    .read_exact_at(&mut dst_bytes[dst_off..dst_off + len], file_off)?;
            }
            return Ok(dst);
        }

        // Partition `spans` and `dst_bytes` into disjoint mutable chunks for lock-free parallel
        // pread.
        let chunk_items = spans.len().div_ceil(n_threads);
        let mut ranges: Vec<(&[PreadSpan], &mut [u8], usize)> = Vec::with_capacity(n_threads);
        let mut rem_slice = dst_bytes;
        let mut base_off = 0_usize;
        for span_chunk in spans.chunks(chunk_items) {
            let chunk_bytes: usize = span_chunk.iter().map(|s| s.3).sum();
            let (head, tail) = rem_slice.split_at_mut(chunk_bytes);
            ranges.push((span_chunk, head, base_off));
            base_off += chunk_bytes;
            rem_slice = tail;
        }

        std::thread::scope(|s| -> Result<()> {
            let mut handles = Vec::with_capacity(ranges.len());
            for (span_chunk, slice, slice_base) in ranges {
                let shards = &self.shards;
                handles.push(s.spawn(move || -> Result<()> {
                    for &(shard_idx, file_off, dst_off, len) in span_chunk {
                        let rel = dst_off - slice_base;
                        shards[shard_idx].read_exact_at(&mut slice[rel..rel + len], file_off)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| {
                    MetalError::Execution("parallel pread worker panicked".to_owned())
                })??;
            }
            Ok(())
        })?;
        Ok(dst)
    }

    /// Streams sharded quantized PLE n-gram tables (`[rows, head_dim]`, e.g. 4-bit `g32`
    /// 12.23 GiB) directly through GPU `requantize_affine_g64` into compact 3-bit `g64` buffers
    /// (~7.64 GiB) shard-by-shard with zero peak-RAM spike (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if any shard is missing, `head_dim` is not a multiple of 64, or
    /// GPU requantization fails.
    pub fn load_concat_ple_requantized_3bit(
        &self,
        ctx: &MetalContext,
        shard_prefixes: &[String],
        head_dim: u32,
        src_bits: u32,
        src_g: u32,
    ) -> Result<(MetalBuffer, MetalBuffer, MetalBuffer)> {
        const NAME: &str = "load_concat_ple_requantized_3bit";
        if !head_dim.is_multiple_of(64) {
            return Err(MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!("head_dim={head_dim} must be a multiple of 64"),
            });
        }
        if src_g == 0 || !head_dim.is_multiple_of(src_g) {
            return Err(MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!("src_g={src_g} must be positive and divide head_dim={head_dim}"),
            });
        }
        let mut total_rows = 0_usize;
        let mut shard_rows = Vec::with_capacity(shard_prefixes.len());
        for pfx in shard_prefixes {
            let meta =
                self.meta(&format!("{pfx}.weight"))
                    .ok_or_else(|| MetalError::InvalidArgs {
                        kernel: NAME,
                        reason: format!("missing tensor '{pfx}.weight'"),
                    })?;
            let rows = *meta.shape.first().unwrap_or(&0);
            shard_rows.push(rows);
            total_rows = total_rows
                .checked_add(rows)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("total PLE row count overflow at shard '{pfx}'"),
                })?;
        }

        let dst_w_row_bytes =
            (head_dim as usize)
                .checked_mul(3)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("dst weight row size overflow for head_dim={head_dim}"),
                })?
                / 8;
        let dst_sb_row_bytes =
            ((head_dim / 64) as usize)
                .checked_mul(2)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("dst scales/biases row size overflow for head_dim={head_dim}"),
                })?;
        let dst_w_bytes =
            total_rows
                .checked_mul(dst_w_row_bytes)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "dst weight buffer size overflow: total_rows={total_rows}, \
                         row_bytes={dst_w_row_bytes}"
                    ),
                })?;
        let dst_sb_bytes =
            total_rows
                .checked_mul(dst_sb_row_bytes)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "dst scales/biases buffer size overflow: total_rows={total_rows}, \
                         row_bytes={dst_sb_row_bytes}"
                    ),
                })?;
        let dst_w = ctx.alloc_buffer(dst_w_bytes, StorageMode::Shared)?;
        let dst_s = ctx.alloc_buffer(dst_sb_bytes, StorageMode::Shared)?;
        let dst_b = ctx.alloc_buffer(dst_sb_bytes, StorageMode::Shared)?;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RequantParams {
            n: u32,
            k: u32,
            src_bits: u32,
            src_g: u32,
            dst_bits: u32,
        }
        let pipe = ctx.pipeline("requantize_affine_g64")?;
        let src_w_row_bytes = (head_dim as usize)
            .checked_mul(src_bits as usize)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "src weight row size overflow: head_dim={head_dim}, src_bits={src_bits}"
                ),
            })?
            / 8;
        let src_groups = head_dim
            .checked_div(src_g)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: NAME,
                reason: format!("invalid src_g={src_g}"),
            })? as usize;
        let src_sb_row_bytes =
            src_groups
                .checked_mul(2)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("src scales/biases row size overflow: groups={src_groups}"),
                })?;

        // Keep each Metal dispatch chunk bounded (<= 2M rows) to stay well within GPU watchdog.
        const MAX_CHUNK_ROWS: usize = 2_000_000;
        let mut dst_row_cursor = 0_usize;

        for (pfx, &rows) in shard_prefixes.iter().zip(shard_rows.iter()) {
            let (_, sw) = self.load_buffer(ctx, &format!("{pfx}.weight"))?;
            let (_, ss) = self.load_buffer(ctx, &format!("{pfx}.scales"))?;
            let (_, sb) = self.load_buffer(ctx, &format!("{pfx}.biases"))?;

            let mut off = 0_usize;
            while off < rows {
                let cnt = (rows - off).min(MAX_CHUNK_ROWS);
                let params = RequantParams {
                    n: u32::try_from(cnt).unwrap_or(u32::MAX),
                    k: head_dim,
                    src_bits,
                    src_g,
                    dst_bits: 3,
                };
                let slice_err = || MetalError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("PLE chunk byte offset overflow at shard '{pfx}'"),
                };
                let src_w_off = off.checked_mul(src_w_row_bytes).ok_or_else(slice_err)?;
                let src_w_len = cnt.checked_mul(src_w_row_bytes).ok_or_else(slice_err)?;
                let src_sb_off = off.checked_mul(src_sb_row_bytes).ok_or_else(slice_err)?;
                let src_sb_len = cnt.checked_mul(src_sb_row_bytes).ok_or_else(slice_err)?;
                let dst_row = dst_row_cursor.checked_add(off).ok_or_else(slice_err)?;
                let dst_w_off = dst_row.checked_mul(dst_w_row_bytes).ok_or_else(slice_err)?;
                let dst_w_len = cnt.checked_mul(dst_w_row_bytes).ok_or_else(slice_err)?;
                let dst_sb_off = dst_row
                    .checked_mul(dst_sb_row_bytes)
                    .ok_or_else(slice_err)?;
                let dst_sb_len = cnt.checked_mul(dst_sb_row_bytes).ok_or_else(slice_err)?;

                let mut batch = ctx.begin_batch()?;
                batch.set_pipeline(&pipe)?;
                batch.set_buffer(0, sw.slice(src_w_off, src_w_len)?)?;
                batch.set_buffer(1, ss.slice(src_sb_off, src_sb_len)?)?;
                batch.set_buffer(2, sb.slice(src_sb_off, src_sb_len)?)?;
                batch.set_buffer(3, dst_w.slice(dst_w_off, dst_w_len)?)?;
                batch.set_buffer(4, dst_s.slice(dst_sb_off, dst_sb_len)?)?;
                batch.set_buffer(5, dst_b.slice(dst_sb_off, dst_sb_len)?)?;
                batch.set_bytes(6, &params)?;
                batch.dispatch_threads((32, (head_dim / 64) as usize, cnt), (32, 1, 1))?;
                batch.commit_and_wait()?;
                off = off.saturating_add(cnt);
            }
            dst_row_cursor = dst_row_cursor.saturating_add(rows);
        }

        Ok((dst_w, dst_s, dst_b))
    }

    /// Loads a 1D tensor as FP32 GPU [`MetalBuffer`] (accepting BF16 or F32 source dtypes).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if missing or unsupported dtype.
    pub fn load_f32_buffer(&self, ctx: &MetalContext, name: &str) -> Result<MetalBuffer> {
        let (meta, raw) = self.read_vec(name)?;
        let out_f32: Vec<f32> = match meta.dtype {
            StDtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect(),
            StDtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            other => {
                return Err(MetalError::InvalidArgs {
                    kernel: "load_f32_buffer",
                    reason: format!("unsupported dtype {other:?} for '{name}'"),
                });
            }
        };
        ctx.buffer_from_slice(&out_f32)
    }

    /// Loads a 1D BF16 RMSNorm weight and optionally folds `1.0 + w` on host (Qwen4's
    /// zero-centered RMSNorm convention), returning a ready-to-bind GPU [`MetalBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if missing or dtype is not BF16/F32.
    pub fn load_bf16_norm_weight(
        &self,
        ctx: &MetalContext,
        name: &str,
        add_one: bool,
    ) -> Result<MetalBuffer> {
        let (meta, raw) = self.read_vec(name)?;
        let out_u16: Vec<u16> = match meta.dtype {
            StDtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| {
                    let v = bf16::from_le_bytes(c).to_f32();
                    let w = if add_one { v + 1.0 } else { v };
                    bf16::from_f32(w).to_bits()
                })
                .collect(),
            StDtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| {
                    let v = f32::from_le_bytes(c);
                    let w = if add_one { v + 1.0 } else { v };
                    bf16::from_f32(w).to_bits()
                })
                .collect(),
            other => {
                return Err(MetalError::InvalidArgs {
                    kernel: "load_bf16_norm_weight",
                    reason: format!("unsupported norm dtype {other:?} for '{name}'"),
                });
            }
        };
        ctx.buffer_from_slice(&out_u16)
    }

    /// Total number of indexed tensors across all shards.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if no tensors were indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Helper returning a slice view over any buffer's raw bytes (used by tests & sanitizers).
    #[must_use]
    pub fn view_of(buf: &MetalBuffer) -> BufferView<'_> {
        buf.view()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use anyhow::Result;
    use half::bf16;
    use mlx_rs::{
        Dtype,
        ops::{
            QuantizationMode, QuantizeOptions, QuantizedMatmulOptions, quantize, quantized_matmul,
        },
        random, transforms,
    };

    use super::{OwnedQuantWeight, SafetensorsRepo};
    use crate::{MetalContext, MetalError, QuantPipelines, StorageMode, encode_qmv_or_qmm};

    #[test]
    fn test_should_reject_zero_group_size_and_overflow_in_slice_rows_view() -> Result<()> {
        let ctx = MetalContext::new()?;
        let make_weight = |out_dim, in_dim, bits, group_size| -> Result<OwnedQuantWeight> {
            Ok(OwnedQuantWeight {
                w_q: ctx.alloc_buffer(64, StorageMode::Shared)?,
                scales: ctx.alloc_buffer(64, StorageMode::Shared)?,
                biases: ctx.alloc_buffer(64, StorageMode::Shared)?,
                out_dim,
                in_dim,
                bits,
                group_size,
            })
        };

        let zero_group = make_weight(16, 64, 4, 0)?;
        assert!(matches!(
            zero_group.slice_rows_view(4),
            Err(MetalError::InvalidArgs {
                kernel: "OwnedQuantWeight::slice_rows_view",
                ..
            })
        ));

        let weight_overflow = make_weight(u32::MAX, u32::MAX, 8, 64)?;
        assert!(matches!(
            weight_overflow.slice_rows_view(u32::MAX),
            Err(MetalError::InvalidArgs {
                kernel: "OwnedQuantWeight::slice_rows_view",
                ..
            })
        ));

        let scale_bias_overflow = make_weight(u32::MAX, u32::MAX, 1, 1)?;
        assert!(matches!(
            scale_bias_overflow.slice_rows_view(u32::MAX),
            Err(MetalError::InvalidArgs {
                kernel: "OwnedQuantWeight::slice_rows_view",
                ..
            })
        ));

        assert!(matches!(
            zero_group.requantize_rows_gpu(&ctx, 4, 4),
            Err(MetalError::InvalidArgs {
                kernel: "requantize_affine_g64",
                ..
            })
        ));
        assert!(matches!(
            zero_group.compact_rows(&ctx, &[0]),
            Err(MetalError::InvalidArgs {
                kernel: "OwnedQuantWeight::compact_rows",
                ..
            })
        ));

        let repo = SafetensorsRepo {
            shards: Vec::new(),
            tensors: HashMap::new(),
        };
        assert!(matches!(
            repo.load_concat_ple_requantized_3bit(&ctx, &[], 128, 4, 0),
            Err(MetalError::InvalidArgs {
                kernel: "load_concat_ple_requantized_3bit",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn test_should_requantize_8bit_to_6bit_4bit_3bit_on_gpu_accurately() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = QuantPipelines::load(&ctx)?;
        let (n, k) = (256_u32, 1024_u32);

        let w_raw = random::normal::<f32>(&[n as i32, k as i32], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let x_mlx = random::normal::<f32>(&[1, k as i32], None, Some(0.25), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let (wq8, sc8, bi8) = quantize(
            &w_raw,
            QuantizeOptions {
                group_size: Some(64),
                bits: Some(8),
                mode: QuantizationMode::Affine,
            },
        )?;
        let bi8 = bi8.ok_or_else(|| anyhow::anyhow!("missing bias"))?;
        let y_ref_mlx = quantized_matmul(
            &x_mlx,
            &wq8,
            &sc8,
            Some(&bi8),
            QuantizedMatmulOptions {
                transpose: true,
                group_size: Some(64),
                bits: Some(8),
                mode: QuantizationMode::Affine,
            },
        )?
        .as_dtype(Dtype::Float32)?;
        transforms::eval([&x_mlx, &wq8, &sc8, &bi8, &y_ref_mlx])?;

        let to_u16 = |a: &mlx_rs::Array| -> Result<Vec<u16>> {
            let f = a.contiguous()?.as_dtype(Dtype::Float32)?;
            transforms::eval([&f])?;
            Ok(f.as_slice::<f32>()
                .iter()
                .map(|&v| bf16::from_f32(v).to_bits())
                .collect())
        };

        let w8 = OwnedQuantWeight {
            w_q: ctx.buffer_from_slice(wq8.contiguous()?.as_slice::<u32>())?,
            scales: ctx.buffer_from_slice(&to_u16(&sc8)?)?,
            biases: ctx.buffer_from_slice(&to_u16(&bi8)?)?,
            out_dim: n,
            in_dim: k,
            bits: 8,
            group_size: 64,
        };
        let x_buf = ctx.buffer_from_slice(&to_u16(&x_mlx)?)?;
        let y_buf = ctx.alloc_buffer((n as usize) * 2, StorageMode::Shared)?;
        let y_ref = y_ref_mlx.as_slice::<f32>();

        for (target_bits, tol) in [(6_u32, 0.15_f32), (4_u32, 0.5_f32), (3_u32, 1.0_f32)] {
            let wt = w8.requantize_gpu(&ctx, target_bits)?;
            let mut batch = ctx.begin_batch()?;
            encode_qmv_or_qmm(
                &mut batch,
                &pipes,
                x_buf.view(),
                wt.as_view(),
                y_buf.view(),
                1,
            )?;
            batch.commit_and_wait()?;
            let got = y_buf.to_vec::<u16>()?;
            // Cosine similarity should stay very high (> 0.999 for 6b, > 0.99 for 4b, > 0.97 for
            // 3b).
            let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut max_d = 0.0_f32;
            for (&u, &r) in got.iter().zip(y_ref.iter()) {
                let g = bf16::from_bits(u).to_f32();
                dot += f64::from(g) * f64::from(r);
                na += f64::from(g) * f64::from(g);
                nb += f64::from(r) * f64::from(r);
                max_d = max_d.max((g - r).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let min_cos = match target_bits {
                6 => 0.999,
                4 => 0.99,
                _ => 0.96,
            };
            assert!(
                cos >= min_cos && max_d < tol,
                "requantize {target_bits}b failed: cos={cos:.6}, max_d={max_d:.4}"
            );
        }
        Ok(())
    }
}
