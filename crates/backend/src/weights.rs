//! Direct-`pread` safetensors checkpoint loader (`clade:DES-398` Phase M0, backend-neutral per
//! `clade:DES-439` §4.4).
//!
//! - Parses only the lightweight JSON headers of multi-shard HuggingFace checkpoints (no full-file
//!   `mmap` virtual memory bloat) and reads each tensor via `FileExt::read_exact_at` (`pread`)
//!   directly into a [`Placement::Host`] buffer of any [`Backend`].
//! - Provides parallel multi-shard `pread` helpers for large sharded tables (e.g. 15 GB PLE) and
//!   streaming GPU re-quantization of PLE tables through [`Qwen4Kernels::requantize_affine_g64`].

use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use half::bf16;
use safetensors::Dtype as StDtype;
use serde::Deserialize;

use crate::{
    device::{Backend, CommandList, DeviceBuffer, Placement},
    error::{BackendError, Result},
    kernels::Qwen4Kernels,
    params::RequantParams,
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
    /// Index of the shard file holding this tensor inside the repository.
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
    /// Returns [`BackendError`] on missing index/shards or corrupted safetensors headers.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn open(model_dir: &Path) -> Result<Self> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_paths: Vec<PathBuf> = if index_path.exists() {
            let text = std::fs::read_to_string(&index_path)?;
            let idx: SafetensorsIndex =
                serde_json::from_str(&text).map_err(|e| BackendError::InvalidArgs {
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
                return Err(BackendError::InvalidArgs {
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
                BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("corrupt header length in {}", path.display()),
                }
            })?;
            if header_len == 0 || header_len > 64 * 1024 * 1024 {
                return Err(BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("invalid header length {header_len} in {}", path.display()),
                });
            }
            let mut header_bytes = vec![0_u8; header_len];
            file.read_exact_at(&mut header_bytes, 8)?;
            let parsed: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
                .map_err(|e| BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("failed to parse header JSON of {}: {e}", path.display()),
                })?;
            let data_base = 8 + header_len;
            for (name, val) in parsed {
                if name == "__metadata__" {
                    continue;
                }
                let entry: RawTensorHeader =
                    serde_json::from_value(val).map_err(|e| BackendError::InvalidArgs {
                        kernel: "SafetensorsRepo::open",
                        reason: format!("invalid tensor header `{name}`: {e}"),
                    })?;
                let [start, end] = entry.data_offsets;
                if end < start {
                    return Err(BackendError::InvalidArgs {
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
            "indexed safetensors checkpoint for direct-pread device upload"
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
    /// Returns [`BackendError`] if `name` is missing, `dst.len() != meta.len_bytes`, or I/O fails.
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> Result<&ShardTensorMeta> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::read_into",
                reason: format!("missing tensor '{name}'"),
            })?;
        if dst.len() != meta.len_bytes {
            return Err(BackendError::InvalidArgs {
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
    /// Returns [`BackendError`] if `name` is missing or I/O fails.
    pub fn read_vec(&self, name: &str) -> Result<(&ShardTensorMeta, Vec<u8>)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::read_vec",
                reason: format!("missing tensor '{name}'"),
            })?;
        let mut buf = vec![0_u8; meta.len_bytes];
        self.shards[meta.shard_idx].read_exact_at(&mut buf, meta.file_offset as u64)?;
        Ok((meta, buf))
    }

    /// Loads tensor `name` via direct `pread` into a fresh [`Placement::Host`] device buffer (zero
    /// intermediate copy, zero `mmap` duplication).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `name` is missing, allocation fails, or I/O fails.
    pub fn load_buffer<B: Backend>(
        &self,
        dev: &B,
        name: &str,
    ) -> Result<(ShardTensorMeta, B::Buffer)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::load_buffer",
                reason: format!("missing tensor '{name}'"),
            })?;
        let mut buf = dev.alloc_buffer(meta.len_bytes, Placement::Host)?;
        if meta.len_bytes > 0 {
            self.shards[meta.shard_idx]
                .read_exact_at(buf.as_mut_bytes()?, meta.file_offset as u64)?;
        }
        Ok((meta.clone(), buf))
    }

    /// Allocates ONE contiguous host-visible device buffer and reads all `names` directly into
    /// their respective slices in parallel across up to 8 OS threads (zero intermediate copies!).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any tensor is missing, allocation fails, or I/O fails.
    pub fn load_concat_parallel<B: Backend>(&self, dev: &B, names: &[String]) -> Result<B::Buffer> {
        type PreadSpan = (usize, u64, usize, usize);
        let mut spans: Vec<PreadSpan> = Vec::with_capacity(names.len());
        let mut total = 0_usize;
        for name in names {
            let meta = self
                .tensors
                .get(name)
                .ok_or_else(|| BackendError::InvalidArgs {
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
        let mut dst = dev.alloc_buffer(total, Placement::Host)?;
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
                    BackendError::Execution("parallel pread worker panicked".to_owned())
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
    /// Returns [`BackendError`] if any shard is missing, `head_dim` is not a multiple of 64, or
    /// GPU requantization fails.
    pub fn load_concat_ple_requantized_3bit<B: Backend>(
        &self,
        dev: &B,
        kernels: &Qwen4Kernels<B>,
        shard_prefixes: &[String],
        head_dim: u32,
        src_bits: u32,
        src_g: u32,
    ) -> Result<(B::Buffer, B::Buffer, B::Buffer)> {
        const NAME: &str = "load_concat_ple_requantized_3bit";
        if !head_dim.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!("head_dim={head_dim} must be a multiple of 64"),
            });
        }
        if src_g == 0 || !head_dim.is_multiple_of(src_g) {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!("src_g={src_g} must be positive and divide head_dim={head_dim}"),
            });
        }
        let mut total_rows = 0_usize;
        let mut shard_rows = Vec::with_capacity(shard_prefixes.len());
        for pfx in shard_prefixes {
            let meta =
                self.meta(&format!("{pfx}.weight"))
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: NAME,
                        reason: format!("missing tensor '{pfx}.weight'"),
                    })?;
            let rows = *meta.shape.first().unwrap_or(&0);
            shard_rows.push(rows);
            total_rows = total_rows
                .checked_add(rows)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("total PLE row count overflow at shard '{pfx}'"),
                })?;
        }

        let dst_w_row_bytes =
            (head_dim as usize)
                .checked_mul(3)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("dst weight row size overflow for head_dim={head_dim}"),
                })?
                / 8;
        let dst_sb_row_bytes =
            ((head_dim / 64) as usize)
                .checked_mul(2)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("dst scales/biases row size overflow for head_dim={head_dim}"),
                })?;
        let dst_w_bytes =
            total_rows
                .checked_mul(dst_w_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "dst weight buffer size overflow: total_rows={total_rows}, \
                         row_bytes={dst_w_row_bytes}"
                    ),
                })?;
        let dst_sb_bytes =
            total_rows
                .checked_mul(dst_sb_row_bytes)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!(
                        "dst scales/biases buffer size overflow: total_rows={total_rows}, \
                         row_bytes={dst_sb_row_bytes}"
                    ),
                })?;
        let dst_w = dev.alloc_buffer(dst_w_bytes, Placement::Host)?;
        let dst_s = dev.alloc_buffer(dst_sb_bytes, Placement::Host)?;
        let dst_b = dev.alloc_buffer(dst_sb_bytes, Placement::Host)?;

        let src_w_row_bytes = (head_dim as usize)
            .checked_mul(src_bits as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "src weight row size overflow: head_dim={head_dim}, src_bits={src_bits}"
                ),
            })?
            / 8;
        let src_groups = head_dim
            .checked_div(src_g)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!("invalid src_g={src_g}"),
            })? as usize;
        let src_sb_row_bytes =
            src_groups
                .checked_mul(2)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: NAME,
                    reason: format!("src scales/biases row size overflow: groups={src_groups}"),
                })?;

        // Keep each GPU dispatch chunk bounded (<= 2M rows) to stay well within GPU watchdog.
        const MAX_CHUNK_ROWS: usize = 2_000_000;
        let mut dst_row_cursor = 0_usize;

        for (pfx, &rows) in shard_prefixes.iter().zip(shard_rows.iter()) {
            let (_, sw) = self.load_buffer(dev, &format!("{pfx}.weight"))?;
            let (_, ss) = self.load_buffer(dev, &format!("{pfx}.scales"))?;
            let (_, sb) = self.load_buffer(dev, &format!("{pfx}.biases"))?;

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
                let slice_err = || BackendError::InvalidArgs {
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

                let mut batch = dev.begin_batch()?;
                kernels.requantize_affine_g64(
                    &mut batch,
                    sw.slice(src_w_off, src_w_len)?,
                    ss.slice(src_sb_off, src_sb_len)?,
                    sb.slice(src_sb_off, src_sb_len)?,
                    dst_w.slice(dst_w_off, dst_w_len)?,
                    dst_s.slice(dst_sb_off, dst_sb_len)?,
                    dst_b.slice(dst_sb_off, dst_sb_len)?,
                    params,
                )?;
                batch.commit_and_wait()?;
                off = off.saturating_add(cnt);
            }
            dst_row_cursor = dst_row_cursor.saturating_add(rows);
        }

        Ok((dst_w, dst_s, dst_b))
    }

    /// Loads a 1D tensor as an FP32 device buffer (accepting BF16 or F32 source dtypes).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if missing or unsupported dtype.
    pub fn load_f32_buffer<B: Backend>(&self, dev: &B, name: &str) -> Result<B::Buffer> {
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
                return Err(BackendError::InvalidArgs {
                    kernel: "load_f32_buffer",
                    reason: format!("unsupported dtype {other:?} for '{name}'"),
                });
            }
        };
        dev.buffer_from_slice(&out_f32)
    }

    /// Loads a 1D BF16 RMSNorm weight and optionally folds `1.0 + w` on host (Qwen4's
    /// zero-centered RMSNorm convention), returning a ready-to-bind device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if missing or dtype is not BF16/F32.
    pub fn load_bf16_norm_weight<B: Backend>(
        &self,
        dev: &B,
        name: &str,
        add_one: bool,
    ) -> Result<B::Buffer> {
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
                return Err(BackendError::InvalidArgs {
                    kernel: "load_bf16_norm_weight",
                    reason: format!("unsupported norm dtype {other:?} for '{name}'"),
                });
            }
        };
        dev.buffer_from_slice(&out_u16)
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
}
