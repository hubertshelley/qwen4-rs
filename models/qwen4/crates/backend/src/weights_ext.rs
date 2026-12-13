//! Qwen4-specific streaming PLE re-quantization extension on [`tensa_core::SafetensorsRepo`].

use tensa_core::{BackendError, CommandList, DeviceBuffer, Placement, Result, SafetensorsRepo};

use crate::{kernels::Qwen4Kernels, params::RequantParams, qwen4_backend::Qwen4Backend};

/// Qwen4-specific sharded checkpoint loading helpers.
pub trait Qwen4WeightsExt {
    /// Streams sharded quantized PLE n-gram tables directly through GPU `requantize_affine_g64`
    /// into compact 3-bit `g64` buffers shard-by-shard with zero peak-RAM spike (`clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any shard is missing, `head_dim` is not a multiple of 64, or
    /// GPU requantization fails.
    fn load_concat_ple_requantized_3bit<B: Qwen4Backend>(
        &self,
        dev: &B,
        kernels: &Qwen4Kernels<B>,
        shard_prefixes: &[String],
        head_dim: u32,
        src_bits: u32,
        src_g: u32,
    ) -> Result<(B::Buffer, B::Buffer, B::Buffer)>;
}

impl Qwen4WeightsExt for SafetensorsRepo {
    fn load_concat_ple_requantized_3bit<B: Qwen4Backend>(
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
}
