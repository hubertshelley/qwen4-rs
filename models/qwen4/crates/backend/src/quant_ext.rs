//! Qwen4-specific GPU re-quantization extensions on [`tensa_core::QuantWeight`].

use tensa_core::{BackendError, CommandList, DeviceBuffer, Placement, QuantWeight, Result};

use crate::{kernels::Qwen4Kernels, params::RequantParams, qwen4_backend::Qwen4Backend};

const REQUANT: &str = "requantize_affine_g64";

/// GPU affine re-quantization helpers driven by [`Qwen4Kernels`].
pub trait Qwen4QuantExt<B: Qwen4Backend>: Sized {
    /// Re-quantizes `self` on the GPU into `(target_bits, 64)` (`self.bits > target_bits`),
    /// returning a new compact weight.
    ///
    /// # Errors
    ///
    /// Propagates kernel validation, allocation, or execution errors.
    fn requantize(&self, dev: &B, kernels: &Qwen4Kernels<B>, target_bits: u32) -> Result<Self>;

    /// Re-quantizes the leading `max_rows` rows of `self` on the GPU into `(target_bits, 64)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `max_rows == 0 || max_rows > self.out_dim` or the
    /// spec is unsupported, or propagates allocation/execution errors.
    fn requantize_rows(
        &self,
        dev: &B,
        kernels: &Qwen4Kernels<B>,
        target_bits: u32,
        max_rows: u32,
    ) -> Result<Self>;

    /// Re-quantizes every weight in `weights` whose bit width exceeds `target_bits` inside one
    /// concurrent command list, replacing each in place. Returns how many were replaced.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] for an unsupported `target_bits`, or propagates
    /// allocation/execution errors.
    fn compress_batch_in_place(
        dev: &B,
        kernels: &Qwen4Kernels<B>,
        weights: &mut [&mut Self],
        target_bits: u32,
    ) -> Result<usize>;
}

impl<B: Qwen4Backend> Qwen4QuantExt<B> for QuantWeight<B> {
    fn requantize(&self, dev: &B, kernels: &Qwen4Kernels<B>, target_bits: u32) -> Result<Self> {
        self.requantize_rows(dev, kernels, target_bits, self.out_dim)
    }

    fn requantize_rows(
        &self,
        dev: &B,
        kernels: &Qwen4Kernels<B>,
        target_bits: u32,
        max_rows: u32,
    ) -> Result<Self> {
        if max_rows == 0 || max_rows > self.out_dim {
            return Err(BackendError::InvalidArgs {
                kernel: REQUANT,
                reason: format!(
                    "max_rows={max_rows} out of bounds for out_dim={}",
                    self.out_dim
                ),
            });
        }
        if !matches!(target_bits, 3 | 4 | 6) {
            return Err(BackendError::InvalidArgs {
                kernel: REQUANT,
                reason: format!("unsupported target_bits={target_bits} (expected 3, 4, or 6)"),
            });
        }
        if !self.in_dim.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: REQUANT,
                reason: format!("in_dim={} must be a multiple of 64", self.in_dim),
            });
        }
        let mut batch = dev.begin_batch()?;
        let out = encode_requantize(self, dev, kernels, &mut batch, target_bits, max_rows)?;
        batch.commit_and_wait()?;
        Ok(out)
    }

    fn compress_batch_in_place(
        dev: &B,
        kernels: &Qwen4Kernels<B>,
        weights: &mut [&mut Self],
        target_bits: u32,
    ) -> Result<usize> {
        if !matches!(target_bits, 3 | 4 | 6) {
            return Err(BackendError::InvalidArgs {
                kernel: REQUANT,
                reason: format!("unsupported target_bits={target_bits}"),
            });
        }
        let mut batch = dev.begin_concurrent_batch(false)?;
        let mut staged: Vec<(usize, Self)> = Vec::new();
        for (idx, w) in weights.iter().enumerate() {
            if w.bits <= target_bits || !w.in_dim.is_multiple_of(64) {
                continue;
            }
            staged.push((
                idx,
                encode_requantize(w, dev, kernels, &mut batch, target_bits, w.out_dim)?,
            ));
        }
        if staged.is_empty() {
            return Ok(0);
        }
        batch.commit_and_wait()?;
        let count = staged.len();
        for (idx, new_w) in staged {
            if let Some(slot) = weights.get_mut(idx) {
                **slot = new_w;
            }
        }
        Ok(count)
    }
}

fn encode_requantize<B: Qwen4Backend>(
    src: &QuantWeight<B>,
    dev: &B,
    kernels: &Qwen4Kernels<B>,
    batch: &mut B::Batch,
    target_bits: u32,
    rows: u32,
) -> Result<QuantWeight<B>> {
    if src.group_size == 0 {
        return Err(BackendError::InvalidArgs {
            kernel: REQUANT,
            reason: "source group_size must be positive".to_owned(),
        });
    }
    let dst_w_bytes = (rows as usize)
        .checked_mul(src.in_dim as usize)
        .and_then(|v| v.checked_mul(target_bits as usize))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: REQUANT,
            reason: format!(
                "weight byte size overflow: rows={rows}, in_dim={}, target_bits={target_bits}",
                src.in_dim
            ),
        })?
        / 8;
    let dst_sb_bytes = (rows as usize)
        .checked_mul((src.in_dim / 64) as usize)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: REQUANT,
            reason: format!(
                "scales/biases byte size overflow: rows={rows}, in_dim={}",
                src.in_dim
            ),
        })?;
    let dst: QuantWeight<B> = QuantWeight {
        w_q: dev.alloc_buffer(dst_w_bytes, Placement::Device)?,
        scales: dev.alloc_buffer(dst_sb_bytes, Placement::Device)?,
        biases: dev.alloc_buffer(dst_sb_bytes, Placement::Device)?,
        out_dim: rows,
        in_dim: src.in_dim,
        bits: target_bits,
        group_size: 64,
    };
    kernels.requantize_affine_g64(
        batch,
        src.w_q.view(),
        src.scales.view(),
        src.biases.view(),
        dst.w_q.view(),
        dst.scales.view(),
        dst.biases.view(),
        RequantParams {
            n: rows,
            k: src.in_dim,
            src_bits: src.bits,
            src_g: src.group_size,
            dst_bits: target_bits,
        },
    )?;
    Ok(dst)
}
