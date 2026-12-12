//! Shared test helpers bridging the `qwen4-rs-reference` CPU oracle to Metal buffers.

use anyhow::Result;
use qwen4_rs_backend::{Backend, DeviceBuffer, QuantWeight};
use qwen4_rs_reference::AffineQuant;

use crate::{MetalBuffer, MetalContext};

/// Uploads bf16-representable f32 values as a bf16 GPU buffer.
pub(crate) fn bf16_buffer(ctx: &MetalContext, values: &[f32]) -> Result<MetalBuffer> {
    Ok(ctx.buffer_from_slice(&qwen4_rs_reference::bf16::to_bits(values))?)
}

/// Reads a bf16 GPU buffer back as f32.
pub(crate) fn read_bf16(buf: &MetalBuffer) -> Result<Vec<f32>> {
    Ok(qwen4_rs_reference::bf16::from_bits(&buf.to_vec::<u16>()?))
}

/// Uploads an MLX-packed affine quantized matrix as a [`QuantWeight`].
pub(crate) fn upload_quant(
    ctx: &MetalContext,
    q: &AffineQuant,
) -> Result<QuantWeight<MetalContext>> {
    Ok(QuantWeight {
        w_q: ctx.buffer_from_slice(q.packed())?,
        scales: ctx.buffer_from_slice(q.scales_bits())?,
        biases: ctx.buffer_from_slice(q.biases_bits())?,
        out_dim: u32::try_from(q.rows())?,
        in_dim: u32::try_from(q.cols())?,
        bits: q.bits(),
        group_size: q.group_size(),
    })
}
