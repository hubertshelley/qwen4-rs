//! Affine quantized linear projection dispatcher (`clade:DES-398` Phase M0):
//! - `M == 1`: [`encode_qmv_or_qmm`] dispatches high-bandwidth `qmv_affine_{3,4,6,8}b`
//! - `2 <= M <= 8`: dispatches weight-reusing `qmm_small_m_{3,4,6,8}b`
//! - `M >= 16`: dispatches Apple M5 Metal 4 NAX `qmm_nax_{3,4,6,8}b` (`mpp::tensor_ops::matmul2d`)

use crate::{
    buffer::BufferView,
    context::{ComputePipeline, GpuProfile, MetalContext},
    encoder::CommandBatch,
    error::{MetalError, Result},
};

/// Uniform parameter block shared with `shaders/qmv_affine.metal` (`QuantParams`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QuantParams {
    m: u32,
    n: u32,
    k: u32,
    g: u32,
}

/// Pre-cached Metal 4 compute pipelines for all affine quantized matmul regimes (`3/4/6/8-bit`).
#[derive(Debug)]
pub struct QuantPipelines {
    qmv: [ComputePipeline; 4],
    qmv_narrow: [ComputePipeline; 4],
    qmm_m2: [ComputePipeline; 4],
    qmm_m3: [ComputePipeline; 4],
    qmm_m4: [ComputePipeline; 4],
    small_m: [ComputePipeline; 4],
    nax: [ComputePipeline; 4],
    gpu_profile: GpuProfile,
}

impl QuantPipelines {
    /// Pre-loads all affine quantized compute pipelines from the embedded AOT Metal 4 library.
    ///
    /// # Errors
    ///
    /// Propagates [`MetalError::Pipeline`] if any kernel is absent.
    pub fn load(ctx: &MetalContext) -> Result<Self> {
        let load4 = |prefix: &str| -> Result<[ComputePipeline; 4]> {
            Ok([
                ctx.pipeline(&format!("{prefix}_8b"))?,
                ctx.pipeline(&format!("{prefix}_6b"))?,
                ctx.pipeline(&format!("{prefix}_4b"))?,
                ctx.pipeline(&format!("{prefix}_3b"))?,
            ])
        };
        Ok(Self {
            qmv: load4("qmv_affine")?,
            qmv_narrow: load4("qmv_narrow")?,
            qmm_m2: load4("qmm_m2")?,
            qmm_m3: load4("qmm_m3")?,
            qmm_m4: load4("qmm_m4")?,
            small_m: load4("qmm_small_m")?,
            nax: load4("qmm_nax")?,
            gpu_profile: ctx.gpu_profile(),
        })
    }

    fn bits_slot(bits: u32) -> Result<usize> {
        match bits {
            8 => Ok(0),
            6 => Ok(1),
            4 => Ok(2),
            3 => Ok(3),
            _ => Err(MetalError::InvalidArgs {
                kernel: "QuantPipelines",
                reason: format!("unsupported quantization bit-width {bits}"),
            }),
        }
    }
}

/// Borrowed affine-quantized linear projection weight views matching MLX bit-packing.
#[derive(Debug, Clone, Copy)]
pub struct QuantWeightView<'a> {
    /// Packed `u32` quantized weights `[out_dim, in_dim * bits / 32]`.
    pub w_q: BufferView<'a>,
    /// Per-group BF16 scales `[out_dim, in_dim / group_size]`.
    pub scales: BufferView<'a>,
    /// Per-group BF16 biases `[out_dim, in_dim / group_size]`.
    pub biases: BufferView<'a>,
    /// Output features `N`.
    pub out_dim: u32,
    /// Input features `K` (must be a multiple of `group_size` and 8).
    pub in_dim: u32,
    /// Bit width (`3`, `4`, `6`, or `8`).
    pub bits: u32,
    /// Group size (`64` or `128`).
    pub group_size: u32,
}

/// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` into `batch`, selecting the optimal Metal 4
/// kernel for `m`:
/// - `m == 1` -> `qmv_affine` (`NR=4` rows/simdgroup, 16 rows/TG)
/// - `2 <= m <= 8` -> `qmm_small_m` (`NR=2` rows/simdgroup reading weights once across all `M`
///   rows)
/// - `m >= 9` -> `qmm_nax` (`32x64` tile using Apple M5 hardware NAX `mpp::tensor_ops::matmul2d`)
///
/// # Errors
///
/// Returns [`MetalError::InvalidArgs`] on mismatched buffer sizes or unsupported
/// `bits`/`group_size`.
pub fn encode_qmv_or_qmm(
    batch: &mut CommandBatch,
    pipelines: &QuantPipelines,
    x: BufferView<'_>,
    w: QuantWeightView<'_>,
    y: BufferView<'_>,
    m: u32,
) -> Result<()> {
    const NAME: &str = "encode_qmv_or_qmm";
    if m == 0
        || w.out_dim == 0
        || w.in_dim == 0
        || w.group_size == 0
        || !matches!(w.group_size, 64 | 128)
        || !w.in_dim.is_multiple_of(w.group_size)
        || !matches!(w.bits, 3 | 4 | 6 | 8)
    {
        return Err(MetalError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid dims/spec: M={m}, N={}, K={}, bits={}, G={}",
                w.out_dim, w.in_dim, w.bits, w.group_size
            ),
        });
    }

    let overflow_err = || MetalError::InvalidArgs {
        kernel: NAME,
        reason: format!(
            "buffer size overflow: M={m}, N={}, K={}, bits={}, G={}",
            w.out_dim, w.in_dim, w.bits, w.group_size
        ),
    };
    let x_need = (m as usize)
        .checked_mul(w.in_dim as usize)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow_err)?;
    let y_need = (m as usize)
        .checked_mul(w.out_dim as usize)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow_err)?;
    let w_need = (w.out_dim as usize)
        .checked_mul(w.in_dim as usize)
        .and_then(|v| v.checked_mul(w.bits as usize))
        .ok_or_else(overflow_err)?
        / 8;
    let groups = w
        .in_dim
        .checked_div(w.group_size)
        .ok_or_else(overflow_err)? as usize;
    let sb_need = (w.out_dim as usize)
        .checked_mul(groups)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow_err)?;
    if x.len_bytes() < x_need
        || y.len_bytes() < y_need
        || w.w_q.len_bytes() < w_need
        || w.scales.len_bytes() < sb_need
        || w.biases.len_bytes() < sb_need
    {
        return Err(MetalError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "buffer too small: x={} (need {x_need}), y={} (need {y_need}), w={} (need \
                 {w_need}), s={} (need {sb_need}), b={} (need {sb_need})",
                x.len_bytes(),
                y.len_bytes(),
                w.w_q.len_bytes(),
                w.scales.len_bytes(),
                w.biases.len_bytes()
            ),
        });
    }

    let params = QuantParams {
        m,
        n: w.out_dim,
        k: w.in_dim,
        g: w.group_size,
    };

    let slot = QuantPipelines::bits_slot(w.bits)?;
    if m == 1 {
        // Select `qmv_narrow` (`NR = 1`) vs `qmv_affine` (`NR = 4`) based on detected GPU die
        // width: Pro/base dies (10–20 cores) use `NR=1` on narrow-N/deep-K shapes (`N<=512,
        // K>=4096`), while wide Max/Ultra dies (32–80 cores, e.g. M1/M2 Ultra) widen `NR=1` up to
        // `N<=2048` so 4x more threadgroups keep every GPU core saturated and hide memory/ALU
        // latency.
        let use_narrow = pipelines
            .gpu_profile
            .should_use_narrow_qmv(w.out_dim, w.in_dim);
        let (pipe, nr) = if use_narrow {
            (&pipelines.qmv_narrow[slot], 1_usize)
        } else {
            (&pipelines.qmv[slot], 4_usize)
        };
        batch.set_pipeline(pipe)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, &params)?;
        let num_sgs = (w.out_dim as usize).div_ceil(nr);
        let grid_y = num_sgs
            .div_ceil(4)
            .checked_mul(4)
            .ok_or_else(overflow_err)?;
        batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))?;
    } else if m <= 8 {
        let (pipe, nr) = match m {
            2 => (&pipelines.qmm_m2[slot], 4_usize),
            3 => (&pipelines.qmm_m3[slot], 4_usize),
            4 => (&pipelines.qmm_m4[slot], 2_usize),
            _ => (&pipelines.small_m[slot], 2_usize),
        };
        batch.set_pipeline(pipe)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, &params)?;
        let num_sgs = (w.out_dim as usize).div_ceil(nr);
        let grid_y = num_sgs
            .div_ceil(4)
            .checked_mul(4)
            .ok_or_else(overflow_err)?;
        batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))?;
    } else {
        let pipe = &pipelines.nax[slot];
        batch.set_pipeline(pipe)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, &params)?;
        let tg_x = (w.out_dim as usize).div_ceil(64);
        let tg_y = (m as usize).div_ceil(64);
        batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use half::bf16;
    use mlx_rs::{
        Dtype,
        ops::{
            QuantizationMode, QuantizeOptions, QuantizedMatmulOptions, quantize, quantized_matmul,
        },
        random, transforms,
    };

    use super::{QuantPipelines, QuantWeightView, encode_qmv_or_qmm};
    use crate::{MetalContext, StorageMode};

    fn array_to_u16_vec(arr: &mlx_rs::Array) -> Result<Vec<u16>> {
        let contig = arr.contiguous()?;
        transforms::eval([&contig])?;
        // View bf16 raw bits by casting via `view` or reading f32 -> bf16.
        let f32_arr = contig.as_dtype(Dtype::Float32)?;
        transforms::eval([&f32_arr])?;
        let vals = f32_arr.as_slice::<f32>();
        Ok(vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect())
    }

    fn array_to_u32_vec(arr: &mlx_rs::Array) -> Result<Vec<u32>> {
        let contig = arr.contiguous()?;
        transforms::eval([&contig])?;
        Ok(contig.as_slice::<u32>().to_vec())
    }

    #[test]
    fn test_should_match_mlx_quantized_matmul_across_all_bits_groups_and_m_regimes() -> Result<()> {
        let ctx = MetalContext::new()?;
        let pipes = QuantPipelines::load(&ctx)?;

        // Cover every Qwen4 bit-width {8, 6, 4, 3}, group_size {64, 128}, and all 3 kernel
        // regimes: S=1 (qmv_affine), S=3 (qmm_small_m), and S=48 (qmm_nax M5 tensor_ops).
        let cases = [
            (8_i32, 64_i32, 1_u32, 512_u32, 2048_u32),
            (6, 64, 1, 512, 2048),
            (4, 64, 1, 512, 2048),
            (3, 64, 1, 512, 2048),
            (8, 128, 1, 256, 2048),
            (8, 64, 3, 512, 2048),
            (6, 64, 3, 512, 2048),
            (4, 64, 3, 512, 2048),
            (3, 64, 3, 512, 2048),
            (8, 64, 48, 320, 1024),
            (6, 64, 48, 320, 1024),
            (4, 64, 48, 320, 1024),
            (3, 64, 48, 320, 1024),
            (8, 128, 37, 260, 512), // non-multiple M and N bounds check!
        ];

        for (bits, group_size, m, n, k) in cases {
            let x_mlx = random::normal::<f32>(&[m as i32, k as i32], None, Some(0.25), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let w_raw = random::normal::<f32>(&[n as i32, k as i32], None, Some(0.1), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let qopts = QuantizeOptions {
                group_size: Some(group_size),
                bits: Some(bits),
                mode: QuantizationMode::Affine,
            };
            let (wq_mlx, sc_mlx, bi_mlx) = quantize(&w_raw, qopts)?;
            let bi_mlx = bi_mlx.ok_or_else(|| anyhow::anyhow!("missing affine biases"))?;

            let qmm_opts = QuantizedMatmulOptions {
                transpose: true,
                group_size: Some(group_size),
                bits: Some(bits),
                mode: QuantizationMode::Affine,
            };
            let y_ref_mlx = quantized_matmul(&x_mlx, &wq_mlx, &sc_mlx, Some(&bi_mlx), qmm_opts)?
                .as_dtype(Dtype::Float32)?;
            transforms::eval([&y_ref_mlx])?;
            let y_ref = y_ref_mlx.as_slice::<f32>();

            let x_buf = ctx.buffer_from_slice(&array_to_u16_vec(&x_mlx)?)?;
            let wq_buf = ctx.buffer_from_slice(&array_to_u32_vec(&wq_mlx)?)?;
            let sc_buf = ctx.buffer_from_slice(&array_to_u16_vec(&sc_mlx)?)?;
            let bi_buf = ctx.buffer_from_slice(&array_to_u16_vec(&bi_mlx)?)?;
            let y_buf = ctx.alloc_buffer((m as usize) * (n as usize) * 2, StorageMode::Shared)?;

            let mut batch = ctx.begin_batch()?;
            encode_qmv_or_qmm(
                &mut batch,
                &pipes,
                x_buf.view(),
                QuantWeightView {
                    w_q: wq_buf.view(),
                    scales: sc_buf.view(),
                    biases: bi_buf.view(),
                    out_dim: n,
                    in_dim: k,
                    bits: bits as u32,
                    group_size: group_size as u32,
                },
                y_buf.view(),
                m,
            )?;
            batch.commit_and_wait()?;

            let y_got_bits = y_buf.to_vec::<u16>()?;
            assert_eq!(y_got_bits.len(), y_ref.len());
            let mut max_diff = 0.0_f32;
            for (&bits_u16, &ref_v) in y_got_bits.iter().zip(y_ref.iter()) {
                let got_v = bf16::from_bits(bits_u16).to_f32();
                let d = (got_v - ref_v).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            assert!(
                max_diff < 5e-2,
                "parity mismatch bits={bits} g={group_size} M={m} N={n} K={k}: \
                 max_abs_diff={max_diff}"
            );
        }
        Ok(())
    }
}
