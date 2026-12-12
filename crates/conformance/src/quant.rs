//! Quantized matmul conformance: every bit width, group size, and `M` regime against the CPU
//! oracle.

use anyhow::Result;
use qwen4_rs_backend::{Backend, CommandList, DeviceBuffer, Placement, Qwen4Kernels};
use qwen4_rs_reference::{AffineQuant, Rng, bf16, ops};

use crate::support;

/// Conformance check
/// `should_match_reference_quantized_matmul_across_all_bits_groups_and_m_regimes`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_reference_quantized_matmul_across_all_bits_groups_and_m_regimes<B: Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let mut rng = Rng::new(0x5155_414e);

    // Cover every Qwen4 bit-width {8, 6, 4, 3}, group_size {64, 128}, and all 3 kernel
    // regimes: S=1 (qmv_affine), S=3 (qmm_small_m), and S=48 (qmm_tiled).
    let cases = [
        (8_u32, 64_u32, 1_u32, 512_u32, 2048_u32),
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
        let (mu, nu, ku) = (m as usize, n as usize, k as usize);
        let x = rng.normal(mu * ku, 0.25);
        let q = AffineQuant::quantize(&rng.normal(nu * ku, 0.1), nu, ku, bits, group_size)?;
        let y_ref = ops::quantized_matmul_nt(&x, mu, &q)?;

        let w = support::upload_quant(ctx, &q)?;
        let x_buf = support::bf16_buffer(ctx, &x)?;
        let y_buf = ctx.alloc_buffer(mu * nu * 2, Placement::Host)?;

        let mut batch = ctx.begin_batch()?;
        pipes.qmv_or_qmm(&mut batch, x_buf.view(), w.as_view(), y_buf.view(), m)?;
        batch.commit_and_wait()?;

        let max_diff = bf16::max_abs_diff(&y_buf.to_vec::<u16>()?, &y_ref);
        assert!(
            max_diff < 5e-2,
            "parity mismatch bits={bits} g={group_size} M={m} N={n} K={k}: max_abs_diff={max_diff}"
        );
    }
    Ok(())
}
