//! Numerical parity tests for M1 HC FP32/Marlin fusion and parallel DAG branching
//! (`clade:RFC-129` M1).

use half::bf16;
use qwen4_rs_backend::{
    CommandList, DeviceBuffer, HcNormParams, Placement, Qwen4Backend, Qwen4Kernels,
};

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    (bits - 0.5) * 2.0
}

fn make_bf16(len: usize, seed: &mut u64, scale: f32) -> Vec<bf16> {
    (0..len)
        .map(|_| bf16::from_f32(lcg_f32(seed) * scale))
        .collect()
}

#[cfg(feature = "cuda")]
fn max_abs_diff(a: &[bf16], b: &[bf16]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
        .fold(0.0_f32, f32::max)
}

fn run_parallel_branch_smoke<B: Qwen4Backend>(ctx: B) -> Result<(), Box<dyn std::error::Error>> {
    let pipes = Qwen4Kernels::load(&ctx)?;
    let s = 2_u32;
    let hc = 4_u32;
    let d = 256_u32;
    let mut seed = 0xfeed_face_1234_5678_u64;
    let h_host = make_bf16((s * hc * d) as usize, &mut seed, 0.5);
    let w_host = make_bf16((hc * d) as usize, &mut seed, 1.0);
    let h_buf = ctx.buffer_from_slice(&h_host)?;
    let w_buf = ctx.buffer_from_slice(&w_host)?;
    let out_a = ctx.alloc_zeroed_buffer(h_host.len() * 2, Placement::Host)?;
    let out_b = ctx.alloc_zeroed_buffer(h_host.len() * 2, Placement::Host)?;
    let p = HcNormParams {
        s,
        hc,
        d,
        eps: 1e-6,
    };

    // Execute 3 times so CUDA Graph captures and replays the dual-branch DAG.
    for _ in 0..3 {
        let mut batch = ctx.begin_concurrent_batch(false)?;
        batch.parallel_branch_begin()?;
        pipes.hc_norm(&mut batch, h_buf.view(), w_buf.view(), out_a.view(), p)?;
        batch.barrier()?;
        batch.parallel_branch_next()?;
        pipes.hc_norm(&mut batch, h_buf.view(), w_buf.view(), out_b.view(), p)?;
        batch.parallel_branch_join()?;
        batch.commit_and_wait()?;
    }

    let mut a = vec![bf16::ZERO; h_host.len()];
    let mut b = vec![bf16::ZERO; h_host.len()];
    out_a.read_into(&mut a)?;
    out_b.read_into(&mut b)?;
    assert_eq!(a, b, "parallel branch outputs must match exactly");
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_hc_marlin_fusion_cuda() -> Result<(), Box<dyn std::error::Error>> {
    use qwen4_rs_backend::QuantWeight;
    use tensa_core::Backend;
    let ctx = tensa_cuda::CudaContext::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    if !pipes.has_marlin() {
        return Ok(());
    }

    let s = 2_u32;
    let hc = 4_u32;
    let d = 512_u32;
    let k = hc * d;
    let n = 64_u32;
    let g = 64_u32;
    let mut seed = 0x55aa_1234_9988_7766_u64;

    let h_host = make_bf16((s * k) as usize, &mut seed, 0.5);
    let x_f32_host: Vec<f32> = (0..(s * d) as usize)
        .map(|_| lcg_f32(&mut seed) * 0.4)
        .collect();
    let inj_host = make_bf16((s * hc) as usize, &mut seed, 0.8);
    let w_norm_host = make_bf16(k as usize, &mut seed, 1.0);

    let x_f32 = ctx.buffer_from_slice(&x_f32_host)?;
    let inj = ctx.buffer_from_slice(&inj_host)?;
    let w_norm = ctx.buffer_from_slice(&w_norm_host)?;

    for bits in [4_u32, 8_u32] {
        let w_bytes = (n as usize) * (k as usize) * (bits as usize) / 8;
        let sb_len = (n as usize) * ((k / g) as usize);
        let w_raw_host: Vec<u8> = (0..w_bytes)
            .map(|i| ((i.wrapping_mul(131) ^ 0x5a) & 0xff) as u8)
            .collect();
        let s_raw_host = make_bf16(sb_len, &mut seed, 0.05);
        let b_raw_host = make_bf16(sb_len, &mut seed, 0.02);

        let qw = QuantWeight {
            w_q: ctx.buffer_from_slice(&w_raw_host)?,
            scales: ctx.buffer_from_slice(&s_raw_host)?,
            biases: ctx.buffer_from_slice(&b_raw_host)?,
            out_dim: n,
            in_dim: k,
            group_size: g,
            bits,
        };
        let mut repack_b = ctx.begin_batch()?;
        let marlin = pipes.marlin_repack_linear(&ctx, &mut repack_b, &qw)?;
        repack_b.commit_and_wait()?;

        // Reference: `hc_inject_and_norm_f32` + `qmm_marlin`
        let h_ref = ctx.buffer_from_slice(&h_host)?;
        let normed_ref = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
        let down_ref = ctx.alloc_zeroed_buffer((s * n) as usize * 2, Placement::Host)?;

        // Fused: `hc_inject_norm_down_marlin` (`inject_mode = 2` for FP32 prev_x)
        let h_in = ctx.buffer_from_slice(&h_host)?;
        let h_fused = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
        let normed_fused = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
        let down_fused = ctx.alloc_zeroed_buffer((s * n) as usize * 2, Placement::Host)?;

        let p = HcNormParams {
            s,
            hc,
            d,
            eps: 1e-6,
        };

        let mut batch = ctx.begin_batch()?;
        pipes.hc_inject_and_norm_f32(
            &mut batch,
            h_ref.view(),
            x_f32.view(),
            inj.view(),
            w_norm.view(),
            normed_ref.view(),
            p,
        )?;
        batch.barrier()?;
        pipes.qmm_marlin(
            &mut batch,
            normed_ref.view(),
            marlin.as_view(),
            down_ref.view(),
            s,
        )?;
        batch.barrier()?;
        pipes.hc_inject_norm_down_marlin(
            &mut batch,
            h_in.view(),
            h_fused.view(),
            x_f32.view(),
            inj.view(),
            w_norm.view(),
            normed_fused.view(),
            marlin.as_view(),
            down_fused.view(),
            p,
            2,
        )?;
        batch.commit_and_wait()?;

        let mut hr = vec![bf16::ZERO; (s * k) as usize];
        let mut hf = vec![bf16::ZERO; (s * k) as usize];
        h_ref.read_into(&mut hr)?;
        h_fused.read_into(&mut hf)?;
        assert_eq!(hr, hf, "bits={bits} injected h_out mismatch");

        let mut nr = vec![bf16::ZERO; (s * k) as usize];
        let mut nf = vec![bf16::ZERO; (s * k) as usize];
        normed_ref.read_into(&mut nr)?;
        normed_fused.read_into(&mut nf)?;
        assert_eq!(nr, nf, "bits={bits} normed_out mismatch");

        let mut dr = vec![bf16::ZERO; (s * n) as usize];
        let mut df = vec![bf16::ZERO; (s * n) as usize];
        down_ref.read_into(&mut dr)?;
        down_fused.read_into(&mut df)?;
        let diff = max_abs_diff(&dr, &df);
        assert!(
            diff < 2e-2,
            "bits={bits} hc_inject_norm_down_marlin down_out max diff too large: {diff}"
        );
    }

    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_execute_parallel_branch_smoke_metal() -> Result<(), Box<dyn std::error::Error>> {
    use tensa_core::Backend;
    let ctx = tensa_metal::MetalContext::open()?;
    run_parallel_branch_smoke(ctx)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn test_should_execute_parallel_branch_and_hc_fusion_cuda() -> Result<(), Box<dyn std::error::Error>>
{
    use tensa_core::Backend;
    let ctx = tensa_cuda::CudaContext::open()?;
    run_parallel_branch_smoke(ctx)?;
    run_hc_marlin_fusion_cuda()
}
