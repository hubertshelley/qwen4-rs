//! Phase M0 (`clade:DES-398`) bandwidth & latency gate comparing native Metal 4 AOT kernels
//! (`qmv_affine`, `qmm_small_m`, `qmm_nax`) against MLX `quantized_matmul` on exact Qwen4-35B-A3B
//! projection geometries.

use std::time::Instant;

use anyhow::Result;
use half::bf16;
use mlx_rs::{
    Dtype,
    ops::{QuantizationMode, QuantizeOptions, QuantizedMatmulOptions, quantize, quantized_matmul},
    random, transforms,
};
use qwen4_rs_metal_runtime::{
    MetalContext, QuantPipelines, QuantWeightView, StorageMode, encode_qmv_or_qmm,
};

fn to_u16(arr: &mlx_rs::Array) -> Result<Vec<u16>> {
    let f = arr.contiguous()?.as_dtype(Dtype::Float32)?;
    transforms::eval([&f])?;
    Ok(f.as_slice::<f32>()
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect())
}

fn to_u32(arr: &mlx_rs::Array) -> Result<Vec<u32>> {
    let c = arr.contiguous()?;
    transforms::eval([&c])?;
    Ok(c.as_slice::<u32>().to_vec())
}

#[allow(clippy::print_stdout)]
fn main() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipes = QuantPipelines::load(&ctx)?;
    println!(
        "Native Metal 4 AOT Runtime: device={} metallib={} KB\n",
        ctx.device_name(),
        ctx.aot_metallib_bytes() / 1024
    );

    println!(
        "{:<34} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8}",
        "Qwen4 Projection (M x N x K)", "MLX (us)", "M4 (us)", "M4 GB/s", "Speedup", "MaxDiff"
    );
    println!("{}", "-".repeat(94));

    let benches: &[(&str, i32, i32, u32, u32, u32)] = &[
        ("GDN in_proj S=1 8b g64", 8, 64, 1, 12352, 2048),
        ("GDN in_proj S=1 4b g64", 4, 64, 1, 12352, 2048),
        ("GDN in_proj S=3 8b g64", 8, 64, 3, 12352, 2048),
        ("GDN in_proj S=3 4b g64", 4, 64, 3, 12352, 2048),
        ("GDN in_proj S=512 8b g64 (NAX)", 8, 64, 512, 12352, 2048),
        ("GDN in_proj S=512 4b g64 (NAX)", 4, 64, 512, 12352, 2048),
        ("HC down S=1 8b g64", 8, 64, 1, 260, 8192),
        ("HC up S=1 8b g64", 8, 64, 1, 8192, 256),
        ("lm_head 248K S=1 6b g64", 6, 64, 1, 248320, 2048),
        ("lm_head 248K S=3 6b g64", 6, 64, 3, 248320, 2048),
        ("draft_head 151K S=1 3b g64", 3, 64, 1, 151680, 2048),
    ];

    const BATCH: usize = 16;
    const ITERS: usize = 8;

    for &(label, bits, g, m, n, k) in benches {
        let x_mlx = random::normal::<f32>(&[m as i32, k as i32], None, Some(0.25), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let w_raw = random::normal::<f32>(&[n as i32, k as i32], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let (wq_mlx, sc_mlx, bi_mlx) = quantize(
            &w_raw,
            QuantizeOptions {
                group_size: Some(g),
                bits: Some(bits),
                mode: QuantizationMode::Affine,
            },
        )?;
        let bi_mlx = bi_mlx.ok_or_else(|| anyhow::anyhow!("missing bias"))?;
        transforms::eval([&x_mlx, &wq_mlx, &sc_mlx, &bi_mlx])?;

        let qmm_opts = QuantizedMatmulOptions {
            transpose: true,
            group_size: Some(g),
            bits: Some(bits),
            mode: QuantizationMode::Affine,
        };

        // Reference parity
        let y_ref_mlx = quantized_matmul(&x_mlx, &wq_mlx, &sc_mlx, Some(&bi_mlx), qmm_opts)?
            .as_dtype(Dtype::Float32)?;
        transforms::eval([&y_ref_mlx])?;
        let y_ref = y_ref_mlx.as_slice::<f32>();

        // Benchmark MLX (batched 16x per sync to amortize host wait)
        let batch_n = if m >= 512 || n >= 150_000 { 4 } else { BATCH };
        for _ in 0..2 {
            let mut outs = Vec::with_capacity(batch_n);
            for _ in 0..batch_n {
                outs.push(quantized_matmul(
                    &x_mlx,
                    &wq_mlx,
                    &sc_mlx,
                    Some(&bi_mlx),
                    qmm_opts,
                )?);
            }
            transforms::eval(outs.iter())?;
        }
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let mut outs = Vec::with_capacity(batch_n);
            for _ in 0..batch_n {
                outs.push(quantized_matmul(
                    &x_mlx,
                    &wq_mlx,
                    &sc_mlx,
                    Some(&bi_mlx),
                    qmm_opts,
                )?);
            }
            transforms::eval(outs.iter())?;
        }
        let mlx_us = t0.elapsed().as_secs_f64() * 1e6 / (ITERS * batch_n) as f64;

        // Upload to Native Metal 4 buffers
        let x_buf = ctx.buffer_from_slice(&to_u16(&x_mlx)?)?;
        let wq_buf = ctx.buffer_from_slice(&to_u32(&wq_mlx)?)?;
        let sc_buf = ctx.buffer_from_slice(&to_u16(&sc_mlx)?)?;
        let bi_buf = ctx.buffer_from_slice(&to_u16(&bi_mlx)?)?;
        let y_buf = ctx.alloc_buffer((m as usize) * (n as usize) * 2, StorageMode::Shared)?;
        let w_view = QuantWeightView {
            w_q: wq_buf.view(),
            scales: sc_buf.view(),
            biases: bi_buf.view(),
            out_dim: n,
            in_dim: k,
            bits: bits as u32,
            group_size: g as u32,
        };

        // Warmup + parity check
        let mut b0 = ctx.begin_batch()?;
        encode_qmv_or_qmm(&mut b0, &pipes, x_buf.view(), w_view, y_buf.view(), m)?;
        b0.commit_and_wait()?;
        let got_u16 = y_buf.to_vec::<u16>()?;
        let max_diff = got_u16
            .iter()
            .zip(y_ref.iter())
            .map(|(&u, &r)| (bf16::from_bits(u).to_f32() - r).abs())
            .fold(0.0_f32, f32::max);

        for _ in 0..2 {
            let mut b = ctx.begin_batch()?;
            for _ in 0..batch_n {
                encode_qmv_or_qmm(&mut b, &pipes, x_buf.view(), w_view, y_buf.view(), m)?;
            }
            b.commit_and_wait()?;
        }
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let mut b = ctx.begin_batch()?;
            for _ in 0..batch_n {
                encode_qmv_or_qmm(&mut b, &pipes, x_buf.view(), w_view, y_buf.view(), m)?;
            }
            b.commit_and_wait()?;
        }
        let m4_us = t1.elapsed().as_secs_f64() * 1e6 / (ITERS * batch_n) as f64;

        let weight_bytes = (n as f64) * (k as f64) * (bits as f64) / 8.0
            + (n as f64) * (k as f64 / g as f64) * 4.0;
        let gb_s = (weight_bytes / 1e9) / (m4_us / 1e6);
        let speedup = mlx_us / m4_us;

        println!(
            "{label:<34} | {:>9.1} | {:>9.1} | {:>9.1} | {:>8.2}x | {:>8.4}",
            mlx_us, m4_us, gb_s, speedup, max_diff
        );
    }
    Ok(())
}
