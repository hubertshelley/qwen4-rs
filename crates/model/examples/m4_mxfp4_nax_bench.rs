//! M4 Dedicated Evaluation: MXFP4 vs Affine 4-bit/6-bit vs MXFP8 on Apple M5 Pro NAX
//! (`clade:RFC-62` §7 M4 exit criteria).
//!
//! Benchmarks exact Qwen4-35B-A3B layer shapes:
//! 1. Quantization fidelity (RMSE & Cosine Similarity) on Gaussian and heavy-tailed (kurtotic)
//!    weight tensors matching real Qwen4 MoE distributions.
//! 2. Dense projection `quantized_matmul` throughput (`us` / TFLOP/s) across decode (`B=1, 4, 8`)
//!    and prefill (`S=512, 1024`).
//! 3. 256-expert top-8 MoE `gather_qmm` latency & effective bandwidth across decode (`B=1, 4, 8`)
//!    and sorted prefill (`S=512`).
//!
//! Usage:
//!   `cargo run --release -p qwen4-rs-model --example m4_mxfp4_nax_bench`

use std::{io::Write, time::Instant};

use anyhow::Result;
use mlx_rs::{
    Array, Dtype,
    ops::{
        self, DequantizeOptions, GatherQmmOptions, QuantizationMode, QuantizeOptions,
        QuantizedMatmulOptions, dequantize, gather_qmm, quantize, quantized_matmul,
    },
    random, transforms,
};
use qwen4_rs_mlx_bridge::{RuntimeConfig, init_runtime};

const BATCH_SUBMIT: usize = 20;

struct ModeSpec {
    label: &'static str,
    mode: QuantizationMode,
    group_size: i32,
    bits: i32,
    bytes_per_elem: f64,
}

const SPECS: &[ModeSpec] = &[
    ModeSpec {
        label: "affine_4b_g64",
        mode: QuantizationMode::Affine,
        group_size: 64,
        bits: 4,
        bytes_per_elem: 0.5 + 4.0 / 64.0,
    },
    ModeSpec {
        label: "affine_4b_g32",
        mode: QuantizationMode::Affine,
        group_size: 32,
        bits: 4,
        bytes_per_elem: 0.5 + 4.0 / 32.0,
    },
    ModeSpec {
        label: "mxfp4_g32    ",
        mode: QuantizationMode::Mxfp4,
        group_size: 32,
        bits: 4,
        bytes_per_elem: 0.5 + 1.0 / 32.0,
    },
    ModeSpec {
        label: "affine_6b_g64",
        mode: QuantizationMode::Affine,
        group_size: 64,
        bits: 6,
        bytes_per_elem: 0.75 + 4.0 / 64.0,
    },
    ModeSpec {
        label: "mxfp8_g32    ",
        mode: QuantizationMode::Mxfp8,
        group_size: 32,
        bits: 8,
        bytes_per_elem: 1.0 + 1.0 / 32.0,
    },
];

fn bench_op<F>(warmup_batches: usize, iters: usize, mut f: F) -> Result<f64>
where
    F: FnMut() -> Result<Array>,
{
    for _ in 0..warmup_batches {
        let mut outs = Vec::with_capacity(BATCH_SUBMIT);
        for _ in 0..BATCH_SUBMIT {
            outs.push(f()?);
        }
        transforms::eval(outs.iter())?;
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut outs = Vec::with_capacity(BATCH_SUBMIT);
        for _ in 0..BATCH_SUBMIT {
            outs.push(f()?);
        }
        transforms::eval(outs.iter())?;
    }
    #[allow(clippy::cast_precision_loss)]
    Ok(t0.elapsed().as_secs_f64() / ((iters * BATCH_SUBMIT) as f64))
}

fn cosine_and_rmse(orig: &Array, recon: &Array) -> Result<(f32, f32)> {
    let a = orig.as_dtype(Dtype::Float32)?;
    let b = recon.as_dtype(Dtype::Float32)?;
    let diff = a.subtract(&b)?;
    let rmse = diff.square()?.mean(false)?.sqrt()?;
    let dot = a.multiply(&b)?.sum(false)?;
    let na = a.square()?.sum(false)?.sqrt()?;
    let nb = b.square()?.sum(false)?.sqrt()?;
    let cos = dot.divide(&na.multiply(&nb)?)?;
    transforms::eval([&rmse, &cos])?;
    Ok((cos.item_exact::<f32>(), rmse.item_exact::<f32>()))
}

fn bench_fidelity(out: &mut impl Write) -> Result<()> {
    writeln!(
        out,
        "\n=== 1. Quantization Fidelity (Qwen4 2048x2048 weight matrix: Gaussian vs Heavy-Tail) \
         ==="
    )?;
    writeln!(
        out,
        "{:<14} | {:>10} | {:>10} | {:>10} | {:>10} | {:>8}",
        "Mode", "Gauss Cos", "Gauss RMSE", "Tail Cos", "Tail RMSE", "B/elem"
    )?;
    writeln!(out, "{}", "-".repeat(78))?;

    let _ = random::seed(42);
    let w_gauss =
        random::normal::<f32>(&[2048, 2048], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?;
    let mask =
        random::uniform::<_, f32>(0.0, 1.0, &[2048, 2048], None)?.lt(Array::from_f32(0.005))?;
    let spikes = random::normal::<f32>(&[2048, 2048], None, Some(0.30), None)?;
    let w_tail = ops::select(&mask, &spikes, &w_gauss.as_dtype(Dtype::Float32)?)?
        .as_dtype(Dtype::Bfloat16)?;
    transforms::eval([&w_gauss, &w_tail])?;

    for s in SPECS {
        let q_opts = QuantizeOptions {
            mode: s.mode,
            group_size: Some(s.group_size),
            bits: Some(s.bits),
        };
        let dq_opts = DequantizeOptions {
            mode: s.mode,
            group_size: Some(s.group_size),
            bits: Some(s.bits),
        };

        let (wq_g, sc_g, bi_g) = quantize(&w_gauss, q_opts)?;
        let rec_g = dequantize(&wq_g, &sc_g, bi_g.as_ref(), dq_opts)?;
        let (cg, rg) = cosine_and_rmse(&w_gauss, &rec_g)?;

        let (wq_t, sc_t, bi_t) = quantize(&w_tail, q_opts)?;
        let rec_t = dequantize(&wq_t, &sc_t, bi_t.as_ref(), dq_opts)?;
        let (ct, rt) = cosine_and_rmse(&w_tail, &rec_t)?;

        writeln!(
            out,
            "{:<14} | {:>10.6} | {:>10.6} | {:>10.6} | {:>10.6} | {:>8.3}",
            s.label, cg, rg, ct, rt, s.bytes_per_elem
        )?;
    }
    Ok(())
}

fn bench_dense_qmm(out: &mut impl Write) -> Result<()> {
    writeln!(
        out,
        "\n=== 2. Dense QSA Projection quantized_matmul (K=2048 -> N=6144, M5 Pro NAX) ==="
    )?;
    writeln!(
        out,
        "{:<14} | {:>9} | {:>9} | {:>9} | {:>12} | {:>13}",
        "Mode", "B=1 (us)", "B=4 (us)", "B=8 (us)", "S=512 (TF/s)", "S=1024 (TF/s)"
    )?;
    writeln!(out, "{}", "-".repeat(82))?;

    let (k, n) = (2048_i32, 6144_i32);
    let w_bf16 =
        random::normal::<f32>(&[n, k], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?;
    transforms::eval([&w_bf16])?;

    for s in SPECS {
        let (wq, sc, bi) = quantize(
            &w_bf16,
            QuantizeOptions {
                mode: s.mode,
                group_size: Some(s.group_size),
                bits: Some(s.bits),
            },
        )?;
        transforms::eval([&wq, &sc])?;
        if let Some(ref b) = bi {
            transforms::eval([b])?;
        }
        let qmm_opts = QuantizedMatmulOptions {
            transpose: true,
            group_size: Some(s.group_size),
            bits: Some(s.bits),
            mode: s.mode,
        };

        let mut dec_us = [0.0_f64; 3];
        for (slot, &b_sz) in [1_i32, 4, 8].iter().enumerate() {
            let x = random::normal::<f32>(&[b_sz, 1, k], None, None, None)?
                .as_dtype(Dtype::Bfloat16)?;
            transforms::eval([&x])?;
            let secs = bench_op(2, 6, || {
                Ok(quantized_matmul(&x, &wq, &sc, bi.as_ref(), qmm_opts)?)
            })?;
            dec_us[slot] = secs * 1e6;
        }

        let mut pre_tflops = [0.0_f64; 2];
        for (slot, &seq) in [512_i32, 1024].iter().enumerate() {
            let x =
                random::normal::<f32>(&[1, seq, k], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            transforms::eval([&x])?;
            let secs = bench_op(1, 3, || {
                Ok(quantized_matmul(&x, &wq, &sc, bi.as_ref(), qmm_opts)?)
            })?;
            let flops = 2.0 * f64::from(seq) * f64::from(k) * f64::from(n);
            pre_tflops[slot] = flops / secs / 1e12;
        }

        writeln!(
            out,
            "{:<14} | {:>9.1} | {:>9.1} | {:>9.1} | {:>12.2} | {:>13.2}",
            s.label, dec_us[0], dec_us[1], dec_us[2], pre_tflops[0], pre_tflops[1]
        )?;
    }
    Ok(())
}

fn bench_moe_gather_qmm(out: &mut impl Write) -> Result<()> {
    writeln!(
        out,
        "\n=== 3. Qwen4 256-Expert Top-8 MoE gather_qmm (E=256, K=2048 -> N=1024, M5 Pro NAX) ==="
    )?;
    writeln!(
        out,
        "{:<14} | {:>9} | {:>9} | {:>9} | {:>11} | {:>12}",
        "Mode", "B=1 (us)", "B=4 (us)", "B=8 (us)", "B=1 GB/s", "S=512 (TF/s)"
    )?;
    writeln!(out, "{}", "-".repeat(80))?;

    let (e, k, n, top_k) = (256_i32, 2048_i32, 1024_i32, 8_i32);
    let w_bf16 =
        random::normal::<f32>(&[e, n, k], None, Some(0.02), None)?.as_dtype(Dtype::Bfloat16)?;
    transforms::eval([&w_bf16])?;

    for s in SPECS {
        let (wq, sc, bi) = quantize(
            &w_bf16,
            QuantizeOptions {
                mode: s.mode,
                group_size: Some(s.group_size),
                bits: Some(s.bits),
            },
        )?;
        transforms::eval([&wq, &sc])?;
        if let Some(ref b) = bi {
            transforms::eval([b])?;
        }

        let mut dec_us = [0.0_f64; 3];
        for (slot, &b_sz) in [1_i32, 4, 8].iter().enumerate() {
            let x = random::normal::<f32>(&[b_sz, 1, 1, 1, k], None, None, None)?
                .as_dtype(Dtype::Bfloat16)?;
            let idx = random::randint::<_, i32>(0, e, &[b_sz, 1, top_k], None)?;
            transforms::eval([&x, &idx])?;
            let secs = bench_op(2, 6, || {
                Ok(gather_qmm(
                    &x,
                    &wq,
                    &sc,
                    bi.as_ref(),
                    GatherQmmOptions {
                        lhs_indices: None,
                        rhs_indices: Some(&idx),
                        transpose: true,
                        group_size: Some(s.group_size),
                        bits: Some(s.bits),
                        mode: s.mode,
                        sorted_indices: false,
                    },
                )?)
            })?;
            dec_us[slot] = secs * 1e6;
        }

        let active_bytes_b1 = f64::from(top_k) * f64::from(n) * f64::from(k) * s.bytes_per_elem;
        let b1_gb_s = active_bytes_b1 / (dec_us[0] * 1e-6) / 1e9;

        let seq = 512_i32;
        let pairs = seq * top_k;
        let x_pre = random::normal::<f32>(&[pairs, 1, 1, k], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        let raw_idx = random::randint::<_, i32>(0, e, &[pairs], None)?;
        let idx_sorted = ops::sort(&raw_idx)?.reshape(&[pairs, 1])?;
        transforms::eval([&x_pre, &idx_sorted])?;
        let secs = bench_op(1, 3, || {
            Ok(gather_qmm(
                &x_pre,
                &wq,
                &sc,
                bi.as_ref(),
                GatherQmmOptions {
                    lhs_indices: None,
                    rhs_indices: Some(&idx_sorted),
                    transpose: true,
                    group_size: Some(s.group_size),
                    bits: Some(s.bits),
                    mode: s.mode,
                    sorted_indices: true,
                },
            )?)
        })?;
        let flops = 2.0 * f64::from(pairs) * f64::from(k) * f64::from(n);
        let pre_tflops = flops / secs / 1e12;

        writeln!(
            out,
            "{:<14} | {:>9.1} | {:>9.1} | {:>9.1} | {:>11.1} | {:>12.2}",
            s.label, dec_us[0], dec_us[1], dec_us[2], b1_gb_s, pre_tflops
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let runtime = init_runtime(&RuntimeConfig::default())?;
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "M4 MXFP4 vs Affine NAX Evaluation | chip={} | nax={:?}",
        runtime.nax_report.hardware.chip_brand, runtime.nax_report.status
    )?;
    bench_fidelity(&mut out)?;
    bench_dense_qmm(&mut out)?;
    bench_moe_gather_qmm(&mut out)?;
    Ok(())
}
