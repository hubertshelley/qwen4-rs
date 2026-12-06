//! M0 Apple M5 Pro roofline microbenchmark for Qwen4-35B-A3B hot shapes.
//!
//! Measures:
//! 1. NAX metallib verification & MetalClaim acquisition.
//! 2. Dense BF16 GEMM (prefill NAX TFLOPS).
//! 3. Quantized matmul (`Affine 4-bit`, `Affine 8-bit`, `MXFP4`, `NVFP4`) across decode (`M=1`),
//!    Lightning MTP verify (`M=4`, `M=6`), and prefill (`M=512`).
//! 4. MoE SwitchGLU `gather_qmm` (`E=256, top_k=8, hidden=2048, inter=512`) across `Affine 4-bit`
//!    vs `MXFP4` for `M=1`, `M=4`, `M=6`, and `M=512`.

use std::time::Instant;

use anyhow::Result;
use mlx_rs::{
    Array, Dtype,
    ops::{
        GatherQmmOptions, QuantizationMode, QuantizeOptions, QuantizedMatmulOptions, gather_qmm,
        matmul, quantize, quantized_matmul,
    },
    random, transforms,
};
use qwen4_rs_mlx_bridge::{MemorySnapshot, RuntimeConfig, clear_and_reset_peak, init_runtime};

const WARMUP_ITERS: usize = 3;
const BENCH_ITERS: usize = 10;
/// Number of ops queued per `eval()` boundary to amortize host command-buffer submit
/// latency and match a real 40-layer Qwen4 lazy forward pass.
const FUSED_STEPS: usize = 40;

fn bench_op<F>(warmup: usize, iters: usize, mut f: F) -> Result<f64>
where
    F: FnMut() -> Result<Array>,
{
    for _ in 0..warmup {
        let mut outs = Vec::with_capacity(FUSED_STEPS);
        for _ in 0..FUSED_STEPS {
            outs.push(f()?);
        }
        transforms::eval(outs.iter())?;
    }
    let start = Instant::now();
    for _ in 0..iters {
        let mut outs = Vec::with_capacity(FUSED_STEPS);
        for _ in 0..FUSED_STEPS {
            outs.push(f()?);
        }
        transforms::eval(outs.iter())?;
    }
    let elapsed_secs = start.elapsed().as_secs_f64();
    #[allow(clippy::cast_precision_loss)]
    Ok(elapsed_secs / ((iters * FUSED_STEPS) as f64))
}

fn bench_dense_bf16(m: i32, k: i32, n: i32) -> Result<()> {
    let x = random::normal::<f32>(&[m, k], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
    let w = random::normal::<f32>(&[k, n], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
    transforms::eval([&x, &w])?;

    let secs = bench_op(WARMUP_ITERS, BENCH_ITERS, || Ok(matmul(&x, &w)?))?;
    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    let tflops = flops / secs / 1e12;
    tracing::info!(
        op = "dense_bf16_gemm",
        m,
        k,
        n,
        ms = format_args!("{:.3}", secs * 1e3),
        tflops = format_args!("{tflops:.2}"),
        "bench"
    );
    Ok(())
}

fn bench_qmm_mode(
    label: &str,
    mode: QuantizationMode,
    group_size: Option<i32>,
    bits: Option<i32>,
    k: i32,
    n: i32,
) -> Result<()> {
    let w_bf16 = random::normal::<f32>(&[n, k], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
    let (w_q, scales, biases) = quantize(
        &w_bf16,
        QuantizeOptions {
            mode,
            group_size,
            bits,
        },
    )?;
    transforms::eval([&w_q, &scales])?;
    if let Some(ref b) = biases {
        transforms::eval([b])?;
    }

    let weight_bytes = w_q.nbytes() + scales.nbytes() + biases.as_ref().map_or(0, Array::nbytes);
    let mut single_tok_secs = 0.0_f64;

    for &m in &[1_i32, 4, 6, 512] {
        let x = random::normal::<f32>(&[m, k], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&x])?;

        let secs = bench_op(WARMUP_ITERS, BENCH_ITERS, || {
            Ok(quantized_matmul(
                &x,
                &w_q,
                &scales,
                biases.as_ref(),
                QuantizedMatmulOptions {
                    mode,
                    group_size,
                    bits,
                    transpose: true,
                },
            )?)
        })?;
        if m == 1 {
            single_tok_secs = secs;
        }
        #[allow(clippy::cast_precision_loss)]
        let gb_per_s = (weight_bytes as f64) / secs / 1e9;
        let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
        let tflops = flops / secs / 1e12;
        let per_tok_speedup = if m > 1 && single_tok_secs > 0.0 {
            (single_tok_secs * f64::from(m)) / secs
        } else {
            1.0
        };

        tracing::info!(
            op = "quantized_matmul",
            mode = label,
            m,
            k,
            n,
            weight_mb = format_args!("{:.2}", weight_bytes as f64 / (1024.0 * 1024.0)),
            ms = format_args!("{:.3}", secs * 1e3),
            gb_s = format_args!("{gb_per_s:.1}"),
            tflops = format_args!("{tflops:.2}"),
            mtp_eff_x = format_args!("{per_tok_speedup:.2}x"),
            "bench"
        );
    }
    Ok(())
}

fn bench_moe_gather_qmm(
    label: &str,
    mode: QuantizationMode,
    group_size: Option<i32>,
    bits: Option<i32>,
) -> Result<()> {
    // Qwen4-35B-A3B routed MoE dimensions: E=256 experts, top_k=8, hidden=2048, inter=512
    let num_experts = 256_i32;
    let top_k = 8_i32;
    let hidden = 2048_i32;
    let inter = 512_i32;

    let w_bf16 = random::normal::<f32>(&[num_experts, inter, hidden], None, None, None)?
        .as_dtype(Dtype::Bfloat16)?;
    let (w_q, scales, biases) = quantize(
        &w_bf16,
        QuantizeOptions {
            mode,
            group_size,
            bits,
        },
    )?;
    transforms::eval([&w_q, &scales])?;
    if let Some(ref b) = biases {
        transforms::eval([b])?;
    }

    let bytes_per_expert =
        (w_q.nbytes() + scales.nbytes() + biases.as_ref().map_or(0, Array::nbytes))
            / usize::try_from(num_experts).unwrap_or(1);

    for &m in &[1_i32, 4, 6, 512] {
        // Shape [M, 1, 1, hidden] with rhs_indices [M, top_k] matching SwitchGLU layout
        let x = random::normal::<f32>(&[m, 1, 1, hidden], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        let raw_indices = random::randint::<i32, i32>(0, num_experts, &[m * top_k], None)?;
        let sorted = m >= 64;
        let rhs_indices = if sorted {
            mlx_rs::ops::sort(&raw_indices)?.reshape(&[m, top_k])?
        } else {
            raw_indices.reshape(&[m, top_k])?
        };
        transforms::eval([&x, &rhs_indices])?;

        let secs = bench_op(WARMUP_ITERS, BENCH_ITERS, || {
            Ok(gather_qmm(
                &x,
                &w_q,
                &scales,
                biases.as_ref(),
                GatherQmmOptions {
                    mode,
                    group_size,
                    bits,
                    transpose: true,
                    lhs_indices: None,
                    rhs_indices: Some(&rhs_indices),
                    sorted_indices: sorted,
                },
            )?)
        })?;

        let active_experts = (m * top_k).min(num_experts);
        #[allow(clippy::cast_precision_loss)]
        let approx_bytes = (bytes_per_expert as f64) * f64::from(active_experts);
        let gb_per_s = approx_bytes / secs / 1e9;
        // 3 projections (gate, up, down) x 40 layers = 120 MoE gather_qmm calls per forward pass
        let projected_40l_ms = secs * 120.0 * 1e3;

        tracing::info!(
            op = "moe_gather_qmm",
            mode = label,
            m,
            experts = num_experts,
            top_k,
            sorted,
            ms = format_args!("{:.3}", secs * 1e3),
            approx_gb_s = format_args!("{gb_per_s:.1}"),
            proj_40l_moe_ms = format_args!("{projected_40l_ms:.2}"),
            "bench"
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .compact()
        .init();

    let guard = init_runtime(&RuntimeConfig::default())?;
    tracing::info!(
        chip = %guard.nax_report.hardware.chip_brand,
        macos = ?guard.nax_report.hardware.macos_version,
        ram_gb = guard.nax_report.hardware.unified_memory_bytes >> 30,
        nax_status = ?guard.nax_report.status,
        metallib = ?guard.nax_report.metallib_path,
        "M0 runtime initialized"
    );

    clear_and_reset_peak()?;

    // 1. Dense BF16 GEMM (verifies M5 NAX compute path)
    bench_dense_bf16(512, 2048, 2048)?;
    bench_dense_bf16(2048, 2048, 2048)?;
    bench_dense_bf16(512, 2048, 8192)?;

    // 2. Quantized Linear (Qwen4 Hyper-Connection / Attention projection shape: 2048 -> 8192)
    bench_qmm_mode(
        "affine_4bit_g64",
        QuantizationMode::Affine,
        Some(64),
        Some(4),
        2048,
        8192,
    )?;
    bench_qmm_mode(
        "affine_8bit_g64",
        QuantizationMode::Affine,
        Some(64),
        Some(8),
        2048,
        8192,
    )?;
    bench_qmm_mode(
        "mxfp4_g32",
        QuantizationMode::Mxfp4,
        Some(32),
        Some(4),
        2048,
        8192,
    )?;
    bench_qmm_mode(
        "nvfp4_g16",
        QuantizationMode::Nvfp4,
        Some(16),
        Some(4),
        2048,
        8192,
    )?;

    // 3. MoE SwitchGLU gather_qmm (E=256, top_k=8, hidden=2048, inter=512)
    bench_moe_gather_qmm(
        "affine_4bit_g64",
        QuantizationMode::Affine,
        Some(64),
        Some(4),
    )?;
    bench_moe_gather_qmm("mxfp4_g32", QuantizationMode::Mxfp4, Some(32), Some(4))?;

    let mem = MemorySnapshot::capture()?;
    tracing::info!(
        active_mb = mem.active_bytes / (1024 * 1024),
        cache_mb = mem.cache_bytes / (1024 * 1024),
        peak_mb = mem.peak_bytes / (1024 * 1024),
        limit_gb = mem.memory_limit_bytes >> 30,
        "M0 benchmark complete"
    );

    Ok(())
}
