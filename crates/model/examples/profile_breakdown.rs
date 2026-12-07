//! Phase 0 (`clade:DES-397`) micro-profiler & roofline breakdown for `Qwen4-35B-A3B` on Apple M5
//! Pro.
//!
//! Two modes:
//! 1. `--synthetic` (default when no model_dir is passed): runs exact Qwen4-35B-A3B geometry
//!    operator benchmarks (GDN, QSA, SparseMoE, GatedResidual, lm_head, draft_lm_head, Sampler)
//!    using ~300 MB GPU RAM and projects exact 40-layer ms/step & DRAM utilization.
//! 2. `<model_dir> [tokenizer_json]`: runs full 40-layer `oQ4e-mtp` CPU graph-build vs GPU exec
//!    profiling and end-to-end greedy / stochastic / reasoning MTP throughput benchmarks.
//!
//! Usage:
//!   `cargo run --release -p qwen4-rs-model --example profile_breakdown -- --synthetic`
//!   `cargo run --release -p qwen4-rs-model --example profile_breakdown -- <model_dir> [tok.json]`

use std::{io::Write, path::PathBuf, sync::atomic::AtomicBool, time::Instant};

use anyhow::{Context, Result};
use mlx_rs::{
    Array, Dtype, fast, nn, ops,
    ops::{
        GatherQmmOptions, QuantizationMode, QuantizeOptions, QuantizedMatmulOptions, gather_qmm,
        indexing::{TryIndexOp, argmax_axis, take_along_axis},
        quantize, quantized_matmul,
    },
    random, transforms,
};
use qwen4_rs_core::{DenseBits, SamplingParams};
use qwen4_rs_kernels::{
    SparseAttnVariant, compute_g_beta, compute_g_beta_strided, gated_delta_step,
    gdn_conv_silu_qknorm, hc_inject_and_norm, hc_post_mix, hc_scale_silu, moe_combine_shared,
    moe_router_topk8, mul_sigmoid, mul_sigmoid_qsa_strided, qk_norm_rope, qk_norm_rope_qsa_fused,
    qsa_indexed_attention, rms_norm_gated, rms_norm_gated_strided, swiglu_fused, swiglu_split_last,
};
use qwen4_rs_mlx_bridge::{RuntimeConfig, init_runtime};
use qwen4_rs_model::{
    ModelLoadOptions, NoopGrammar, Qwen4Model,
    sampler::{filtered_probabilities, sample_from_probs, sample_next_token},
};
use tokenizers::Tokenizer;

const DEFAULT_CODE_PROMPT: &str = "<|im_start|>user\nWrite a complete, idiomatic Rust \
                                   implementation of a thread-safe LRU cache with O(1) get and \
                                   put operations, including unit \
                                   tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";

const DEFAULT_REASON_PROMPT: &str = "<|im_start|>user\nExplain why Apple M5 Pro's unified memory \
                                     bandwidth and Metal 4 NAX units create a sharp roofline \
                                     difference between prefill and single-stream MoE \
                                     decode.<|im_end|>\n<|im_start|>assistant\n<think>\n";

const PIPELINE_BATCH: usize = 16;

fn bench_us<F>(warmup: usize, iters: usize, mut f: F) -> Result<(f64, f64)>
where
    F: FnMut() -> Result<Vec<Array>>,
{
    for _ in 0..warmup {
        let mut outs = Vec::with_capacity(PIPELINE_BATCH * 2);
        for _ in 0..PIPELINE_BATCH {
            outs.extend(f()?);
        }
        transforms::eval(outs.iter())?;
    }
    let mut cpu_total = 0.0_f64;
    let mut wall_total = 0.0_f64;
    for _ in 0..iters {
        let t0 = Instant::now();
        let mut outs = Vec::with_capacity(PIPELINE_BATCH * 2);
        for _ in 0..PIPELINE_BATCH {
            outs.extend(f()?);
        }
        transforms::async_eval(outs.iter())?;
        let t_cpu = t0.elapsed().as_secs_f64();
        transforms::eval(outs.iter())?;
        let t_wall = t0.elapsed().as_secs_f64();
        cpu_total += t_cpu;
        wall_total += t_wall;
    }
    #[allow(clippy::cast_precision_loss)]
    let n = (iters * PIPELINE_BATCH) as f64;
    Ok((cpu_total / n * 1e6, wall_total / n * 1e6))
}

fn make_q_linear(
    out_dim: i32,
    in_dim: i32,
    bits: i32,
    group_size: i32,
) -> Result<(Array, Array, Option<Array>, QuantizedMatmulOptions)> {
    let w = random::normal::<f32>(&[out_dim, in_dim], None, Some(0.02), None)?
        .as_dtype(Dtype::Bfloat16)?;
    let (wq, sc, bi) = quantize(
        &w,
        QuantizeOptions {
            group_size: Some(group_size),
            bits: Some(bits),
            mode: QuantizationMode::Affine,
        },
    )?;
    if let Some(ref b) = bi {
        transforms::eval([&wq, &sc, b])?;
    } else {
        transforms::eval([&wq, &sc])?;
    }
    let opts = QuantizedMatmulOptions {
        transpose: true,
        group_size: Some(group_size),
        bits: Some(bits),
        mode: QuantizationMode::Affine,
    };
    Ok((wq, sc, bi, opts))
}

fn run_synthetic_profile(out: &mut impl Write) -> Result<()> {
    let _ = random::seed(42);
    writeln!(
        out,
        "\n=========================================================================="
    )?;
    writeln!(
        out,
        " Phase 0 Component Breakdown (Exact Qwen4-35B-A3B-oQ4e-mtp Geometry)"
    )?;
    writeln!(
        out,
        "=========================================================================="
    )?;
    writeln!(
        out,
        "{:<42} | {:>9} | {:>9} | {:>10}",
        "Component (per-layer / per-call)", "CPU (us)", "Wall (us)", "40L proj"
    )?;
    writeln!(out, "{}", "-".repeat(78))?;

    // 1. GatedResidual (81x per token, 8-bit g64)
    {
        let (hc, d, lr) = (4, 2048, 256);
        let h =
            random::normal::<f32>(&[1, 1, hc * d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let px = random::normal::<f32>(&[1, 1, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let pinj =
            random::normal::<f32>(&[1, 1, hc], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let nw = ops::ones::<f32>(&[hc * d])?.as_dtype(Dtype::Bfloat16)?;
        let (dn_w, dn_s, dn_b, dn_o) = make_q_linear(lr + hc, hc * d, 8, 64)?;
        let (up_w, up_s, up_b, up_o) = make_q_linear(hc * d, lr, 8, 64)?;
        transforms::eval([&h, &px, &pinj, &nw])?;

        for (label, s) in [
            ("GatedResidual S=1 (8b g64)", 1_i32),
            ("GatedResidual S=3 (8b g64)", 3),
        ] {
            let hs = ops::broadcast_to(&h, &[1, s, hc * d])?.contiguous()?;
            let pxs = ops::broadcast_to(&px, &[1, s, d])?.contiguous()?;
            let pinjs = ops::broadcast_to(&pinj, &[1, s, hc])?.contiguous()?;
            transforms::eval([&hs, &pxs, &pinjs])?;
            let (cpu, wall) = bench_us(3, 15, || {
                let (h2, normed) = hc_inject_and_norm(&hs, &pxs, &pinjs, &nw, hc, d, 1e-6)?;
                let down = quantized_matmul(&normed, &dn_w, &dn_s, dn_b.as_ref(), dn_o)?;
                let w = hc_scale_silu(&down, lr, hc)?;
                let up = quantized_matmul(&w, &up_w, &up_s, up_b.as_ref(), up_o)?;
                let (mixed, inj) = hc_post_mix(&up, &normed, &down, hc, d, lr, true)?;
                Ok(vec![h2, mixed, inj.unwrap_or(down)])
            })?;
            writeln!(
                out,
                "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
                label,
                cpu,
                wall,
                wall * 81.0 / 1000.0
            )?;
        }
    }

    // 2. GatedDeltaNet (30x per token, 8-bit g64)
    {
        let (d, n_k, n_v, dk, dv, conv_k) = (2048, 16, 32, 128, 128, 4);
        let key_dim = n_k * dk;
        let val_dim = n_v * dv;
        let conv_dim = key_dim * 2 + val_dim; // 8192
        let (in_w, in_s, in_b, in_o) = make_q_linear(conv_dim + val_dim + n_v * 2, d, 8, 64)?;
        let (out_w, out_s, out_b, out_o) = make_q_linear(d, val_dim, 8, 64)?;
        let conv_w = random::normal::<f32>(&[conv_dim, conv_k, 1], None, Some(0.05), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let a_log = ops::zeros_dtype(&[n_v], Dtype::Float32)?;
        let dt_bias = ops::zeros_dtype(&[n_v], Dtype::Bfloat16)?;
        let norm_w = ops::ones::<f32>(&[dv])?.as_dtype(Dtype::Bfloat16)?;
        let conv_state = ops::zeros_dtype(&[1, conv_k - 1, conv_dim], Dtype::Bfloat16)?;
        let rec_fp32 = ops::zeros_dtype(&[1, n_v, dv, dk], Dtype::Float32)?;
        let rec_bf16 = ops::zeros_dtype(&[1, n_v, dv, dk], Dtype::Bfloat16)?;
        transforms::eval([
            &conv_w,
            &a_log,
            &dt_bias,
            &norm_w,
            &conv_state,
            &rec_fp32,
            &rec_bf16,
        ])?;

        for (label, s, state_ref) in [
            ("GDN full layer S=1 (FP32 state)", 1_i32, &rec_fp32),
            ("GDN full layer S=1 (BF16 state)", 1_i32, &rec_bf16),
            ("GDN full layer S=3 (FP32 state)", 3_i32, &rec_fp32),
            ("GDN full layer S=3 (BF16 state)", 3_i32, &rec_bf16),
        ] {
            let x =
                random::normal::<f32>(&[1, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            transforms::eval([&x])?;
            let splits = [conv_dim, conv_dim + val_dim, conv_dim + val_dim + n_v];
            let inv_scale = (dk as f32).sqrt().recip();
            let inv_scale_sq = inv_scale * inv_scale;
            let rms_eps = 1e-6_f32 * inv_scale_sq;
            let (cpu, wall) = bench_us(3, 12, || {
                let all = quantized_matmul(&x, &in_w, &in_s, in_b.as_ref(), in_o)?;
                let parts = all.split_at_indices(&splits, -1)?;
                let conv_in = ops::concatenate(&[&conv_state, &parts[0]], 1)?;
                let new_cs = conv_in
                    .try_index((.., s..(s + conv_k - 1), ..))?
                    .contiguous()?;
                let conv_out = nn::silu(&ops::conv1d(&conv_in, &conv_w, 1, 0, 1, conv_dim)?)?;
                let qkv = conv_out.split_at_indices(&[key_dim, 2 * key_dim], -1)?;
                let q = qkv[0].reshape(&[1, s, n_k, dk])?;
                let k = qkv[1].reshape(&[1, s, n_k, dk])?;
                let v = qkv[2].reshape(&[1, s, n_v, dv])?;
                let qn = fast::rms_norm(&q, None, rms_eps)?
                    .multiply(&Array::from_f32(inv_scale_sq).as_dtype(Dtype::Bfloat16)?)?;
                let kn = fast::rms_norm(&k, None, rms_eps)?
                    .multiply(&Array::from_f32(inv_scale).as_dtype(Dtype::Bfloat16)?)?;
                let (g, beta) = compute_g_beta(&parts[3], &parts[2], &a_log, &dt_bias)?;
                let (y, st) = gated_delta_step(&qn, &kn, &v, &g, &beta, state_ref, None)?;
                let z = parts[1].reshape(&[1, s, n_v, dv])?;
                let gated = rms_norm_gated(&y, &z, &norm_w, false, 1e-6)?.reshape(&[1, s, -1])?;
                let o = quantized_matmul(&gated, &out_w, &out_s, out_b.as_ref(), out_o)?;
                Ok(vec![o, st, new_cs])
            })?;
            writeln!(
                out,
                "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
                label,
                cpu,
                wall,
                wall * 30.0 / 1000.0
            )?;
            if label.contains("FP32") {
                let (cpu_p2, wall_p2) = bench_us(3, 12, || {
                    let all = quantized_matmul(&x, &in_w, &in_s, in_b.as_ref(), in_o)?;
                    let (g, beta) =
                        compute_g_beta_strided(&all, splits[2], splits[1], n_v, &a_log, &dt_bias)?;
                    let (qn, kn, v, new_cs) =
                        gdn_conv_silu_qknorm(&all, &conv_state, &conv_w, n_k, n_v, dk, conv_k)?;
                    let (y, st) = gated_delta_step(&qn, &kn, &v, &g, &beta, state_ref, None)?;
                    let gated = rms_norm_gated_strided(&y, &all, splits[0], &norm_w, false, 1e-6)?
                        .reshape(&[1, s, -1])?;
                    let o = quantized_matmul(&gated, &out_w, &out_s, out_b.as_ref(), out_o)?;
                    Ok(vec![o, st, new_cs])
                })?;
                writeln!(
                    out,
                    "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
                    format!("GDN full S={s} P2 FUSED (6 launches)"),
                    cpu_p2,
                    wall_p2,
                    wall_p2 * 30.0 / 1000.0
                )?;
            }
        }
    }

    // 3. SparseMoeBlock (40x per token): Separate gate/up vs Fused gate_up, Unsorted vs Sorted
    {
        let (e, d, inter, top_k) = (256, 2048, 512, 8);
        let wg_raw = random::normal::<f32>(&[e, inter, d], None, Some(0.02), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let wu_raw = random::normal::<f32>(&[e, inter, d], None, Some(0.02), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let wd_raw = random::normal::<f32>(&[e, d, inter], None, Some(0.02), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let qopts = QuantizeOptions {
            group_size: Some(64),
            bits: Some(4),
            mode: QuantizationMode::Affine,
        };
        let (wg, sg, bg) = quantize(&wg_raw, qopts)?;
        let (wu, su, bu) = quantize(&wu_raw, qopts)?;
        let (wd, sd, bd) = quantize(&wd_raw, qopts)?;
        let wgu = ops::concatenate(&[&wg, &wu], 1)?;
        let sgu = ops::concatenate(&[&sg, &su], 1)?;
        let bgu = match (&bg, &bu) {
            (Some(a), Some(b)) => Some(ops::concatenate(&[a, b], 1)?),
            _ => None,
        };
        let router_w = random::normal::<f32>(&[e, d], None, Some(0.02), None)?;
        let (sh_gu_w, sh_gu_s, sh_gu_b, sh_gu_o) = make_q_linear(inter * 2, d, 8, 128)?;
        let (sh_dn_w, sh_dn_s, sh_dn_b, sh_dn_o) = make_q_linear(d, inter, 8, 128)?;
        let (sh_g_w, sh_g_s, sh_g_b, sh_g_o) = make_q_linear(1, d, 8, 64)?;
        transforms::eval([&wg, &sg, &wu, &su, &wd, &sd, &wgu, &sgu, &router_w])?;
        if let Some(ref b) = bg {
            transforms::eval([b])?;
        }
        if let Some(ref b) = bu {
            transforms::eval([b])?;
        }
        if let Some(ref b) = bd {
            transforms::eval([b])?;
        }
        if let Some(ref b) = bgu {
            transforms::eval([b])?;
        }
        drop((wg_raw, wu_raw, wd_raw));
        let _ = mlx_rs::memory::clear_cache();

        for (s, sorted) in [(1_i32, false), (3, false), (3, true), (4, false), (4, true)] {
            let x =
                random::normal::<f32>(&[1, s, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            transforms::eval([&x])?;
            let run_moe = |fused_gu: bool| -> Result<(f64, f64)> {
                bench_us(3, 12, || {
                    let logits = ops::matmul(&x.as_dtype(Dtype::Float32)?, &router_w.transpose()?)?;
                    let idx = ops::argpartition_axis(&logits.negative()?, top_k - 1, -1)?
                        .try_index((.., .., ..top_k))?;
                    let top_l = take_along_axis(&logits, &idx, -1)?;
                    let weights = ops::softmax_axis(&top_l, -1, false)?;

                    let routed = if sorted {
                        let pairs = s * top_k;
                        let x_flat = x.reshape(&[s, 1, d])?;
                        let idx_flat = idx.reshape(&[pairs])?;
                        let order = ops::argsort(&idx_flat)?;
                        let inv_order = ops::argsort(&order)?;
                        let tok_order = order.floor_divide(Array::from_int(top_k))?;
                        let x_s = x_flat
                            .take_axis(&tok_order, 0)?
                            .reshape(&[pairs, 1, 1, d])?;
                        let i_s = idx_flat.take_axis(&order, 0)?.reshape(&[pairs, 1])?;
                        let act = if fused_gu {
                            let gu = gather_qmm(
                                &x_s,
                                &wgu,
                                &sgu,
                                bgu.as_ref(),
                                GatherQmmOptions {
                                    lhs_indices: None,
                                    rhs_indices: Some(&i_s),
                                    transpose: true,
                                    group_size: Some(64),
                                    bits: Some(4),
                                    mode: QuantizationMode::Affine,
                                    sorted_indices: true,
                                },
                            )?;
                            swiglu_split_last(&gu)?
                        } else {
                            let g = gather_qmm(
                                &x_s,
                                &wg,
                                &sg,
                                bg.as_ref(),
                                GatherQmmOptions {
                                    lhs_indices: None,
                                    rhs_indices: Some(&i_s),
                                    transpose: true,
                                    group_size: Some(64),
                                    bits: Some(4),
                                    mode: QuantizationMode::Affine,
                                    sorted_indices: true,
                                },
                            )?;
                            let u = gather_qmm(
                                &x_s,
                                &wu,
                                &su,
                                bu.as_ref(),
                                GatherQmmOptions {
                                    lhs_indices: None,
                                    rhs_indices: Some(&i_s),
                                    transpose: true,
                                    group_size: Some(64),
                                    bits: Some(4),
                                    mode: QuantizationMode::Affine,
                                    sorted_indices: true,
                                },
                            )?;
                            swiglu_fused(&g, &u)?
                        };
                        let dn = gather_qmm(
                            &act,
                            &wd,
                            &sd,
                            bd.as_ref(),
                            GatherQmmOptions {
                                lhs_indices: None,
                                rhs_indices: Some(&i_s),
                                transpose: true,
                                group_size: Some(64),
                                bits: Some(4),
                                mode: QuantizationMode::Affine,
                                sorted_indices: true,
                            },
                        )?
                        .reshape(&[pairs, d])?;
                        dn.take_axis(&inv_order, 0)?.reshape(&[1, s, top_k, d])?
                    } else {
                        let x_e = x.reshape(&[1, s, 1, 1, d])?;
                        let act = if fused_gu {
                            let gu = gather_qmm(
                                &x_e,
                                &wgu,
                                &sgu,
                                bgu.as_ref(),
                                GatherQmmOptions {
                                    lhs_indices: None,
                                    rhs_indices: Some(&idx),
                                    transpose: true,
                                    group_size: Some(64),
                                    bits: Some(4),
                                    mode: QuantizationMode::Affine,
                                    sorted_indices: false,
                                },
                            )?;
                            swiglu_split_last(&gu)?
                        } else {
                            let g = gather_qmm(
                                &x_e,
                                &wg,
                                &sg,
                                bg.as_ref(),
                                GatherQmmOptions {
                                    lhs_indices: None,
                                    rhs_indices: Some(&idx),
                                    transpose: true,
                                    group_size: Some(64),
                                    bits: Some(4),
                                    mode: QuantizationMode::Affine,
                                    sorted_indices: false,
                                },
                            )?;
                            let u = gather_qmm(
                                &x_e,
                                &wu,
                                &su,
                                bu.as_ref(),
                                GatherQmmOptions {
                                    lhs_indices: None,
                                    rhs_indices: Some(&idx),
                                    transpose: true,
                                    group_size: Some(64),
                                    bits: Some(4),
                                    mode: QuantizationMode::Affine,
                                    sorted_indices: false,
                                },
                            )?;
                            swiglu_fused(&g, &u)?
                        };
                        gather_qmm(
                            &act,
                            &wd,
                            &sd,
                            bd.as_ref(),
                            GatherQmmOptions {
                                lhs_indices: None,
                                rhs_indices: Some(&idx),
                                transpose: true,
                                group_size: Some(64),
                                bits: Some(4),
                                mode: QuantizationMode::Affine,
                                sorted_indices: false,
                            },
                        )?
                        .reshape(&[1, s, top_k, d])?
                    };
                    let w_exp = weights.reshape(&[1, s, top_k, 1])?;
                    let out_r = routed
                        .multiply(&w_exp)?
                        .sum_axis(-2, false)?
                        .as_dtype(Dtype::Bfloat16)?;
                    let sh_g = ops::sigmoid(&quantized_matmul(
                        &x,
                        &sh_g_w,
                        &sh_g_s,
                        sh_g_b.as_ref(),
                        sh_g_o,
                    )?)?;
                    let sh_gu =
                        quantized_matmul(&x, &sh_gu_w, &sh_gu_s, sh_gu_b.as_ref(), sh_gu_o)?;
                    let sh_act = swiglu_split_last(&sh_gu)?;
                    let sh_o =
                        quantized_matmul(&sh_act, &sh_dn_w, &sh_dn_s, sh_dn_b.as_ref(), sh_dn_o)?;
                    Ok(vec![out_r.add(&sh_g.multiply(&sh_o)?)?])
                })
            };

            let tag = if sorted { "sorted" } else { "unsort" };
            let (c0, w0) = run_moe(false)?;
            writeln!(
                out,
                "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
                format!("MoE S={s} {tag} sep gate+up (current)"),
                c0,
                w0,
                w0 * 40.0 / 1000.0
            )?;
            let (c1, w1) = run_moe(true)?;
            writeln!(
                out,
                "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
                format!("MoE S={s} {tag} FUSED gate_up"),
                c1,
                w1,
                w1 * 40.0 / 1000.0
            )?;
        }
    }

    // 4. QSA Sparse Decode (S=1, ctx=8192): Gather+SDPA vs Zero-copy QSA kernel
    {
        let (h, kvh, d, kv_len, topk) = (16, 2, 256, 8192, 2048);
        let q = random::normal::<f32>(&[1, h, 1, d], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let k_buf = random::normal::<f32>(&[1, kvh, kv_len, d], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let v_buf = random::normal::<f32>(&[1, kvh, kv_len, d], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let tok = random::randint::<_, i32>(0, kv_len, &[1, 1, topk], None)?;
        let valid = ops::ones::<bool>(&[1, 1, topk])?;
        let scale = (d as f32).sqrt().recip();
        transforms::eval([&q, &k_buf, &v_buf, &tok, &valid])?;

        let (c_g, w_g) = bench_us(3, 15, || {
            let first = ops::arange::<i32, i32>(0, kvh * kv_len, kv_len)?.reshape(&[1, kvh, 1])?;
            let k_flat = k_buf.reshape(&[-1, d])?;
            let v_flat = v_buf.reshape(&[-1, d])?;
            let rows = first.add(&tok)?;
            let k_sel = k_flat.take_axis(&rows, 0)?;
            let v_sel = v_flat.take_axis(&rows, 0)?;
            let valid_4d = valid.reshape(&[1, 1, 1, -1])?;
            let o = fast::scaled_dot_product_attention(
                &q,
                &k_sel,
                &v_sel,
                scale,
                fast::ScaledDotProductAttentionMask::Array(&valid_4d),
                None,
            )?;
            Ok(vec![o])
        })?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "QSA S=1 ctx=8K gather+SDPA (current)",
            c_g,
            w_g,
            w_g * 10.0 / 1000.0
        )?;

        let q3 = q.try_index((0, .., .., ..))?;
        let k3 = k_buf.try_index((0, .., .., ..))?;
        let v3 = v_buf.try_index((0, .., .., ..))?;
        let idx2 = tok.try_index((0, .., ..))?;
        let variant = SparseAttnVariant::default_for_host();
        transforms::eval([&q3, &k3, &v3, &idx2])?;
        let (c_z, w_z) = bench_us(3, 15, || {
            let o = qsa_indexed_attention(&q3, &k3, &v3, &idx2, scale, variant)?
                .context("qsa_indexed_attention returned None")?;
            Ok(vec![o])
        })?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "QSA S=1 ctx=8K zero-copy kernel",
            c_z,
            w_z,
            w_z * 10.0 / 1000.0
        )?;
    }

    // 5. lm_head & draft_lm_head variants
    {
        let (d, vocab) = (2048, 248_320);
        let x1 = random::normal::<f32>(&[1, 1, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let x3 = random::normal::<f32>(&[1, 3, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&x1, &x3])?;

        for (label, rows, bits, gs, x_ref) in [
            ("lm_head 6b g64 248K (S=1)", vocab, 6, 64, &x1),
            ("lm_head 6b g64 248K (S=3 MTP)", vocab, 6, 64, &x3),
            ("draft_lm_head 3b g64 248K (current)", vocab, 3, 64, &x1),
            ("draft_lm_head 2b g64 248K", vocab, 2, 64, &x1),
            ("draft_lm_head 4b g64 64K shortlist", 65_536, 4, 64, &x1),
            ("draft_lm_head 4b g64 32K shortlist", 32_768, 4, 64, &x1),
        ] {
            let (w, s, b, o) = make_q_linear(rows, d, bits, gs)?;
            let (cpu, wall) = bench_us(2, 10, || {
                Ok(vec![quantized_matmul(x_ref, &w, &s, b.as_ref(), o)?])
            })?;
            writeln!(
                out,
                "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
                label,
                cpu,
                wall,
                wall / 1000.0
            )?;
            drop((w, s, b));
            let _ = mlx_rs::memory::clear_cache();
        }
    }

    // 6. Sampler (248K vocab): Greedy vs current 14-step top_p bisection
    {
        let vocab = 248_320;
        let l1 =
            random::normal::<f32>(&[1, vocab], None, Some(2.0), None)?.as_dtype(Dtype::Bfloat16)?;
        let l3 =
            random::normal::<f32>(&[3, vocab], None, Some(2.0), None)?.as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&l1, &l3])?;

        let (c0, w0) = bench_us(3, 15, || Ok(vec![argmax_axis(&l3, -1, false)?]))?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "Sampler Greedy argmax [3, 248K]",
            c0,
            w0,
            w0 / 1000.0
        )?;

        let mut stoch = SamplingParams::default();
        stoch.temperature = 0.6;
        stoch.top_p = 0.95;
        let (c1, w1) = bench_us(3, 12, || {
            let tok = sample_next_token(&l1, &stoch, None, &[])?;
            Ok(vec![tok])
        })?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "Sampler Top-P 14-bisect [1, 248K]",
            c1,
            w1,
            w1 / 1000.0
        )?;

        let (c2, w2) = bench_us(3, 12, || {
            let p = filtered_probabilities(&l3, &stoch, &[], true)?;
            let bonus = sample_from_probs(&p.try_index((2..3, ..))?)?;
            Ok(vec![p, bonus])
        })?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "Sampler MTP Top-P 14-bisect [3, 248K]",
            c2,
            w2,
            w2 / 1000.0
        )?;
    }

    // 7. Quick check: QSA qk_norm_rope + mul_sigmoid with vs without split_at_indices copies (S=3)
    {
        let (h, kvh, d, s) = (16, 2, 256, 3);
        let qg = random::normal::<f32>(&[1, s, h, 2 * d], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        let k =
            random::normal::<f32>(&[1, s, kvh, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let qn = ops::ones::<f32>(&[d])?.as_dtype(Dtype::Bfloat16)?;
        let kn = ops::ones::<f32>(&[d])?.as_dtype(Dtype::Bfloat16)?;
        let att_out =
            random::normal::<f32>(&[1, s, h * d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&qg, &k, &qn, &kn, &att_out])?;

        let (c, w) = bench_us(3, 20, || {
            let parts = qg.split_equal(2, -1)?;
            let gate = parts[1].reshape(&[1, s, h * d])?;
            let (q_r, k_r) = qk_norm_rope(&parts[0], &k, &qn, &kn, &[128], 64, 1e7, 1e-6)?;
            let g_out = mul_sigmoid(&att_out, &gate)?;
            Ok(vec![q_r, k_r, g_out])
        })?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "QSA S=3 split+qk_norm_rope+mul_sigmoid",
            c,
            w,
            w * 10.0 / 1000.0
        )?;

        let qsa_stride = h * 2 * d + kvh * d + kvh * d + 640;
        let qsa_proj = random::normal::<f32>(&[1, s, qsa_stride], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&qsa_proj])?;
        let (c_f, w_f) = bench_us(3, 20, || {
            let (q_r, k_r) = qk_norm_rope_qsa_fused(
                &qsa_proj,
                h * 2 * d,
                h,
                kvh,
                d,
                &qn,
                &kn,
                &[128],
                64,
                1e7,
                1e-6,
            )?;
            let g_out = mul_sigmoid_qsa_strided(&att_out, &qsa_proj, h, d)?;
            Ok(vec![q_r, k_r, g_out])
        })?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "QSA S=3 P1 zero-copy strided",
            c_f,
            w_f,
            w_f * 10.0 / 1000.0
        )?;

        // Also benchmark Phase 1 MoE router + combine kernels directly (S=3)
        let r_logits = random::normal::<f32>(&[1, 3, 256], None, Some(1.0), None)?;
        let r_routed = random::normal::<f32>(&[1, 3, 8, 2048], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let r_sh = random::normal::<f32>(&[1, 3, 2048], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let r_sg =
            random::normal::<f32>(&[1, 3, 1], None, Some(0.5), None)?.as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&r_logits, &r_routed, &r_sh, &r_sg])?;
        let (c_mb, w_mb) = bench_us(3, 20, || {
            let idx =
                ops::argpartition_axis(&r_logits.negative()?, 7, -1)?.try_index((.., .., ..8))?;
            let tl = take_along_axis(&r_logits, &idx, -1)?;
            let wts = ops::softmax_axis(&tl, -1, false)?;
            let w_exp = wts.reshape(&[1, 3, 8, 1])?;
            let o = r_routed
                .multiply(&w_exp)?
                .sum_axis(-2, false)?
                .as_dtype(Dtype::Bfloat16)?
                .add(&ops::sigmoid(&r_sg)?.multiply(&r_sh)?)?;
            Ok(vec![idx, o])
        })?;
        let (c_mf, w_mf) = bench_us(3, 20, || {
            let (idx, wts) = moe_router_topk8(&r_logits, 8)?;
            let o = moe_combine_shared(&r_routed, &wts, &r_sh, &r_sg)?;
            Ok(vec![idx, o])
        })?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "MoE router+combine S=3 (baseline 11 ops)",
            c_mb,
            w_mb,
            w_mb * 40.0 / 1000.0
        )?;
        writeln!(
            out,
            "{:<42} | {:>9.1} | {:>9.1} | {:>7.2} ms",
            "MoE router+combine S=3 (P1 2 kernels)",
            c_mf,
            w_mf,
            w_mf * 40.0 / 1000.0
        )?;
    }

    Ok(())
}

fn run_full_model_profile(
    out: &mut impl Write,
    model_dir: PathBuf,
    tok_path: PathBuf,
    dense_bits: DenseBits,
) -> Result<()> {
    let mut runtime_cfg = RuntimeConfig::default();
    runtime_cfg.wired_limit_bytes = Some(48_usize << 30);
    let _guard = init_runtime(&runtime_cfg)?;

    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?;
    let t_load = Instant::now();
    let mut load_opts = ModelLoadOptions::default();
    load_opts.include_mtp = true;
    load_opts.dense_bits = dense_bits;
    let model = Qwen4Model::from_dir_with_options(&model_dir, load_opts)
        .with_context(|| format!("failed to load {}", model_dir.display()))?;
    writeln!(
        out,
        "Loaded Qwen4Model in {:.2}s (has_mtp={}, dense_bits={dense_bits})",
        t_load.elapsed().as_secs_f64(),
        model.has_mtp()
    )?;
    model.warmup()?;

    let eos_ids = model.config().all_eos_token_ids();
    let code_ids = tokenizer
        .encode(DEFAULT_CODE_PROMPT, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let reason_ids = tokenizer
        .encode(DEFAULT_REASON_PROMPT, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();

    // Measure single-step S=1 graph-build vs async_eval vs Wall over 32 decode steps
    {
        let mut cache = model.new_cache()?;
        let logits = model.forward_last_logits(&code_ids, &mut cache)?;
        let mut tok = argmax_axis(&logits, -1, false)?;
        transforms::eval([&tok])?;
        let mut graph_sum = 0.0_f64;
        let mut async_sum = 0.0_f64;
        let mut wall_sum = 0.0_f64;
        let steps = 32;
        for _ in 0..steps {
            let t0 = Instant::now();
            let l = model.forward_last_logits_array(&tok.reshape(&[1, 1])?, &mut cache)?;
            tok = argmax_axis(&l, -1, false)?;
            graph_sum += t0.elapsed().as_secs_f64();
            transforms::async_eval([&tok])?;
            async_sum += t0.elapsed().as_secs_f64();
            transforms::eval([&tok])?;
            wall_sum += t0.elapsed().as_secs_f64();
        }
        let active_gb = match dense_bits {
            DenseBits::Native => 3.0136,
            DenseBits::Bits6 => 2.543,
            DenseBits::Bits4 => 2.060,
        };
        writeln!(
            out,
            "\nFull 40L S=1 sync-per-step: Graph={:.2} ms | +async={:.2} ms | Wall={:.2} ms \
             ({:.1} tok/s, eff {:.1} GB/s)",
            graph_sum / steps as f64 * 1e3,
            async_sum / steps as f64 * 1e3,
            wall_sum / steps as f64 * 1e3,
            steps as f64 / wall_sum,
            active_gb / (wall_sum / steps as f64)
        )?;
    }

    let make_params = |temperature: f32, top_p: f32, repetition_penalty: f32| {
        let mut p = SamplingParams::default();
        p.max_tokens = 256;
        p.temperature = temperature;
        p.top_p = top_p;
        p.repetition_penalty = repetition_penalty;
        p
    };

    // End-to-end suite (256 tokens each)
    let cancel = AtomicBool::new(false);
    let scenarios: Vec<(&str, &[u32], SamplingParams, bool, usize)> = vec![
        (
            "Baseline Greedy (MTP off)",
            &code_ids,
            make_params(0.0, 1.0, 1.0),
            false,
            2,
        ),
        (
            "Code Greedy MTP K=2",
            &code_ids,
            make_params(0.0, 1.0, 1.0),
            true,
            2,
        ),
        (
            "Code Greedy MTP K=3",
            &code_ids,
            make_params(0.0, 1.0, 1.0),
            true,
            3,
        ),
        (
            "Code Stoch t=0.2 p=0.9 K=2",
            &code_ids,
            make_params(0.2, 0.9, 1.0),
            true,
            2,
        ),
        (
            "Reason Stoch t=0.6 p=0.95 K=2",
            &reason_ids,
            make_params(0.6, 0.95, 1.0),
            true,
            2,
        ),
        (
            "Reason RepPen=1.1 t=0.6 K=2",
            &reason_ids,
            make_params(0.6, 0.95, 1.1),
            true,
            2,
        ),
    ];

    writeln!(
        out,
        "\n{:<32} | {:>7} | {:>9} | {:>8} | {:>8}",
        "Scenario (256 tokens)", "GenTok", "Decode", "Acc%", "Tok/Step"
    )?;
    writeln!(out, "{}", "-".repeat(76))?;
    for (name, prompt, params, use_mtp, k) in scenarios {
        let mut cache = model.new_cache()?;
        let stats = model.generate_streaming(
            prompt,
            0,
            &mut cache,
            &params,
            &eos_ids,
            use_mtp,
            k,
            &cancel,
            || false,
            &[],
            |_, _| {},
            None::<&mut NoopGrammar>,
            |_| true,
        )?;
        let dec_toks = stats.generated_tokens.saturating_sub(1);
        let tps = if stats.decode_secs > 0.0 {
            dec_toks as f64 / stats.decode_secs
        } else {
            0.0
        };
        let acc = if stats.mtp_total_drafts > 0 {
            stats.mtp_accepted_drafts as f64 / stats.mtp_total_drafts as f64 * 100.0
        } else {
            0.0
        };
        let tps_step = if stats.mtp_verify_steps > 0 {
            dec_toks as f64 / stats.mtp_verify_steps as f64
        } else {
            1.0
        };
        writeln!(
            out,
            "{:<32} | {:>7} | {:>6.1} t/s | {:>6.1}% | {:>8.2}",
            name, stats.generated_tokens, tps, acc, tps_step
        )?;
    }

    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut out = std::io::stdout().lock();

    let mut dense_bits = DenseBits::Native;
    let mut positional = Vec::new();
    let mut i = 1_usize;
    while i < args.len() {
        if args[i] == "--dense-bits"
            && let Some(val) = args.get(i + 1)
        {
            dense_bits = val.parse()?;
            i += 2;
            continue;
        }
        positional.push(args[i].clone());
        i += 1;
    }

    if positional.first().map(String::as_str) == Some("--synthetic") || positional.is_empty() {
        run_synthetic_profile(&mut out)?;
        return Ok(());
    }

    let model_dir = PathBuf::from(&positional[0]);
    let tok_path = positional
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("tokenizer.json"));
    run_full_model_profile(&mut out, model_dir, tok_path, dense_bits)
}
