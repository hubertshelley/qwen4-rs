//! Decode kernel micro-benchmark on the platform's default GPU backend (Metal on macOS, CUDA
//! elsewhere): every hot `S = 1` (and MTP-verify `S = 3`) kernel of a Qwen4-35B-A3B decode step at
//! its real shape, timed in isolation with random valid affine-quantized weights.
//!
//! Each case encodes `REPS` back-to-back launches per batch and reports the mean time per launch
//! and the weight bandwidth it implies. Like a real decode step, where every layer reads different
//! weights, consecutive launches rotate over enough weight copies (or expert selections) to defeat
//! the GPU's last-level cache. Correctness is covered by the conformance suite.
//!
//! ```sh
//! cargo run --release -p qwen4-rs-engine --example m4_decode_kernels_bench
//! ```

use std::time::Instant;

use anyhow::Result;
use qwen4_rs_backend::{
    Backend, CommandList, DeviceBuffer, MoeParams, Placement, QuantWeight, Qwen4Kernels,
};
use qwen4_rs_conformance::support::{bf16_buffer, upload_quant};
use qwen4_rs_engine::DefaultBackend;
use qwen4_rs_reference::{AffineQuant, Rng};

const WARMUP: usize = 3;
const ITERS: usize = 20;
const REPS: usize = 32;
const HIDDEN: u32 = 2048;
const HC: u32 = 4;
const LOWRANK: u32 = 256;
const EXPERTS: u32 = 256;
const TOP_K: u32 = 8;
const MOE_INTER: u32 = 512;
const VOCAB: u32 = 248_320;
const GROUP: u32 = 64;
/// Weight bytes a case rotates over, well past any GPU's last-level cache.
const ROTATION_BYTES: f64 = 256.0 * 1024.0 * 1024.0;
/// Upper bound on weight copies per case.
const MAX_COPIES: usize = 64;
/// Distinct top-8 expert selections the routed-expert cases rotate over.
const ROUTINGS: usize = 32;

/// Mean microseconds per encode of `op`, which receives a running launch index.
fn time_op<B: Backend>(
    ctx: &B,
    mut op: impl FnMut(&mut B::Batch, usize) -> Result<()>,
) -> Result<f64> {
    let mut launch = 0_usize;
    let mut run = || -> Result<()> {
        let mut batch = ctx.begin_batch()?;
        for _ in 0..REPS {
            op(&mut batch, launch)?;
            launch = launch.wrapping_add(1);
        }
        batch.commit_and_wait()?;
        Ok(())
    };
    for _ in 0..WARMUP {
        run()?;
    }
    let started = Instant::now();
    for _ in 0..ITERS {
        run()?;
    }
    Ok(started.elapsed().as_secs_f64() * 1e6 / (ITERS * REPS) as f64)
}

/// Bytes a kernel streams for an affine-quantized `[rows, cols]` matrix (codes + scales + biases).
fn quant_bytes(rows: u32, cols: u32, bits: u32) -> f64 {
    let (r, c) = (f64::from(rows), f64::from(cols));
    r * c * f64::from(bits) / 8.0 + 2.0 * 2.0 * r * c / f64::from(GROUP)
}

#[allow(clippy::print_stdout)]
fn report(name: &str, us: f64, bytes: f64) {
    println!("{name:<44} | {us:>9.2} | {:>8.1}", bytes / us / 1e3);
}

fn quant<B: Backend>(
    ctx: &B,
    rng: &mut Rng,
    rows: u32,
    cols: u32,
    bits: u32,
) -> Result<QuantWeight<B>> {
    let q = AffineQuant::random(rng, rows as usize, cols as usize, bits, GROUP, 0.1)?;
    upload_quant(ctx, &q)
}

/// Makes `buffers` device-resident up front, as the engine does for model weights.
fn wire<B: Backend>(ctx: &B, buffers: &[&B::Buffer]) -> Result<()> {
    ctx.wire_buffers(buffers)?;
    Ok(())
}

fn wire_quant<B: Backend>(ctx: &B, weights: &[&QuantWeight<B>]) -> Result<()> {
    let buffers: Vec<&B::Buffer> = weights
        .iter()
        .flat_map(|w| [&w.w_q, &w.scales, &w.biases])
        .collect();
    wire(ctx, &buffers)
}

/// Device copies of one random quantized matrix, enough to span `ROTATION_BYTES`.
fn quant_copies<B: Backend>(
    ctx: &B,
    rng: &mut Rng,
    rows: u32,
    cols: u32,
    bits: u32,
) -> Result<Vec<QuantWeight<B>>> {
    let q = AffineQuant::random(rng, rows as usize, cols as usize, bits, GROUP, 0.1)?;
    let copies = (ROTATION_BYTES / quant_bytes(rows, cols, bits)).ceil() as usize;
    let weights = (0..copies.clamp(1, MAX_COPIES))
        .map(|_| upload_quant(ctx, &q))
        .collect::<Result<Vec<_>>>()?;
    wire_quant(ctx, &weights.iter().collect::<Vec<_>>())?;
    Ok(weights)
}

/// `ROUTINGS` selections of `TOP_K` distinct experts (ids, equal routing weights).
fn routings<B: Backend>(ctx: &B, rng: &mut Rng) -> Result<Vec<(B::Buffer, B::Buffer)>> {
    let weights = vec![1.0_f32 / TOP_K as f32; TOP_K as usize];
    (0..ROUTINGS)
        .map(|_| {
            let mut ids: Vec<i32> = Vec::with_capacity(TOP_K as usize);
            while ids.len() < TOP_K as usize {
                let id = (rng.normal(1, 1.0)[0].abs() * 1e4) as i32 % EXPERTS as i32;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            Ok((
                ctx.buffer_from_slice(&ids)?,
                ctx.buffer_from_slice(&weights)?,
            ))
        })
        .collect()
}

fn bench_qmv<B: Backend>(ctx: &B, pipes: &Qwen4Kernels<B>, rng: &mut Rng) -> Result<()> {
    // (bits, out_dim, in_dim, m): dense projections of a decode step, the 6-bit LM head and MTP
    // verify (m = 3) projections.
    let cases = [
        (8, 2048, 2048, 1),
        (8, 4096, 2048, 1),
        (8, 8192, 2048, 1),
        (8, 12_288, 2048, 1),
        (8, 2048, 4096, 1),
        (4, 4096, 2048, 1),
        (6, VOCAB, 2048, 1),
        (8, 4096, 2048, 3),
        (8, 2048, 4096, 3),
    ];
    for (bits, n, k, m) in cases {
        let ws = quant_copies(ctx, rng, n, k, bits)?;
        let x = bf16_buffer(ctx, &rng.normal((m * k) as usize, 0.25))?;
        let y = ctx.alloc_buffer((m * n) as usize * 2, Placement::Device)?;
        let us = time_op(ctx, |b, i| {
            let w = ws[i % ws.len()].as_view();
            Ok(pipes.qmv_or_qmm(b, x.view(), w, y.view(), m)?)
        })?;
        report(
            &format!("qmv {bits}b m={m} [{n} x {k}]"),
            us,
            quant_bytes(n, k, bits),
        );
    }
    Ok(())
}

fn bench_hc<B: Backend>(ctx: &B, pipes: &Qwen4Kernels<B>, rng: &mut Rng) -> Result<()> {
    let down_dim = LOWRANK + HC;
    let ups = quant_copies(ctx, rng, HC * HIDDEN, LOWRANK, 8)?;
    for s in [1_u32, 3] {
        let down = bf16_buffer(ctx, &rng.normal((s * down_dim) as usize, 0.5))?;
        let normed = bf16_buffer(ctx, &rng.normal((s * HC * HIDDEN) as usize, 0.5))?;
        let mixed = ctx.alloc_buffer((s * HIDDEN) as usize * 2, Placement::Device)?;
        let inject = ctx.alloc_buffer((s * HC) as usize * 2, Placement::Device)?;
        let us = time_op(ctx, |b, i| {
            Ok(pipes.hc_up_post_mix_fused_m(
                b,
                down.view(),
                normed.view(),
                ups[i % ups.len()].as_view(),
                mixed.view(),
                inject.view(),
                s,
                HC,
                HIDDEN,
                LOWRANK,
                down_dim,
                true,
            )?)
        })?;
        report(
            &format!("hc_up_post_mix 8b s={s} [{} x {LOWRANK}]", HC * HIDDEN),
            us,
            quant_bytes(HC * HIDDEN, LOWRANK, 8),
        );
    }
    Ok(())
}

fn bench_routed_experts<B: Backend>(ctx: &B, pipes: &Qwen4Kernels<B>, rng: &mut Rng) -> Result<()> {
    let params = MoeParams {
        s: 1,
        d: HIDDEN,
        i: MOE_INTER,
        e: EXPERTS,
        top_k: TOP_K,
        g: GROUP,
    };
    let routes = routings(ctx, rng)?;
    let routers = (0..(ROTATION_BYTES / f64::from(EXPERTS * HIDDEN * 2)).ceil() as usize)
        .map(|_| bf16_buffer(ctx, &rng.normal((EXPERTS * HIDDEN) as usize, 0.05)))
        .collect::<Result<Vec<_>>>()?;
    wire(ctx, &routers.iter().collect::<Vec<_>>())?;
    let gate = quant(ctx, rng, EXPERTS * MOE_INTER, HIDDEN, 4)?;
    let up = quant(ctx, rng, EXPERTS * MOE_INTER, HIDDEN, 4)?;
    let down = quant(ctx, rng, EXPERTS * HIDDEN, MOE_INTER, 4)?;
    wire_quant(ctx, &[&gate, &up, &down])?;
    let x = bf16_buffer(ctx, &rng.normal(HIDDEN as usize, 0.25))?;
    let logits = ctx.alloc_buffer(EXPERTS as usize * 4, Placement::Device)?;
    let idx = ctx.alloc_buffer(TOP_K as usize * 4, Placement::Device)?;
    let wt = ctx.alloc_buffer(TOP_K as usize * 4, Placement::Device)?;
    let inter = ctx.alloc_buffer((TOP_K * MOE_INTER) as usize * 2, Placement::Device)?;
    let shared_out = bf16_buffer(ctx, &rng.normal(HIDDEN as usize, 0.2))?;
    let shared_gate = bf16_buffer(ctx, &rng.normal(1, 0.5))?;
    let out = ctx.alloc_buffer(HIDDEN as usize * 2, Placement::Device)?;

    let us = time_op(ctx, |b, i| {
        let router = routers[i % routers.len()].view();
        Ok(pipes.moe_router_mv(b, x.view(), router, logits.view(), params)?)
    })?;
    report(
        &format!("moe router matvec (bf16 [{EXPERTS} x {HIDDEN}])"),
        us,
        f64::from(EXPERTS * HIDDEN) * 2.0,
    );
    let us = time_op(ctx, |b, _| {
        Ok(pipes.moe_topk8(b, logits.view(), idx.view(), wt.view(), params)?)
    })?;
    report(
        &format!("moe top-{TOP_K} softmax [{EXPERTS}]"),
        us,
        f64::from(EXPERTS) * 4.0,
    );
    let us = time_op(ctx, |b, i| {
        let (ids, _) = &routes[i % routes.len()];
        Ok(pipes.moe_gate_up_swiglu_4b(
            b,
            x.view(),
            ids.view(),
            gate.w_q.view(),
            gate.scales.view(),
            gate.biases.view(),
            up.w_q.view(),
            up.scales.view(),
            up.biases.view(),
            inter.view(),
            params,
        )?)
    })?;
    report(
        &format!("moe gate_up_swiglu 4b ({TOP_K} x 2 x [{MOE_INTER} x {HIDDEN}])"),
        us,
        2.0 * f64::from(TOP_K) * quant_bytes(MOE_INTER, HIDDEN, 4),
    );
    let us = time_op(ctx, |b, i| {
        let (ids, weights) = &routes[i % routes.len()];
        Ok(pipes.moe_down_combine_4b(
            b,
            inter.view(),
            ids.view(),
            weights.view(),
            down.w_q.view(),
            down.scales.view(),
            down.biases.view(),
            shared_out.view(),
            shared_gate.view(),
            out.view(),
            params,
        )?)
    })?;
    report(
        &format!("moe down_combine 4b ({TOP_K} x [{HIDDEN} x {MOE_INTER}])"),
        us,
        f64::from(TOP_K) * quant_bytes(HIDDEN, MOE_INTER, 4),
    );
    Ok(())
}

fn bench_shared_expert<B: Backend>(ctx: &B, pipes: &Qwen4Kernels<B>, rng: &mut Rng) -> Result<()> {
    let gate_ups = quant_copies(ctx, rng, 2 * MOE_INTER, HIDDEN, 8)?;
    let sh_gate = quant(ctx, rng, 1, HIDDEN, 8)?;
    for s in [1_u32, 3] {
        let xs = bf16_buffer(ctx, &rng.normal((s * HIDDEN) as usize, 0.25))?;
        let act = ctx.alloc_buffer((s * MOE_INTER) as usize * 2, Placement::Device)?;
        let gate_out = ctx.alloc_buffer(s as usize * 2, Placement::Device)?;
        let us = time_op(ctx, |b, i| {
            Ok(pipes.moe_shared_fused_m(
                b,
                xs.view(),
                gate_ups[i % gate_ups.len()].as_view(),
                sh_gate.as_view(),
                act.view(),
                gate_out.view(),
                s,
                HIDDEN,
                MOE_INTER,
            )?)
        })?;
        report(
            &format!("moe shared_fused 8b s={s} [{} x {HIDDEN}]", 2 * MOE_INTER),
            us,
            quant_bytes(2 * MOE_INTER, HIDDEN, 8),
        );
    }
    Ok(())
}

fn bench_argmax<B: Backend>(ctx: &B, pipes: &Qwen4Kernels<B>, rng: &mut Rng) -> Result<()> {
    let logits = bf16_buffer(ctx, &rng.normal(VOCAB as usize, 1.0))?;
    let ids = ctx.alloc_buffer(4, Placement::Device)?;
    let us = time_op(ctx, |b, _| {
        Ok(pipes.argmax_bf16(b, logits.view(), ids.view(), 1, VOCAB)?)
    })?;
    report(
        &format!("argmax bf16 [{VOCAB}]"),
        us,
        f64::from(VOCAB) * 2.0,
    );
    Ok(())
}

#[allow(clippy::print_stdout)]
fn main() -> Result<()> {
    let ctx = DefaultBackend::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut rng = Rng::new(0x4d34_4245);
    println!(
        "{} decode kernels on {}",
        DefaultBackend::NAME,
        ctx.device_name()
    );
    println!("{:<44} | {:>9} | {:>8}", "kernel", "us/call", "GB/s");
    println!("{}", "-".repeat(67));
    bench_qmv(&ctx, &pipes, &mut rng)?;
    bench_hc(&ctx, &pipes, &mut rng)?;
    bench_routed_experts(&ctx, &pipes, &mut rng)?;
    bench_shared_expert(&ctx, &pipes, &mut rng)?;
    bench_argmax(&ctx, &pipes, &mut rng)?;
    Ok(())
}
