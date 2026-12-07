//! Phase M1 (`clade:DES-398`) operator speed gate comparing Native Metal 4 end-to-end fused
//! 256-expert MoE (`S=1, S=3`) and 248K Argmax against MLX on Apple M5 Pro.

use std::time::Instant;

use anyhow::Result;
use half::bf16;
use mlx_rs::{
    Array, Dtype, nn, ops,
    ops::{
        GatherQmmOptions, QuantizationMode, QuantizeOptions, gather_qmm,
        indexing::{TryIndexOp, take_along_axis},
        quantize,
    },
    random, transforms,
};
use qwen4_rs_metal_runtime::{
    MetalContext, MoeParams, NativePipelines, StorageMode, encode_moe_down_combine_4b,
    encode_moe_gate_up_swiglu_4b, encode_moe_router_topk,
};

fn to_u16(a: &Array) -> Result<Vec<u16>> {
    let f = a.contiguous()?.as_dtype(Dtype::Float32)?;
    transforms::eval([&f])?;
    Ok(f.as_slice::<f32>()
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect())
}

fn to_u32(a: &Array) -> Result<Vec<u32>> {
    let c = a.contiguous()?;
    transforms::eval([&c])?;
    Ok(c.as_slice::<u32>().to_vec())
}

#[allow(clippy::print_stdout)]
fn main() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipes = NativePipelines::load(&ctx)?;
    let (d, i_dim, e, top_k) = (2048_i32, 512_i32, 256_i32, 8_i32);

    let gate_w =
        random::normal::<f32>(&[e, d], None, Some(0.05), None)?.as_dtype(Dtype::Bfloat16)?;
    let qopts = QuantizeOptions {
        group_size: Some(64),
        bits: Some(4),
        mode: QuantizationMode::Affine,
    };
    let (gw, gs, gb) = quantize(
        &random::normal::<f32>(&[e, i_dim, d], None, Some(0.05), None)?
            .as_dtype(Dtype::Bfloat16)?,
        qopts,
    )?;
    let (uw, us, ub) = quantize(
        &random::normal::<f32>(&[e, i_dim, d], None, Some(0.05), None)?
            .as_dtype(Dtype::Bfloat16)?,
        qopts,
    )?;
    let (dw, ds, db) = quantize(
        &random::normal::<f32>(&[e, d, i_dim], None, Some(0.05), None)?
            .as_dtype(Dtype::Bfloat16)?,
        qopts,
    )?;
    let (gb, ub, db) = (
        gb.ok_or_else(|| anyhow::anyhow!("gb"))?,
        ub.ok_or_else(|| anyhow::anyhow!("ub"))?,
        db.ok_or_else(|| anyhow::anyhow!("db"))?,
    );
    transforms::eval([&gate_w, &gw, &gs, &gb, &uw, &us, &ub, &dw, &ds, &db])?;

    let gate_w_buf = ctx.buffer_from_slice(&to_u16(&gate_w)?)?;
    let gw_buf = ctx.buffer_from_slice(&to_u32(&gw)?)?;
    let gs_buf = ctx.buffer_from_slice(&to_u16(&gs)?)?;
    let gb_buf = ctx.buffer_from_slice(&to_u16(&gb)?)?;
    let uw_buf = ctx.buffer_from_slice(&to_u32(&uw)?)?;
    let us_buf = ctx.buffer_from_slice(&to_u16(&us)?)?;
    let ub_buf = ctx.buffer_from_slice(&to_u16(&ub)?)?;
    let dw_buf = ctx.buffer_from_slice(&to_u32(&dw)?)?;
    let ds_buf = ctx.buffer_from_slice(&to_u16(&ds)?)?;
    let db_buf = ctx.buffer_from_slice(&to_u16(&db)?)?;

    println!(
        "{:<32} | {:>9} | {:>9} | {:>10} | {:>8}",
        "256-Expert Top-8 MoE (1 layer)", "MLX (us)", "M4 (us)", "40L Saved", "Speedup"
    );
    println!("{}", "-".repeat(80));

    for s in [1_i32, 3_i32, 4_i32] {
        let x =
            random::normal::<f32>(&[1, s, d], None, Some(0.25), None)?.as_dtype(Dtype::Bfloat16)?;
        let sh =
            random::normal::<f32>(&[1, s, d], None, Some(0.2), None)?.as_dtype(Dtype::Bfloat16)?;
        let sg =
            random::normal::<f32>(&[1, s, 1], None, Some(0.5), None)?.as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&x, &sh, &sg])?;

        const B: usize = 8;
        const ITERS: usize = 10;

        let run_mlx =
            || -> Result<Array> {
                let logits = ops::matmul(
                    &x.as_dtype(Dtype::Float32)?,
                    &gate_w.as_dtype(Dtype::Float32)?.transpose()?,
                )?;
                let idx = ops::argpartition_axis(&logits.negative()?, top_k - 1, -1)?
                    .try_index((.., .., ..top_k))?;
                let top_l = take_along_axis(&logits, &idx, -1)?;
                let w_ref = ops::softmax_axis(&top_l, -1, false)?;
                let gqmm = GatherQmmOptions {
                    lhs_indices: None,
                    rhs_indices: Some(&idx),
                    transpose: true,
                    group_size: Some(64),
                    bits: Some(4),
                    mode: QuantizationMode::Affine,
                    sorted_indices: false,
                };
                let x_exp = x.reshape(&[1, s, 1, 1, d])?;
                let g_out = gather_qmm(&x_exp, &gw, &gs, Some(&gb), gqmm)?;
                let u_out = gather_qmm(&x_exp, &uw, &us, Some(&ub), gqmm)?;
                let act = nn::silu(&g_out)?.multiply(&u_out)?;
                let routed =
                    gather_qmm(&act, &dw, &ds, Some(&db), gqmm)?.reshape(&[1, s, top_k, d])?;
                Ok(routed
                    .multiply(&w_ref.reshape(&[1, s, top_k, 1])?)?
                    .sum_axis(-2, false)?
                    .as_dtype(Dtype::Bfloat16)?
                    .add(&ops::sigmoid(&sg)?.multiply(&sh)?)?)
            };

        for _ in 0..2 {
            let mut outs = Vec::with_capacity(B);
            for _ in 0..B {
                outs.push(run_mlx()?);
            }
            transforms::eval(outs.iter())?;
        }
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let mut outs = Vec::with_capacity(B);
            for _ in 0..B {
                outs.push(run_mlx()?);
            }
            transforms::eval(outs.iter())?;
        }
        let mlx_us = t0.elapsed().as_secs_f64() * 1e6 / (ITERS * B) as f64;

        let x_buf = ctx.buffer_from_slice(&to_u16(&x)?)?;
        let sh_buf = ctx.buffer_from_slice(&to_u16(&sh)?)?;
        let sg_buf = ctx.buffer_from_slice(&to_u16(&sg)?)?;
        let logits_buf = ctx.alloc_buffer((s * e) as usize * 4, StorageMode::Private)?;
        let idx_buf = ctx.alloc_buffer((s * top_k) as usize * 4, StorageMode::Private)?;
        let wt_buf = ctx.alloc_buffer((s * top_k) as usize * 4, StorageMode::Private)?;
        let inter_buf = ctx.alloc_buffer((s * top_k * i_dim) as usize * 2, StorageMode::Private)?;
        let out_buf = ctx.alloc_buffer((s * d) as usize * 2, StorageMode::Private)?;
        let params = MoeParams {
            s: s as u32,
            d: d as u32,
            i: i_dim as u32,
            e: e as u32,
            top_k: top_k as u32,
            g: 64,
        };

        for _ in 0..2 {
            let mut batch = ctx.begin_batch()?;
            for _ in 0..B {
                encode_moe_router_topk(
                    &mut batch,
                    &pipes,
                    x_buf.view(),
                    gate_w_buf.view(),
                    logits_buf.view(),
                    idx_buf.view(),
                    wt_buf.view(),
                    params,
                )?;
                encode_moe_gate_up_swiglu_4b(
                    &mut batch,
                    &pipes,
                    x_buf.view(),
                    idx_buf.view(),
                    gw_buf.view(),
                    gs_buf.view(),
                    gb_buf.view(),
                    uw_buf.view(),
                    us_buf.view(),
                    ub_buf.view(),
                    inter_buf.view(),
                    params,
                )?;
                encode_moe_down_combine_4b(
                    &mut batch,
                    &pipes,
                    inter_buf.view(),
                    idx_buf.view(),
                    wt_buf.view(),
                    dw_buf.view(),
                    ds_buf.view(),
                    db_buf.view(),
                    sh_buf.view(),
                    sg_buf.view(),
                    out_buf.view(),
                    params,
                )?;
            }
            batch.commit_and_wait()?;
        }
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let mut batch = ctx.begin_batch()?;
            for _ in 0..B {
                encode_moe_router_topk(
                    &mut batch,
                    &pipes,
                    x_buf.view(),
                    gate_w_buf.view(),
                    logits_buf.view(),
                    idx_buf.view(),
                    wt_buf.view(),
                    params,
                )?;
                encode_moe_gate_up_swiglu_4b(
                    &mut batch,
                    &pipes,
                    x_buf.view(),
                    idx_buf.view(),
                    gw_buf.view(),
                    gs_buf.view(),
                    gb_buf.view(),
                    uw_buf.view(),
                    us_buf.view(),
                    ub_buf.view(),
                    inter_buf.view(),
                    params,
                )?;
                encode_moe_down_combine_4b(
                    &mut batch,
                    &pipes,
                    inter_buf.view(),
                    idx_buf.view(),
                    wt_buf.view(),
                    dw_buf.view(),
                    ds_buf.view(),
                    db_buf.view(),
                    sh_buf.view(),
                    sg_buf.view(),
                    out_buf.view(),
                    params,
                )?;
            }
            batch.commit_and_wait()?;
        }
        let m4_us = t1.elapsed().as_secs_f64() * 1e6 / (ITERS * B) as f64;
        let saved_ms = (mlx_us - m4_us) * 40.0 / 1000.0;
        println!(
            "{:<32} | {:>9.1} | {:>9.1} | {:>+8.2} ms | {:>7.2}x",
            format!("MoE 256e Top-8 S={s}"),
            mlx_us,
            m4_us,
            saved_ms,
            mlx_us / m4_us
        );
    }
    Ok(())
}
