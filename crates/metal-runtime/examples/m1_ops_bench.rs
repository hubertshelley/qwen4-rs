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
    GdnParams, IndexerParams, MetalContext, MoeParams, NativePipelines, QsaParams, StorageMode,
    encode_gdn_core, encode_moe_down_combine_4b, encode_moe_gate_up_swiglu_4b,
    encode_moe_grouped_prefill_4b, encode_moe_router_topk, encode_qsa_indexed_gated,
    encode_qsa_indexer_update,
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

    // -----------------------------------------------------------------------
    // Prefill S=512 Component Profiler (MoE QMV vs Grouped vs MLX, GDN, QSA!)
    // -----------------------------------------------------------------------
    println!("\n=== Prefill S=512 Component Breakdown (Apple M5 Pro) ===");
    for s in [256_u32, 512_u32] {
        let x = random::normal::<f32>(&[1, s as i32, d], None, Some(0.25), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let sh = random::normal::<f32>(&[1, s as i32, d], None, Some(0.2), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let sg = random::normal::<f32>(&[1, s as i32, 1], None, Some(0.5), None)?
            .as_dtype(Dtype::Bfloat16)?;
        transforms::eval([&x, &sh, &sg])?;

        let x_buf = ctx.buffer_from_slice(&to_u16(&x)?)?;
        let sh_buf = ctx.buffer_from_slice(&to_u16(&sh)?)?;
        let sg_buf = ctx.buffer_from_slice(&to_u16(&sg)?)?;
        let logits_buf = ctx.alloc_buffer((s as usize) * (e as usize) * 4, StorageMode::Private)?;
        let idx_buf =
            ctx.alloc_buffer((s as usize) * (top_k as usize) * 4, StorageMode::Private)?;
        let wt_buf = ctx.alloc_buffer((s as usize) * (top_k as usize) * 4, StorageMode::Private)?;
        let inter_buf = ctx.alloc_buffer(
            (s as usize) * (top_k as usize) * (i_dim as usize) * 2,
            StorageMode::Private,
        )?;
        let out_buf = ctx.alloc_buffer((s as usize) * (d as usize) * 2, StorageMode::Private)?;
        let offsets = ctx.alloc_buffer((e as usize + 1) * 4, StorageMode::Private)?;
        let sorted_slots =
            ctx.alloc_buffer((s as usize) * (top_k as usize) * 4, StorageMode::Private)?;
        let expert_out = ctx.alloc_buffer(
            (s as usize) * (top_k as usize) * (d as usize) * 2,
            StorageMode::Private,
        )?;
        let params = MoeParams {
            s,
            d: d as u32,
            i: i_dim as u32,
            e: e as u32,
            top_k: top_k as u32,
            g: 64,
        };

        // Warmup + time OLD QMV MoE
        let mut b = ctx.begin_batch()?;
        encode_moe_router_topk(
            &mut b,
            &pipes,
            x_buf.view(),
            gate_w_buf.view(),
            logits_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            params,
        )?;
        b.commit_and_wait()?;

        let mut b = ctx.begin_batch()?;
        encode_moe_gate_up_swiglu_4b(
            &mut b,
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
            &mut b,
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
        b.commit_and_wait()?;

        let t0 = Instant::now();
        for _ in 0..4 {
            let mut b = ctx.begin_batch()?;
            encode_moe_gate_up_swiglu_4b(
                &mut b,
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
                &mut b,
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
            b.commit_and_wait()?;
        }
        let qmv_ms = t0.elapsed().as_secs_f64() * 1e3 / 4.0;

        // Warmup + time NEW Grouped MoE
        let mut b = ctx.begin_batch()?;
        encode_moe_grouped_prefill_4b(
            &mut b,
            &pipes,
            x_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            gw_buf.view(),
            gs_buf.view(),
            gb_buf.view(),
            uw_buf.view(),
            us_buf.view(),
            ub_buf.view(),
            dw_buf.view(),
            ds_buf.view(),
            db_buf.view(),
            sh_buf.view(),
            sg_buf.view(),
            offsets.view(),
            sorted_slots.view(),
            inter_buf.view(),
            expert_out.view(),
            out_buf.view(),
            params,
        )?;
        b.commit_and_wait()?;

        let t1 = Instant::now();
        for _ in 0..4 {
            let mut b = ctx.begin_batch()?;
            encode_moe_grouped_prefill_4b(
                &mut b,
                &pipes,
                x_buf.view(),
                idx_buf.view(),
                wt_buf.view(),
                gw_buf.view(),
                gs_buf.view(),
                gb_buf.view(),
                uw_buf.view(),
                us_buf.view(),
                ub_buf.view(),
                dw_buf.view(),
                ds_buf.view(),
                db_buf.view(),
                sh_buf.view(),
                sg_buf.view(),
                offsets.view(),
                sorted_slots.view(),
                inter_buf.view(),
                expert_out.view(),
                out_buf.view(),
                params,
            )?;
            b.commit_and_wait()?;
        }
        let grp_ms = t1.elapsed().as_secs_f64() * 1e3 / 4.0;

        println!(
            " S={s:>3} MoE 1L: Old QMV={qmv_ms:.2} ms (40L={:.0} ms) | New Grouped={grp_ms:.2} ms \
             (40L={:.0} ms) | Speedup={:.2}x",
            qmv_ms * 40.0,
            grp_ms * 40.0,
            qmv_ms / grp_ms
        );
    }

    // Time 1L GDN core at S=512 AND 1L QSA sparse indexed at S=512, kv_len=8192
    {
        let s = 512_u32;
        let in_stride = 12_352_u32;
        let proj = ctx.alloc_buffer((s * in_stride) as usize * 2, StorageMode::Private)?;
        let conv_a = ctx.alloc_buffer(3 * 8192 * 2, StorageMode::Private)?;
        let conv_b = ctx.alloc_buffer(3 * 8192 * 2, StorageMode::Private)?;
        let conv_w = ctx.alloc_buffer(4 * 8192 * 2, StorageMode::Private)?;
        let a_log = ctx.alloc_buffer(32 * 4, StorageMode::Private)?;
        let dt_b = ctx.alloc_buffer(32 * 4, StorageMode::Private)?;
        let nw = ctx.alloc_buffer(128 * 2, StorageMode::Private)?;
        let st = ctx.alloc_buffer(32 * 128 * 128 * 4, StorageMode::Private)?;
        let qb = ctx.alloc_buffer((s * 16 * 128) as usize * 2, StorageMode::Private)?;
        let kb = ctx.alloc_buffer((s * 16 * 128) as usize * 2, StorageMode::Private)?;
        let vb = ctx.alloc_buffer((s * 32 * 128) as usize * 2, StorageMode::Private)?;
        let gb = ctx.alloc_buffer((s * 32) as usize * 4, StorageMode::Private)?;
        let bb = ctx.alloc_buffer((s * 32) as usize * 4, StorageMode::Private)?;
        let yb = ctx.alloc_buffer((s * 32 * 128) as usize * 2, StorageMode::Private)?;
        let outb = ctx.alloc_buffer((s * 32 * 128) as usize * 2, StorageMode::Private)?;
        let gp = GdnParams {
            s,
            hk: 16,
            hv: 32,
            d: 128,
            conv_k: 4,
            in_stride,
            z_off: 8192,
            b_off: 12288,
            a_off: 12320,
            use_sigmoid: 1,
            eps: 1e-6,
        };
        let mut b = ctx.begin_batch()?;
        encode_gdn_core(
            &mut b,
            &pipes,
            proj.view(),
            conv_a.view(),
            conv_b.view(),
            conv_w.view(),
            a_log.view(),
            dt_b.view(),
            nw.view(),
            st.view(),
            st.view(),
            qb.view(),
            kb.view(),
            vb.view(),
            gb.view(),
            bb.view(),
            yb.view(),
            outb.view(),
            gp,
        )?;
        b.commit_and_wait()?;
        let t0 = Instant::now();
        for _ in 0..4 {
            let mut b = ctx.begin_batch()?;
            encode_gdn_core(
                &mut b,
                &pipes,
                proj.view(),
                conv_a.view(),
                conv_b.view(),
                conv_w.view(),
                a_log.view(),
                dt_b.view(),
                nw.view(),
                st.view(),
                st.view(),
                qb.view(),
                kb.view(),
                vb.view(),
                gb.view(),
                bb.view(),
                yb.view(),
                outb.view(),
                gp,
            )?;
            b.commit_and_wait()?;
        }
        let gdn_ms = t0.elapsed().as_secs_f64() * 1e3 / 4.0;
        println!(
            " S=512 GDN core 1L: {gdn_ms:.2} ms (30L={:.0} ms)",
            gdn_ms * 30.0
        );
    }

    {
        let s = 512_u32;
        let max_ctx = 8192_u32;
        let offset = 6144_u32;
        let in_stride = 10_880_u32;
        let proj = ctx.alloc_buffer((s * in_stride) as usize * 2, StorageMode::Private)?;
        let qw = ctx.alloc_buffer(256 * 2, StorageMode::Private)?;
        let kw = ctx.alloc_buffer(256 * 2, StorageMode::Private)?;
        let iqw = ctx.alloc_buffer(128 * 2, StorageMode::Private)?;
        let ikw = ctx.alloc_buffer(128 * 2, StorageMode::Private)?;
        let qbuf = ctx.alloc_buffer((s * 16 * 256) as usize * 2, StorageMode::Private)?;
        let qidx = ctx.alloc_buffer((s * 4 * 128) as usize * 2, StorageMode::Private)?;
        let kc = ctx.alloc_buffer((2 * max_ctx * 256) as usize * 2, StorageMode::Private)?;
        let vc = ctx.alloc_buffer((2 * max_ctx * 256) as usize * 2, StorageMode::Private)?;
        let pend = ctx.alloc_buffer(4 * 128 * 2, StorageMode::Private)?;
        let bkeys = ctx.alloc_buffer((max_ctx / 4) as usize * 128 * 2, StorageMode::Private)?;
        let scores = ctx.alloc_buffer((s * (max_ctx / 4)) as usize * 4, StorageMode::Private)?;
        let tids = ctx.alloc_buffer((s * 513 * 4) as usize * 4, StorageMode::Private)?;
        let outb = ctx.alloc_buffer((s * 16 * 256) as usize * 2, StorageMode::Private)?;
        let qp = QsaParams {
            s,
            hq: 16,
            hk: 2,
            d: 256,
            in_stride,
            k_off: 8192,
            v_off: 8704,
            rotary_dim: 64,
            offset,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
            scale: (256.0_f32).sqrt().recip(),
        };
        let ip = IndexerParams {
            s,
            in_stride,
            idx_off: 9216,
            n_heads: 4,
            head_dim: 128,
            rotary_dim: 64,
            r: 4,
            prev_offset: offset,
            n_blocks: (offset + s) / 4,
            block_topk: 512,
            eps: 1e-6,
            log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
            scale: (128.0_f32).sqrt().recip(),
        };
        let mut b = ctx.begin_batch()?;
        encode_qsa_indexer_update(
            &mut b,
            &pipes,
            proj.view(),
            ikw.view(),
            pend.view(),
            bkeys.view(),
            ip,
        )?;
        encode_qsa_indexed_gated(
            &mut b,
            &pipes,
            proj.view(),
            qw.view(),
            kw.view(),
            iqw.view(),
            qbuf.view(),
            qidx.view(),
            kc.view(),
            vc.view(),
            bkeys.view(),
            scores.view(),
            tids.view(),
            outb.view(),
            qp,
            ip,
        )?;
        b.commit_and_wait()?;
        let t0 = Instant::now();
        for _ in 0..4 {
            let mut b = ctx.begin_batch()?;
            encode_qsa_indexer_update(
                &mut b,
                &pipes,
                proj.view(),
                ikw.view(),
                pend.view(),
                bkeys.view(),
                ip,
            )?;
            encode_qsa_indexed_gated(
                &mut b,
                &pipes,
                proj.view(),
                qw.view(),
                kw.view(),
                iqw.view(),
                qbuf.view(),
                qidx.view(),
                kc.view(),
                vc.view(),
                bkeys.view(),
                scores.view(),
                tids.view(),
                outb.view(),
                qp,
                ip,
            )?;
            b.commit_and_wait()?;
        }
        let qsa_ms = t0.elapsed().as_secs_f64() * 1e3 / 4.0;
        println!(
            " S=512 QSA Sparse (kv=6656) 1L: {qsa_ms:.2} ms (10L={:.0} ms)",
            qsa_ms * 10.0
        );
    }

    Ok(())
}
