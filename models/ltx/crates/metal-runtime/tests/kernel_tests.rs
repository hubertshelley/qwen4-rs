//! Numerical verification tests for both Metal 4 NAX and portable Metal 3 compute kernels.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::cast_precision_loss)]

use std::{collections::BTreeMap, fs, sync::Arc};

use half::bf16;
use ltx_metal_runtime::{LinearWeight, MetalContext, MetalOps, SafetensorsReader, ScratchArena};

fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
    bits * 2.0 - 1.0
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn cpu_fwht_block(data: &mut [f64], group_size: usize) {
    // Exact Regular Hadamard H_4^{\otimes k} / sqrt(G) matching
    // `comfy_kitchen/tensor/int8_utils.py`.
    let inv_sqrt = 1.0 / (group_size as f64).sqrt();
    let is_pow4 =
        group_size >= 4 && group_size.is_power_of_two() && (group_size & 0x5555_5555) != 0;
    for chunk in data.chunks_exact_mut(group_size) {
        if is_pow4 {
            let mut stride = 1;
            while stride < group_size {
                for base in (0..group_size).step_by(stride * 4) {
                    for off in 0..stride {
                        let a = chunk[base + off];
                        let b = chunk[base + off + stride];
                        let c = chunk[base + off + 2 * stride];
                        let d = chunk[base + off + 3 * stride];
                        let s = (a + b) + (c + d);
                        chunk[base + off] = s - 2.0 * d;
                        chunk[base + off + stride] = s - 2.0 * c;
                        chunk[base + off + 2 * stride] = s - 2.0 * b;
                        chunk[base + off + 3 * stride] = s - 2.0 * a;
                    }
                }
                stride <<= 2;
            }
        } else {
            let mut stride = 1;
            while stride < group_size {
                for base in (0..group_size).step_by(stride * 2) {
                    for off in 0..stride {
                        let a = chunk[base + off];
                        let b = chunk[base + off + stride];
                        chunk[base + off] = a + b;
                        chunk[base + off + stride] = a - b;
                    }
                }
                stride <<= 1;
            }
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

fn run_convrot_suite(ctx: Arc<MetalContext>) {
    let ops = MetalOps::new(ctx.clone()).unwrap();
    let arena = ScratchArena::new(&ctx, 16 * 1024 * 1024).unwrap();
    let mut seed = 42u64;

    // Cover GEMV (M=1), NAX-32 non-aligned (M=37, N=71), and NAX-64 large tile (M=131, N=133).
    for &(m, k, n, g) in &[
        (1, 256, 71, 64),
        (37, 256, 71, 256),
        (131, 512, 133, 256),
        (16, 1024, 64, 1024),
    ] {
        let x_f32: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut seed)).collect();
        let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        // Generate original unrotated weight W[N, K], then apply ConvRot offline:
        // W_rot = W @ H^T, quantize each row to INT8 with per-row absmax scale.
        let w_orig: Vec<f64> = (0..n * k)
            .map(|_| f64::from(lcg_f32(&mut seed)) * 0.5)
            .collect();
        let bias_f32: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed) * 0.1).collect();
        let bias_bf16: Vec<bf16> = bias_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        let mut w_rot = w_orig.clone();
        for row in w_rot.chunks_exact_mut(k) {
            cpu_fwht_block(row, g);
        }

        let mut w_i8 = vec![0i8; n * k];
        let mut scales = vec![0.0_f32; n];
        for r in 0..n {
            let row = &w_rot[r * k..(r + 1) * k];
            let max_abs = row
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1e-8);
            let sc = (max_abs / 127.0) as f32;
            scales[r] = sc;
            for c in 0..k {
                #[allow(clippy::cast_possible_truncation)]
                let q = (row[c] / f64::from(sc)).round().clamp(-127.0, 127.0) as i8;
                w_i8[r * k + c] = q;
            }
        }

        // CPU ground truth against original unrotated W: Y = X @ W^T + bias.
        let mut ref_y = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = f64::from(bias_f32[c]);
                for kk in 0..k {
                    acc += f64::from(x_bf16[r * k + kk].to_f32()) * w_orig[c * k + kk];
                }
                ref_y[r * n + c] = acc as f32;
            }
        }

        let x_buf = ctx.buffer_from_slice(&x_bf16).unwrap();
        let y_buf = ctx.alloc_buffer(m * n * 2).unwrap();
        let lin = LinearWeight::Int8 {
            weight: ctx.buffer_from_slice(&w_i8).unwrap(),
            scale: ctx.buffer_from_slice(&scales).unwrap(),
            bias: Some(ctx.buffer_from_slice(&bias_bf16).unwrap()),
            in_features: k,
            out_features: n,
            convrot_group_size: Some(g),
        };

        arena.reset();
        let batch = ctx.begin_batch().unwrap();
        ops.linear(&batch, &arena, x_buf.as_slice(), &lin, y_buf.as_slice(), m)
            .unwrap();
        batch.commit_and_wait().unwrap();

        let got_bf16: Vec<bf16> = y_buf.read_vec(0, m * n).unwrap();
        let got: Vec<f32> = got_bf16.into_iter().map(bf16::to_f32).collect();

        let cos = cosine_sim(&got, &ref_y);
        assert!(
            cos > 0.999,
            "INT8-ConvRot failed (nax={}, m={m}, k={k}, n={n}, g={g}): cos={cos:.6}",
            ctx.supports_nax()
        );
    }
}

fn run_flash_sdpa_suite(ctx: Arc<MetalContext>) {
    let ops = MetalOps::new(ctx.clone()).unwrap();
    let mut seed = 1337u64;

    // Test Self-Attn (D=128 video), Cross-Attn (L_q != L_k, D=64 audio), and Causal GQA (Gemma).
    for &(l_q, l_k, h_q, h_kv, d, is_causal) in &[
        (37, 37, 4, 4, 128, false),
        (29, 53, 4, 4, 64, false),
        (33, 33, 8, 2, 128, true),
        (5, 19, 4, 2, 64, false),
    ] {
        let q_bf16: Vec<bf16> = (0..l_q * h_q * d)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();
        let k_bf16: Vec<bf16> = (0..l_k * h_kv * d)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();
        let v_bf16: Vec<bf16> = (0..l_k * h_kv * d)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();

        let scale = 1.0 / (d as f32).sqrt();
        let mut ref_out = vec![0.0_f32; l_q * h_q * d];
        let gqa = h_q / h_kv;

        for h in 0..h_q {
            let kvh = h / gqa;
            for qi in 0..l_q {
                let k_lim = if is_causal { (qi + 1).min(l_k) } else { l_k };
                let mut scores = vec![0.0_f64; k_lim];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..k_lim {
                    let mut dot = 0.0_f64;
                    for dd in 0..d {
                        let qv = f64::from(q_bf16[(qi * h_q + h) * d + dd].to_f32());
                        let kv = f64::from(k_bf16[(ki * h_kv + kvh) * d + dd].to_f32());
                        dot += qv * kv;
                    }
                    let s = dot * f64::from(scale);
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for dd in 0..d {
                    let mut acc = 0.0_f64;
                    for ki in 0..k_lim {
                        let vv = f64::from(v_bf16[(ki * h_kv + kvh) * d + dd].to_f32());
                        acc += (scores[ki] / sum) * vv;
                    }
                    ref_out[(qi * h_q + h) * d + dd] = acc as f32;
                }
            }
        }

        let q_buf = ctx.buffer_from_slice(&q_bf16).unwrap();
        let k_buf = ctx.buffer_from_slice(&k_bf16).unwrap();
        let v_buf = ctx.buffer_from_slice(&v_bf16).unwrap();
        let out_buf = ctx.alloc_buffer(l_q * h_q * d * 2).unwrap();

        let batch = ctx.begin_batch().unwrap();
        ops.flash_sdpa(
            &batch,
            q_buf.as_slice(),
            k_buf.as_slice(),
            v_buf.as_slice(),
            out_buf.as_slice(),
            l_q,
            l_k,
            h_q,
            h_kv,
            d,
            scale,
            is_causal,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let got: Vec<f32> = out_buf
            .read_vec::<bf16>(0, l_q * h_q * d)
            .unwrap()
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let cos = cosine_sim(&got, &ref_out);
        let err = max_abs_err(&got, &ref_out);
        assert!(
            cos > 0.9995 && err < 0.02,
            "flash_sdpa failed (nax={}, l_q={l_q}, l_k={l_k}, d={d}, causal={is_causal}): \
             cos={cos:.6} max_err={err:.5}",
            ctx.supports_nax()
        );
    }
}

#[test]
fn int8_convrot_matches_cpu_on_metal4_and_metal3() {
    let ctx_auto = Arc::new(MetalContext::new().unwrap());
    run_convrot_suite(ctx_auto);

    let ctx_m3 = Arc::new(MetalContext::new_metal3().unwrap());
    assert!(!ctx_m3.supports_nax());
    run_convrot_suite(ctx_m3);
}

#[test]
fn flash_sdpa_matches_cpu_on_metal4_and_metal3() {
    let ctx_auto = Arc::new(MetalContext::new().unwrap());
    run_flash_sdpa_suite(ctx_auto);

    let ctx_m3 = Arc::new(MetalContext::new_metal3().unwrap());
    run_flash_sdpa_suite(ctx_m3);
}

#[test]
fn fwht_is_exact_involution() {
    let ctx = Arc::new(MetalContext::new().unwrap());
    let ops = MetalOps::new(ctx.clone()).unwrap();
    let mut seed = 99u64;

    for &g in &[64usize, 256, 1024] {
        let m = 7;
        let k = g * 2;
        let x: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed)))
            .collect();
        let buf_x = ctx.buffer_from_slice(&x).unwrap();
        let buf_y = ctx.alloc_buffer(m * k * 2).unwrap();

        let batch = ctx.begin_batch().unwrap();
        ops.fwht_block(&batch, buf_x.as_slice(), buf_y.as_slice(), m, k, g)
            .unwrap();
        ops.barrier(&batch);
        // Apply FWHT a second time in-place: H(H(x)) == x.
        ops.fwht_block(&batch, buf_y.as_slice(), buf_y.as_slice(), m, k, g)
            .unwrap();
        batch.commit_and_wait().unwrap();

        let orig: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
        let back: Vec<f32> = buf_y
            .read_vec::<bf16>(0, m * k)
            .unwrap()
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let cos = cosine_sim(&orig, &back);
        assert!(cos > 0.9998, "FWHT involution failed for G={g}: cos={cos}");
    }
}

#[test]
fn rmsnorm_adaln_residual_gelu_and_split_rope() {
    let ctx = Arc::new(MetalContext::new().unwrap());
    let ops = MetalOps::new(ctx.clone()).unwrap();
    let mut seed = 777u64;

    // 1. RMSNorm + AdaLN + Residual Gate Add
    let rows = 5;
    let dim = 256;
    let eps = 1e-6_f32;
    let x_bf16: Vec<bf16> = (0..rows * dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed)))
        .collect();
    let sc_bf16: Vec<bf16> = (0..dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.2))
        .collect();
    let sh_bf16: Vec<bf16> = (0..dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.2))
        .collect();
    let gate_bf16: Vec<bf16> = (0..dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
        .collect();

    let x_buf = ctx.buffer_from_slice(&x_bf16).unwrap();
    let sc_buf = ctx.buffer_from_slice(&sc_bf16).unwrap();
    let sh_buf = ctx.buffer_from_slice(&sh_bf16).unwrap();
    let g_buf = ctx.buffer_from_slice(&gate_bf16).unwrap();
    let norm_buf = ctx.alloc_buffer(rows * dim * 2).unwrap();
    let out_buf = ctx.alloc_buffer(rows * dim * 2).unwrap();

    let batch = ctx.begin_batch().unwrap();
    ops.rmsnorm_adaln(
        &batch,
        x_buf.as_slice(),
        sc_buf.as_slice(),
        sh_buf.as_slice(),
        norm_buf.as_slice(),
        rows,
        dim,
        eps,
        false,
    )
    .unwrap();
    ops.barrier(&batch);
    ops.residual_gate_add(
        &batch,
        x_buf.as_slice(),
        norm_buf.as_slice(),
        g_buf.as_slice(),
        out_buf.as_slice(),
        rows,
        dim,
        false,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let mut ref_out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let mut sum_sq = 0.0_f32;
        for d in 0..dim {
            let v = x_bf16[r * dim + d].to_f32();
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
        for d in 0..dim {
            let xv = x_bf16[r * dim + d].to_f32();
            let nv = xv * inv_rms * (1.0 + sc_bf16[d].to_f32()) + sh_bf16[d].to_f32();
            ref_out[r * dim + d] = xv + gate_bf16[d].to_f32() * nv;
        }
    }
    let got: Vec<f32> = out_buf
        .read_vec::<bf16>(0, rows * dim)
        .unwrap()
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    assert!(cosine_sim(&got, &ref_out) > 0.9999);

    // 2. Split-RoPE preserves vector norm per head
    let seq = 8;
    let heads = 4;
    let head_dim = 64;
    let freqs = ltx_core::precompute_1d_split_rope(
        &(0..seq).map(|i| i as f64 * 0.04).collect::<Vec<_>>(),
        10_000.0,
        20.0,
        heads * head_dim,
    )
    .unwrap();
    let q_init: Vec<bf16> = (0..seq * heads * head_dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed)))
        .collect();
    let q_buf = ctx.buffer_from_slice(&q_init).unwrap();
    let cos_buf = ctx.buffer_from_slice(&freqs.cos).unwrap();
    let sin_buf = ctx.buffer_from_slice(&freqs.sin).unwrap();

    let batch = ctx.begin_batch().unwrap();
    ops.apply_split_rope(
        &batch,
        q_buf.as_slice(),
        cos_buf.as_slice(),
        sin_buf.as_slice(),
        seq,
        heads,
        head_dim,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let q_rot: Vec<f32> = q_buf
        .read_vec::<bf16>(0, q_init.len())
        .unwrap()
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let norm_before: f32 = q_init.iter().map(|v| v.to_f32().powi(2)).sum();
    let norm_after: f32 = q_rot.iter().map(|v| v.powi(2)).sum();
    assert!((norm_before - norm_after).abs() / norm_before < 1e-2);
}

#[test]
fn safetensors_comfy_quant_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic_convrot.safetensors");

    let w_bytes: Vec<u8> = (0..64 * 256).map(|i| ((i % 251) as i8) as u8).collect();
    let s_vals: Vec<f32> = (0..64).map(|i| 0.01 + i as f32 * 0.001).collect();
    let s_bytes: Vec<u8> = s_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cq_bytes = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;

    let mut header = BTreeMap::new();
    let mut off = 0usize;
    header.insert(
        "blocks.0.attn1.to_q.weight",
        serde_json::json!({"dtype":"I8","shape":[64,256],"data_offsets":[off, off + w_bytes.len()]}),
    );
    off += w_bytes.len();
    header.insert(
        "blocks.0.attn1.to_q.weight_scale",
        serde_json::json!({"dtype":"F32","shape":[64,1],"data_offsets":[off, off + s_bytes.len()]}),
    );
    off += s_bytes.len();
    header.insert(
        "blocks.0.attn1.to_q.comfy_quant",
        serde_json::json!({"dtype":"U8","shape":[cq_bytes.len()],"data_offsets":[off, off + cq_bytes.len()]}),
    );

    let hdr_json = serde_json::to_vec(&header).unwrap();
    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_json);
    file_bytes.extend_from_slice(&w_bytes);
    file_bytes.extend_from_slice(&s_bytes);
    file_bytes.extend_from_slice(cq_bytes);
    fs::write(&path, file_bytes).unwrap();

    let ctx = MetalContext::new().unwrap();
    let reader = SafetensorsReader::open_file(&path).unwrap();
    let summary = reader.inspect_summary().unwrap();
    assert_eq!(summary.total_tensors, 3);
    assert_eq!(summary.comfy_quant_layers, 1);

    let lin = reader.load_linear(&ctx, "blocks.0.attn1.to_q").unwrap();
    assert_eq!(lin.in_features(), 256);
    assert_eq!(lin.out_features(), 64);
    assert_eq!(lin.convrot_group_size(), Some(256));
}
