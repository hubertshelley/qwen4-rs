//! Micro-benchmark and numerical verification harness for `tensa-ops` CUDA kernels on NVIDIA GPUs.
//!
//! Run on a CUDA host with:
//! `cargo run --release -p tensa-ops --features cuda --example cuda_bench`
#![allow(
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

#[cfg(not(feature = "cuda"))]
fn main() {
    println!("Build with `--features cuda` on an NVIDIA GPU host to run cuda_bench.");
}

#[cfg(feature = "cuda")]
fn main() {
    use std::time::Instant;

    use half::bf16;
    use tensa_core::Placement;
    use tensa_cuda::ModelCudaRuntime;
    use tensa_ops::cuda::{SharedBf16Ops, SharedF32Ops, TENSA_OPS_CUDA_BUNDLE};

    let rt = ModelCudaRuntime::open(&TENSA_OPS_CUDA_BUNDLE).expect("open CUDA runtime");
    let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("SharedBf16Ops");
    let f32_ops = SharedF32Ops::for_runtime(&rt).expect("SharedF32Ops");
    println!(
        "Device: {} | SM {:?} | {} SMs | tensor_cores={}",
        rt.device_name(),
        rt.compute_capability(),
        rt.sm_count(),
        bf16_ops.supports_nax()
    );

    // Helper: wire buffers so all benchmarked tensors live in HBM2e/HBM3
    let wire = |bufs: &[&tensa_cuda::SharedBuffer]| {
        let mut res = rt.new_residency_set(bufs.len());
        for b in bufs {
            res.add_buffer(b);
        }
        res.commit();
        res
    };

    // 1. BF16 GEMV (decode shape: M=1, K=4096, N=4096 & K=2048, N=12288)
    for &(k, n) in &[(2048usize, 2048usize), (4096, 4096), (2048, 12288)] {
        let x_bf: Vec<u16> = (0..k)
            .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05).to_bits())
            .collect();
        let w_bf: Vec<u16> = (0..n * k)
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.03).to_bits())
            .collect();
        let x = rt.buffer_from_slice(&x_bf).unwrap();
        let w = rt.buffer_from_slice(&w_bf).unwrap();
        let y = rt.alloc_buffer(n * 2).unwrap();
        let _res = wire(&[&x, &w, &y]);

        // Warmup
        for _ in 0..10 {
            let b = rt.begin_batch().unwrap();
            bf16_ops
                .linear_bf16(&b, x.as_slice(), &w, None, y.as_slice(), 1, k, n, true)
                .unwrap();
            b.commit_and_wait().unwrap();
        }
        let iters = 200;
        let t0 = Instant::now();
        let b = rt.begin_batch().unwrap();
        for _ in 0..iters {
            bf16_ops
                .linear_bf16(&b, x.as_slice(), &w, None, y.as_slice(), 1, k, n, true)
                .unwrap();
        }
        b.commit_and_wait().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (n * k + k + n) as f64 * 2.0;
        let gbs = bytes / (us * 1e3);
        println!("bf16_gemv  M=1    K={k:<5} N={n:<5} : {us:7.2} us | {gbs:7.1} GB/s");
    }

    // 2. BF16 GEMM (prefill/vision/DiT shapes)
    for &(m, k, n) in &[
        (512usize, 2048usize, 2048usize),
        (1024, 2048, 4096),
        (2048, 4096, 4096),
    ] {
        let x = rt.alloc_buffer(m * k * 2).unwrap();
        let w = rt.alloc_buffer(n * k * 2).unwrap();
        let y = rt.alloc_buffer(m * n * 2).unwrap();
        let _res = wire(&[&x, &w, &y]);
        for _ in 0..5 {
            let b = rt.begin_batch().unwrap();
            bf16_ops
                .linear_bf16(&b, x.as_slice(), &w, None, y.as_slice(), m, k, n, true)
                .unwrap();
            b.commit_and_wait().unwrap();
        }
        let iters = 50;
        let t0 = Instant::now();
        let b = rt.begin_batch().unwrap();
        for _ in 0..iters {
            bf16_ops
                .linear_bf16(&b, x.as_slice(), &w, None, y.as_slice(), m, k, n, true)
                .unwrap();
        }
        b.commit_and_wait().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let tflops = (2.0 * m as f64 * n as f64 * k as f64) / (us * 1e6);
        println!("bf16_gemm  M={m:<4} K={k:<5} N={n:<5} : {us:7.2} us | {tflops:7.2} TFLOPS");
    }

    // 3. Affine Q8 & Q4 QMV (decode M=1) and QMM (prefill M=512)
    for bits in [8u8, 4u8] {
        let (k, n, gs) = (4096usize, 4096usize, 64usize);
        let packed_k = if bits == 8 { k } else { k / 2 };
        let ng = k / gs;
        let x = rt.alloc_buffer(512 * k * 2).unwrap();
        let wq = rt.alloc_buffer(n * packed_k).unwrap();
        let sc = rt.alloc_buffer(n * ng * 2).unwrap();
        let zr = rt.alloc_buffer(n * ng * 2).unwrap();
        let y = rt.alloc_buffer(512 * n * 2).unwrap();
        let _res = wire(&[&x, &wq, &sc, &zr, &y]);

        // M=1 QMV
        for _ in 0..10 {
            let b = rt.begin_batch().unwrap();
            bf16_ops
                .linear_affine_quantized(
                    &b,
                    x.subslice(0, k * 2).unwrap(),
                    &wq,
                    &sc,
                    &zr,
                    None,
                    y.subslice(0, n * 2).unwrap(),
                    1,
                    k,
                    n,
                    gs,
                    bits,
                )
                .unwrap();
            b.commit_and_wait().unwrap();
        }
        let iters = 200;
        let t0 = Instant::now();
        let b = rt.begin_batch().unwrap();
        for _ in 0..iters {
            bf16_ops
                .linear_affine_quantized(
                    &b,
                    x.subslice(0, k * 2).unwrap(),
                    &wq,
                    &sc,
                    &zr,
                    None,
                    y.subslice(0, n * 2).unwrap(),
                    1,
                    k,
                    n,
                    gs,
                    bits,
                )
                .unwrap();
        }
        b.commit_and_wait().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (n * packed_k + n * ng * 4 + k * 2 + n * 2) as f64;
        println!(
            "qmv_{bits}b     M=1    K={k:<5} N={n:<5} : {us:7.2} us | {:7.1} GB/s",
            bytes / (us * 1e3)
        );

        // M=512 QMM
        for _ in 0..5 {
            let b = rt.begin_batch().unwrap();
            bf16_ops
                .linear_affine_quantized(
                    &b,
                    x.as_slice(),
                    &wq,
                    &sc,
                    &zr,
                    None,
                    y.as_slice(),
                    512,
                    k,
                    n,
                    gs,
                    bits,
                )
                .unwrap();
            b.commit_and_wait().unwrap();
        }
        let iters = 50;
        let t0 = Instant::now();
        let b = rt.begin_batch().unwrap();
        for _ in 0..iters {
            bf16_ops
                .linear_affine_quantized(
                    &b,
                    x.as_slice(),
                    &wq,
                    &sc,
                    &zr,
                    None,
                    y.as_slice(),
                    512,
                    k,
                    n,
                    gs,
                    bits,
                )
                .unwrap();
        }
        b.commit_and_wait().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let tflops = (2.0 * 512.0 * n as f64 * k as f64) / (us * 1e6);
        println!("qmm_{bits}b     M=512  K={k:<5} N={n:<5} : {us:7.2} us | {tflops:7.2} TFLOPS");
    }

    // 4. FP32 GEMV + GEMM (IndexTTS / BigVGAN / AudioVAE shapes)
    {
        let (m, k, n) = (512usize, 1024usize, 4096usize);
        let x = rt.alloc_buffer(m * k * 4).unwrap();
        let w = rt.alloc_buffer(n * k * 4).unwrap();
        let y = rt.alloc_buffer(m * n * 4).unwrap();
        let dummy = rt.alloc_buffer(64).unwrap();
        let _res = wire(&[&x, &w, &y, &dummy]);

        let k_u = k as u32;
        let n_u = n as u32;
        let m_u = m as u32;
        let no_bias = 0u32;

        // f32_gemv
        for _ in 0..10 {
            let b = rt.begin_batch().unwrap();
            b.set_pipeline(f32_ops.f32_gemv());
            b.set_buffer(0, &x, 0);
            b.set_buffer(1, &w, 0);
            b.set_buffer(2, &dummy, 0);
            b.set_buffer(3, &y, 0);
            b.set_bytes(4, &k_u);
            b.set_bytes(5, &n_u);
            b.set_bytes(6, &no_bias);
            b.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
            b.commit_and_wait().unwrap();
        }
        let iters = 200;
        let t0 = Instant::now();
        let b = rt.begin_batch().unwrap();
        for _ in 0..iters {
            b.set_pipeline(f32_ops.f32_gemv());
            b.set_buffer(0, &x, 0);
            b.set_buffer(1, &w, 0);
            b.set_buffer(2, &dummy, 0);
            b.set_buffer(3, &y, 0);
            b.set_bytes(4, &k_u);
            b.set_bytes(5, &n_u);
            b.set_bytes(6, &no_bias);
            b.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }
        b.commit_and_wait().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (n * k + k + n) as f64 * 4.0;
        println!(
            "f32_gemv   M=1    K={k:<5} N={n:<5} : {us:7.2} us | {:7.1} GB/s",
            bytes / (us * 1e3)
        );

        // f32_gemm_nax (64x64x16 register-blocked exact IEEE FP32)
        let f32_pso = f32_ops.f32_gemm_nax().unwrap_or_else(|| f32_ops.f32_gemm());
        let f32_tile = if f32_ops.f32_gemm_nax().is_some() {
            64
        } else {
            32
        };
        for _ in 0..5 {
            let b = rt.begin_batch().unwrap();
            b.set_pipeline(f32_pso);
            b.set_buffer(0, &x, 0);
            b.set_buffer(1, &w, 0);
            b.set_buffer(2, &dummy, 0);
            b.set_buffer(3, &y, 0);
            b.set_bytes(4, &m_u);
            b.set_bytes(5, &k_u);
            b.set_bytes(6, &n_u);
            b.set_bytes(7, &no_bias);
            b.dispatch_threadgroups((n.div_ceil(f32_tile), m.div_ceil(f32_tile), 1), (128, 1, 1));
            b.commit_and_wait().unwrap();
        }
        let iters = 50;
        let t0 = Instant::now();
        let b = rt.begin_batch().unwrap();
        for _ in 0..iters {
            b.set_pipeline(f32_pso);
            b.set_buffer(0, &x, 0);
            b.set_buffer(1, &w, 0);
            b.set_buffer(2, &dummy, 0);
            b.set_buffer(3, &y, 0);
            b.set_bytes(4, &m_u);
            b.set_bytes(5, &k_u);
            b.set_bytes(6, &n_u);
            b.set_bytes(7, &no_bias);
            b.dispatch_threadgroups((n.div_ceil(f32_tile), m.div_ceil(f32_tile), 1), (128, 1, 1));
        }
        b.commit_and_wait().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let tflops = (2.0 * m as f64 * n as f64 * k as f64) / (us * 1e6);
        println!("f32_gemm   M={m:<4} K={k:<5} N={n:<5} : {us:7.2} us | {tflops:7.2} TFLOPS");
    }

    // 5. RMSNorm BF16
    {
        let (rows, d) = (1024usize, 4096usize);
        let x = rt.alloc_buffer(rows * d * 2).unwrap();
        let w = rt.alloc_buffer(d * 2).unwrap();
        let y = rt.alloc_buffer(rows * d * 2).unwrap();
        let _res = wire(&[&x, &w, &y]);
        for _ in 0..10 {
            let b = rt.begin_batch().unwrap();
            bf16_ops
                .rmsnorm_bf16(&b, x.as_slice(), &w, y.as_slice(), rows, d, 1e-6)
                .unwrap();
            b.commit_and_wait().unwrap();
        }
        let iters = 200;
        let t0 = Instant::now();
        let b = rt.begin_batch().unwrap();
        for _ in 0..iters {
            bf16_ops
                .rmsnorm_bf16(&b, x.as_slice(), &w, y.as_slice(), rows, d, 1e-6)
                .unwrap();
        }
        b.commit_and_wait().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (2 * rows * d + d) as f64 * 2.0;
        println!(
            "rmsnorm    R={rows:<4} D={d:<5}         : {us:7.2} us | {:7.1} GB/s",
            bytes / (us * 1e3)
        );
    }

    let _ = Placement::Device;
}
