//! Runs the shared backend conformance suite (`qwen4-rs-conformance`) on the CUDA device.
//!
//! Requires an NVIDIA GPU with the CUDA driver and NVRTC libraries, so the suite is ignored by
//! default; `make cuda-test` runs it with `--ignored` on the CUDA test host.

qwen4_rs_conformance::conformance_suite!(
    #[ignore = "requires an NVIDIA GPU with the CUDA driver and NVRTC"]
    qwen4_rs_backend_cuda::CudaContext
);
