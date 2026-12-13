//! Runs the Qwen4 kernel conformance suite against `tensa-metal` (macOS) and `tensa-cuda`
//! (when the `cuda` feature is enabled).

#[cfg(target_os = "macos")]
mod metal {
    qwen4_rs_conformance::conformance_suite!(tensa_metal::MetalContext);
}

#[cfg(feature = "cuda")]
mod cuda {
    qwen4_rs_conformance::conformance_suite!(
        #[ignore = "requires an NVIDIA GPU with CUDA driver"]
        tensa_cuda::CudaContext
    );
}
