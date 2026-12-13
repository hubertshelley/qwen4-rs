//! Runs the backend-neutral conformance suite on [`tensa_cuda::CudaContext`].

tensa_conformance::backend_conformance_suite!(
    #[ignore = "requires an NVIDIA GPU with CUDA driver"]
    tensa_cuda::CudaContext
);
