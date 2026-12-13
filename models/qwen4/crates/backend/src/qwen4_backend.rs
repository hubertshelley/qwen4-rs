//! Qwen4-specific backend contract (`Qwen4Backend`), launch heuristics (`LaunchTuning`,
//! `SimdgroupRows`), and Metal / CUDA kernel library bindings (`clade:RFC-109`, `clade:DES-439`).

use tensa_core::{Backend, Result};

/// Qwen4-specific launch heuristics consulted by [`crate::Qwen4Kernels`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchTuning {
    /// `m == 1` projections with at most this many output rows use the one-row-per-SIMD-group
    /// matrix-vector kernel, which launches 4x more threadgroups to keep wide GPUs busy.
    pub narrow_qmv_max_n: u32,
    /// Minimum input width for the narrow matrix-vector kernel (`0` disables the floor).
    pub narrow_qmv_min_k: u32,
    /// SIMD groups of one threadgroup splitting the input dimension of an `m == 1` projection in
    /// the narrow range (`qmv_splitk_*`).
    pub qmv_split_k_warps: u32,
    /// Output rows per SIMD group of the warp-per-rows decode kernels.
    pub rows: SimdgroupRows,
    /// Open decode and MTP batches with `concurrent: true` so backends with DAG graphs (CUDA)
    /// overlap independent kernels between explicit barriers.
    pub concurrent_decode: bool,
    /// Fuse HC deferred inject + grouped RMSNorm + `hc.down` into one kernel (`S = 1..=4`).
    pub fuse_hc_inject_norm_down: bool,
    /// Fuse MoE router matvec + top-k softmax into one multi-block kernel (`S <= 16`).
    pub fuse_moe_router_topk: bool,
    /// Fuse `shared_expert.down_proj` into `moe_down_combine_4b` (`S = 1..=4`).
    pub fuse_moe_shared_down: bool,
    /// Use multi-block argmax over large vocabularies (`S <= 16`).
    pub multiblock_argmax: bool,
}

/// Output rows each SIMD group computes in Qwen4's warp-per-rows decode kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimdgroupRows {
    /// `moe_router_matvec_bf16_native` router logits.
    pub moe_router: u32,
    /// `moe_gate_up_swiglu_qmv_4b` intermediate rows (one gate and one up row each).
    pub moe_gate_up: u32,
    /// `moe_down_combine_qmv_4b` output rows.
    pub moe_down: u32,
    /// `moe_shared_gate_up_swiglu_*` activation rows (one gate and one up row each).
    pub moe_shared: u32,
    /// `hc_up_post_mix_*` output columns, indexed by token count `S - 1` for `S = 1..=4`.
    pub hc_up: [u32; 4],
}

impl LaunchTuning {
    /// Whether an `m == 1` projection of shape `[out_dim, in_dim]` should use the narrow kernel.
    #[must_use]
    pub const fn prefer_narrow_qmv(self, out_dim: u32, in_dim: u32) -> bool {
        out_dim <= self.narrow_qmv_max_n && in_dim >= self.narrow_qmv_min_k
    }
}

/// Extension of [`tensa_core::Backend`] supplying Qwen4's kernel library and launch heuristics.
pub trait Qwen4Backend: Backend {
    /// Loads Qwen4's compiled shader/kernel library onto this GPU device context.
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError::Pipeline`] if kernel loading or compilation fails.
    fn load_qwen4_library(&self) -> Result<Self::Library>;

    /// Qwen4 launch heuristics tuned for this device.
    fn launch_tuning(&self) -> LaunchTuning;
}

#[cfg(target_os = "macos")]
mod metal_impl {
    use tensa_core::Result;
    use tensa_metal::{GpuProfile, MetalContext, MetalLibrary};

    use super::{LaunchTuning, Qwen4Backend, SimdgroupRows};

    include!(concat!(env!("OUT_DIR"), "/qwen4_metallib.rs"));

    /// Computes Qwen4 Metal launch heuristics from the detected Apple Silicon GPU profile.
    #[must_use]
    pub const fn metal_launch_tuning(profile: GpuProfile) -> LaunchTuning {
        let narrow_qmv_max_n = if profile.is_ultra {
            2048
        } else if profile.is_max {
            1024
        } else {
            512
        };
        LaunchTuning {
            narrow_qmv_max_n,
            narrow_qmv_min_k: if profile.is_wide_gpu { 0 } else { 4096 },
            qmv_split_k_warps: 1,
            rows: SimdgroupRows {
                moe_router: 4,
                moe_gate_up: 2,
                moe_down: 4,
                moe_shared: 2,
                hc_up: [4, 4, 4, 2],
            },
            concurrent_decode: false,
            fuse_hc_inject_norm_down: false,
            fuse_moe_router_topk: false,
            fuse_moe_shared_down: false,
            multiblock_argmax: false,
        }
    }

    impl Qwen4Backend for MetalContext {
        fn load_qwen4_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&QWEN4_METALLIB)
        }

        fn launch_tuning(&self) -> LaunchTuning {
            metal_launch_tuning(self.gpu_profile())
        }
    }

    #[cfg(test)]
    mod tests {
        use tensa_metal::GpuProfile;

        use super::metal_launch_tuning;

        #[test]
        fn test_should_derive_qwen4_metal_launch_tuning_from_gpu_profile() {
            let m1_ultra = GpuProfile::from_device_caps("Apple M1 Ultra", false, false);
            let t1 = metal_launch_tuning(m1_ultra);
            assert_eq!(t1.narrow_qmv_max_n, 2048);
            assert!(t1.prefer_narrow_qmv(2048, 2048));
            assert!(!t1.prefer_narrow_qmv(4096, 2048));

            let m2_max = GpuProfile::from_device_caps("Apple M2 Max", true, false);
            let t2 = metal_launch_tuning(m2_max);
            assert_eq!(t2.narrow_qmv_max_n, 1024);
            assert!(t2.prefer_narrow_qmv(1024, 2048));
            assert!(!t2.prefer_narrow_qmv(2048, 2048));

            let m5_pro = GpuProfile::from_device_caps("Apple M5 Pro", true, true);
            let t5 = metal_launch_tuning(m5_pro);
            assert_eq!(t5.narrow_qmv_max_n, 512);
            assert!(t5.prefer_narrow_qmv(260, 8192));
            assert!(!t5.prefer_narrow_qmv(512, 2048));
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use tensa_core::{CudaSourceBundle, Result};
    use tensa_cuda::{CudaContext, CudaLibrary};

    use super::{LaunchTuning, Qwen4Backend, SimdgroupRows};

    const NARROW_QMV_BLOCKS_PER_SM: u32 = 4;
    const QMV_SPLIT_K_WARPS: u32 = 4;

    /// Embedded Qwen4 CUDA C++ kernel bundle compiled via NVRTC on first load.
    pub const QWEN4_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
        name: "qwen4_kernels.cu",
        prelude_name: "common.cuh",
        prelude: include_str!("../kernels/common.cuh"),
        sources: &[
            ("qmv_affine.cu", include_str!("../kernels/qmv_affine.cu")),
            ("requantize.cu", include_str!("../kernels/requantize.cu")),
            ("hc_ops.cu", include_str!("../kernels/hc_ops.cu")),
            ("gdn_ops.cu", include_str!("../kernels/gdn_ops.cu")),
            ("mtp_ops.cu", include_str!("../kernels/mtp_ops.cu")),
            ("moe_ops.cu", include_str!("../kernels/moe_ops.cu")),
            ("qsa_ops.cu", include_str!("../kernels/qsa_ops.cu")),
            ("qsa_indexer.cu", include_str!("../kernels/qsa_indexer.cu")),
            (
                "ple_and_sample.cu",
                include_str!("../kernels/ple_and_sample.cu"),
            ),
            ("sampler.cu", include_str!("../kernels/sampler.cu")),
        ],
    };

    impl Qwen4Backend for CudaContext {
        fn load_qwen4_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&QWEN4_CUDA_BUNDLE)
        }

        fn launch_tuning(&self) -> LaunchTuning {
            LaunchTuning {
                narrow_qmv_max_n: self
                    .sm_count()
                    .saturating_mul(16 * NARROW_QMV_BLOCKS_PER_SM),
                narrow_qmv_min_k: 0,
                qmv_split_k_warps: QMV_SPLIT_K_WARPS,
                rows: SimdgroupRows {
                    moe_router: 1,
                    moe_gate_up: 1,
                    moe_down: 1,
                    moe_shared: 1,
                    hc_up: [1; 4],
                },
                concurrent_decode: true,
                fuse_hc_inject_norm_down: true,
                fuse_moe_router_topk: true,
                fuse_moe_shared_down: true,
                multiblock_argmax: true,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::QWEN4_CUDA_BUNDLE;

        #[test]
        fn test_should_assemble_qwen4_cuda_translation_unit_cleanly() {
            let unit = QWEN4_CUDA_BUNDLE.translation_unit();
            assert!(!unit.contains("#include \"common.cuh\""));
            for &(name, _) in QWEN4_CUDA_BUNDLE.sources {
                assert!(unit.contains(&format!("#line 1 \"{name}\"")));
            }
        }
    }
}
