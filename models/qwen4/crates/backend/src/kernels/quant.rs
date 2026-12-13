//! Affine quantized linear projection launcher (`clade:DES-398` Phase M0, `clade:DES-439`):
//! - `M == 1`: `qmv_affine_{3,4,6,8}b` / `qmv_narrow_{3,4,6,8}b` matrix-vector kernels
//! - `2 <= M <= 8`: weight-reusing `qmm_m{2,3,4}_*` / `qmm_small_m_*` kernels
//! - `1 <= M <= 4` on narrow shapes, on backends that split those rows across SIMD groups:
//!   `qmv_splitk_*` / `qmm_splitk_m{2,3,4}_*`, chosen by shape alone so every `M` sums each token
//!   in the same order (MTP verification stays bit-identical to single-token decode)
//! - `M >= 9`: `qmm_tiled_{3,4,6,8}b` 64x64 tiled GEMM (hardware matrix units where the backend has
//!   them)

use tensa_core::{
    Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, QuantView, Result,
};

use crate::qwen4_backend::LaunchTuning;

/// Uniform parameter block of the quantized matmul kernels (`QuantParams`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QuantParams {
    m: u32,
    n: u32,
    k: u32,
    g: u32,
}

/// Kernels for every affine quantized matmul regime (`3/4/6/8-bit`).
#[derive(Debug)]
pub(crate) struct QuantKernels<B: Backend> {
    qmv: [B::Kernel; 4],
    qmv_narrow: [B::Kernel; 4],
    qmm_m2: [B::Kernel; 4],
    qmm_m3: [B::Kernel; 4],
    qmm_m4: [B::Kernel; 4],
    small_m: [B::Kernel; 4],
    tiled: [B::Kernel; 4],
    /// Split-K kernels indexed by `M - 1` for `M = 1..=4`; present when
    /// [`LaunchTuning::qmv_split_k_warps`] is above 1.
    split_k: Option<[[B::Kernel; 4]; 4]>,
    tuning: LaunchTuning,
}

impl<B: Backend> QuantKernels<B> {
    /// Loads every quantized matmul kernel from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates [`BackendError::Pipeline`] if any kernel is absent.
    pub(crate) fn load(lib: &B::Library, tuning: LaunchTuning) -> Result<Self> {
        let load4 = |prefix: &str| -> Result<[B::Kernel; 4]> {
            Ok([
                lib.kernel(&format!("{prefix}_8b"))?,
                lib.kernel(&format!("{prefix}_6b"))?,
                lib.kernel(&format!("{prefix}_4b"))?,
                lib.kernel(&format!("{prefix}_3b"))?,
            ])
        };
        Ok(Self {
            qmv: load4("qmv_affine")?,
            qmv_narrow: load4("qmv_narrow")?,
            qmm_m2: load4("qmm_m2")?,
            qmm_m3: load4("qmm_m3")?,
            qmm_m4: load4("qmm_m4")?,
            small_m: load4("qmm_small_m")?,
            tiled: load4("qmm_tiled")?,
            split_k: if tuning.qmv_split_k_warps > 1 {
                Some([
                    load4("qmv_splitk")?,
                    load4("qmm_splitk_m2")?,
                    load4("qmm_splitk_m3")?,
                    load4("qmm_splitk_m4")?,
                ])
            } else {
                None
            },
            tuning,
        })
    }

    /// The device's launch heuristics, shared with the non-quant launchers.
    pub(crate) const fn tuning(&self) -> LaunchTuning {
        self.tuning
    }

    /// Binds the arguments every quantized matmul kernel shares.
    fn bind(
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        params: &QuantParams,
    ) -> Result<()> {
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, params)
    }

    fn bits_slot(bits: u32) -> Result<usize> {
        match bits {
            8 => Ok(0),
            6 => Ok(1),
            4 => Ok(2),
            3 => Ok(3),
            _ => Err(BackendError::InvalidArgs {
                kernel: "QuantKernels",
                reason: format!("unsupported quantization bit-width {bits}"),
            }),
        }
    }

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` into `batch`, selecting the kernel for `m`:
    /// - `m == 1` -> `qmv_affine` (`NR=4` rows/simdgroup, 16 rows/TG)
    /// - `2 <= m <= 8` -> `qmm_small_m` (`NR=2` rows/simdgroup reading weights once across all `M`
    ///   rows)
    /// - `m >= 9` -> `qmm_tiled` (`64x64` output tile per threadgroup)
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on mismatched buffer sizes or unsupported
    /// `bits`/`group_size`.
    pub(crate) fn qmv_or_qmm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        const NAME: &str = "qmv_or_qmm";
        if m == 0
            || w.out_dim == 0
            || w.in_dim == 0
            || w.group_size == 0
            || !matches!(w.group_size, 64 | 128)
            || !w.in_dim.is_multiple_of(w.group_size)
            || !matches!(w.bits, 3 | 4 | 6 | 8)
        {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "invalid dims/spec: M={m}, N={}, K={}, bits={}, G={}",
                    w.out_dim, w.in_dim, w.bits, w.group_size
                ),
            });
        }

        let overflow_err = || BackendError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "buffer size overflow: M={m}, N={}, K={}, bits={}, G={}",
                w.out_dim, w.in_dim, w.bits, w.group_size
            ),
        };
        let x_need = (m as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow_err)?;
        let y_need = (m as usize)
            .checked_mul(w.out_dim as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow_err)?;
        let w_need = (w.out_dim as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(w.bits as usize))
            .ok_or_else(overflow_err)?
            / 8;
        let groups = w
            .in_dim
            .checked_div(w.group_size)
            .ok_or_else(overflow_err)? as usize;
        let sb_need = (w.out_dim as usize)
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow_err)?;
        if x.len_bytes() < x_need
            || y.len_bytes() < y_need
            || w.w_q.len_bytes() < w_need
            || w.scales.len_bytes() < sb_need
            || w.biases.len_bytes() < sb_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: NAME,
                reason: format!(
                    "buffer too small: x={} (need {x_need}), y={} (need {y_need}), w={} (need \
                     {w_need}), s={} (need {sb_need}), b={} (need {sb_need})",
                    x.len_bytes(),
                    y.len_bytes(),
                    w.w_q.len_bytes(),
                    w.scales.len_bytes(),
                    w.biases.len_bytes()
                ),
            });
        }

        let params = QuantParams {
            m,
            n: w.out_dim,
            k: w.in_dim,
            g: w.group_size,
        };

        let slot = Self::bits_slot(w.bits)?;
        // `qmv_narrow` (`NR = 1`) launches 4x more threadgroups than `qmv_affine` (`NR = 4`),
        // which keeps wide GPUs saturated on narrow-N / deep-K shapes; the backend decides where
        // that pays off, and may split those rows further across SIMD groups.
        let use_narrow = self.tuning.prefer_narrow_qmv(w.out_dim, w.in_dim);
        let split = self.tuning.qmv_split_k_warps;
        let split_k = self.split_k.as_ref().filter(|_| {
            use_narrow
                && (2..=32).contains(&split)
                && w.in_dim.is_multiple_of(split.saturating_mul(w.group_size))
        });
        if let (Some(kernels), 1..=4) = (split_k, m) {
            batch.set_kernel(&kernels[(m - 1) as usize][slot])?;
            Self::bind(batch, x, w, y, &params)?;
            batch.dispatch_threadgroups((w.out_dim as usize, 1, 1), (32, split as usize, 1))?;
            return Ok(());
        }
        if m == 1 {
            let (pipe, nr) = if use_narrow {
                (&self.qmv_narrow[slot], 1_usize)
            } else {
                (&self.qmv[slot], 4_usize)
            };
            batch.set_kernel(pipe)?;
            Self::bind(batch, x, w, y, &params)?;
            let num_sgs = (w.out_dim as usize).div_ceil(nr);
            let grid_y = num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(overflow_err)?;
            batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))?;
        } else if m <= 8 {
            let (pipe, nr) = match m {
                2 => (&self.qmm_m2[slot], 4_usize),
                3 => (&self.qmm_m3[slot], 4_usize),
                4 => (&self.qmm_m4[slot], 2_usize),
                _ => (&self.small_m[slot], 2_usize),
            };
            batch.set_kernel(pipe)?;
            Self::bind(batch, x, w, y, &params)?;
            let num_sgs = (w.out_dim as usize).div_ceil(nr);
            let grid_y = num_sgs
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(overflow_err)?;
            batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))?;
        } else {
            let pipe = &self.tiled[slot];
            batch.set_kernel(pipe)?;
            Self::bind(batch, x, w, y, &params)?;
            let tg_x = (w.out_dim as usize).div_ceil(64);
            let tg_y = (m as usize).div_ceil(64);
            batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))?;
        }
        Ok(())
    }
}
