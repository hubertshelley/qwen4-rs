//! Fused QSA (Qwen Sparse Attention) indexed attention Metal kernel.
//!
//! Direct port of `ml-explore/mlx-lm` `mlx_lm/kernels/sparse_attention.py`:
//! - On Apple M5+ / macOS 26.2+: uses **Metal 4 `mpp::tensor_ops::matmul2d`** (`16x32x16`)
//!   targeting per-core GPU Neural Accelerators (NAX).
//! - On pre-M5 Apple Silicon (M1–M4): falls back to `simdgroup_matrix` (`8x8x8`).
//!
//! Computes exact online-softmax attention for every query over only its selected `TOPK`
//! key/value rows, avoiding `[L, TOPK, D]` materialization copies across 1M-token contexts.

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};
use qwen4_rs_mlx_bridge::HostHardware;

use crate::error::{KernelError, Result};

const QSA_HEADER: &str = include_str!("../metal/qsa_header.metal");
const QSA_TENSOR_OPS: &str = include_str!("../metal/qsa_tensor_ops.metal");
const QSA_SIMDGROUP_MATRIX: &str = include_str!("../metal/qsa_simdgroup_matrix.metal");
const QSA_BODY: &str = include_str!("../metal/qsa_indexed_attention.metal");

/// Matrix-fragment backend used by [`qsa_indexed_attention`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseAttnVariant {
    /// Metal 4 `mpp::tensor_ops::matmul2d` (`16x32x16` on M5+ / macOS 26.2+).
    TensorOps,
    /// `simdgroup_matrix` (`8x8x8` on M1–M4 and newer).
    SimdgroupMatrix,
}

impl SparseAttnVariant {
    /// Selects the optimal variant for the current host hardware (`TensorOps` on M5+).
    #[must_use]
    pub fn default_for_host() -> Self {
        let hw = HostHardware::detect();
        if hw.is_nax_capable() {
            Self::TensorOps
        } else {
            Self::SimdgroupMatrix
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::TensorOps => "sparse_gqa_tensor_ops_u4_2",
            Self::SimdgroupMatrix => "sparse_gqa_simdgroup_matrix_u2_1",
        }
    }

    const fn header_fragment(self) -> &'static str {
        match self {
            Self::TensorOps => QSA_TENSOR_OPS,
            Self::SimdgroupMatrix => QSA_SIMDGROUP_MATRIX,
        }
    }

    const fn unroll_counts(self) -> (u32, u32) {
        match self {
            Self::TensorOps => (4, 2),
            Self::SimdgroupMatrix => (2, 1),
        }
    }
}

thread_local! {
    static TENSOR_OPS_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static SIMDGROUP_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

fn with_qsa_kernel<R>(
    variant: SparseAttnVariant,
    f: impl FnOnce(&MetalKernel) -> Result<R>,
) -> Result<R> {
    let slot = match variant {
        SparseAttnVariant::TensorOps => &TENSOR_OPS_KERNEL,
        SparseAttnVariant::SimdgroupMatrix => &SIMDGROUP_KERNEL,
    };
    slot.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            let (qk_u, pv_u) = variant.unroll_counts();
            let source = QSA_BODY
                .replace(
                    "QK_UNROLL",
                    &format!("_Pragma(\"clang loop unroll_count({qk_u})\")"),
                )
                .replace(
                    "PV_UNROLL",
                    &format!("_Pragma(\"clang loop unroll_count({pv_u})\")"),
                );
            let header = format!("{QSA_HEADER}\n{}", variant.header_fragment());
            let kernel = MetalKernel::new(
                variant.name(),
                &["q", "q_pe", "kv", "k_pe", "v", "idx", "scale"],
                &["out"],
                &source,
                MetalKernelOptions {
                    header,
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )?;
            *guard = Some(kernel);
        }
        let Some(ref kernel) = *guard else {
            return Err(KernelError::InvalidArgs {
                kernel: "qsa_indexed_attention",
                reason: "kernel cache unexpectedly empty".to_owned(),
            });
        };
        f(kernel)
    })
}

const fn simdgroups_for_dim(dim: i32) -> Option<i32> {
    if dim > 0 && dim % (32 * 8) == 0 {
        Some(8)
    } else if dim > 0 && dim % (32 * 4) == 0 {
        Some(4)
    } else if dim > 0 && dim % (32 * 2) == 0 {
        Some(2)
    } else {
        None
    }
}

const fn head_group_size(heads: i32, kv_heads: i32) -> Option<i32> {
    if heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 {
        return None;
    }
    let ratio = heads / kv_heads;
    let group = if ratio < 16 { ratio } else { 16 };
    if heads % (kv_heads * group) == 0 {
        Some(group)
    } else {
        None
    }
}

/// Returns `true` when [`qsa_indexed_attention`] supports the given GQA geometry and dtype.
#[must_use]
pub fn supports_qsa_indexed(heads: i32, kv_heads: i32, head_dim: i32, dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Bfloat16 | Dtype::Float16)
        && simdgroups_for_dim(head_dim).is_some()
        && head_group_size(heads, kv_heads).is_some()
}

/// Computes fused sparse GQA attention for a single sequence over per-query selected key rows.
///
/// Expected shapes:
/// - `q`: `[heads, L, dim]` (`Bfloat16` or `Float16`)
/// - `k`: `[kv_heads, N, dim]` (same dtype as `q`)
/// - `v`: `[kv_heads, N, dim]` (same shape and dtype as `k`)
/// - `indices`: `[L, topk]` (`Int32`, entries outside `[0, N)` such as `-1` are masked out)
/// - `scale`: `head_dim.sqrt().recip()`
///
/// Returns `Ok(Some(out))` with shape `[heads, L, dim]`, or `Ok(None)` when the geometry is
/// unsupported by the fused kernel (caller should fall back to gather + SDPA).
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] on mismatched shapes/dtypes or [`KernelError::Mlx`]
/// on Metal execution failure.
pub fn qsa_indexed_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    indices: &Array,
    scale: f32,
    variant: SparseAttnVariant,
) -> Result<Option<Array>> {
    const NAME: &str = "qsa_indexed_attention";

    if q.ndim() != 3 || k.ndim() != 3 || v.ndim() != 3 || indices.ndim() != 2 {
        return Ok(None);
    }
    let dtype = q.dtype();
    if k.dtype() != dtype || v.dtype() != dtype || k.shape() != v.shape() {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "k/v must match q dtype ({dtype:?}) and each other's shape, got k={:?}/{:?} \
                 v={:?}/{:?}",
                k.shape(),
                k.dtype(),
                v.shape(),
                v.dtype()
            ),
        });
    }

    let q_shape = q.shape();
    let k_shape = k.shape();
    let idx_shape = indices.shape();
    let (Some(&heads), Some(&seq_len), Some(&dim)) =
        (q_shape.first(), q_shape.get(1), q_shape.get(2))
    else {
        return Ok(None);
    };
    let (Some(&kv_heads), Some(&kv_len), Some(&k_dim)) =
        (k_shape.first(), k_shape.get(1), k_shape.get(2))
    else {
        return Ok(None);
    };
    let (Some(&idx_l), Some(&topk)) = (idx_shape.first(), idx_shape.get(1)) else {
        return Ok(None);
    };

    if seq_len <= 0 || kv_len <= 0 || k_dim != dim || idx_l != seq_len || topk <= 0 {
        return Ok(None);
    }
    if !supports_qsa_indexed(heads, kv_heads, dim, dtype) {
        return Ok(None);
    }
    let (Some(wn), Some(group)) = (simdgroups_for_dim(dim), head_group_size(heads, kv_heads))
    else {
        return Ok(None);
    };

    // Unused rope placeholder buffer (size 64 so MLX passes a device pointer rather than scalar).
    let unused = mlx_rs::ops::zeros_dtype(&[64], dtype)?;
    let k_flat = k.reshape(&[-1, dim])?;
    let v_flat = v.reshape(&[-1, dim])?;
    let mut idx_i32 = indices.as_dtype(Dtype::Int32)?;

    let block = 32 * wn;
    let rem = topk % block;
    let padded_topk = if rem != 0 {
        let pad = block - rem;
        let pad_arr = mlx_rs::ops::full::<i32>(&[seq_len, pad], Array::from_int(-1))?;
        idx_i32 = mlx_rs::ops::concatenate(&[&idx_i32, &pad_arr], -1)?;
        topk + pad
    } else {
        topk
    };

    let scale_arr = Array::from_slice(&[scale], &[1]);
    let tg_x = 32 * wn;
    let grid_y = seq_len * (heads / group);

    let outputs = [MetalKernelOutput {
        shape: vec![heads, seq_len, dim],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("R".to_owned(), TemplateArg::Int(dim)),
            ("RP".to_owned(), TemplateArg::Int(0)),
            ("TOPK".to_owned(), TemplateArg::Int(padded_topk)),
            ("WN".to_owned(), TemplateArg::Int(wn)),
            ("G".to_owned(), TemplateArg::Int(group)),
            ("KVH".to_owned(), TemplateArg::Int(kv_heads)),
            ("SEPV".to_owned(), TemplateArg::Bool(true)),
        ],
        init_value: None,
        verbose: false,
    };

    with_qsa_kernel(variant, |kernel| {
        let inputs = [q, &unused, &k_flat, &unused, &v_flat, &idx_i32, &scale_arr];
        // SAFETY:
        // - All inputs are row-contiguous (`ensure_row_contiguous: true`).
        // - `q` has shape `[heads, L, dim]`, `k_flat`/`v_flat` have `[kv_heads * N, dim]`,
        //   `idx_i32` has `[L, padded_topk]` where `padded_topk % (32 * WN) == 0`, `scale_arr` has
        //   `[1]` (float32).
        // - `RP == 0` disables rope loops; out-of-range indices (e.g. -1) are clamped to row 0 and
        //   masked out via `valid[c]`.
        // - Grid `(32 * WN, L * (heads / G), 1)` writes disjoint `(head_group, qi)` slices of `out`
        //   with shape `[heads, L, dim]`.
        #[allow(unsafe_code)]
        let mut results =
            unsafe { kernel.apply(&inputs, &outputs, (tg_x, grid_y, 1), (tg_x, 1, 1), options)? };
        Ok(results.pop())
    })
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{
        Array, Dtype,
        fast::{ScaledDotProductAttentionMask, scaled_dot_product_attention},
        ops,
        ops::indexing::TryIndexOp,
        random, transforms,
    };

    use super::{SparseAttnVariant, qsa_indexed_attention};

    #[test]
    fn test_should_match_gather_sdpa_for_metal4_tensor_ops_and_simdgroup() -> Result<()> {
        // Exact Qwen4-35B-A3B QSA geometry: heads=16, kv_heads=2, head_dim=256.
        let (heads, kv_heads, seq_len, kv_len, dim, topk) = (16, 2, 4, 64, 256, 32);
        let scale = (dim as f32).sqrt().recip();

        let q = random::normal::<f32>(&[heads, seq_len, dim], None, None, None)?
            .multiply(Array::from_f32(0.15))?
            .as_dtype(Dtype::Bfloat16)?;
        let k = random::normal::<f32>(&[kv_heads, kv_len, dim], None, None, None)?
            .multiply(Array::from_f32(0.15))?
            .as_dtype(Dtype::Bfloat16)?;
        let v = random::normal::<f32>(&[kv_heads, kv_len, dim], None, None, None)?
            .multiply(Array::from_f32(0.15))?
            .as_dtype(Dtype::Bfloat16)?;

        // Pick valid indices [0..31] plus a few -1 masked slots to exercise bounds masking.
        let mut idx_host = Vec::with_capacity((seq_len * topk) as usize);
        for qi in 0..seq_len {
            for j in 0..topk {
                if j < topk - 4 {
                    idx_host.push((qi * 5 + j * 2) % kv_len);
                } else {
                    idx_host.push(-1);
                }
            }
        }
        let indices = Array::from_slice(&idx_host, &[seq_len, topk]);

        // Reference via gather + standard MLX SDPA per query row.
        let group = heads / kv_heads;
        let mut ref_rows = Vec::new();
        for qi in 0..seq_len {
            let qi_idx = indices.try_index((qi, ..))?.reshape(&[topk])?;
            let valid = qi_idx.ge(Array::from_int(0))?;
            let safe_idx = ops::select(&valid, &qi_idx, Array::from_int(0))?;
            let mask_bool = valid.reshape(&[1, 1, 1, topk])?;
            let mut g_outs = Vec::new();
            for g in 0..kv_heads {
                let kg = k
                    .try_index((g, .., ..))?
                    .take_axis(&safe_idx, 0)?
                    .reshape(&[1, 1, topk, dim])?;
                let vg = v
                    .try_index((g, .., ..))?
                    .take_axis(&safe_idx, 0)?
                    .reshape(&[1, 1, topk, dim])?;
                let qg = q
                    .try_index((g * group..(g + 1) * group, qi, ..))?
                    .reshape(&[1, 1, group, dim])?;
                let out_g = scaled_dot_product_attention(
                    &qg,
                    &kg,
                    &vg,
                    scale,
                    ScaledDotProductAttentionMask::Array(&mask_bool),
                    None,
                )?
                .reshape(&[group, 1, dim])?;
                g_outs.push(out_g);
            }
            ref_rows.push(ops::concatenate(&g_outs, 0)?);
        }
        let expected = ops::concatenate(&ref_rows, 1)?;

        for variant in [
            SparseAttnVariant::SimdgroupMatrix,
            SparseAttnVariant::default_for_host(),
        ] {
            let out = qsa_indexed_attention(&q, &k, &v, &indices, scale, variant)?
                .ok_or_else(|| anyhow::anyhow!("variant {variant:?} returned None"))?;
            let diff = ops::abs(
                &out.as_dtype(Dtype::Float32)?
                    .subtract(&expected.as_dtype(Dtype::Float32)?)?,
            )?
            .max(false)?;
            transforms::eval([&diff])?;
            let max_err = diff.item_exact::<f32>();
            assert!(
                max_err < 2e-2,
                "QSA {variant:?} mismatch too large: {max_err}"
            );
        }
        Ok(())
    }
}
