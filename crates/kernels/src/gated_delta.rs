//! Fused Gated DeltaNet recurrent step Metal kernel.
//!
//! Matches `ml-explore/mlx-lm` `mlx_lm/kernels/gated_delta.py` bit-for-bit using
//! 32-lane `simd_sum` reductions across `Dk` per `(batch, hv, dv)` slice.

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
    ops::indexing::TryIndexOp,
};

use crate::error::{KernelError, Result};

const GATED_DELTA_SRC: &str = include_str!("../metal/gated_delta_step.metal");
const GATED_DELTA_MASK_SRC: &str = include_str!("../metal/gated_delta_step_mask.metal");
const GATED_DELTA_PACKED_SRC: &str = include_str!("../metal/gated_delta_packed.metal");

thread_local! {
    static UNMASKED_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static MASKED_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static PACKED_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

fn with_packed_kernel<R>(f: impl FnOnce(&MetalKernel) -> Result<R>) -> Result<R> {
    PACKED_KERNEL.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            let kernel = MetalKernel::new(
                "gated_delta_step_packed",
                &["q", "k", "v", "g", "beta", "state_in", "T"],
                &["y", "state_out"],
                GATED_DELTA_PACKED_SRC,
                MetalKernelOptions {
                    header: String::new(),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )?;
            *guard = Some(kernel);
        }
        let Some(ref kernel) = *guard else {
            return Err(KernelError::InvalidArgs {
                kernel: "gated_delta_step_packed",
                reason: "kernel cache unexpectedly empty".to_owned(),
            });
        };
        f(kernel)
    })
}

fn with_kernel<R>(masked: bool, f: impl FnOnce(&MetalKernel) -> Result<R>) -> Result<R> {
    let slot = if masked {
        &MASKED_KERNEL
    } else {
        &UNMASKED_KERNEL
    };
    slot.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            let kernel = if masked {
                MetalKernel::new(
                    "gated_delta_step_mask",
                    &["q", "k", "v", "g", "beta", "state_in", "T", "mask"],
                    &["y", "state_out"],
                    GATED_DELTA_MASK_SRC,
                    MetalKernelOptions {
                        header: String::new(),
                        ensure_row_contiguous: true,
                        atomic_outputs: false,
                    },
                )?
            } else {
                MetalKernel::new(
                    "gated_delta_step",
                    &["q", "k", "v", "g", "beta", "state_in", "T"],
                    &["y", "state_out"],
                    GATED_DELTA_SRC,
                    MetalKernelOptions {
                        header: String::new(),
                        ensure_row_contiguous: true,
                        atomic_outputs: false,
                    },
                )?
            };
            *guard = Some(kernel);
        }
        let Some(ref kernel) = *guard else {
            return Err(KernelError::InvalidArgs {
                kernel: "gated_delta_step",
                reason: "kernel cache unexpectedly empty".to_owned(),
            });
        };
        f(kernel)
    })
}

/// Runs the fused Gated DeltaNet recurrence on Apple Metal GPU.
///
/// Expected shapes:
/// - `q`, `k`: `[B, T, Hk, Dk]` (same dtype `InT`, `Dk` positive multiple of 32)
/// - `v`: `[B, T, Hv, Dv]` (same dtype `InT`, `Hv` positive multiple of `Hk`, `Dv` positive)
/// - `g`, `beta`: `[B, T, Hv]` (scalar per value-head gate and step size)
/// - `state_in`: `[B, Hv, Dv, Dk]` (state dtype `StT`, typically `Float32` or `InT`)
/// - `mask`: optional `[B, T]` bool mask for right-padded batches (`true` = active token)
///
/// Returns `(y, state_out)` with shapes `([B, T, Hv, Dv], [B, Hv, Dv, Dk])`.
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] on shape/dtype precondition mismatches, or
/// [`KernelError::Mlx`] on Metal execution failure.
pub fn gated_delta_step(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state_in: &Array,
    mask: Option<&Array>,
) -> Result<(Array, Array)> {
    const NAME: &str = "gated_delta_step";

    let q_shape = q.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4 || k.shape() != q_shape || v_shape.len() != 4 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected 4D q/k/v with q.shape==k.shape, got q={q_shape:?} k={:?} v={v_shape:?}",
                k.shape()
            ),
        });
    }

    let (Some(&b), Some(&t), Some(&hk), Some(&dk)) = (
        q_shape.first(),
        q_shape.get(1),
        q_shape.get(2),
        q_shape.get(3),
    ) else {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: "q must be 4D".to_owned(),
        });
    };
    let (Some(&vb), Some(&vt), Some(&hv), Some(&dv)) = (
        v_shape.first(),
        v_shape.get(1),
        v_shape.get(2),
        v_shape.get(3),
    ) else {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: "v must be 4D".to_owned(),
        });
    };

    if b != vb || t != vt || b <= 0 || t <= 0 || hk <= 0 || hv <= 0 || dv <= 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("mismatched or non-positive dims: q={q_shape:?}, v={v_shape:?}"),
        });
    }
    if hv % hk != 0 || dk <= 0 || dk % 32 != 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("require Hv % Hk == 0 and Dk % 32 == 0, got Hk={hk}, Hv={hv}, Dk={dk}"),
        });
    }
    if g.shape() != [b, t, hv] || beta.shape() != [b, t, hv] {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected g/beta shape [{b}, {t}, {hv}], got g={:?} beta={:?}",
                g.shape(),
                beta.shape()
            ),
        });
    }
    if state_in.shape() != [b, hv, dv, dk] {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected state_in shape [{b}, {hv}, {dv}, {dk}], got {:?}",
                state_in.shape()
            ),
        });
    }
    if let Some(m) = mask
        && m.shape() != [b, t]
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected mask shape [{b}, {t}], got {:?}", m.shape()),
        });
    }

    let in_dtype = q.dtype();
    if k.dtype() != in_dtype || v.dtype() != in_dtype {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "q/k/v dtypes must match, got q={in_dtype:?} k={:?} v={:?}",
                k.dtype(),
                v.dtype()
            ),
        });
    }
    let state_dtype = state_in.dtype();
    let t_arr = Array::from_int(t);

    let grid_y = dv;
    let grid_z = b * hv;
    let tg_y = grid_y.min(4);

    let outputs = [
        MetalKernelOutput {
            shape: vec![b, t, hv, dv],
            dtype: in_dtype,
        },
        MetalKernelOutput {
            shape: vec![b, hv, dv, dk],
            dtype: state_dtype,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("InT".to_owned(), TemplateArg::Dtype(in_dtype)),
            ("StT".to_owned(), TemplateArg::Dtype(state_dtype)),
            ("Dk".to_owned(), TemplateArg::Int(dk)),
            ("Dv".to_owned(), TemplateArg::Int(dv)),
            ("Hk".to_owned(), TemplateArg::Int(hk)),
            ("Hv".to_owned(), TemplateArg::Int(hv)),
        ],
        init_value: None,
        verbose: false,
    };

    // Fast packed specialization: 8 value rows per simdgroup (8x fewer threadgroups) when
    // unmasked and Dk == 128, Dv % 8 == 0 (matches Qwen4-35B-A3B exactly).
    if mask.is_none() && dk == 128 && dv % 8 == 0 {
        let packed_y = dv / 8;
        let packed_tg_y = packed_y.min(4);
        return with_packed_kernel(|kernel| {
            let inputs = [q, k, v, g, beta, state_in, &t_arr];
            // SAFETY:
            // - All inputs are row-contiguous with validated shapes, Dk == 128, Dv % 8 == 0.
            // - Each simdgroup processes 8 distinct dv rows (4 lanes/row * 32 state regs/lane),
            //   grid `(32, Dv / 8, B * Hv)` covers all `Dv` rows without overlap.
            #[allow(unsafe_code)]
            let mut results = unsafe {
                kernel.apply(
                    &inputs,
                    &outputs,
                    (32, packed_y, grid_z),
                    (32, packed_tg_y, 1),
                    options,
                )?
            };
            let Some(state_out) = results.pop() else {
                return Err(KernelError::InvalidArgs {
                    kernel: NAME,
                    reason: "packed kernel did not return state_out".to_owned(),
                });
            };
            let Some(y) = results.pop() else {
                return Err(KernelError::InvalidArgs {
                    kernel: NAME,
                    reason: "packed kernel did not return y".to_owned(),
                });
            };
            Ok((y, state_out))
        });
    }

    with_kernel(mask.is_some(), |kernel| {
        let mut results = if let Some(m) = mask {
            let inputs = [q, k, v, g, beta, state_in, &t_arr, m];
            // SAFETY:
            // - All inputs are copied to row-contiguous buffers (`ensure_row_contiguous: true`).
            // - Shapes are validated above: q/k `[B, T, Hk, Dk]`, v `[B, T, Hv, Dv]`, g/beta `[B,
            //   T, Hv]`, state_in `[B, Hv, Dv, Dk]`, mask `[B, T]`.
            // - `Dk % 32 == 0` and `Hv % Hk == 0`, so every lane's `s_idx` and `hk_idx` are in
            //   bounds.
            // - Grid `(32, Dv, B * Hv)` writes disjoint `(b, hv, dv)` rows of `y` and `state_out`,
            //   matching declared output shapes and dtypes.
            #[allow(unsafe_code)]
            unsafe {
                kernel.apply(
                    &inputs,
                    &outputs,
                    (32, grid_y, grid_z),
                    (32, tg_y, 1),
                    options,
                )?
            }
        } else {
            let inputs = [q, k, v, g, beta, state_in, &t_arr];
            // SAFETY: Same invariants as the masked branch above (without `mask` indexing).
            #[allow(unsafe_code)]
            unsafe {
                kernel.apply(
                    &inputs,
                    &outputs,
                    (32, grid_y, grid_z),
                    (32, tg_y, 1),
                    options,
                )?
            }
        };

        let Some(state_out) = results.pop() else {
            return Err(KernelError::InvalidArgs {
                kernel: NAME,
                reason: "kernel did not return state_out".to_owned(),
            });
        };
        let Some(y) = results.pop() else {
            return Err(KernelError::InvalidArgs {
                kernel: NAME,
                reason: "kernel did not return y".to_owned(),
            });
        };
        Ok((y, state_out))
    })
}

/// Pure-MLX reference implementation of Gated DeltaNet recurrence for numerical parity tests.
///
/// # Errors
///
/// Propagates any [`KernelError::Mlx`] from MLX array ops.
pub fn gated_delta_reference(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state_in: &Array,
) -> Result<(Array, Array)> {
    let q_shape = q.shape();
    let v_shape = v.shape();
    let (b, t, hk, dk) = (
        *q_shape.first().unwrap_or(&0),
        *q_shape.get(1).unwrap_or(&0),
        *q_shape.get(2).unwrap_or(&0),
        *q_shape.get(3).unwrap_or(&0),
    );
    let (hv, dv) = (*v_shape.get(2).unwrap_or(&0), *v_shape.get(3).unwrap_or(&0));

    let repeat = hv / hk;
    let q_rep = if repeat > 1 {
        mlx_rs::ops::repeat_axis::<i32>(q, repeat, -2)?
    } else {
        q.clone()
    };
    let k_rep = if repeat > 1 {
        mlx_rs::ops::repeat_axis::<i32>(k, repeat, -2)?
    } else {
        k.clone()
    };

    let mut state = state_in.as_dtype(Dtype::Float32)?;
    let mut ys = Vec::with_capacity(usize::try_from(t).unwrap_or(0));

    for step in 0..t {
        let q_t = q_rep
            .try_index((.., step, .., ..))?
            .reshape(&[b, hv, 1, dk])?
            .as_dtype(Dtype::Float32)?;
        let k_t = k_rep
            .try_index((.., step, .., ..))?
            .reshape(&[b, hv, 1, dk])?
            .as_dtype(Dtype::Float32)?;
        let v_t = v
            .try_index((.., step, .., ..))?
            .reshape(&[b, hv, dv])?
            .as_dtype(Dtype::Float32)?;
        let g_t = g
            .try_index((.., step, ..))?
            .reshape(&[b, hv, 1, 1])?
            .as_dtype(Dtype::Float32)?;
        let beta_t = beta
            .try_index((.., step, ..))?
            .reshape(&[b, hv, 1])?
            .as_dtype(Dtype::Float32)?;

        state = state.multiply(&g_t)?;
        let kv_mem = state.multiply(&k_t)?.sum_axis(-1, false)?;
        let delta = v_t.subtract(&kv_mem)?.multiply(&beta_t)?;
        let delta_4d = delta.reshape(&[b, hv, dv, 1])?;
        state = state.add(&k_t.multiply(&delta_4d)?)?;
        let y_t = state
            .multiply(&q_t)?
            .sum_axis(-1, false)?
            .as_dtype(q.dtype())?;
        ys.push(y_t);
    }

    let y = mlx_rs::ops::stack(&ys, 1)?;
    let state_out = state.as_dtype(state_in.dtype())?;
    Ok((y, state_out))
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{Dtype, ops, random, transforms};

    use super::{gated_delta_reference, gated_delta_step};

    #[test]
    fn test_should_match_gated_delta_reference_kernel_bf16() -> Result<()> {
        // Matches Qwen4-35B-A3B head dimensions (Dk=128, Dv=128, GQA ratio Hv/Hk=2).
        let (b, t, hk, hv, dk, dv) = (1, 6, 4, 8, 128, 128);
        let q = random::normal::<f32>(&[b, t, hk, dk], None, None, None)?
            .multiply(mlx_rs::Array::from_f32(0.05))?
            .as_dtype(Dtype::Bfloat16)?;
        let k = random::normal::<f32>(&[b, t, hk, dk], None, None, None)?
            .multiply(mlx_rs::Array::from_f32(0.05))?
            .as_dtype(Dtype::Bfloat16)?;
        let v = random::normal::<f32>(&[b, t, hv, dv], None, None, None)?
            .multiply(mlx_rs::Array::from_f32(0.2))?
            .as_dtype(Dtype::Bfloat16)?;
        let g = ops::sigmoid(&random::normal::<f32>(&[b, t, hv], None, None, None)?)?;
        let beta = ops::sigmoid(&random::normal::<f32>(&[b, t, hv], None, None, None)?)?;
        let state = random::normal::<f32>(&[b, hv, dv, dk], None, None, None)?
            .multiply(mlx_rs::Array::from_f32(0.1))?;

        let (y_kern, s_kern) = gated_delta_step(&q, &k, &v, &g, &beta, &state, None)?;
        let (y_ref, s_ref) = gated_delta_reference(&q, &k, &v, &g, &beta, &state)?;
        let y_diff = ops::abs(
            &y_kern
                .as_dtype(Dtype::Float32)?
                .subtract(&y_ref.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        let s_diff = ops::abs(&s_kern.subtract(&s_ref)?)?.max(false)?;
        transforms::eval([&y_diff, &s_diff])?;

        let max_y = y_diff.item_exact::<f32>();
        let max_s = s_diff.item_exact::<f32>();
        assert!(max_y < 1e-2, "y mismatch too large: {max_y}");
        assert!(max_s < 1e-3, "state mismatch too large: {max_s}");
        Ok(())
    }
}
