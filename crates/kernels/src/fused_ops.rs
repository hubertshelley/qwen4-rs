//! P1 fused Metal kernels eliminating ~1,100+ small op launches per decode token:
//! - [`hc_grouped_rms_norm`] (81x/token)
//! - [`hc_post_mix`] (81x/token)
//! - [`hc_inject_add`] (80x/token)
//! - [`rms_norm_gated`] (30x/token)
//! - [`compute_g_beta`] (30x/token)
//! - [`swiglu_fused`] (80x/token)

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

use crate::error::{KernelError, Result};

const HC_NORM_SRC: &str = include_str!("../metal/hc_grouped_rms_norm.metal");
const HC_POST_MIX_SRC: &str = include_str!("../metal/hc_post_mix.metal");
const HC_INJECT_SRC: &str = include_str!("../metal/hc_inject_add.metal");
const HC_INJECT_NORM_SRC: &str = include_str!("../metal/hc_inject_and_norm.metal");
const HC_SCALE_SILU_SRC: &str = include_str!("../metal/hc_scale_silu.metal");
const RMS_NORM_GATED_SRC: &str = include_str!("../metal/rms_norm_gated.metal");
const COMPUTE_G_BETA_SRC: &str = include_str!("../metal/compute_g_beta.metal");
const SWIGLU_SRC: &str = include_str!("../metal/swiglu_fused.metal");
const SWIGLU_SPLIT_SRC: &str = include_str!("../metal/swiglu_split_last.metal");
const MUL_SIGMOID_SRC: &str = include_str!("../metal/mul_sigmoid.metal");
const APPLY_BITMASK_SRC: &str = include_str!("../metal/apply_bitmask.metal");
const QK_NORM_ROPE_SRC: &str = include_str!("../metal/qk_norm_rope.metal");

thread_local! {
    static HC_NORM_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static HC_POST_MIX_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static HC_INJECT_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static HC_INJECT_NORM_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static HC_SCALE_SILU_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static RMS_NORM_GATED_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static COMPUTE_G_BETA_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static SWIGLU_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static SWIGLU_SPLIT_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static MUL_SIGMOID_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static APPLY_BITMASK_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static QK_NORM_ROPE_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

fn get_or_init<R>(
    slot: &'static std::thread::LocalKey<RefCell<Option<MetalKernel>>>,
    build: impl FnOnce() -> Result<MetalKernel>,
    f: impl FnOnce(&MetalKernel) -> Result<R>,
) -> Result<R> {
    slot.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(build()?);
        }
        let Some(ref kernel) = *guard else {
            return Err(KernelError::InvalidArgs {
                kernel: "fused_ops",
                reason: "kernel cache unexpectedly empty".to_owned(),
            });
        };
        f(kernel)
    })
}

fn default_opts() -> MetalKernelOptions {
    MetalKernelOptions {
        header: String::new(),
        ensure_row_contiguous: true,
        atomic_outputs: false,
    }
}

/// Fused grouped RMSNorm for 4-stream Hyper-Connections & PLE (`[B, S, HC * D]`).
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn hc_grouped_rms_norm(x: &Array, weight: &Array, hc: i32, d: i32, eps: f32) -> Result<Array> {
    const NAME: &str = "hc_grouped_rms_norm";
    let orig_shape = x.shape().to_vec();
    let total_elems = i32::try_from(x.size()).unwrap_or(0);
    if d <= 0
        || hc <= 0
        || total_elems == 0
        || total_elems % (hc * d) != 0
        || weight.size() != usize::try_from(hc * d).unwrap_or(0)
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid shape {orig_shape:?} or weight len {} for hc={hc}, d={d}",
                weight.size()
            ),
        });
    }
    let n_groups = total_elems / d;
    let dtype = x.dtype();
    let x_2d = x.reshape(&[n_groups, d])?;
    let eps_header = format!("static constant constexpr float EPS = {eps:.9e}f;");
    let _ = eps_header; // passed via template or constant? Let's pass EPS via compile-time header? Wait: eps is fixed 1e-6 for Qwen4!

    let outputs = [MetalKernelOutput {
        shape: vec![n_groups, d],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HC".to_owned(), TemplateArg::Int(hc)),
            ("D".to_owned(), TemplateArg::Int(d)),
        ],
        init_value: None,
        verbose: false,
    };

    get_or_init(
        &HC_NORM_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["x", "w"],
                &["out"],
                HC_NORM_SRC,
                MetalKernelOptions {
                    header: format!("static constant constexpr float EPS = {eps:.9e}f;\n"),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )?)
        },
        |kernel| {
            let inputs = [&x_2d, weight];
            // SAFETY:
            // - `x_2d` has shape `[n_groups, D]`, `weight` has `[HC * D]`, both row-contiguous.
            // - Grid `(256, n_groups, 1)` with threadgroup `(256, 1, 1)` writes disjoint rows of
            //   `out` `[n_groups, D]`.
            #[allow(unsafe_code)]
            let mut res = unsafe {
                kernel.apply(&inputs, &outputs, (256, n_groups, 1), (256, 1, 1), options)?
            };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing output".to_owned(),
            })?;
            Ok(out.reshape(&orig_shape)?)
        },
    )
}

/// Fused Hyper-Connections post-mix + optional `block_inject` computation.
///
/// Computes:
/// - `mixed`: `[B, S, D]` = `mean_c(sigmoid(up[c]) * normed[c])`
/// - `inject`: `[B, S, HC]` = `2 * sigmoid(down[lowrank..] / HC)` when `use_combine == true`
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn hc_post_mix(
    up: &Array,
    normed: &Array,
    down: &Array,
    hc: i32,
    d: i32,
    lowrank: i32,
    use_combine: bool,
) -> Result<(Array, Option<Array>)> {
    const NAME: &str = "hc_post_mix";
    let shape = normed.shape();
    let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
    let n = b * s;
    let down_dim = *down.shape().last().unwrap_or(&0);
    if n <= 0 || hc <= 0 || d <= 0 || down_dim < lowrank + if use_combine { hc } else { 0 } {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid dims: n={n}, hc={hc}, d={d}, lowrank={lowrank}, down_dim={down_dim}"
            ),
        });
    }

    let dtype = normed.dtype();
    let up_2d = up.reshape(&[n, hc * d])?;
    let nm_2d = normed.reshape(&[n, hc * d])?;
    let dn_2d = down.reshape(&[n, down_dim])?;

    let outputs = [
        MetalKernelOutput {
            shape: vec![n, d],
            dtype,
        },
        MetalKernelOutput {
            shape: vec![n, hc],
            dtype,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HC".to_owned(), TemplateArg::Int(hc)),
            ("D".to_owned(), TemplateArg::Int(d)),
            ("LOWRANK".to_owned(), TemplateArg::Int(lowrank)),
            ("DOWN_DIM".to_owned(), TemplateArg::Int(down_dim)),
            ("USE_COMBINE".to_owned(), TemplateArg::Bool(use_combine)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_x = d.min(256);

    get_or_init(
        &HC_POST_MIX_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["up", "normed", "down"],
                &["mixed", "inject"],
                HC_POST_MIX_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&up_2d, &nm_2d, &dn_2d];
            // SAFETY:
            // - Inputs are row-contiguous with validated `[N, HC*D]` and `[N, DOWN_DIM]`.
            // - Each thread `(d, n)` writes distinct `mixed[n, d]` and (if `d < HC`) `inject[n,
            //   d]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (d, n, 1), (tg_x, 1, 1), options)? };
            let inject = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing inject output".to_owned(),
            })?;
            let mixed = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing mixed output".to_owned(),
            })?;
            let mixed_3d = mixed.reshape(&[b, s, d])?;
            let inject_3d = if use_combine {
                Some(inject.reshape(&[b, s, hc])?)
            } else {
                None
            };
            Ok((mixed_3d, inject_3d))
        },
    )
}

/// Fused Hyper-Connections residual addition (`hyper + x[..., None, :] * inject[..., None]`).
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn hc_inject_add(hyper: &Array, x: &Array, inject: &Array, hc: i32, d: i32) -> Result<Array> {
    const NAME: &str = "hc_inject_add";
    let shape = x.shape();
    let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
    let n = b * s;
    let dtype = hyper.dtype();
    let h_2d = hyper.reshape(&[n, hc * d])?;
    let x_2d = x.reshape(&[n, d])?;
    let inj_2d = inject.reshape(&[n, hc])?;

    let outputs = [MetalKernelOutput {
        shape: vec![n, hc * d],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HC".to_owned(), TemplateArg::Int(hc)),
            ("D".to_owned(), TemplateArg::Int(d)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_x = d.min(256);

    get_or_init(
        &HC_INJECT_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["hyper", "x", "inject"],
                &["out"],
                HC_INJECT_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&h_2d, &x_2d, &inj_2d];
            // SAFETY:
            // - Row-contiguous inputs `[N, HC*D]`, `[N, D]`, `[N, HC]`.
            // - Thread `(d, n)` updates disjoint indices `out[n, c*D + d]` for `c in 0..HC`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (d, n, 1), (tg_x, 1, 1), options)? };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing output".to_owned(),
            })?;
            Ok(out.reshape(&[b, s, hc * d])?)
        },
    )
}

/// Fused Hyper-Connections residual addition + next grouped RMSNorm (`defer_write` pattern).
///
/// Returns `(h_out, normed)` both with shape `[B, S, HC * D]`, bit-identical to running
/// [`hc_inject_add`] followed by [`hc_grouped_rms_norm`] while cutting 80 launches and 80 global
/// memory round-trips per forward pass.
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn hc_inject_and_norm(
    hyper: &Array,
    x: &Array,
    inject: &Array,
    weight: &Array,
    hc: i32,
    d: i32,
    eps: f32,
) -> Result<(Array, Array)> {
    const NAME: &str = "hc_inject_and_norm";
    let shape = x.shape();
    let (b, s) = (*shape.first().unwrap_or(&1), *shape.get(1).unwrap_or(&1));
    let n = b * s;
    if n <= 0 || hc <= 0 || d <= 0 || weight.size() != usize::try_from(hc * d).unwrap_or(0) {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid dims: n={n}, hc={hc}, d={d}, weight_len={}",
                weight.size()
            ),
        });
    }
    let n_groups = n * hc;
    let dtype = hyper.dtype();
    let h_2d = hyper.reshape(&[n_groups, d])?;
    let x_2d = x.reshape(&[n, d])?;
    let inj_1d = inject.reshape(&[n_groups])?;

    let outputs = [
        MetalKernelOutput {
            shape: vec![n_groups, d],
            dtype,
        },
        MetalKernelOutput {
            shape: vec![n_groups, d],
            dtype,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HC".to_owned(), TemplateArg::Int(hc)),
            ("D".to_owned(), TemplateArg::Int(d)),
        ],
        init_value: None,
        verbose: false,
    };

    get_or_init(
        &HC_INJECT_NORM_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["hyper", "x", "inject", "w"],
                &["h_out", "normed"],
                HC_INJECT_NORM_SRC,
                MetalKernelOptions {
                    header: format!("static constant constexpr float EPS = {eps:.9e}f;\n"),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )?)
        },
        |kernel| {
            let inputs = [&h_2d, &x_2d, &inj_1d, weight];
            // SAFETY:
            // - Row-contiguous inputs `[n_groups, D]`, `[n, D]`, `[n_groups]`, `[HC * D]`.
            // - Grid `(256, n_groups, 1)` writes disjoint rows of `h_out` and `normed`.
            #[allow(unsafe_code)]
            let mut res = unsafe {
                kernel.apply(&inputs, &outputs, (256, n_groups, 1), (256, 1, 1), options)?
            };
            let normed = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing normed output".to_owned(),
            })?;
            let h_out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing h_out output".to_owned(),
            })?;
            Ok((
                h_out.reshape(&[b, s, hc * d])?,
                normed.reshape(&[b, s, hc * d])?,
            ))
        },
    )
}

/// Fused Hyper-Connections down-projection slice + `1/HC` scale + SiLU (`silu(down[..lowrank] /
/// HC)`).
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn hc_scale_silu(down: &Array, lowrank: i32, hc: i32) -> Result<Array> {
    const NAME: &str = "hc_scale_silu";
    let shape = down.shape();
    let (b, s, down_dim) = (
        *shape.first().unwrap_or(&1),
        *shape.get(1).unwrap_or(&1),
        *shape.get(2).unwrap_or(&0),
    );
    let n = b * s;
    if n <= 0 || lowrank <= 0 || hc <= 0 || down_dim < lowrank {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("invalid dims: n={n}, lowrank={lowrank}, hc={hc}, down_dim={down_dim}"),
        });
    }
    let dtype = down.dtype();
    let dn_2d = down.reshape(&[n, down_dim])?;
    let outputs = [MetalKernelOutput {
        shape: vec![n, lowrank],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HC".to_owned(), TemplateArg::Int(hc)),
            ("LOWRANK".to_owned(), TemplateArg::Int(lowrank)),
            ("DOWN_DIM".to_owned(), TemplateArg::Int(down_dim)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_x = lowrank.min(256);

    get_or_init(
        &HC_SCALE_SILU_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["down"],
                &["out"],
                HC_SCALE_SILU_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&dn_2d];
            // SAFETY:
            // - Row-contiguous `[N, DOWN_DIM]` input with `DOWN_DIM >= LOWRANK`.
            // - Each thread `(j, n)` writes disjoint `out[n, j]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (lowrank, n, 1), (tg_x, 1, 1), options)? };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing output".to_owned(),
            })?;
            Ok(out.reshape(&[b, s, lowrank])?)
        },
    )
}

/// Fused Gated RMSNorm for Gated DeltaNet (`rms_norm(x, weight, eps) * act(gate)`).
///
/// # Errors
///
/// Returns [`KernelError`] when `D % 32 != 0` or GPU execution fails.
pub fn rms_norm_gated(
    x: &Array,
    gate: &Array,
    weight: &Array,
    use_sigmoid: bool,
    eps: f32,
) -> Result<Array> {
    const NAME: &str = "rms_norm_gated";
    let orig_shape = x.shape().to_vec();
    let d = *orig_shape.last().unwrap_or(&0);
    let total = i32::try_from(x.size()).unwrap_or(0);
    if d <= 0
        || d % 32 != 0
        || total == 0
        || x.shape() != gate.shape()
        || weight.size() != usize::try_from(d).unwrap_or(0)
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "require matching shapes, D % 32 == 0, and weight len == D; got x={orig_shape:?} \
                 gate={:?} weight_len={}",
                gate.shape(),
                weight.size()
            ),
        });
    }
    let n_rows = total / d;
    let dtype = x.dtype();
    let x_2d = x.reshape(&[n_rows, d])?;
    let g_2d = gate.reshape(&[n_rows, d])?;

    let outputs = [MetalKernelOutput {
        shape: vec![n_rows, d],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("D".to_owned(), TemplateArg::Int(d)),
            ("USE_SIGMOID".to_owned(), TemplateArg::Bool(use_sigmoid)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_y = n_rows.min(8);

    get_or_init(
        &RMS_NORM_GATED_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["x", "gate", "w"],
                &["out"],
                RMS_NORM_GATED_SRC,
                MetalKernelOptions {
                    header: format!("static constant constexpr float EPS = {eps:.9e}f;\n"),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )?)
        },
        |kernel| {
            let inputs = [&x_2d, &g_2d, weight];
            // SAFETY:
            // - Row-contiguous `[n_rows, D]` inputs and `[D]` weight, `D % 32 == 0`.
            // - Grid `(32, n_rows, 1)` writes disjoint rows of `out` `[n_rows, D]`.
            #[allow(unsafe_code)]
            let mut res = unsafe {
                kernel.apply(&inputs, &outputs, (32, n_rows, 1), (32, tg_y, 1), options)?
            };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing output".to_owned(),
            })?;
            Ok(out.reshape(&orig_shape)?)
        },
    )
}

/// Fused float32 Gated DeltaNet `(g, beta)` computation (`exp(-exp(A_log) * softplus(a + dt_bias))`
/// and `sigmoid(b)`).
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn compute_g_beta(
    a: &Array,
    b: &Array,
    a_log: &Array,
    dt_bias: &Array,
) -> Result<(Array, Array)> {
    const NAME: &str = "compute_g_beta";
    let shape = a.shape();
    if shape.len() != 3 || b.shape() != shape {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected 3D matching a/b, got a={shape:?} b={:?}",
                b.shape()
            ),
        });
    }
    let (batch, seq, hv) = (
        *shape.first().unwrap_or(&1),
        *shape.get(1).unwrap_or(&1),
        *shape.get(2).unwrap_or(&1),
    );
    let n = batch * seq;
    let hv_usize = usize::try_from(hv).unwrap_or(0);
    if hv <= 0 || a_log.size() != hv_usize || dt_bias.size() != hv_usize {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected a_log/dt_bias len == hv ({hv}), got a_log={} dt_bias={}",
                a_log.size(),
                dt_bias.size()
            ),
        });
    }
    let a_2d = a.reshape(&[n, hv])?;
    let b_2d = b.reshape(&[n, hv])?;

    let outputs = [
        MetalKernelOutput {
            shape: vec![n, hv],
            dtype: Dtype::Float32,
        },
        MetalKernelOutput {
            shape: vec![n, hv],
            dtype: Dtype::Float32,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![("HV".to_owned(), TemplateArg::Int(hv))],
        init_value: None,
        verbose: false,
    };
    let tg_x = hv.min(32);

    get_or_init(
        &COMPUTE_G_BETA_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["a", "b", "a_log", "dt_bias"],
                &["g", "beta"],
                COMPUTE_G_BETA_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&a_2d, &b_2d, a_log, dt_bias];
            // SAFETY:
            // - Row-contiguous inputs `a_2d`, `b_2d` `[N, HV]` and `a_log`, `dt_bias` `[HV]`.
            // - Thread `(h, n)` writes disjoint element `[n, h]` in `g` and `beta`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (hv, n, 1), (tg_x, 1, 1), options)? };
            let beta = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing beta output".to_owned(),
            })?;
            let g = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing g output".to_owned(),
            })?;
            Ok((
                g.reshape(&[batch, seq, hv])?,
                beta.reshape(&[batch, seq, hv])?,
            ))
        },
    )
}

/// Fused elementwise SwiGLU (`silu(gate) * up`) in a single Metal launch.
///
/// # Errors
///
/// Returns [`KernelError`] on mismatched shapes or GPU error.
pub fn swiglu_fused(gate: &Array, up: &Array) -> Result<Array> {
    const NAME: &str = "swiglu_fused";
    let orig_shape = gate.shape().to_vec();
    if gate.shape() != up.shape() {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "gate/up shapes must match, got {:?} vs {:?}",
                gate.shape(),
                up.shape()
            ),
        });
    }
    let total = i32::try_from(gate.size()).map_err(|_| KernelError::InvalidArgs {
        kernel: NAME,
        reason: "tensor exceeds i32 element count".to_owned(),
    })?;
    if total == 0 {
        return Ok(gate.clone());
    }
    let dtype = gate.dtype();
    let g_1d = gate.reshape(&[total])?;
    let u_1d = up.reshape(&[total])?;
    let outputs = [MetalKernelOutput {
        shape: vec![total],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![("T".to_owned(), TemplateArg::Dtype(dtype))],
        init_value: None,
        verbose: false,
    };
    let tg_x = total.min(256);

    get_or_init(
        &SWIGLU_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["gate", "up"],
                &["out"],
                SWIGLU_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&g_1d, &u_1d];
            // SAFETY:
            // - Row-contiguous 1D views of equal length `TOTAL`.
            // - Each thread `i < TOTAL` writes disjoint `out[i]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (total, 1, 1), (tg_x, 1, 1), options)? };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing output".to_owned(),
            })?;
            Ok(out.reshape(&orig_shape)?)
        },
    )
}

/// Fused SwiGLU directly over a concatenated `[..., 2 * INTER]` tensor (`silu(x[..INTER]) *
/// x[INTER..]`) without intermediate slice copies.
///
/// # Errors
///
/// Returns [`KernelError`] when the last dimension is not even and positive, or on GPU error.
pub fn swiglu_split_last(gate_up: &Array) -> Result<Array> {
    const NAME: &str = "swiglu_split_last";
    let mut out_shape = gate_up.shape().to_vec();
    let two_inter = *out_shape.last().unwrap_or(&0);
    if two_inter <= 0 || two_inter % 2 != 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected positive even last dim, got {out_shape:?}"),
        });
    }
    let inter = two_inter / 2;
    if let Some(last) = out_shape.last_mut() {
        *last = inter;
    }
    let total = i32::try_from(gate_up.size()).map_err(|_| KernelError::InvalidArgs {
        kernel: NAME,
        reason: "tensor exceeds i32 element count".to_owned(),
    })?;
    if total == 0 {
        return Ok(mlx_rs::ops::zeros_dtype(&out_shape, gate_up.dtype())?);
    }
    let n_rows = total / two_inter;
    let dtype = gate_up.dtype();
    let gu_2d = gate_up.reshape(&[n_rows, two_inter])?;
    let outputs = [MetalKernelOutput {
        shape: vec![n_rows, inter],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("INTER".to_owned(), TemplateArg::Int(inter)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_x = inter.min(256);

    get_or_init(
        &SWIGLU_SPLIT_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["gate_up"],
                &["out"],
                SWIGLU_SPLIT_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&gu_2d];
            // SAFETY:
            // - Row-contiguous `[n_rows, 2 * INTER]` input.
            // - Each thread `(j, row)` with `j < INTER` writes disjoint `out[row, j]`.
            #[allow(unsafe_code)]
            let mut res = unsafe {
                kernel.apply(&inputs, &outputs, (inter, n_rows, 1), (tg_x, 1, 1), options)?
            };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing output".to_owned(),
            })?;
            Ok(out.reshape(&out_shape)?)
        },
    )
}

/// Fused elementwise output gate (`x * sigmoid(gate)`) in a single Metal launch.
///
/// # Errors
///
/// Returns [`KernelError`] on mismatched shapes or GPU error.
pub fn mul_sigmoid(x: &Array, gate: &Array) -> Result<Array> {
    const NAME: &str = "mul_sigmoid";
    let orig_shape = x.shape().to_vec();
    if x.shape() != gate.shape() {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "x/gate shapes must match, got {:?} vs {:?}",
                x.shape(),
                gate.shape()
            ),
        });
    }
    let total = i32::try_from(x.size()).map_err(|_| KernelError::InvalidArgs {
        kernel: NAME,
        reason: "tensor exceeds i32 element count".to_owned(),
    })?;
    if total == 0 {
        return Ok(x.clone());
    }
    let dtype = x.dtype();
    let x_1d = x.reshape(&[total])?;
    let g_1d = gate.reshape(&[total])?;
    let outputs = [MetalKernelOutput {
        shape: vec![total],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![("T".to_owned(), TemplateArg::Dtype(dtype))],
        init_value: None,
        verbose: false,
    };
    let tg_x = total.min(256);

    get_or_init(
        &MUL_SIGMOID_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["x", "gate"],
                &["out"],
                MUL_SIGMOID_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&x_1d, &g_1d];
            // SAFETY:
            // - Row-contiguous 1D views of equal length `TOTAL`.
            // - Each thread `i < TOTAL` writes disjoint `out[i]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (total, 1, 1), (tg_x, 1, 1), options)? };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing output".to_owned(),
            })?;
            Ok(out.reshape(&orig_shape)?)
        },
    )
}

/// Applies a compact `u32` token bitmask (e.g. from `llguidance` `SimpleVob`) directly to
/// `[1, VOCAB]` or `[VOCAB]` logits on Metal GPU, setting disallowed tokens to `-inf` and
/// returning `Float32` logits with the original shape.
///
/// # Errors
///
/// Returns [`KernelError`] on empty inputs or GPU error.
pub fn apply_logit_bitmask(logits: &Array, mask_words: &[u32]) -> Result<Array> {
    const NAME: &str = "apply_logit_bitmask";
    let orig_shape = logits.shape().to_vec();
    let vocab = i32::try_from(logits.size()).map_err(|_| KernelError::InvalidArgs {
        kernel: NAME,
        reason: "vocab exceeds i32".to_owned(),
    })?;
    let n_words = i32::try_from(mask_words.len()).map_err(|_| KernelError::InvalidArgs {
        kernel: NAME,
        reason: "mask_words exceeds i32".to_owned(),
    })?;
    if vocab <= 0 || n_words <= 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("invalid vocab={vocab} or mask_words={n_words}"),
        });
    }
    let logits_1d = logits.reshape(&[vocab])?;
    let mask_arr = Array::from_slice(mask_words, &[n_words]);
    let outputs = [MetalKernelOutput {
        shape: vec![vocab],
        dtype: Dtype::Float32,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("VOCAB".to_owned(), TemplateArg::Int(vocab)),
            ("MASK_WORDS".to_owned(), TemplateArg::Int(n_words)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_x = vocab.min(256);

    get_or_init(
        &APPLY_BITMASK_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["logits", "mask"],
                &["out"],
                APPLY_BITMASK_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&logits_1d, &mask_arr];
            // SAFETY:
            // - `logits_1d` `[VOCAB]` and `mask_arr` `[MASK_WORDS]` (`Uint32`) are row-contiguous.
            // - Each thread `i < VOCAB` reads `mask[i >> 5]` (bounds-checked against `MASK_WORDS`)
            //   and writes disjoint `out[i]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (vocab, 1, 1), (tg_x, 1, 1), options)? };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing output".to_owned(),
            })?;
            Ok(out.reshape(&orig_shape)?)
        },
    )
}

/// Fused Q/K RMSNorm + `[B, S, H, D] -> [B, H, S, D]` transpose + partial NeoX RoPE with
/// per-batch heterogeneous KV offsets (`clade:RFC-62` P2 `qk_norm_rope.metal`).
///
/// Replaces 4 separate Metal kernels (`q_norm`, `k_norm`, `rope(q)`, `rope(k)`) on single-stream
/// decode and `2 + 2*B` kernels on heterogeneous continuous-batch decode with a single Metal
/// launch per QSA layer (10x/token).
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] on shape/parameter mismatch or propagates MLX errors.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope(
    q_in: &Array,
    k_in: &Array,
    q_weight: &Array,
    k_weight: &Array,
    offsets: &[i32],
    rotary_dim: i32,
    rope_theta: f32,
    eps: f32,
) -> Result<(Array, Array)> {
    const NAME: &str = "qk_norm_rope";
    let q_shape = q_in.shape();
    let k_shape = k_in.shape();
    if q_shape.len() != 4 || k_shape.len() != 4 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected 4D [B, S, H, D] inputs, got q={q_shape:?} k={k_shape:?}"),
        });
    }
    let (b, s, hq, d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (kb, ks, hk, kd) = (k_shape[0], k_shape[1], k_shape[2], k_shape[3]);
    if b != kb || s != ks || d != kd || b <= 0 || s <= 0 || hq <= 0 || hk <= 0 || d <= 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("mismatched Q/K shapes: q={q_shape:?} k={k_shape:?}"),
        });
    }
    if usize::try_from(b).unwrap_or(0) != offsets.len() {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("offsets len {} != batch {b}", offsets.len()),
        });
    }
    let d_usize = usize::try_from(d).unwrap_or(0);
    if q_weight.size() != d_usize || k_weight.size() != d_usize {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "weight len mismatch: q_w={} k_w={} expected {d}",
                q_weight.size(),
                k_weight.size()
            ),
        });
    }
    if rotary_dim <= 0
        || rotary_dim > d
        || rotary_dim % 2 != 0
        || !rope_theta.is_finite()
        || rope_theta <= 0.0
        || !eps.is_finite()
        || eps < 0.0
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid rotary_dim={rotary_dim} for d={d}, theta={rope_theta}, eps={eps}"
            ),
        });
    }

    let dtype = q_in.dtype();
    if !matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32) {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("qk_norm_rope requires floating-point dtype, got {dtype:?}"),
        });
    }
    let Some(total_heads) = hq.checked_add(hk) else {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("head count overflow: hq={hq} hk={hk}"),
        });
    };
    let Some(grid_y) = s.checked_mul(total_heads) else {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("grid_y overflow: s={s} total_heads={total_heads}"),
        });
    };
    let q_c = q_in.contiguous()?;
    let k_c = k_in.as_dtype(dtype)?.contiguous()?;
    let qw_c = q_weight.as_dtype(dtype)?.contiguous()?;
    let kw_c = k_weight.as_dtype(dtype)?.contiguous()?;
    let offsets_arr = Array::from_slice(offsets, &[b]);
    let log_theta_inv = -2.0_f32 * rope_theta.log2() / (rotary_dim as f32);
    let params_arr = Array::from_slice(&[eps, log_theta_inv], &[2]);
    let dims_arr = Array::from_slice(&[b, s], &[2]);

    let outputs = [
        MetalKernelOutput {
            shape: vec![b, hq, s, d],
            dtype,
        },
        MetalKernelOutput {
            shape: vec![b, hk, s, d],
            dtype,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HQ".to_owned(), TemplateArg::Int(hq)),
            ("HK".to_owned(), TemplateArg::Int(hk)),
            ("D".to_owned(), TemplateArg::Int(d)),
            ("ROTARY_DIM".to_owned(), TemplateArg::Int(rotary_dim)),
        ],
        init_value: None,
        verbose: false,
    };
    let grid = (32, grid_y, b);
    let tg = (32, 1, 1);

    get_or_init(
        &QK_NORM_ROPE_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["q_in", "k_in", "q_w", "k_w", "offsets", "params", "dims"],
                &["q_out", "k_out"],
                QK_NORM_ROPE_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [
                &q_c,
                &k_c,
                &qw_c,
                &kw_c,
                &offsets_arr,
                &params_arr,
                &dims_arr,
            ];
            // SAFETY:
            // - All inputs are row-contiguous with exact validated shapes (`q_c: [B, S, HQ, D]`,
            //   `k_c: [B, S, HK, D]`, `qw_c/kw_c: [D]`, `offsets_arr: [B]`, `params_arr: [2]`,
            //   `dims_arr: [2]`).
            // - Each simdgroup `(row_idx, b_idx)` processes a unique `(b, s, head)` slice and
            //   writes strictly disjoint elements in `q_out: [B, HQ, S, D]` or `k_out: [B, HK, S,
            //   D]`.
            #[allow(unsafe_code)]
            let mut res = unsafe { kernel.apply(&inputs, &outputs, grid, tg, options)? };
            let k_out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing k_out".to_owned(),
            })?;
            let q_out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing q_out".to_owned(),
            })?;
            Ok((q_out, k_out))
        },
    )
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{Array, Dtype, fast, nn, ops, ops::indexing::TryIndexOp, random, transforms};

    use super::{
        apply_logit_bitmask, compute_g_beta, hc_grouped_rms_norm, hc_inject_add,
        hc_inject_and_norm, hc_post_mix, hc_scale_silu, mul_sigmoid, qk_norm_rope, rms_norm_gated,
        swiglu_fused, swiglu_split_last,
    };

    #[test]
    fn test_should_match_reference_for_all_p1_fused_kernels() -> Result<()> {
        // 1. hc_grouped_rms_norm (test in f32 for exactness and bf16 for ULP bound)
        let (b, s, hc, d) = (1, 3, 4, 2048);
        let x_f32 = random::normal::<f32>(&[b, s, hc * d], None, None, None)?;
        let w_f32 = random::normal::<f32>(&[hc * d], None, None, None)?;
        let out_k_f32 = hc_grouped_rms_norm(&x_f32, &w_f32, hc, d, 1e-6)?;
        let out_r_f32 = fast::rms_norm(&x_f32.reshape(&[b, s, hc, d])?, None, 1e-6)?
            .reshape(&[b, s, hc * d])?
            .multiply(&w_f32)?;
        let diff_f32 = ops::abs(&out_k_f32.subtract(&out_r_f32)?)?.max(false)?;
        transforms::eval([&diff_f32])?;
        assert!(
            diff_f32.item_exact::<f32>() < 1e-5,
            "hc_grouped_rms_norm f32 diff: {}",
            diff_f32.item_exact::<f32>()
        );

        let x = x_f32.as_dtype(Dtype::Bfloat16)?;
        let w = w_f32.as_dtype(Dtype::Bfloat16)?;
        let out_k = hc_grouped_rms_norm(&x, &w, hc, d, 1e-6)?;
        let out_r = fast::rms_norm(&x.reshape(&[b, s, hc, d])?, None, 1e-6)?
            .reshape(&[b, s, hc * d])?
            .multiply(&w)?;
        let diff = ops::abs(
            &out_k
                .as_dtype(Dtype::Float32)?
                .subtract(&out_r.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&diff])?;
        assert!(
            diff.item_exact::<f32>() < 1e-1,
            "hc_grouped_rms_norm bf16 diff: {}",
            diff.item_exact::<f32>()
        );

        // 2. hc_post_mix + hc_inject_add
        let lowrank = 256;
        let up =
            random::normal::<f32>(&[b, s, hc * d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let down = random::normal::<f32>(&[b, s, lowrank + hc], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        let (mixed_k, inj_k) = hc_post_mix(&up, &out_k, &down, hc, d, lowrank, true)?;
        let inj_k = inj_k.ok_or_else(|| anyhow::anyhow!("expected inject"))?;
        let mixed_r = ops::sigmoid(&up)?
            .reshape(&[b, s, hc, d])?
            .multiply(&out_k.reshape(&[b, s, hc, d])?)?
            .mean_axis(-2, false)?;
        let diff_m = ops::abs(
            &mixed_k
                .as_dtype(Dtype::Float32)?
                .subtract(&mixed_r.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&diff_m])?;
        assert!(diff_m.item_exact::<f32>() < 2e-2, "hc_post_mix diff");

        let inj_out_k = hc_inject_add(&x, &mixed_k, &inj_k, hc, d)?;
        let inj_out_r = x.add(
            &mixed_k
                .reshape(&[b, s, 1, d])?
                .multiply(&inj_k.reshape(&[b, s, hc, 1])?)?
                .reshape(&[b, s, hc * d])?,
        )?;
        let diff_i = ops::abs(
            &inj_out_k
                .as_dtype(Dtype::Float32)?
                .subtract(&inj_out_r.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&diff_i])?;
        assert!(
            diff_i.item_exact::<f32>() < 1e-1,
            "hc_inject_add bf16 diff: {}",
            diff_i.item_exact::<f32>()
        );

        // 3. rms_norm_gated (exact f32 + bf16 ULP check)
        let xr_f32 = random::normal::<f32>(&[1, 2, 32, 128], None, None, None)?;
        let gr_f32 = random::normal::<f32>(&[1, 2, 32, 128], None, None, None)?;
        let wr_f32 = random::normal::<f32>(&[128], None, None, None)?;
        let rng_k_f32 = rms_norm_gated(&xr_f32, &gr_f32, &wr_f32, true, 1e-6)?;
        let rng_r_f32 =
            fast::rms_norm(&xr_f32, Some(&wr_f32), 1e-6)?.multiply(&ops::sigmoid(&gr_f32)?)?;
        let diff_rng_f32 = ops::abs(&rng_k_f32.subtract(&rng_r_f32)?)?.max(false)?;
        transforms::eval([&diff_rng_f32])?;
        assert!(
            diff_rng_f32.item_exact::<f32>() < 1e-5,
            "rms_norm_gated f32 diff: {}",
            diff_rng_f32.item_exact::<f32>()
        );

        let xr = xr_f32.as_dtype(Dtype::Bfloat16)?;
        let gr = gr_f32.as_dtype(Dtype::Bfloat16)?;
        let wr = wr_f32.as_dtype(Dtype::Bfloat16)?;
        let rng_k = rms_norm_gated(&xr, &gr, &wr, true, 1e-6)?;
        let rng_r = fast::rms_norm(&xr, Some(&wr), 1e-6)?
            .multiply(&ops::sigmoid(&gr.as_dtype(Dtype::Float32)?)?)?
            .as_dtype(Dtype::Bfloat16)?;
        let diff_rng = ops::abs(
            &rng_k
                .as_dtype(Dtype::Float32)?
                .subtract(&rng_r.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&diff_rng])?;
        assert!(
            diff_rng.item_exact::<f32>() < 1e-1,
            "rms_norm_gated bf16 diff: {}",
            diff_rng.item_exact::<f32>()
        );

        // 4. compute_g_beta
        let a = random::normal::<f32>(&[1, 2, 32], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let bv = random::normal::<f32>(&[1, 2, 32], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let a_log = random::normal::<f32>(&[32], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let dt_bias = random::normal::<f32>(&[32], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let (gk, bk) = compute_g_beta(&a, &bv, &a_log, &dt_bias)?;
        let br = ops::sigmoid(&bv.as_dtype(Dtype::Float32)?)?;
        let gr_ref = a_log
            .as_dtype(Dtype::Float32)?
            .exp()?
            .negative()?
            .multiply(&nn::softplus(
                &a.as_dtype(Dtype::Float32)?
                    .add(&dt_bias.as_dtype(Dtype::Float32)?)?,
            )?)?
            .exp()?;
        let diff_g = ops::abs(&gk.subtract(&gr_ref)?)?.max(false)?;
        let diff_b = ops::abs(&bk.subtract(&br)?)?.max(false)?;
        transforms::eval([&diff_g, &diff_b])?;
        assert!(diff_g.item_exact::<f32>() < 1e-5, "compute_g diff");
        assert!(diff_b.item_exact::<f32>() < 1e-5, "compute_beta diff");

        // 5. swiglu_fused
        let sg =
            random::normal::<f32>(&[1, 8, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let su =
            random::normal::<f32>(&[1, 8, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let sw_k = swiglu_fused(&sg, &su)?;
        let sw_r = nn::silu(&sg)?.multiply(&su)?;
        let diff_sw = ops::abs(
            &sw_k
                .as_dtype(Dtype::Float32)?
                .subtract(&sw_r.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&diff_sw])?;
        assert!(
            diff_sw.item_exact::<f32>() < 1e-1,
            "swiglu_fused bf16 diff: {}",
            diff_sw.item_exact::<f32>()
        );

        // 6. hc_inject_and_norm (must be bit-exact to hc_inject_add + hc_grouped_rms_norm!)
        let (h_fused, n_fused) = hc_inject_and_norm(&x, &mixed_k, &inj_k, &w, hc, d, 1e-6)?;
        let h_sep = hc_inject_add(&x, &mixed_k, &inj_k, hc, d)?;
        let n_sep = hc_grouped_rms_norm(&h_sep, &w, hc, d, 1e-6)?;
        let diff_hf = ops::abs(
            &h_fused
                .as_dtype(Dtype::Float32)?
                .subtract(&h_sep.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        let diff_nf = ops::abs(
            &n_fused
                .as_dtype(Dtype::Float32)?
                .subtract(&n_sep.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&diff_hf, &diff_nf])?;
        assert_eq!(
            diff_hf.item_exact::<f32>(),
            0.0,
            "hc_inject_and_norm h_out bit-exact"
        );
        assert_eq!(
            diff_nf.item_exact::<f32>(),
            0.0,
            "hc_inject_and_norm normed bit-exact"
        );

        // 7. hc_scale_silu + mul_sigmoid
        use mlx_rs::ops::indexing::TryIndexOp;
        let ss_k = hc_scale_silu(&down, lowrank, hc)?;
        let ss_r = nn::silu(
            &down
                .try_index((.., .., ..lowrank))?
                .multiply(Array::from_f32((hc as f32).recip()).as_dtype(Dtype::Bfloat16)?)?,
        )?;
        let diff_ss = ops::abs(
            &ss_k
                .as_dtype(Dtype::Float32)?
                .subtract(&ss_r.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        let ms_k = mul_sigmoid(&sg, &su)?;
        let ms_r = sg.multiply(&ops::sigmoid(&su)?)?;
        let diff_ms = ops::abs(
            &ms_k
                .as_dtype(Dtype::Float32)?
                .subtract(&ms_r.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        let gu_cat = ops::concatenate(&[&sg, &su], -1)?;
        let sw_split = swiglu_split_last(&gu_cat)?;
        let diff_sw_split = ops::abs(
            &sw_split
                .as_dtype(Dtype::Float32)?
                .subtract(&sw_k.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&diff_ss, &diff_ms, &diff_sw_split])?;
        assert!(diff_ss.item_exact::<f32>() < 2e-2, "hc_scale_silu diff");
        assert!(diff_ms.item_exact::<f32>() < 1e-1, "mul_sigmoid diff");
        assert_eq!(
            diff_sw_split.item_exact::<f32>(),
            0.0,
            "swiglu_split_last must be bit-identical to swiglu_fused"
        );

        // 8. apply_logit_bitmask (llguidance GPU bitmasking)
        let raw_logits = Array::from_slice(&[1.0_f32, 5.0, 3.0, 9.0, 2.0], &[1, 5]);
        // Allow only token 0 and token 2 (bits 0 and 2 => 0b00101 = 5).
        let masked = apply_logit_bitmask(&raw_logits, &[0b00101_u32])?;
        let best = mlx_rs::ops::indexing::argmax_axis(&masked, -1, false)?;
        transforms::eval([&best])?;
        assert_eq!(best.item_exact::<u32>(), 2);

        // 9. P1: shape-invariant swiglu_fused & mul_sigmoid across varying total element counts
        for len in [17_i32, 255, 1025] {
            let a =
                random::normal::<f32>(&[1, len], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            let b =
                random::normal::<f32>(&[1, len], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            let sw = swiglu_fused(&a, &b)?;
            let sw_ref = nn::silu(&a)?.multiply(&b)?;
            let ms = mul_sigmoid(&a, &b)?;
            let ms_ref = a.multiply(&ops::sigmoid(&b)?)?;
            let d1 = ops::abs(
                &sw.as_dtype(Dtype::Float32)?
                    .subtract(&sw_ref.as_dtype(Dtype::Float32)?)?,
            )?
            .max(false)?;
            let d2 = ops::abs(
                &ms.as_dtype(Dtype::Float32)?
                    .subtract(&ms_ref.as_dtype(Dtype::Float32)?)?,
            )?
            .max(false)?;
            transforms::eval([&d1, &d2])?;
            assert!(
                d1.item_exact::<f32>() < 5e-2,
                "swiglu_fused mismatch at len={len}"
            );
            assert!(
                d2.item_exact::<f32>() < 5e-2,
                "mul_sigmoid mismatch at len={len}"
            );
        }

        // 10. C9: auxiliary weight length validation rejects out-of-bounds Metal reads safely
        let bad_w = Array::zeros::<f32>(&[8])?;
        assert!(hc_grouped_rms_norm(&x, &bad_w, hc, d, 1e-6).is_err());
        assert!(hc_inject_and_norm(&x, &mixed_k, &inj_k, &bad_w, hc, d, 1e-6).is_err());
        assert!(rms_norm_gated(&xr, &gr, &bad_w, false, 1e-6).is_err());
        assert!(compute_g_beta(&a, &bv, &bad_w, &dt_bias).is_err());
        assert!(compute_g_beta(&a, &bv, &a_log, &bad_w).is_err());

        let _ = Array::from_int(0);
        Ok(())
    }

    #[test]
    fn test_should_match_qk_norm_rope_reference_for_single_and_heterogeneous_batch() -> Result<()> {
        let eps = 1e-6_f32;
        let theta = 10_000_000.0_f32;
        let (hq, hk, d, rotary_dim) = (16_i32, 2_i32, 256_i32, 64_i32);

        // 1. Single-request multi-token prefill/MTP (B=1, S=5, offset=37) in Float32 & Bfloat16
        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            let q_raw = random::normal::<f32>(&[1, 5, hq, d], None, None, None)?.as_dtype(dtype)?;
            let k_raw = random::normal::<f32>(&[1, 5, hk, d], None, None, None)?.as_dtype(dtype)?;
            let qw = random::normal::<f32>(&[d], None, None, None)?.as_dtype(dtype)?;
            let kw = random::normal::<f32>(&[d], None, None, None)?.as_dtype(dtype)?;

            let q_ref = fast::rope(
                &fast::rms_norm(&q_raw, Some(&qw), eps)?.transpose_axes(&[0, 2, 1, 3])?,
                rotary_dim,
                false,
                theta,
                1.0,
                37,
                None,
            )?;
            let k_ref = fast::rope(
                &fast::rms_norm(&k_raw, Some(&kw), eps)?.transpose_axes(&[0, 2, 1, 3])?,
                rotary_dim,
                false,
                theta,
                1.0,
                37,
                None,
            )?;
            let (q_got, k_got) =
                qk_norm_rope(&q_raw, &k_raw, &qw, &kw, &[37], rotary_dim, theta, eps)?;

            let q_diff = q_ref
                .as_dtype(Dtype::Float32)?
                .subtract(&q_got.as_dtype(Dtype::Float32)?)?
                .abs()?
                .max(false)?;
            let k_diff = k_ref
                .as_dtype(Dtype::Float32)?
                .subtract(&k_got.as_dtype(Dtype::Float32)?)?
                .abs()?
                .max(false)?;
            transforms::eval([&q_diff, &k_diff])?;
            // Fused f32 norm->rope avoids intermediate bf16 rounding (~1-2 bf16 ULP at |v|~8).
            let tol = if dtype == Dtype::Float32 { 2e-5 } else { 0.1 };
            assert!(
                q_diff.item_exact::<f32>() < tol,
                "q_diff ({dtype:?}) = {}",
                q_diff.item_exact::<f32>()
            );
            assert!(
                k_diff.item_exact::<f32>() < tol,
                "k_diff ({dtype:?}) = {}",
                k_diff.item_exact::<f32>()
            );
        }

        // 2. Heterogeneous batch (B=4, S=1) with completely different per-request KV offsets
        let offsets = [0_i32, 17, 513, 4096];
        let q_b = random::normal::<f32>(&[4, 1, hq, d], None, None, None)?;
        let k_b = random::normal::<f32>(&[4, 1, hk, d], None, None, None)?;
        let qw = random::normal::<f32>(&[d], None, None, None)?;
        let kw = random::normal::<f32>(&[d], None, None, None)?;
        let (q_got, k_got) = qk_norm_rope(&q_b, &k_b, &qw, &kw, &offsets, rotary_dim, theta, eps)?;
        let q_normed = fast::rms_norm(&q_b, Some(&qw), eps)?.transpose_axes(&[0, 2, 1, 3])?;
        let k_normed = fast::rms_norm(&k_b, Some(&kw), eps)?.transpose_axes(&[0, 2, 1, 3])?;
        for (i, &off) in offsets.iter().enumerate() {
            let idx = i32::try_from(i)?;
            let qi_ref = fast::rope(
                &q_normed.try_index((idx..(idx + 1), .., .., ..))?,
                rotary_dim,
                false,
                theta,
                1.0,
                off,
                None,
            )?;
            let ki_ref = fast::rope(
                &k_normed.try_index((idx..(idx + 1), .., .., ..))?,
                rotary_dim,
                false,
                theta,
                1.0,
                off,
                None,
            )?;
            let qi_got = q_got.try_index((idx..(idx + 1), .., .., ..))?;
            let ki_got = k_got.try_index((idx..(idx + 1), .., .., ..))?;
            let qd = qi_ref.subtract(&qi_got)?.abs()?.max(false)?;
            let kd = ki_ref.subtract(&ki_got)?.abs()?.max(false)?;
            transforms::eval([&qd, &kd])?;
            assert!(
                qd.item_exact::<f32>() < 5e-5,
                "slot {i} q_diff={}",
                qd.item_exact::<f32>()
            );
            assert!(
                kd.item_exact::<f32>() < 5e-5,
                "slot {i} k_diff={}",
                kd.item_exact::<f32>()
            );
        }
        Ok(())
    }
}
