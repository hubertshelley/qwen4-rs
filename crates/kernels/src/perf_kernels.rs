//! Phase 1–2 (`clade:DES-397`) high-throughput fused Metal kernels:
//! - MoE fused routing & combine: [`moe_router_topk8`], [`moe_combine_shared`]
//! - Zero-copy strided GDN/QSA kernels eliminating ~210 hidden `Copy` launches per verify/prefill:
//!   [`compute_g_beta_strided`], [`rms_norm_gated_strided`], [`qk_norm_rope_qsa_fused`],
//!   [`mul_sigmoid_qsa_strided`], [`gdn_conv_silu_qknorm`]
//! - Single-pass log-space histogram nucleus threshold: [`top_p_threshold`]

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

use crate::error::{KernelError, Result};

const MOE_ROUTER_TOPK8_SRC: &str = include_str!("../metal/moe_router_topk8.metal");
const MOE_COMBINE_SHARED_SRC: &str = include_str!("../metal/moe_combine_shared.metal");
const COMPUTE_G_BETA_STRIDED_SRC: &str = include_str!("../metal/compute_g_beta_strided.metal");
const RMS_NORM_GATED_STRIDED_SRC: &str = include_str!("../metal/rms_norm_gated_strided.metal");
const QK_NORM_ROPE_QSA_FUSED_SRC: &str = include_str!("../metal/qk_norm_rope_qsa_fused.metal");
const MUL_SIGMOID_QSA_STRIDED_SRC: &str = include_str!("../metal/mul_sigmoid_qsa_strided.metal");
const TOP_P_HISTOGRAM_SRC: &str = include_str!("../metal/top_p_histogram.metal");
const TOP_P_FIND_THRESH_SRC: &str = include_str!("../metal/top_p_find_thresh.metal");
const GDN_CONV_SILU_QKNORM_SRC: &str = include_str!("../metal/gdn_conv_silu_qknorm.metal");

thread_local! {
    static MOE_ROUTER_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static MOE_COMBINE_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static G_BETA_STRIDED_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static RMS_GATED_STRIDED_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static QK_ROPE_QSA_FUSED_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static MUL_SIG_QSA_STRIDED_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static TOP_P_HIST_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static TOP_P_THRESH_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static GDN_PRE_STEP_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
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
                kernel: "perf_kernels",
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

/// Fused MoE Top-K router + Softmax (`E % 32 == 0`, `E <= 512`, `1 <= top_k <= 16`).
///
/// Replaces `negative + argpartition + slice + take_along_axis + softmax` with a single
/// 1-simdgroup-per-token Metal kernel.
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn moe_router_topk8(logits: &Array, top_k: i32) -> Result<(Array, Array)> {
    const NAME: &str = "moe_router_topk8";
    let shape = logits.shape();
    if shape.len() != 3 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected 3D logits [B, S, E], got {shape:?}"),
        });
    }
    let (b, s, e) = (
        *shape.first().unwrap_or(&1),
        *shape.get(1).unwrap_or(&1),
        *shape.get(2).unwrap_or(&0),
    );
    let n = b * s;
    if n <= 0 || e <= 0 || e % 32 != 0 || e > 512 || !(1..=16).contains(&top_k) || top_k > e {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("unsupported dims: shape={shape:?}, top_k={top_k}"),
        });
    }

    let logits_f32 = if logits.dtype() == Dtype::Float32 {
        logits.reshape(&[n, e])?
    } else {
        logits.as_dtype(Dtype::Float32)?.reshape(&[n, e])?
    };

    let outputs = [
        MetalKernelOutput {
            shape: vec![n, top_k],
            dtype: Dtype::Int32,
        },
        MetalKernelOutput {
            shape: vec![n, top_k],
            dtype: Dtype::Float32,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("E".to_owned(), TemplateArg::Int(e)),
            ("TOP_K".to_owned(), TemplateArg::Int(top_k)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_y = n.min(8);

    get_or_init(
        &MOE_ROUTER_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["logits"],
                &["top_idx", "top_weights"],
                MOE_ROUTER_TOPK8_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&logits_f32];
            // SAFETY:
            // - `logits_f32` is row-contiguous `[N, E]` float32 with `E % 32 == 0` and `TOP_K <=
            //   E`.
            // - Each simdgroup `n in 0..N` writes disjoint rows `top_idx[n]` and `top_weights[n]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (32, n, 1), (32, tg_y, 1), options)? };
            let weights = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing top_weights".to_owned(),
            })?;
            let indices = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing top_idx".to_owned(),
            })?;
            Ok((
                indices.reshape(&[b, s, top_k])?,
                weights.reshape(&[b, s, top_k])?,
            ))
        },
    )
}

/// Fused MoE routed-expert weighted reduction + sigmoid-gated shared-expert addition.
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn moe_combine_shared(
    routed: &Array,
    weights: &Array,
    shared_out: &Array,
    shared_gate: &Array,
) -> Result<Array> {
    const NAME: &str = "moe_combine_shared";
    let r_shape = routed.shape();
    if r_shape.len() != 4 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected 4D routed [B, S, TOP_K, D], got {r_shape:?}"),
        });
    }
    let (b, s, top_k, d) = (
        *r_shape.first().unwrap_or(&1),
        *r_shape.get(1).unwrap_or(&1),
        *r_shape.get(2).unwrap_or(&0),
        *r_shape.get(3).unwrap_or(&0),
    );
    let n = b * s;
    if n <= 0
        || top_k <= 0
        || d <= 0
        || weights.shape() != [b, s, top_k]
        || shared_out.shape() != [b, s, d]
        || shared_gate.shape() != [b, s, 1]
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "shape mismatch: routed={r_shape:?}, weights={:?}, shared_out={:?}, \
                 shared_gate={:?}",
                weights.shape(),
                shared_out.shape(),
                shared_gate.shape()
            ),
        });
    }

    let dtype = shared_out.dtype();
    let routed_t = if routed.dtype() == dtype {
        routed.reshape(&[n, top_k, d])?
    } else {
        routed.as_dtype(dtype)?.reshape(&[n, top_k, d])?
    };
    let w_f32 = if weights.dtype() == Dtype::Float32 {
        weights.reshape(&[n, top_k])?
    } else {
        weights.as_dtype(Dtype::Float32)?.reshape(&[n, top_k])?
    };
    let sh_2d = shared_out.reshape(&[n, d])?;
    let sg_1d = if shared_gate.dtype() == dtype {
        shared_gate.reshape(&[n])?
    } else {
        shared_gate.as_dtype(dtype)?.reshape(&[n])?
    };

    let outputs = [MetalKernelOutput {
        shape: vec![n, d],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("TOP_K".to_owned(), TemplateArg::Int(top_k)),
            ("D".to_owned(), TemplateArg::Int(d)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_x = d.min(256);

    get_or_init(
        &MOE_COMBINE_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["routed", "weights", "shared_out", "shared_gate"],
                &["out"],
                MOE_COMBINE_SHARED_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&routed_t, &w_f32, &sh_2d, &sg_1d];
            // SAFETY:
            // - All inputs are row-contiguous with matching `[N, TOP_K, D]`, `[N, TOP_K]`, `[N,
            //   D]`, and `[N]` shapes.
            // - Thread `(d, n)` writes disjoint `out[n, d]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (d, n, 1), (tg_x, 1, 1), options)? };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing out".to_owned(),
            })?;
            Ok(out.reshape(&[b, s, d])?)
        },
    )
}

/// Stride-aware fused Gated DeltaNet `(g, beta)` reading `a` and `b` directly from the fused
/// `in_proj` output `[B, S, IN_STRIDE]` without triggering hidden `Copy` kernels on `S > 1`.
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn compute_g_beta_strided(
    proj_all: &Array,
    a_off: i32,
    b_off: i32,
    hv: i32,
    a_log: &Array,
    dt_bias: &Array,
) -> Result<(Array, Array)> {
    const NAME: &str = "compute_g_beta_strided";
    let shape = proj_all.shape();
    if shape.len() != 3 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected 3D proj_all [B, S, IN_STRIDE], got {shape:?}"),
        });
    }
    let (batch, seq, stride) = (
        *shape.first().unwrap_or(&1),
        *shape.get(1).unwrap_or(&1),
        *shape.get(2).unwrap_or(&0),
    );
    let n = batch * seq;
    let hv_usize = usize::try_from(hv).unwrap_or(0);
    if n <= 0
        || hv <= 0
        || a_off < 0
        || b_off < 0
        || a_off + hv > stride
        || b_off + hv > stride
        || a_log.size() != hv_usize
        || dt_bias.size() != hv_usize
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid offsets/dims: shape={shape:?}, a_off={a_off}, b_off={b_off}, hv={hv}"
            ),
        });
    }

    let proj_2d = proj_all.reshape(&[n, stride])?;
    let dtype = proj_all.dtype();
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
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HV".to_owned(), TemplateArg::Int(hv)),
            ("IN_STRIDE".to_owned(), TemplateArg::Int(stride)),
            ("A_OFF".to_owned(), TemplateArg::Int(a_off)),
            ("B_OFF".to_owned(), TemplateArg::Int(b_off)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_x = hv.min(32);

    get_or_init(
        &G_BETA_STRIDED_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["proj_all", "a_log", "dt_bias"],
                &["g", "beta"],
                COMPUTE_G_BETA_STRIDED_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&proj_2d, a_log, dt_bias];
            // SAFETY:
            // - `proj_2d` is row-contiguous `[N, IN_STRIDE]` with `A_OFF + HV <= IN_STRIDE` and
            //   `B_OFF + HV <= IN_STRIDE`; `a_log` and `dt_bias` have length `HV`.
            // - Thread `(h, n)` writes disjoint `g[n, h]` and `beta[n, h]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (hv, n, 1), (tg_x, 1, 1), options)? };
            let beta = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing beta".to_owned(),
            })?;
            let g = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing g".to_owned(),
            })?;
            Ok((
                g.reshape(&[batch, seq, hv])?,
                beta.reshape(&[batch, seq, hv])?,
            ))
        },
    )
}

/// Stride-aware fused Gated RMSNorm for Gated DeltaNet output, reading `gate` (`z`) directly from
/// the fused `in_proj` output `[B, S, IN_STRIDE]` at `gate_off` with zero hidden copy.
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn rms_norm_gated_strided(
    x: &Array,
    proj_all: &Array,
    gate_off: i32,
    weight: &Array,
    use_sigmoid: bool,
    eps: f32,
) -> Result<Array> {
    const NAME: &str = "rms_norm_gated_strided";
    let x_shape = x.shape();
    let p_shape = proj_all.shape();
    if x_shape.len() != 4 || p_shape.len() != 3 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected x [B,S,Hv,Dv] and proj_all [B,S,Stride], got x={x_shape:?} p={p_shape:?}"
            ),
        });
    }
    let (b, s, hv, d) = (
        *x_shape.first().unwrap_or(&1),
        *x_shape.get(1).unwrap_or(&1),
        *x_shape.get(2).unwrap_or(&0),
        *x_shape.get(3).unwrap_or(&0),
    );
    let stride = *p_shape.get(2).unwrap_or(&0);
    let n_tok = b * s;
    let n_rows = n_tok * hv;

    if p_shape[0] != b
        || p_shape[1] != s
        || n_rows <= 0
        || d <= 0
        || d % 32 != 0
        || gate_off < 0
        || gate_off + hv * d > stride
        || weight.size() != usize::try_from(d).unwrap_or(0)
        || x.dtype() != proj_all.dtype()
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid dims: x={x_shape:?}, proj_all={p_shape:?}, gate_off={gate_off}, \
                 weight_len={}",
                weight.size()
            ),
        });
    }

    let dtype = x.dtype();
    let x_2d = x.reshape(&[n_rows, d])?;
    let p_2d = proj_all.reshape(&[n_tok, stride])?;

    let outputs = [MetalKernelOutput {
        shape: vec![n_rows, d],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HV".to_owned(), TemplateArg::Int(hv)),
            ("D".to_owned(), TemplateArg::Int(d)),
            ("IN_STRIDE".to_owned(), TemplateArg::Int(stride)),
            ("GATE_OFF".to_owned(), TemplateArg::Int(gate_off)),
            ("USE_SIGMOID".to_owned(), TemplateArg::Bool(use_sigmoid)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_y = n_rows.min(8);

    get_or_init(
        &RMS_GATED_STRIDED_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["x", "proj_all", "w"],
                &["out"],
                RMS_NORM_GATED_STRIDED_SRC,
                MetalKernelOptions {
                    header: format!("static constant constexpr float EPS = {eps:.9e}f;\n"),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )?)
        },
        |kernel| {
            let inputs = [&x_2d, &p_2d, weight];
            // SAFETY:
            // - `x_2d` `[N_TOK*HV, D]`, `p_2d` `[N_TOK, IN_STRIDE]` with `GATE_OFF + HV*D <=
            //   IN_STRIDE`, and `weight` `[D]` are all row-contiguous and validated above.
            // - Grid `(32, N_TOK*HV, 1)` writes disjoint rows of `out`.
            #[allow(unsafe_code)]
            let mut res = unsafe {
                kernel.apply(&inputs, &outputs, (32, n_rows, 1), (32, tg_y, 1), options)?
            };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing out".to_owned(),
            })?;
            Ok(out.reshape(x_shape)?)
        },
    )
}

/// Zero-copy fused Q/K RMSNorm + `[B, S, H, D] -> [B, H, S, D]` transpose + partial NeoX RoPE
/// reading directly from QSA fused `in_proj` output `[B, S, IN_STRIDE]`.
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_qsa_fused(
    proj_all: &Array,
    k_off: i32,
    hq: i32,
    hk: i32,
    d: i32,
    q_weight: &Array,
    k_weight: &Array,
    offsets: &[i32],
    rotary_dim: i32,
    rope_theta: f32,
    eps: f32,
) -> Result<(Array, Array)> {
    const NAME: &str = "qk_norm_rope_qsa_fused";
    let p_shape = proj_all.shape();
    if p_shape.len() != 3 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected 3D proj_all [B, S, IN_STRIDE], got {p_shape:?}"),
        });
    }
    let (b, s, stride) = (
        *p_shape.first().unwrap_or(&1),
        *p_shape.get(1).unwrap_or(&1),
        *p_shape.get(2).unwrap_or(&0),
    );
    let b_usize = usize::try_from(b).unwrap_or(0);
    if b <= 0
        || s <= 0
        || hq <= 0
        || hk <= 0
        || d <= 0
        || rotary_dim <= 0
        || rotary_dim > d
        || rotary_dim % 2 != 0
        || k_off < hq * 2 * d
        || k_off + hk * d > stride
        || offsets.len() != b_usize
        || q_weight.size() != usize::try_from(d).unwrap_or(0)
        || k_weight.size() != usize::try_from(d).unwrap_or(0)
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid dims: proj_all={p_shape:?}, k_off={k_off}, hq={hq}, hk={hk}, d={d}, \
                 rotary_dim={rotary_dim}, offsets_len={}",
                offsets.len()
            ),
        });
    }

    let dtype = proj_all.dtype();
    let p_2d = proj_all.reshape(&[b * s, stride])?;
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
            ("IN_STRIDE".to_owned(), TemplateArg::Int(stride)),
            ("K_OFF".to_owned(), TemplateArg::Int(k_off)),
            ("ROTARY_DIM".to_owned(), TemplateArg::Int(rotary_dim)),
        ],
        init_value: None,
        verbose: false,
    };

    get_or_init(
        &QK_ROPE_QSA_FUSED_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["proj_all", "q_w", "k_w", "offsets", "params", "dims"],
                &["q_out", "k_out"],
                QK_NORM_ROPE_QSA_FUSED_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [
                &p_2d,
                q_weight,
                k_weight,
                &offsets_arr,
                &params_arr,
                &dims_arr,
            ];
            let grid_y = s * (hq + hk);
            // SAFETY:
            // - All inputs are row-contiguous with validated bounds `HQ*2*D <= K_OFF` and `K_OFF +
            //   HK*D <= IN_STRIDE`, `offsets.len() == B`.
            // - Grid `(32, S*(HQ+HK), B)` writes disjoint `(b, h, s, :)` rows of `q_out` / `k_out`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (32, grid_y, b), (32, 1, 1), options)? };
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

/// Zero-copy QSA output gating (`x * sigmoid(gate)`) reading interleaved `gate` directly from
/// fused QSA `in_proj` output `[B, S, IN_STRIDE]`.
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
pub fn mul_sigmoid_qsa_strided(x: &Array, proj_all: &Array, hq: i32, d: i32) -> Result<Array> {
    const NAME: &str = "mul_sigmoid_qsa_strided";
    let x_shape = x.shape();
    let p_shape = proj_all.shape();
    if x_shape.len() != 3 || p_shape.len() != 3 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected 3D x [B,S,HQ*D] and proj_all [B,S,Stride], got x={x_shape:?} \
                 p={p_shape:?}"
            ),
        });
    }
    let (b, s, cols) = (
        *x_shape.first().unwrap_or(&1),
        *x_shape.get(1).unwrap_or(&1),
        *x_shape.get(2).unwrap_or(&0),
    );
    let stride = *p_shape.get(2).unwrap_or(&0);
    let n = b * s;
    if p_shape[0] != b
        || p_shape[1] != s
        || n <= 0
        || hq <= 0
        || d <= 0
        || cols != hq * d
        || hq * 2 * d > stride
        || x.dtype() != proj_all.dtype()
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("invalid dims: x={x_shape:?}, proj_all={p_shape:?}, hq={hq}, d={d}"),
        });
    }

    let dtype = x.dtype();
    let x_2d = x.reshape(&[n, cols])?;
    let p_2d = proj_all.reshape(&[n, stride])?;

    let outputs = [MetalKernelOutput {
        shape: vec![n, cols],
        dtype,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HQ".to_owned(), TemplateArg::Int(hq)),
            ("D".to_owned(), TemplateArg::Int(d)),
            ("IN_STRIDE".to_owned(), TemplateArg::Int(stride)),
        ],
        init_value: None,
        verbose: false,
    };
    let tg_x = cols.min(256);

    get_or_init(
        &MUL_SIG_QSA_STRIDED_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["x", "proj_all"],
                &["out"],
                MUL_SIGMOID_QSA_STRIDED_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&x_2d, &p_2d];
            // SAFETY:
            // - `x_2d` `[N, HQ*D]` and `p_2d` `[N, IN_STRIDE]` with `HQ*2*D <= IN_STRIDE`.
            // - Thread `(col, n)` writes disjoint `out[n, col]`.
            #[allow(unsafe_code)]
            let mut res =
                unsafe { kernel.apply(&inputs, &outputs, (cols, n, 1), (tg_x, 1, 1), options)? };
            let out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing out".to_owned(),
            })?;
            Ok(out.reshape(x_shape)?)
        },
    )
}

/// Computes exact `top_p` nucleus cutoff thresholds (`[M, 1]` Float32) for normalized probability
/// rows `probs` (`[M, V]` Float32) in two lightweight Metal kernels (replacing 14-iteration MLX
/// bisection = 70 launches).
///
/// # Errors
///
/// Returns [`KernelError`] on shape/dtype mismatch or GPU error.
pub fn top_p_threshold(probs: &Array, top_p: f32) -> Result<Array> {
    const NAME: &str = "top_p_threshold";
    let shape = probs.shape();
    if shape.len() != 2 || probs.dtype() != Dtype::Float32 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected 2D Float32 probs [M, V], got {shape:?} {:?}",
                probs.dtype()
            ),
        });
    }
    let (m, v) = (*shape.first().unwrap_or(&0), *shape.get(1).unwrap_or(&0));
    if m <= 0 || v <= 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected positive dims, got {shape:?}"),
        });
    }

    let num_blocks = ((v + 4095) / 4096).clamp(1, 64);
    let hist_outputs = [
        MetalKernelOutput {
            shape: vec![m, 2048],
            dtype: Dtype::Uint32,
        },
        MetalKernelOutput {
            shape: vec![m],
            dtype: Dtype::Uint32,
        },
    ];
    let hist_opts = MetalKernelApplyOptions {
        template_args: vec![("V".to_owned(), TemplateArg::Int(v))],
        init_value: Some(0.0),
        verbose: false,
    };

    let (hist, max_bits) = get_or_init(
        &TOP_P_HIST_KERNEL,
        || {
            Ok(MetalKernel::new(
                "top_p_histogram",
                &["probs"],
                &["hist", "max_bits"],
                TOP_P_HISTOGRAM_SRC,
                MetalKernelOptions {
                    header: String::new(),
                    ensure_row_contiguous: true,
                    atomic_outputs: true,
                },
            )?)
        },
        |kernel| {
            let inputs = [probs];
            // SAFETY:
            // - `probs` is row-contiguous `[M, V]` float32; outputs `hist [M, 2048]` and `max_bits
            //   [M]` are zero-initialized `atomic_uint` buffers updated via relaxed atomics within
            //   validated bounds `[0, 2048)` and `[0, M)`.
            #[allow(unsafe_code)]
            let mut res = unsafe {
                kernel.apply(
                    &inputs,
                    &hist_outputs,
                    (256, num_blocks, m),
                    (256, 1, 1),
                    hist_opts,
                )?
            };
            let max_bits = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing max_bits".to_owned(),
            })?;
            let hist = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing hist".to_owned(),
            })?;
            Ok((hist, max_bits))
        },
    )?;

    let top_p_arr = Array::from_slice(&[top_p], &[1]);
    let thresh_outputs = [MetalKernelOutput {
        shape: vec![m, 1],
        dtype: Dtype::Float32,
    }];
    let thresh_opts = MetalKernelApplyOptions {
        template_args: Vec::new(),
        init_value: None,
        verbose: false,
    };

    get_or_init(
        &TOP_P_THRESH_KERNEL,
        || {
            Ok(MetalKernel::new(
                "top_p_find_thresh",
                &["hist", "max_bits", "top_p"],
                &["thresh"],
                TOP_P_FIND_THRESH_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&hist, &max_bits, &top_p_arr];
            // SAFETY:
            // - `hist` `[M, 2048]` uint32, `max_bits` `[M]` uint32, `top_p_arr` `[1]` float32.
            // - Grid `(256, M, 1)` with TG `(256, 1, 1)` writes disjoint `thresh[m]`.
            #[allow(unsafe_code)]
            let mut res = unsafe {
                kernel.apply(
                    &inputs,
                    &thresh_outputs,
                    (256, m, 1),
                    (256, 1, 1),
                    thresh_opts,
                )?
            };
            res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing thresh".to_owned(),
            })
        },
    )
}

/// Mega-fused Gated DeltaNet pre-recurrence kernel (`clade:DES-397` Phase 2):
/// replaces `concat(conv_state, mixed_qkv) + contiguous + conv1d + silu + split + 2x rms_norm +
/// 2x scalar scale` (9 launches -> 1 launch across 30 layers = -240 launches/step) while reading
/// `mixed_qkv` directly from the fused `in_proj` output `[B, S, IN_STRIDE]`.
///
/// Returns `(q_norm [B,S,Hk,D], k_norm [B,S,Hk,D], v [B,S,Hv,D], new_conv_state
/// [B,keep,conv_dim])`.
///
/// # Errors
///
/// Returns [`KernelError`] on shape mismatch or GPU error.
#[allow(clippy::too_many_arguments)]
pub fn gdn_conv_silu_qknorm(
    proj_all: &Array,
    conv_state: &Array,
    conv_w: &Array,
    hk: i32,
    hv: i32,
    d: i32,
    conv_k: i32,
) -> Result<(Array, Array, Array, Array)> {
    const NAME: &str = "gdn_conv_silu_qknorm";
    let p_shape = proj_all.shape();
    if p_shape.len() != 3 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected 3D proj_all [B, S, IN_STRIDE], got {p_shape:?}"),
        });
    }
    let (b, s, stride) = (
        *p_shape.first().unwrap_or(&1),
        *p_shape.get(1).unwrap_or(&1),
        *p_shape.get(2).unwrap_or(&0),
    );
    let total_heads = 2 * hk + hv;
    let conv_dim = total_heads * d;
    let keep = conv_k - 1;
    if b <= 0
        || s <= 0
        || hk <= 0
        || hv <= 0
        || d <= 0
        || d % 32 != 0
        || conv_k <= 1
        || conv_dim > stride
        || conv_state.shape() != [b, keep, conv_dim]
        || conv_w.size() != usize::try_from(conv_dim * conv_k).unwrap_or(0)
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid dims: proj_all={p_shape:?}, conv_state={:?}, conv_w={:?}, hk={hk}, \
                 hv={hv}, d={d}, conv_k={conv_k}",
                conv_state.shape(),
                conv_w.shape()
            ),
        });
    }

    let dtype = proj_all.dtype();
    let proj_2d = proj_all.reshape(&[b * s, stride])?;
    let conv_w_2d = conv_w.reshape(&[conv_dim, conv_k])?;
    let dims_arr = Array::from_slice(&[s], &[1]);
    let grid_y = ((total_heads + 3) / 4) * 4;

    let outputs = [
        MetalKernelOutput {
            shape: vec![b, s, hk, d],
            dtype,
        },
        MetalKernelOutput {
            shape: vec![b, s, hk, d],
            dtype,
        },
        MetalKernelOutput {
            shape: vec![b, s, hv, d],
            dtype,
        },
        MetalKernelOutput {
            shape: vec![b, keep, conv_dim],
            dtype,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(dtype)),
            ("HK".to_owned(), TemplateArg::Int(hk)),
            ("HV".to_owned(), TemplateArg::Int(hv)),
            ("D".to_owned(), TemplateArg::Int(d)),
            ("CONV_K".to_owned(), TemplateArg::Int(conv_k)),
            ("IN_STRIDE".to_owned(), TemplateArg::Int(stride)),
        ],
        init_value: None,
        verbose: false,
    };

    get_or_init(
        &GDN_PRE_STEP_KERNEL,
        || {
            Ok(MetalKernel::new(
                NAME,
                &["proj_all", "conv_state", "conv_w", "dims"],
                &["q_out", "k_out", "v_out", "new_conv_state"],
                GDN_CONV_SILU_QKNORM_SRC,
                default_opts(),
            )?)
        },
        |kernel| {
            let inputs = [&proj_2d, conv_state, &conv_w_2d, &dims_arr];
            // SAFETY:
            // - All inputs are row-contiguous with validated shapes (`CONV_DIM <= IN_STRIDE`, `D %
            //   32 == 0`, `conv_state == [B, KEEP, CONV_DIM]`, `conv_w == [CONV_DIM, CONV_K]`).
            // - Each simdgroup handles a distinct `(head, b, s)` slice, writing disjoint elements
            //   of `q_out`/`k_out`/`v_out` and (when `s == S - 1`) disjoint `new_conv_state`.
            #[allow(unsafe_code)]
            let mut res = unsafe {
                kernel.apply(&inputs, &outputs, (32, grid_y, b * s), (32, 4, 1), options)?
            };
            let new_cs = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing new_conv_state".to_owned(),
            })?;
            let v_out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing v_out".to_owned(),
            })?;
            let k_out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing k_out".to_owned(),
            })?;
            let q_out = res.pop().ok_or_else(|| KernelError::InvalidArgs {
                kernel: NAME,
                reason: "missing q_out".to_owned(),
            })?;
            Ok((q_out, k_out, v_out, new_cs))
        },
    )
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{
        Array, Dtype, ops,
        ops::indexing::{TryIndexOp, take_along_axis},
        random, transforms,
    };

    use super::{
        compute_g_beta_strided, gdn_conv_silu_qknorm, moe_combine_shared, moe_router_topk8,
        mul_sigmoid_qsa_strided, qk_norm_rope_qsa_fused, rms_norm_gated_strided, top_p_threshold,
    };
    use crate::fused_ops::{compute_g_beta, mul_sigmoid, qk_norm_rope, rms_norm_gated};

    fn max_abs_diff(a: &Array, b: &Array) -> Result<f32> {
        let diff = ops::abs(
            &a.as_dtype(Dtype::Float32)?
                .subtract(&b.as_dtype(Dtype::Float32)?)?,
        )?
        .max(false)?;
        transforms::eval([&diff])?;
        Ok(diff.item_exact::<f32>())
    }

    #[test]
    fn test_should_match_moe_router_and_combine_shared() -> Result<()> {
        let (b, s, e, top_k, d) = (1, 3, 256, 8, 2048);
        let logits = random::normal::<f32>(&[b, s, e], None, Some(1.5), None)?;
        let (idx_f, w_f) = moe_router_topk8(&logits, top_k)?;

        let idx_ref = ops::argpartition_axis(&logits.negative()?, top_k - 1, -1)?.try_index((
            ..,
            ..,
            ..top_k,
        ))?;
        let top_l_ref = take_along_axis(&logits, &idx_ref, -1)?;
        let w_ref = ops::softmax_axis(&top_l_ref, -1, false)?;

        // Compare sorted weight sums (router emits exact descending top-k while argpartition is
        // unsorted).
        let w_f_sorted = ops::sort_axis(&w_f, -1)?;
        let w_r_sorted = ops::sort_axis(&w_ref, -1)?;
        assert!(max_abs_diff(&w_f_sorted, &w_r_sorted)? < 1e-5);

        let i_f_sorted = ops::sort_axis(&idx_f, -1)?;
        let i_r_sorted = ops::sort_axis(&idx_ref, -1)?;
        assert_eq!(max_abs_diff(&i_f_sorted, &i_r_sorted)?, 0.0);

        let routed = random::normal::<f32>(&[b, s, top_k, d], None, Some(0.2), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let shared =
            random::normal::<f32>(&[b, s, d], None, Some(0.2), None)?.as_dtype(Dtype::Bfloat16)?;
        let sh_gate =
            random::normal::<f32>(&[b, s, 1], None, Some(1.0), None)?.as_dtype(Dtype::Bfloat16)?;

        let out_f = moe_combine_shared(&routed, &w_f, &shared, &sh_gate)?;
        let w_exp = w_f.reshape(&[b, s, top_k, 1])?;
        let out_r = routed
            .multiply(&w_exp)?
            .sum_axis(-2, false)?
            .as_dtype(Dtype::Bfloat16)?
            .add(&ops::sigmoid(&sh_gate)?.multiply(&shared)?)?;
        assert!(max_abs_diff(&out_f, &out_r)? < 2e-2);
        Ok(())
    }

    #[test]
    fn test_should_match_strided_gdn_and_qsa_zero_copy_kernels() -> Result<()> {
        // GDN strided compute_g_beta & rms_norm_gated
        let (b, s, conv_dim, hv, dv) = (1, 3, 8192, 32, 128);
        let val_dim = hv * dv;
        let stride = conv_dim + val_dim + 2 * hv;
        let proj = random::normal::<f32>(&[b, s, stride], None, Some(0.3), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let a_log = random::normal::<f32>(&[hv], None, Some(0.5), None)?;
        let dt_bias =
            random::normal::<f32>(&[hv], None, Some(0.5), None)?.as_dtype(Dtype::Bfloat16)?;
        let nw = ops::ones::<f32>(&[dv])?.as_dtype(Dtype::Bfloat16)?;
        let y = random::normal::<f32>(&[b, s, hv, dv], None, Some(0.3), None)?
            .as_dtype(Dtype::Bfloat16)?;

        let parts =
            proj.split_at_indices(&[conv_dim, conv_dim + val_dim, conv_dim + val_dim + hv], -1)?;
        let (g_ref, beta_ref) = compute_g_beta(&parts[3], &parts[2], &a_log, &dt_bias)?;
        let (g_s, beta_s) = compute_g_beta_strided(
            &proj,
            conv_dim + val_dim + hv,
            conv_dim + val_dim,
            hv,
            &a_log,
            &dt_bias,
        )?;
        assert!(max_abs_diff(&g_s, &g_ref)? < 1e-5);
        assert!(max_abs_diff(&beta_s, &beta_ref)? < 1e-5);

        let z_ref = parts[1].reshape(&[b, s, hv, dv])?;
        let rg_ref = rms_norm_gated(&y, &z_ref, &nw, false, 1e-6)?;
        let rg_s = rms_norm_gated_strided(&y, &proj, conv_dim, &nw, false, 1e-6)?;
        assert!(max_abs_diff(&rg_s, &rg_ref)? < 1e-3);

        // QSA fused qk_norm_rope + mul_sigmoid_strided
        let (hq, hk, d) = (16, 2, 256);
        let qsa_stride = hq * 2 * d + hk * d + hk * d + 640;
        let qsa_proj = random::normal::<f32>(&[b, s, qsa_stride], None, Some(0.3), None)?
            .as_dtype(Dtype::Bfloat16)?;
        let qw = ops::ones::<f32>(&[d])?.as_dtype(Dtype::Bfloat16)?;
        let kw = ops::ones::<f32>(&[d])?.as_dtype(Dtype::Bfloat16)?;
        let att_out = random::normal::<f32>(&[b, s, hq * d], None, Some(0.3), None)?
            .as_dtype(Dtype::Bfloat16)?;

        let qparts = qsa_proj.split_at_indices(&[hq * 2 * d, hq * 2 * d + hk * d], -1)?;
        let qg = qparts[0].reshape(&[b, s, hq, 2 * d])?.split_equal(2, -1)?;
        let k_ref_in = qparts[1].reshape(&[b, s, hk, d])?;
        let (qr_ref, kr_ref) = qk_norm_rope(&qg[0], &k_ref_in, &qw, &kw, &[42], 64, 1e7, 1e-6)?;
        let (qr_f, kr_f) = qk_norm_rope_qsa_fused(
            &qsa_proj,
            hq * 2 * d,
            hq,
            hk,
            d,
            &qw,
            &kw,
            &[42],
            64,
            1e7,
            1e-6,
        )?;
        assert!(max_abs_diff(&qr_f, &qr_ref)? < 1e-3);
        assert!(max_abs_diff(&kr_f, &kr_ref)? < 1e-3);

        let gate_ref = qg[1].reshape(&[b, s, hq * d])?;
        let ms_ref = mul_sigmoid(&att_out, &gate_ref)?;
        let ms_f = mul_sigmoid_qsa_strided(&att_out, &qsa_proj, hq, d)?;
        assert!(max_abs_diff(&ms_f, &ms_ref)? < 1e-3);
        Ok(())
    }

    #[test]
    fn test_should_match_gdn_conv_silu_qknorm_for_s1_s3_and_batch() -> Result<()> {
        let (hk, hv, d, conv_k) = (16, 32, 128, 4);
        let key_dim = hk * d;
        let conv_dim = (2 * hk + hv) * d;
        let stride = conv_dim + hv * d + 2 * hv;
        let keep = conv_k - 1;
        let conv_w = random::normal::<f32>(&[conv_dim, conv_k, 1], None, Some(0.1), None)?
            .as_dtype(Dtype::Bfloat16)?;

        let inv_scale = (d as f32).sqrt().recip();
        let inv_scale_sq = inv_scale * inv_scale;
        let rms_eps = 1e-6_f32 * inv_scale_sq;

        for (b, s) in [(1_i32, 1_i32), (1, 3), (2, 1), (1, 7)] {
            let proj = random::normal::<f32>(&[b, s, stride], None, Some(0.3), None)?
                .as_dtype(Dtype::Bfloat16)?;
            let cs = random::normal::<f32>(&[b, keep, conv_dim], None, Some(0.3), None)?
                .as_dtype(Dtype::Bfloat16)?;

            // Reference
            let mixed_qkv = proj.try_index((.., .., ..conv_dim))?;
            let conv_in = ops::concatenate(&[&cs, &mixed_qkv], 1)?;
            let total_len = keep + s;
            let ncs_ref = conv_in
                .try_index((.., (total_len - keep)..total_len, ..))?
                .contiguous()?;
            let conv_out = mlx_rs::nn::silu(&ops::conv1d(&conv_in, &conv_w, 1, 0, 1, conv_dim)?)?;
            let parts = conv_out.split_at_indices(&[key_dim, 2 * key_dim], -1)?;
            let q_ref = mlx_rs::fast::rms_norm(&parts[0].reshape(&[b, s, hk, d])?, None, rms_eps)?
                .multiply(&Array::from_f32(inv_scale_sq).as_dtype(Dtype::Bfloat16)?)?;
            let k_ref = mlx_rs::fast::rms_norm(&parts[1].reshape(&[b, s, hk, d])?, None, rms_eps)?
                .multiply(&Array::from_f32(inv_scale).as_dtype(Dtype::Bfloat16)?)?;
            let v_ref = parts[2].reshape(&[b, s, hv, d])?;

            // Fused kernel
            let (q_f, k_f, v_f, ncs_f) =
                gdn_conv_silu_qknorm(&proj, &cs, &conv_w, hk, hv, d, conv_k)?;

            assert!(max_abs_diff(&q_f, &q_ref)? < 1e-2, "q mismatch b={b} s={s}");
            assert!(max_abs_diff(&k_f, &k_ref)? < 1e-2, "k mismatch b={b} s={s}");
            assert!(max_abs_diff(&v_f, &v_ref)? < 2e-2, "v mismatch b={b} s={s}");
            assert_eq!(
                max_abs_diff(&ncs_f, &ncs_ref)?,
                0.0,
                "conv_state mismatch b={b} s={s}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_should_compute_accurate_top_p_histogram_threshold() -> Result<()> {
        // Test both small vocab and large 248K vocab with high-entropy tail
        for v in [1000_i32, 248_320_i32] {
            let logits = random::normal::<f32>(&[3, v], None, Some(2.5), None)?;
            let probs = ops::softmax_axis(&logits, -1, false)?;
            let thresh = top_p_threshold(&probs, 0.90)?;
            let zero = Array::from_f32(0.0);
            let kept = ops::select(&probs.ge(&thresh)?, &probs, &zero)?;
            let sums = kept.sum_axis(-1, false)?;
            transforms::eval([&sums, &thresh])?;
            for row in 0..3 {
                let s = sums.try_index(row)?.item_exact::<f32>();
                assert!(
                    (0.89..=1.0001).contains(&s),
                    "top_p=0.90 kept mass out of range for v={v} row={row}: {s}"
                );
            }
        }
        Ok(())
    }
}
