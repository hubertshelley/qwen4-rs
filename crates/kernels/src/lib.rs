//! Custom Metal 4 and MSL compute kernels for `qwen4-rs`.
//!
//! This crate is the sole workspace member permitted to call `unsafe { MetalKernel::apply(..) }`,
//! isolating every GPU shader dispatch behind validated safe Rust wrappers with documented
//! memory and shape invariants.

pub mod error;
pub mod fused_ops;
pub mod gated_delta;
pub mod perf_kernels;
pub mod ple_hash;
pub mod sparse_attention;

pub use error::{KernelError, Result};
pub use fused_ops::{
    apply_logit_bitmask, compute_g_beta, hc_grouped_rms_norm, hc_inject_add, hc_inject_and_norm,
    hc_post_mix, hc_scale_silu, mul_sigmoid, qk_norm_rope, rms_norm_gated, swiglu_fused,
    swiglu_split_last,
};
pub use gated_delta::{gated_delta_reference, gated_delta_step};
pub use perf_kernels::{
    compute_g_beta_strided, gdn_conv_silu_qknorm, moe_combine_shared, moe_router_topk8,
    mul_sigmoid_qsa_strided, qk_norm_rope_qsa_fused, rms_norm_gated_strided, top_p_threshold,
};
pub use ple_hash::ple_ngram_hash;
pub use sparse_attention::{SparseAttnVariant, qsa_indexed_attention, supports_qsa_indexed};
