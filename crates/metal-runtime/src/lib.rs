//! Zero-MLX native Apple Metal 4 AOT runtime, static arena allocator, and quantized/NAX compute
//! dispatch primitives for `qwen4-rs` (`clade:DES-398`).
//!
//! This crate is the isolated `unsafe` FFI boundary over `objc2-metal` and `memmap2`, exposing
//! bounds-validated safe Rust APIs so higher-level crates (`crates/model-metal`, `apps/*`) keep
//! `#![forbid(unsafe_code)]`.

pub mod arena;
pub mod buffer;
pub mod context;
pub mod encoder;
pub mod error;
pub mod ops;
pub mod quant;
pub mod safetensors_loader;
#[cfg(test)]
mod test_support;

pub use arena::{ARENA_ALIGN, ArenaSlot, ScratchArena};
pub use buffer::{BufferView, MetalBuffer, StorageMode};
pub use context::{ComputePipeline, GpuProfile, HostSystemInfo, MetalContext, MetalResidencySet};
pub use encoder::{CommandBatch, CommittedBatch};
pub use error::{MetalError, Result};
pub use ops::{
    EmbedParams, GdnParams, HcMixParams, HcNormParams, IndexerParams, MoeParams, NativePipelines,
    PleGateParams, PleHashParams, QsaParams, SampleParams, encode_argmax_bf16,
    encode_argmax_bf16_mapped, encode_copy_bf16_slice, encode_embedding_tile,
    encode_gdn_conv_rollback, encode_gdn_core, encode_gdn_step_only, encode_hc_inject_add,
    encode_hc_inject_and_norm, encode_hc_norm, encode_hc_post_mix, encode_hc_scale_silu,
    encode_hc_up_post_mix_fused, encode_hc_up_post_mix_fused_m, encode_logits_apply_penalties,
    encode_logits_bf16_to_f32_mask, encode_logits_bf16_to_f32_mask_mapped,
    encode_moe_down_combine_4b, encode_moe_gate_up_swiglu_4b, encode_moe_grouped_prefill_4b,
    encode_moe_router_mv, encode_moe_router_topk, encode_moe_shared_fused,
    encode_moe_shared_fused_m, encode_moe_topk8, encode_mtp_add_broadcast, encode_mtp_pack_token,
    encode_ple_gate_and_conv, encode_ple_hash_lookup, encode_ple_rollback, encode_qsa_dense_gated,
    encode_qsa_indexed_gated, encode_qsa_indexer_update, encode_rms_norm_full, encode_sample_top_p,
    encode_sample_top_p_mapped, encode_swiglu_split_last, encode_target_prob_of_token,
    encode_target_prob_of_token_mapped,
};
pub use quant::{QuantPipelines, QuantWeightView, encode_qmv_or_qmm};
pub use safetensors_loader::{OwnedQuantWeight, SafetensorsRepo, ShardTensorMeta};
