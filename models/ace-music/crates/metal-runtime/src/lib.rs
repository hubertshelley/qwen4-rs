//! Zero-MLX, zero-`unsafe` native Apple Metal 3/4 NAX runtime for `ace-music-rs`,
//! built on `tensa-metal`, `tensa-core`, and `tensa-ops` (`clade:RFC-109`, `clade:DES-438`).
#![forbid(unsafe_code)]

pub mod context;
pub mod decoder_ops;
pub mod dit_ops;
pub mod error;
pub mod gdn_attn;
pub mod loader;
pub mod ops;

pub use context::{
    BufferSlice, CommandBatch, InflightBatch, MetalBuffer, MetalContext, MetalResidencySet,
    PodElement, ScratchArena,
};
pub use error::{MetalError, MetalResult};
pub use loader::{
    CheckpointSummary, LinearWeight, QUANT_GROUP_SIZE, SafetensorsReader, TensorInfo,
    quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32,
};

include!(concat!(env!("OUT_DIR"), "/acemusic_metallib.rs"));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_initialize_metal_context_and_report_metallib_size() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok(), "Metal GPU must initialize on Apple Silicon");
        if let Ok(ctx) = ctx {
            assert_ne!(ctx.device_name(), "");
            assert!(ctx.aot_metallib_bytes() > 0);
            assert!(
                ctx.aot_metallib_bytes() < 1024 * 1024,
                "embedded metallib must stay under 1 MiB, got {}B",
                ctx.aot_metallib_bytes()
            );
        }

        let ctx_m3 = MetalContext::new_metal3();
        assert!(ctx_m3.is_ok());
        if let Ok(ctx_m3) = ctx_m3 {
            assert!(!ctx_m3.supports_nax());
        }
    }
}
