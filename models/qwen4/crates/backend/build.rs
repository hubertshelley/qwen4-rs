//! AOT-compiles Qwen4 Metal compute shaders via `tensa-metal-build` (`clade:RFC-109`).
#![allow(clippy::expect_used)]

use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

fn main() {
    let config = MetalBuildConfig::new("qwen4", ShaderTiers::LatestSingle);
    compile_shaders(&config).expect("failed to compile Qwen4 Metal shaders");
}
