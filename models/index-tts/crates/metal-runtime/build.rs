//! AOT-compiles IndexTTS-2.5 Metal 2.4 / 3.1 / 4.0 shaders via `tensa-metal-build`
//! (`clade:RFC-109`).
#![allow(clippy::expect_used)]

use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

fn main() {
    let mut cfg = MetalBuildConfig::new("itts", ShaderTiers::Metal2And3And4);
    cfg.metal_bin_env = Some("ITTS_METAL_BIN".to_owned());
    cfg.metallib_bin_env = Some("ITTS_METALLIB_BIN".to_owned());
    compile_shaders(&cfg).expect("failed to compile IndexTTS Metal shaders");
}
