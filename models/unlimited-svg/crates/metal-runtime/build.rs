//! AOT-compiles all native Metal 3.2 / Metal 4.0 (`.metal`) compute shaders for Unlimited-SVG
//! via the shared `tensa-metal-build` pipeline (`clade:DES-401`, `clade:RFC-109`).

use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

fn main() {
    let mut config = MetalBuildConfig::new("unlimited_svg", ShaderTiers::Metal3And4);
    config.metal_bin_env = Some("UNLIMITED_SVG_METAL_BIN".to_owned());
    config.metallib_bin_env = Some("UNLIMITED_SVG_METALLIB_BIN".to_owned());

    if let Err(err) = compile_shaders(&config) {
        panic!("unlimited-svg Metal shader compilation failed: {err}");
    }
}
