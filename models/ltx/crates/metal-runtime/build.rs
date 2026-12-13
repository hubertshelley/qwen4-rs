//! Build script: AOT-compiles LTX-2.5 Metal 3.1+ and Metal 4.0 NAX compute shaders via
//! `tensa-metal-build`.

fn main() {
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut cfg = MetalBuildConfig::new("ltx", ShaderTiers::Metal3And4);
    cfg.const_name = "LTX_METALLIB".to_owned();
    if let Err(err) = compile_shaders(&cfg) {
        panic!("failed to compile ltx Metal shaders: {err}");
    }
}
