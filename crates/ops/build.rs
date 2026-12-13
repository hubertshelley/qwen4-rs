//! Build script: AOT-compiles shared Tensa Metal 2.4 / Metal 3.1+ / Metal 4.0 NAX compute kernels
//! (`dense_bf16.metal`, `dense_f32.metal`) into an embedded `TENSA_OPS_METALLIB`.

#[cfg(target_os = "macos")]
fn main() {
    use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

    let mut cfg = MetalBuildConfig::new("tensa_ops", ShaderTiers::Metal2And3And4);
    cfg.const_name = "TENSA_OPS_METALLIB".to_owned();
    let out = compile_shaders(&cfg).unwrap_or_else(|e| {
        panic!("failed to compile tensa-ops Metal shaders: {e}");
    });
    if out.has_metal4 {
        println!("cargo:rustc-cfg=tensa_ops_has_metal4");
    }
    if out.has_metal2 {
        println!("cargo:rustc-cfg=tensa_ops_has_metal2");
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
