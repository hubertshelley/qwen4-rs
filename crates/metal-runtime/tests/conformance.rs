//! Runs the shared backend conformance suite (`qwen4-rs-conformance`) on the Metal device.

qwen4_rs_conformance::conformance_suite!(qwen4_rs_metal_runtime::MetalContext);
