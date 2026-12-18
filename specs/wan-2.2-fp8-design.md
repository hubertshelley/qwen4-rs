# Design: Native `wan-2.2-fp8` Support in `tensa`

- **Status:** Draft (for Lantern AWS `g6e` L40S Spot GPU Workers)
- **License:** Apache 2.0 (`Wan-AI/Wan2.2-I2V-A14B`, `Wan-AI/Wan2.2-TI2V-5B`)
- **Target Hardware:** AWS `g6e` NVIDIA L40S 48GB (CUDA Ada native `F8E4M3` Tensor Cores) + Apple Silicon Metal (dequant-on-fly BF16/FP16 fallback).

---

## 1. Motivation

Lantern (`tfx-apps/lantern`) uses `tensa serve` as its unified pure-Rust GPU worker runtime across audio (`ace-music-v1-flash`, `voxcpm2`) and video (`/v1/videos/generations`). Currently `tensa` only supports `ltx-2.5` for video, which carries a $10M annual revenue cap under the LTX Community License. Adding **Wan 2.2 FP8** (`Apache 2.0`) gives `tensa` a commercially unrestricted, high-quality I2V/T2V video backend that fits comfortably inside a single 48 GB L40S GPU.

---

## 2. Required Changes Across `tensa`

### 2.1 FP8 Dtype & Kernels (`crates/core`, `crates/cuda`, `crates/metal`)
1. **`tensa-core`**: Add `DType::F8E4M3` (1 byte/elem) with per-tensor / per-channel `f32` scale metadata for safetensors FP8 checkpoints (`weight` + `weight_scale`).
2. **`tensa-cuda` (L40S Ada / Hopper)**:
   - Wire `cublasLtMatmul` with `CUDA_R_8F_E4M3` inputs + `CUDA_R_32F` compute / `CUDA_R_16BF` output for linear projections in DiT blocks.
   - Add fused FP8 dequantization kernel for non-GEMM ops and elementwise residuals.
3. **`tensa-metal` (Apple Silicon dev/test)**:
   - Add on-the-fly `F8E4M3 -> BF16/FP16` dequantization inside the Metal matmul shader so the exact same FP8 safetensors run on Mac dev machines without duplicating weights.

### 2.2 Model Crates (`models/wan/crates/*`)
Mirror `models/ltx/crates/*`:
- `wan-core`: Model configs (`Wan2.2-I2V-A14B` MoE dual-expert high/low-noise DiT + `Wan2.2-TI2V-5B`), safetensors FP8 loader, FlowMatch UniPC/Euler scheduler, optional 4–8 step distilled LoRA merger (LightX2V / CausVid).
- `wan-umt5`: UMT5-XXL text encoder (BF16/INT8) + SentencePiece tokenizer with optional CPU residency offload on 48 GB L40S.
- `wan-dit`: Wan 2.2 3D patchify + RoPE-3D + cross-attention + MoE high-noise / low-noise expert switching at SNR boundary (`t_switch`).
- `wan-vae`: Wan 3D Causal Video VAE (spatial 8×, temporal 4×, tiled decoding for 48 GB VRAM safety).
- `wan-pipeline`: End-to-end T2V and I2V (`first_frame` VAE encode + mask conditioning) pipeline producing 24fps MP4 via existing `tensa` muxer.

### 2.3 Server & CLI Integration (`crates/server`, `apps/cli`)
- **`apps/cli/src/hub.rs`**: Add `wan-2.2-fp8` (`Wan-AI/Wan2.2-I2V-A14B` FP8) and `wan-2.2-5b` (`Wan-AI/Wan2.2-TI2V-5B`) presets for `tensa pull`.
- **`apps/cli/src/plugins.rs`**: Register `WanPlugin` (`family: "wan"`, `capabilities: ["video"]`, `estimatedBytes` ~22 GB for FP8 A14B / ~12 GB for 5B).
- **`crates/server/src/video.rs`**: Generalize video dispatch from `LoadedLtx`-only to a `VideoPipeline` enum (`LoadedLtx` | `LoadedWan`) selected by `req.model` (`"wan-2.2-fp8"`, `"ltx-2.5"`, etc.), supporting `image` (I2V base64), `numFrames`, `frameRate`, `seed`, and `steps` (6–8 for distilled LoRA).

---

## 3. Verification Plan
1. Unit tests for `F8E4M3` conversion accuracy (max abs error vs PyTorch `torch.float8_e4m3fn`), Wan 2.2 config/RoPE-3D shapes, and MoE expert boundary switching.
2. Golden-tensor conformance test in `crates/conformance` comparing 1 DiT block + 3D VAE decode against reference PyTorch outputs.
3. End-to-end `tensa video --model wan-2.2-fp8` I2V smoke test on Apple Silicon (Metal) and AWS `g6e.2xlarge` (L40S CUDA FP8), targeting <25s per 4s 768×512 clip with 6–8 step LoRA.
