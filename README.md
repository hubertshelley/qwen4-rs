<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/tensa/">Website &amp; Charts</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM80%2B%20Tensor%20Cores-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**One pure-Rust, zero-Python, zero-MLX native GPU inference platform for 7 multimodal model families — running on Apple Silicon (Metal 2/3/4 NAX) and NVIDIA GPUs (CUDA SM80+ Tensor Cores), unified behind a single `tensa` CLI, on-demand GPU memory manager, OpenAI/Anthropic/Media API server, and embedded 7-tab Tensa Studio UI.**

`tensa` boots at **0.00 GiB GPU memory**, loads any of its **7 multimodal model families on demand**, shares one GPU device context (`MetalContext` on macOS, `CudaContext` on Linux) and one shared operator kernel library (`tensa-ops`), evicts idle models automatically by TTL or LRU memory budget (reclaiming GPU memory back to `0.00 GiB`), and serves every modality over standard HTTP/SSE endpoints (`http://127.0.0.1:8420`) and an embedded React 19 Studio UI.

---

## Supported Model Families

All 7 model families run natively on **both Apple Metal (Metal 2/3/4 NAX)** and **NVIDIA CUDA (NVRTC + SM80+ Tensor Cores + CUDA Graphs)** with `#![forbid(unsafe_code)]` across every model, runtime, server, and CLI crate.

| Model Family | Capability | Default Checkpoint | Key Features |
| :--- | :--- | :--- | :--- |
| **`qwen4`** | **LLM / Reasoning / Code** | `Qwen4-35B-A3B-oQ4e-mtp` | 40-layer hybrid GDN+QSA+PLE+MoE, single-CB Lightning MTP (`K=2`), `llguidance` GPU JSON Schema, 6.51 ms `/v1/state/fork`, load-time pruning (`--profile fast/compact`) |
| **`cohere-asr`** | **Speech Recognition (ASR)** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer encoder + autoregressive decoder, 10 ms forced alignment, single-encode dual-track verbatim/clean filler diff |
| **`voxcpm`** | **Zero-Shot TTS (48 kHz)** | `mlx-community/VoxCPM2-8bit` | Streaming 48 kHz neural speech synthesis, natural-language voice design (`--instruct`), zero-shot & continuation voice cloning |
| **`index-tts`** | **Expressive TTS + Cloning** | `yunfengwang/IndexTTS-2.5-mlx` | 8-class emotion control (`[[emo=...]]` director scripts), `.itts_voice` profiles, GPT + CFM DiT + BigVGANv2 vocoder |
| **`ace-music`** | **Music & Lyrics Generation** | `ACE-Music-V1-Flash` | Full-song stereo music generation from prompt/lyrics, curated style presets, LM + DiT + Audio VAE |
| **`ltx`** | **Joint Audio-Video Generation** | `LTX-2.5` | Synchronized video + audio diffusion, Gemma text encoder, INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`unlimited-svg`** | **Image-to-SVG Vectorization** | `baidu/Unlimited-SVG` | DeepEncoder (SAM-ViT-B + CLIP-L-14) + 64-expert top-6 MoE LLM producing clean semantic multi-layer `<svg>` |

---

## Highlights

- **Single `tensa` CLI & Zero-Idle On-Demand Model Lifecycle**: Start `tensa serve` with **0.00 GiB** allocated. Models load automatically on first request (`singleflight` coalesced), stay warm with configurable TTL (`--keep-alive-s`), and unload explicitly (`tensa unload --all`) or via LRU eviction under your GPU memory budget — verified on both Apple M5 Pro and NVIDIA A100 to reclaim back to `0.00 GiB`. Non-`serve` CLI commands stay clean and quiet by default (`--verbose` or `RUST_LOG=info` enables diagnostic logs).
- **Dual-GPU Native Kernels (`tensa-metal` + `tensa-cuda` + `tensa-ops`)**:
  - **Apple Silicon**: AOT-compiled Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) + Metal 3.2 portable fallback, `MTLResidencySet` weight wiring, direct-`pread` safetensors loading.
  - **NVIDIA CUDA**: Runtime NVRTC compilation (zero CUDA toolkit needed to build), **249+ CUDA kernels** across `tensa-ops` and all 7 models featuring SM80+ 3-stage `cp.async` pipelining, XOR bank-conflict-free shared memory, `ldmatrix.x4` register-fragment double buffering, `mma.sync.aligned.m16n8k16`, CTA L2 swizzling, implicit-GEMM tiled `Conv1d`/`ConvTranspose1d`, and automatic recurring-batch **CUDA Graph DAG replay**.
- **Open-Closed Plugin Architecture**: Every modality registers as a self-contained `CapabilityPlugin` (`crates/server/src/plugin.rs`) on top of the backend-neutral `ModelRuntime<B>` (`crates/core/src/model_runtime.rs`), so adding a new model family requires zero changes to `tensa-core`, `tensa-runtime`, or `tensa-server`.
- **Embedded 7-Tab Tensa Studio UI**: Single-binary React 19 + Tailwind CSS v4 studio (`apps/studio`, embedded via `rust-embed`) with dedicated workspaces for **Chat**, **Speech (TTS)**, **Transcribe (ASR)**, **Music**, **Video**, **SVG**, and **Models** (live GPU residency & unload controls), plus light/dark theme toggle.
- **Drop-In API Compatibility** (default bind `127.0.0.1:8420`):
  - **OpenAI**: `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`
  - **Anthropic (Claude Code ready)**: `/v1/messages` (`thinking`, `redacted_thinking`, `signature_delta`), `/v1/messages/count_tokens`
  - **Multimodal Media & Runtime**: `/v1/music/generations`, `/v1/videos/generations`, `/v1/svg/vectorize`, `/v1/jobs/{id}` (SSE progress + cooperative cancel), `/v1/artifacts/{id}`, `/v1/state/fork`, `/v1/runtime/status`, `/v1/runtime/models`, `/v1/runtime/models/load`, `/v1/runtime/models/unload`.

---

## Performance Benchmarks & Platform Comparison

See interactive comparison charts on the **[Tensa GitHub Pages](https://tyrchen.github.io/tensa/#benchmarks)**.

### 1. All 7 Model Families — End-to-End Real-Hardware Benchmarks (Apple M5 Pro Metal 4 NAX & NVIDIA A100-SXM4-80GB CUDA)

Every `tensa` number below was measured live on real hardware through the single unified Rust binary with zero Python and zero MLX, unloading cleanly to `0.00 GiB` between models (archived in [`benchmarks/results/2026-12-13-a100-80gb-full-7models.json`](benchmarks/results/2026-12-13-a100-80gb-full-7models.json)):

| Model Family | Workload (Warm) | Apple M5 Pro 64 GB (Metal 4 NAX) | NVIDIA A100-SXM4-80GB (CUDA SM80) | VRAM & Highlights |
| :--- | :--- | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`** | HTTP/SSE `B=1` / Continuous Batching | **132.2 (`B=1`) · 310.0 / 370.6 (`B=8` MTP) · 240.8 / 338.6 (`B=8` HTTP)** | **257.5 (`B=1`) · 1,185.1 (`B=16`) · 1,648.1 / 2,275.1 (`B=32` HTTP) · 3,295.2 (Eng)** | `0.00 GiB` unload · 84.6% HBM2e MoE roofline (`1,316 GB/s` on 40 GB A100) · beats vLLM across ALL batches |
| **`VoxCPM2-8bit`** | 48 kHz TTS synthesis (5.3–6.4 s audio) | **`3.04–3.28 s` (`2.06× RT`, `3.06 GiB`)** | **`1.34–1.62 s` (`3.94–3.96× RT`)** | `3.58 GiB -> 0.00 GiB` · parallel-group QMV doubles A100 speed |
| **`Cohere Transcribe 2.0 Nano`** | Dual-track verbatim + clean ASR | **`196.7–199.7 ms` (`31.7× RT`, `1.17 GiB`)** | **`125.3 ms` eng (`39.8× RT`) · `390 ms` CLI e2e** | `1.57 GiB -> 0.00 GiB` · exact word-for-word dual + filler diff |
| **`IndexTTS-2.5`** | Zero-shot voice cloning + BigVGANv2 | **`4.37–4.40 s` (`0.84× RT`, `2.15 GiB`)** | **`5.19 s` / `5.50 s` audio (`1.06× RT`)** | `2.07 GiB -> 0.00 GiB` · faster-than-realtime zero-shot voice clone on A100 |
| **`Unlimited-SVG`** (`Q8`) | DeepEncoder SAM+CLIP + 64-expert MoE | **`225.1 tok/s` (`7.25 s`, `5.03 GiB`)** | **`303.8 tok/s` (`3.02–3.22 s` e2e)** | `5.78 GiB -> 0.00 GiB` · `2.4×` faster wall time via SM80 TC visual prefill |
| **`ACE-Music-V1-Flash`** | 48 kHz stereo music generation | Metal 4 NAX supported | **`49.0 s` (`15 s`) · `79.6 s` (`30 s`, `0.38× RT`)** | `7.35 GiB -> 0.00 GiB` · 48 kHz stereo WAV, LM + DiT + Audio VAE |
| **`LTX-2.5`** (`22B INT8`) | Joint audio-video diffusion + 48 kHz AAC | Metal 4 NAX supported | **`14.9 s` (`draft 25f`) · `29.7 s` (`balanced 49f`)** | `37.1 GiB -> 0.00 GiB` · `384×256` & `768×512` @ 24 fps + stereo AAC MP4 |
| **On-Demand Unload** | `tensa unload --all` | **`-> 0.00 GiB`** (`0` loaded) | **`-> 0.00 GiB`** (`deviceAllocatedBytes: 0`) | Zero-leak GPU reclamation verified across all 7 models |

### 2. Direct Same-Machine Shootout vs Popular Engines (`benchmarks/results/`)

Every number below is **100% directly measured on real hardware** (archived with reproducible scripts in [`benchmarks/`](benchmarks/README.md); zero estimated ranges):

#### NVIDIA A100-SXM4-80GB — Same-Machine OpenAI HTTP/SSE Shootout (`tensa serve` vs `vllm serve 0.35.0`)

Identical host (`NVIDIA A100-SXM4-80GB`, CUDA `13.0`), identical OpenAI streaming HTTP/SSE client (`max_tokens=256`, `temperature=0.0`, archived in [`benchmarks/results/2026-12-13-a100-80gb-marlin-batched-mtp.json`](benchmarks/results/2026-12-13-a100-80gb-marlin-batched-mtp.json)):

| Workload (HTTP/SSE) | **`tensa serve 0.1.0`** (`oQ4e-mtp`, Marlin + Batched MTP `K=1`, lossless 8b dense) | **`vllm serve 0.35.0`** (`AWQ-INT4` Marlin) | Comparison |
| :--- | ---: | ---: | :--- |
| **Startup / Warm Load** | **`19.8 s`** (incl. `4.79 s` GPU Marlin repack) | `176.8 s` (`131.9 s` repack + `44.9 s` init) | **`tensa` 8.9× faster** warm start |
| **Resident VRAM / Unload** | **`33.0 GiB -> 0.00 GiB`** (`cuMemPoolTrimTo(0)`) | `77.0 GiB` (permanently locked) | **`tensa` frees 100%** VRAM on unload |
| **`B = 1` Solo** | **`231.8–257.5 tok/s`** (`16.1–23.4 ms` TTFT, MTP `K=2`) | `127.0 tok/s` (`2.015 s`) | **`tensa` 1.83–2.03× faster** |
| **`B = 4` Distinct Prompts** | **`495.6 tok/s`** (`123.9 /user`, `63.0 ms` TTFT) | `268.4 tok/s` (`67.1 /user`) | **`tensa` 1.85× faster** |
| **`B = 8` Distinct Prompts** | **`745.5 tok/s`** (`93.2 /user`, `99.1 ms` TTFT) | `501.7 tok/s` (`62.7 /user`) | **`tensa` 1.49× faster** |
| **`B = 16` Distinct Prompts** | **`1,075.0 tok/s`** (`67.2 /user`, `203.6 ms` TTFT) | `867.3 tok/s` (`54.2 /user`) | **`tensa` 1.24× faster** |
| **`B = 32` Distinct Prompts** | **`1,428.2 tok/s`** (`44.6 /user`, `378.6 ms` TTFT) | — | Scales past 1.4k tok/s over live HTTP/SSE |
| **`B = 8` SamePrompt Burst** | **`1,161.0 tok/s`** (`145.1 /user`, `52.3 ms` TTFT) | `782.4 tok/s` (`97.8 /user`) | **`tensa` 1.48× faster** |
| **`B = 16` SamePrompt Burst** | **`1,760.6 tok/s`** (`110.0 /user`, `96.8 ms` TTFT) | `1,417.5 tok/s` (`88.6 /user`) | **`tensa` 1.24× faster** |
| **`B = 32` SamePrompt Burst** | **`2,260.8 tok/s`** (`70.7 /user`, `184.2 ms` TTFT) | — | Over `2.26k tok/s` over live HTTP/SSE |
| **`B = 32` Native Engine Peak** | **`1,951.3` Distinct / `2,811.7 tok/s` Same** (MTP `K=1`) | — | Non-MTP: `1,725.5` Distinct / `2,419.0` Same (`EXACT`) |

#### NVIDIA A100-SXM4-40GB (`1,555 GB/s`) — CUDA Roofline v2 (`2026-12-14`, [`benchmarks/results/2026-12-14-a100-40gb-roofline-v2.json`](benchmarks/results/2026-12-14-a100-40gb-roofline-v2.json))

Even with **31% lower HBM bandwidth** than A100-80GB (`1,555` vs `2,039 GB/s`), **CUDA Roofline v2** (SM80 `lop3.b32 + fma.rn.bf16x2` 4-bit dequant, Split-Queue 4-Warp `BN_OUT=32/BN=64` Marlin MoE + L2-hot FP32 `atomicAdd`, Single-Graph Batched MTP `K=2`, indirect slot-table `last_h` gather/scatter, Packed Multi-Prompt Batch Prefill, opt-in `TENSA_GDN_STATE_DTYPE=fp16` & 4-bit Dense Marlin) surpasses our prior 80 GB A100 HTTP/SSE and engine peaks:

| Workload (A100-SXM4-40GB, `1,555 GB/s`) | Lossless Native 8b + FP32 GDN | Native 8b + FP16 GDN (`TENSA_GDN_STATE_DTYPE=fp16`) | 4b Dense Marlin + FP16 GDN | Same-Host `vLLM 0.35.0` (`AWQ-INT4`) |
| :--- | ---: | ---: | ---: | ---: |
| **HTTP/SSE `B = 1` Solo (MTP `K=2`)** | **`238.7 tok/s`** (`29.3 ms` TTFT) | — | — | `117.1 tok/s` (`tensa` **2.04–2.15×**) |
| **HTTP/SSE `B = 4` Distinct (Auto `K=2`)** | **`504.5 tok/s`** (`68.5 ms` TTFT) | — | — | — |
| **HTTP/SSE `B = 8` Distinct (Auto `K=2`)** | **`775.7 tok/s`** (`146.0 ms` TTFT) | — | — | `697.7 tok/s` *(SamePrompt)* |
| **HTTP/SSE `B = 16` Distinct / SamePrompt** | **`1,132.7` / `1,589.3 tok/s`** | **`1,185.1 tok/s`** (Distinct) | — | `1,174.4 tok/s` *(SamePrompt)* |
| **HTTP/SSE `B = 32` Distinct / SamePrompt** | — | **`1,648.1` / `2,275.1 tok/s`** | — | *(vLLM locks `36.1 GiB`)* |
| **Engine Peak (`B = 16 / 32 / 64`)** | **`1,361.0` Dist / `2,122.7` Same (`B=16`)** | **`2,102.4` Dist / `3,061.9` Same (`B=32`)** | **`2,365.5` Dist / `3,295.2` Same (`B=64`)** | 40L cold MoE **`12.16 ms` (84.6% HBM2e)** |
| **Packed Prefill (`B=16`, 443 tok) / Unload** | **`103.5 ms` (`6.47 ms/req`) · `0.00 GiB`** | **`0.00 GiB`** (`565 ms` SIGINT) | **`0.00 GiB`** | `36.14 GiB` locked |

Additional NVIDIA A100-SXM4-40GB same-host baselines: `Ollama 0.40.22` (`qwen3.5:35b` Q4_K_M, `B=1`): **`96.2 tok/s`** (`tensa` is `2.7×` faster); **ASR (`5.76 s` WAV)**: `tensa` Cohere Dual **`125.3 ms` (`39.8× RT`)** vs `faster-whisper 1.2.1` (`beam=1`: `158.1 ms` / `36.4× RT`; `beam=5`: `218.9 ms` / `26.3× RT`) vs `PyTorch 2.14 + Transformers` (`166.1 ms` / `34.7× RT`, `13.11 s` load).

#### Apple M5 Pro 64 GB (Metal 4 NAX, 307 GB/s LPDDR5X)

| Category | Engine & Version | Checkpoint / Precision | Latency / Throughput | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **LLM (`batch=1`)** | **`tensa 0.1.0`** *(Native Metal 4, MTP `K=2`)* | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **132.2 tok/s** (`122.2` `<think>`) | **3.86× faster** than `mlx-vlm`; `5.22 s` load; `19.6 GiB` compact |
| **LLM (`batch=1`)** | **`tensa 0.1.0`** *(Native Metal 4, Greedy)* | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **89.5 tok/s** | **2.62× faster** than `mlx-vlm` without MTP |
| **LLM (`batch=2 / 4 / 8`)** | **`tensa 0.1.0`** *(Native Metal 4 NAX + Batched MTP `K=1`)* | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **176.0 / 221.4 / 310.0 tok/s** *(SamePrompt **370.6**)* | **3.63–4.33×** vs `b=1` (`237.3` non-MTP); HTTP/SSE `b=8` (8b dense): **`240.8` Distinct / `338.6` SamePrompt**; `0.00 GiB` unload |
| **LLM (`batch=1`)** | **Prior Rust+MLX 0.32.5** *(same host)* | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **99.4 tok/s** (`77.0` `<think>`) | `~15 s` cold load; `65.8 tok/s` JSON Schema |
| **LLM (`batch=1`)** | **`mlx-vlm 0.8.4`** *(Python, mlx 0.32.5)* | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **31.9–34.2 tok/s** | `7.07 s` warm-cache load; `34.92 GiB` peak RAM |
| **ASR (`5.76 s` WAV)** | **`tensa 0.1.0`** *(Native Metal 4, Dual)* | `cohere-transcribe-2.0-nano` | **197.6–210.3 ms (`29.1× RT`)** | `31.7× RT` on 6.24 s clip; `1.17 GiB -> 0.00 GiB` |
| **ASR (`5.76 s` WAV)** | **`whisper.cpp`** *(Homebrew Metal CLI)* | `ggml-large-v3-turbo-q5_0.bin` | **262.8 ms compute (`21.9× RT`)** | `547–607 ms` (`10.5× RT`) CLI e2e incl. `156 ms` load |
| **48 kHz TTS** | **`mlx-audio 0.6.10`** *(Python, mlx 0.32.5)* | `mlx-community/VoxCPM2-8bit` | **1.72–2.44 s (`2.36–3.08× RT`)** | `2.00 s` load; `3.09 GiB` peak RAM (Python MLX faster warm) |
| **48 kHz TTS** | **`tensa 0.1.0`** *(Native Metal 4)* | `mlx-community/VoxCPM2-8bit` | **3.04–3.28 s (`2.05–2.06× RT`)** | `1.19 s` cold load + 1st clip; `3.06 GiB -> 0.00 GiB` unload |

### 3. Architecture & Feature Matrix vs Popular Local Engines

| Engine | Runtime / Binary | GPU Backends | Modalities in 1 Runtime | Idle GPU Memory |
| :--- | :--- | :--- | :--- | ---: |
| **`tensa`** | Pure Rust, zero Python, single binary | Apple Metal 2/3/4 NAX + NVIDIA CUDA (NVRTC) | **7** (LLM, ASR, 2×TTS, Music, Video, SVG) | **0.00 GiB** (auto-unload) |
| **`Ollama`** | Go + llama.cpp / MLX runner | Metal + CUDA | LLM / VLM | TTL unload |
| **`llama.cpp`** | C++ (`llama-server`) | Metal + CUDA + Vulkan | LLM / VLM | Manual / slots |
| **`vLLM` / `SGLang`** | Python + PyTorch | CUDA (multi-GPU high-batch focus) | LLM / VLM | Pre-allocated KV pool |
| **`mlx-lm` / `mlx-audio`** | Python + MLX | Apple Silicon only | Split repos per modality | Process-resident |
| **`LM Studio`** | Electron desktop app | Metal + CUDA | LLM / VLM | Manual |

### 4. Shared `tensa-ops` CUDA Kernel Micro-Benchmarks (`cuda_bench`, A100-SXM4-40GB)

| Kernel | Shape | Round 1 Baseline | Final Optimized | Speedup | Key Optimization |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`bf16_gemm`** | `M=2048, K=4096, N=4096` | `2,255 µs` (`30.47 TFLOPS`) | **`470.0 µs` (`146.20 TFLOPS`)** | **4.80×** | `128×128×32`, 3-stage `cp.async`, single sync, `ldmatrix.x4` double-buffer, CTA L2 swizzle |
| **`bf16_gemm`** | `M=1024, K=2048, N=4096` | `462.9 µs` (`37.11 TFLOPS`) | **`157.2 µs` (`109.32 TFLOPS`)** | **2.95×** | Same |
| **`qmm_8b`** | `M=512, K=4096, N=4096` | `1,488 µs` (`11.55 TFLOPS`) | **`337.0 µs` (`50.97 TFLOPS`)** | **4.41×** | `128×128×32` vectorized `uint2` dequant + `cvt.rn.bf16x2` + Tensor Core MMA |
| **`qmm_4b`** | `M=512, K=4096, N=4096` | `900.9 µs` (`19.07 TFLOPS`) | **`283.7–317.1 µs` (`54.19–60.55 TFLOPS`)** | **2.84–3.18×** | Vectorized `uint` 8-nibble dequant + 3-stage `cp.async` + Tensor Core MMA |
| **`qmv_8b`** | `M=1, K=4096, N=4096` | `49.86 µs` (`357.9 GB/s`) | **`18.37–18.67 µs` (`955.6–971.1 GB/s`)** | **2.67–2.71×** | Parallel-across-groups `uint4`+`uint2` loads (100% active lanes, zero div) |
| **`qmv_4b`** | `M=1, K=4096, N=4096` | `35.27 µs` (`268.0 GB/s`) | **`18.00 µs` (`525.2 GB/s`)** | **1.96×** | Parallel-across-groups 16-nibble `uint2` + `uint4×2` loads |
| **`rmsnorm_bf16`** | `R=1024, D=4096` | `20.90 µs` (`803.1 GB/s`) | **`9.92–12.89 µs` (`1,302–1,692 GB/s`)** | **1.62–2.11×** | 128-bit `uint4` vectorized loads/stores + `cvt.rn.bf16x2` |
| **`bf16_gemv`** | `M=1, K=4096, N=4096` | `20.68 µs` (`1,623 GB/s`) | **`21.31 µs` (`1,575 GB/s`)** | Saturated | HBM2e + L2 bandwidth ceiling (`1,555 GB/s` HBM peak) |

---

## Quick Start

### Apple Silicon (macOS — Native Metal 4 NAX)

Prerequisites: Apple Silicon Mac (Xcode CLI tools for `xcrun metal`), Rust stable toolchain (`rustup`), and `pnpm` (for building the embedded Studio UI).

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# Build the embedded 7-tab Tensa Studio UI and install `tensa` to ~/.cargo/bin
make install

# Verify hardware & Metal 4 NAX backend (clean output, zero INFO noise)
tensa hardware

# Start unified server on 127.0.0.1:8420 at 0.00 GiB idle GPU memory & open Studio UI
tensa serve --open
```

### NVIDIA GPU (Linux — Native CUDA SM80+ Tensor Cores)

Prerequisites: NVIDIA GPU (Ampere SM80+ recommended for BF16 Tensor Cores; Pascal+ supported) with NVIDIA driver & NVRTC runtime library (`libnvrtc.so`), and Rust stable toolchain. **No CUDA SDK headers or `nvcc` needed at compile time.**

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# Build release binary with native CUDA support for all 7 model families
cargo build --release -p tensa-cli --features cuda

# Verify NVIDIA GPU, SM version, and Tensor Core support
./target/release/tensa hardware

# Run tensa-ops CUDA kernel micro-benchmarks on your GPU
cargo run --release -p tensa-ops --features cuda --example cuda_bench

# Start unified server on NVIDIA CUDA
./target/release/tensa serve --bind 0.0.0.0:8420
```

---

## Unified `tensa` CLI Reference

All CLI snippets in `README.md`, `README.zh-CN.md`, and `docs/index.html` are automatically validated against `clap` by `cargo test -p tensa-cli` so docs never drift out of sync.

```bash
# Server & GPU lifecycle
tensa serve --open                         # Start unified HTTP/SSE API (127.0.0.1:8420) + open Studio UI
tensa hardware                             # Show GPU backend (Metal 4 NAX / CUDA SM), VRAM, capabilities
tensa --verbose hardware                   # Enable INFO-level diagnostic logging on any CLI command
tensa models                               # List all registered models & loaded/unloaded state
tensa ps                                   # Show resident models, GPU memory usage, leases, idle time
tensa load qwen4-35b-a3b                   # Preload a model into GPU memory
tensa unload --all                         # Immediately unload all models and reclaim GPU memory
tensa pull --list                          # List built-in downloadable model presets

# 1. LLM Chat & Reasoning (Qwen4-35B-A3B)
tensa chat "Explain Rust's borrow checker in two sentences."
tensa chat --model qwen4-reasoner          # Interactive REPL with thinking display

# 2. Speech Synthesis & Voice Cloning (VoxCPM2 & IndexTTS-2.5)
tensa tts --model voxcpm2-8bit "Hello from Tensa native GPU inference." -o hello.wav
tensa tts --model voxcpm2-8bit --instruct "warm radio host" "Welcome back." -o host.wav
tensa tts --model indextts-2.5 --ref-audio hello.wav --emo "happy:0.7" "Expressive voice cloning." -o cloned.wav

# 3. Speech Recognition, Dual-Track Diff & Alignment (Cohere Transcribe 2.0 Nano)
tensa asr hello.wav --timestamps           # 10 ms word-level timestamps
tensa asr hello.wav --dual                 # Single-encode verbatim + clean + filler diff JSON
tensa asr hello.wav --align-text "Hello from Tensa."

# 4. Music Generation (ACE-Music-V1-Flash)
tensa music --preset lofi-chill --duration 30 -o track.wav
tensa music "upbeat synthwave with warm analog bass" --lyrics "[verse] ..." -o synth.wav

# 5. Joint Audio-Video Generation (LTX-2.5)
tensa video "A golden retriever running through sunlit autumn leaves" --frames 97 -o clip.mp4

# 6. Semantic Image-to-SVG Vectorization (Unlimited-SVG)
tensa svg icon.png --max-tokens 1024 -o icon.svg

# Async job monitoring
tensa jobs                                 # List & inspect long-running media jobs
```

---

## API Examples

### Anthropic Messages API (Claude Code Compatible)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8420 \
ANTHROPIC_AUTH_TOKEN=local \
claude --model qwen4-35b-a3b
```

```bash
curl -N http://127.0.0.1:8420/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-reasoner",
    "max_tokens": 512,
    "stream": true,
    "thinking": { "type": "enabled", "budget_tokens": 2048 },
    "messages": [{ "role": "user", "content": "Prove why sqrt(2) is irrational." }]
  }'
```

### OpenAI Chat, Audio Speech (TTS) & Transcriptions (ASR)

```bash
# Chat Completions
curl http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","messages":[{"role":"user","content":"Write quicksort in Rust."}]}'

# Text-to-Speech (VoxCPM2 or IndexTTS-2.5)
curl http://127.0.0.1:8420/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"voxcpm2-8bit","input":"Native GPU inference in pure Rust.","response_format":"wav"}' \
  --output speech.wav

# Speech-to-Text (Cohere Transcribe 2.0 Nano)
curl -F "file=@speech.wav" -F "model=cohere-transcribe-nano" \
  http://127.0.0.1:8420/v1/audio/transcriptions
```

### Multimodal Async Media Jobs (`/v1/svg/vectorize`, `/v1/music/generations`, `/v1/videos/generations`)

```bash
# Submit an SVG vectorization job, stream SSE progress, and download the SVG artifact
JOB_ID=$(curl -sf -X POST -F "image=@icon.png" -F "max_tokens=1024" \
  http://127.0.0.1:8420/v1/svg/vectorize | jq -r '.id')
curl -N "http://127.0.0.1:8420/v1/jobs/${JOB_ID}/events"
```

### Runtime Lifecycle & Zero-Prefill GPU State Forking (`/v1/runtime/*`, `/v1/state/fork`)

```bash
# Inspect live GPU memory & unload all idle models via HTTP
curl -s http://127.0.0.1:8420/v1/runtime/status | jq
curl -s -X POST http://127.0.0.1:8420/v1/runtime/models/unload \
  -H "Content-Type: application/json" -d '{"all":true}' | jq

# Fork a cached 128K hybrid KV/DeltaNet state in 6.51 ms
STATE_ID=$(curl -s http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","save_state":true,"max_tokens":1,"messages":[{"role":"user","content":"<128K doc>..."}]}' \
  | jq -r '.state_id')
FORK_ID=$(curl -s -X POST http://127.0.0.1:8420/v1/state/fork \
  -H "Content-Type: application/json" \
  -d "{\"state_id\":\"$STATE_ID\"}" | jq -r '.state_id')
```

---

## Architecture

```text
tensa/
├── crates/
│   ├── core/          # Backend traits, backend-neutral ModelRuntime<B>, ScratchArena, direct-pread SafetensorsRepo
│   ├── metal/         # Apple Metal 2/3/4 NAX backend (AOT metallibs, MTLResidencySet, CommandBatch)
│   ├── metal-build/   # Build-time Metal 3.2 + Metal 4.0 NAX metallib compiler
│   ├── cuda/          # NVIDIA CUDA backend (cudarc driver API, NVRTC JIT, managed HBM, GraphCache DAG replay)
│   ├── ops/           # Shared BF16/FP32/Q8/Q4 operator library (Metal 4 NAX + CUDA SM80 cp.async/ldmatrix MMA)
│   ├── runtime/       # On-demand ModelManager (singleflight load, TTL/LRU eviction, leases, Jobs, Artifacts)
│   ├── server/        # Unified Axum HTTP/SSE server + OCP CapabilityPlugin & PluginRegistry
│   └── tensa/         # Unified facade crate & DefaultBackend selector (Metal on macOS, CUDA with --features cuda)
├── models/
│   ├── qwen4/         # Qwen4-35B-A3B LLM (GDN + QSA + PLE + 256-expert MoE + Lightning MTP)
│   ├── cohere-asr/    # Cohere Transcribe 2.0 Nano ASR (Conformer + alignment + dual-track diff)
│   ├── voxcpm/        # VoxCPM2 48 kHz TTS (LM + DiT + AudioVAE + cross-platform WSOLA time-pitch)
│   ├── index-tts/     # IndexTTS-2.5 expressive TTS (GPT + CFM DiT + BigVGANv2 + director DSL)
│   ├── ace-music/     # ACE-Music-V1-Flash stereo music generation (LM + DiT + Audio VAE)
│   ├── ltx/           # LTX-2.5 joint audio-video generation (Gemma + INT8-ConvRot DiT + 3D VAE)
│   └── unlimited-svg/ # Unlimited-SVG image-to-SVG (SAM-ViT-B + CLIP-L-14 + 64-expert MoE LLM)
└── apps/
    ├── cli/           # Single `tensa` binary (serve, ps, models, load/unload, chat, tts, asr, music, video, svg)
    └── studio/        # Unified 7-tab React 19 + Tailwind CSS v4 Tensa Studio UI (embedded via rust-embed)
```

---

## License

MIT License — see [LICENSE.md](LICENSE.md).

Copyright © 2025–2026 Tyr Chen
