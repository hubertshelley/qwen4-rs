<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/tensa/">Website</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM80%2B%20Tensor%20Cores-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**One pure-Rust, zero-Python, zero-MLX native GPU inference platform for 7 multimodal model families — running on Apple Silicon (Metal 2/3/4 NAX) and NVIDIA GPUs (CUDA SM80+ Tensor Cores), unified behind a single `tensa` CLI, on-demand GPU memory manager, OpenAI/Anthropic/Media API server, and embedded 7-tab Tensa Studio UI.**

`tensa` boots at **0.00 GiB GPU memory**, loads any of its **7 multimodal model families on demand**, shares one GPU device context (`MetalContext` on macOS, `CudaContext` on Linux) and one shared operator kernel library (`tensa-ops`), evicts idle models automatically by TTL or LRU memory budget (reclaiming GPU memory back to `0.00 GiB`), and serves every modality over standard HTTP/SSE endpoints and an embedded React 19 Studio UI.

---

## Supported Model Families

All 7 model families run natively on **both Apple Metal (Metal 2/3/4 NAX)** and **NVIDIA CUDA (NVRTC + SM80+ Tensor Cores + CUDA Graphs)** with `#![forbid(unsafe_code)]` across every model, runtime, server, and CLI crate.

| Model Family | Capability | Default Checkpoint | Key Features |
| :--- | :--- | :--- | :--- |
| **`qwen4`** | **LLM / Reasoning / Code** | `Qwen4-35B-A3B-oQ4e-mtp` | 40-layer hybrid GDN+QSA+PLE+MoE, single-CB Lightning MTP (`K=2`), `llguidance` GPU JSON Schema, 6.5 ms `/v1/state/fork`, load-time pruning (`--profile fast/compact`) |
| **`cohere-asr`** | **Speech Recognition (ASR)** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer encoder + autoregressive decoder, 10 ms forced alignment, single-encode dual-track verbatim/clean filler diff |
| **`voxcpm`** | **Zero-Shot TTS (48 kHz)** | `mlx-community/VoxCPM2-8bit` | Streaming 48 kHz neural speech synthesis, natural-language voice design (`--instruct`), zero-shot & continuation voice cloning |
| **`index-tts`** | **Expressive TTS + Cloning** | `yunfengwang/IndexTTS-2.5-mlx` | 8-class emotion control (`[[emo=...]]` director scripts), `.itts_voice` profiles, GPT + CFM DiT + BigVGANv2 vocoder |
| **`ace-music`** | **Music & Lyrics Generation** | `ACE-Music-V1-Flash` | Full-song stereo music generation from prompt/lyrics, curated style presets, LM + DiT + Audio VAE |
| **`ltx`** | **Joint Audio-Video Generation** | `LTX-2.5` | Synchronized video + audio diffusion, Gemma text encoder, INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`unlimited-svg`** | **Image-to-SVG Vectorization** | `baidu/Unlimited-SVG` | DeepEncoder (SAM-ViT-B + CLIP-L-14) + 64-expert top-6 MoE LLM producing clean semantic multi-layer `<svg>` |

---

## Highlights

- **Single `tensa` CLI & Zero-Idle On-Demand Model Lifecycle**: Start `tensa serve` with **0.00 GiB** allocated. Models load automatically on first request (`singleflight` coalesced), stay warm with configurable TTL (`keep-alive`), and unload explicitly (`tensa unload --all`) or via LRU eviction under your GPU memory budget — verified on both M5 Pro and A100 to reclaim back to `0.00 GiB`.
- **Dual-GPU Native Kernels (`tensa-metal` + `tensa-cuda` + `tensa-ops`)**:
  - **Apple Silicon**: AOT-compiled Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) + Metal 3.2 portable fallback, `MTLResidencySet` weight wiring, direct-`pread` safetensors loading.
  - **NVIDIA CUDA**: Runtime NVRTC compilation (zero CUDA toolkit needed to build), **249+ CUDA kernels** across `tensa-ops` and all 7 models featuring SM80+ 3-stage `cp.async` pipelining, XOR bank-conflict-free shared memory, `ldmatrix.x4` register-fragment double buffering, `mma.sync.aligned.m16n8k16`, CTA L2 swizzling, implicit-GEMM tiled `Conv1d`/`ConvTranspose1d`, and automatic recurring-batch **CUDA Graph DAG replay**.
- **Open-Closed Plugin Architecture**: Every modality registers as a self-contained `CapabilityPlugin` (`crates/server/src/plugin.rs`) on top of the backend-neutral `ModelRuntime<B>` (`crates/core/src/model_runtime.rs`), so adding a new model family requires zero changes to `tensa-core`, `tensa-runtime`, or `tensa-server`.
- **Embedded 7-Tab Tensa Studio UI**: Single-binary React 19 + Tailwind CSS v4 studio (`apps/studio`, embedded via `rust-embed`) with dedicated workspaces for **Chat**, **Speech (TTS)**, **Transcribe (ASR)**, **Music**, **Video**, **SVG**, and **Models** (live GPU residency & unload controls), plus light/dark theme toggle.
- **Drop-In API Compatibility**:
  - **OpenAI**: `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`
  - **Anthropic (Claude Code ready)**: `/v1/messages` (`thinking`, `redacted_thinking`, `signature_delta`), `/v1/messages/count_tokens`
  - **Multimodal Media & Runtime**: `/v1/music/generations`, `/v1/video/generations`, `/v1/svg/vectorize`, `/v1/jobs/{id}` (SSE progress + cooperative cancel), `/v1/artifacts/{id}`, `/v1/state/fork`, `/v1/models/{id}/load`, `/v1/models/{id}/unload`, `/v1/system/status`.

---

## Performance Benchmarks

### 1. NVIDIA A100-SXM4-40GB (Native CUDA SM80+ Tensor Cores)

Measured live on an **NVIDIA A100-SXM4-40GB** (`SM 8.0, 108 SMs, 40 GiB HBM2e`, `tensa serve --features cuda`, single process with all models loaded on demand then unloaded cleanly to `0.00 GiB`).

#### End-to-End Multimodal Model Throughput

| Model Family | Workload (Warm) | Round 1 CUDA | Final Optimized CUDA | Speedup / Notes |
| :--- | :--- | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`** (`native`) | Greedy decode (256t / 64t) | — | **195.4–200.1 tok/s** | CUDA Graph DAG + fused HC/MoE |
| **`Qwen4-35B-A3B`** (`native`) | Lightning MTP `K=2` (LRU / Refactor / ZH-Rust) | — | **236.9–251.8 tok/s** | Exact parity (`>= 0.95` vs Metal golden) |
| **`VoxCPM2-8bit`** | 48 kHz TTS synthesis (5.0–5.8 s audio) | `2.805 s` (`2.05× RT`) | **`1.270–1.346 s` (`3.91–3.92× RT`)** | **1.91× faster** via parallel-group QMV |
| **`Cohere Transcribe 2.0 Nano`** | Dual-track verbatim + clean ASR (5.0–5.8 s audio) | `164.1 ms` (`519.5 tok/s`, `35.1× RT`) | **`125.3–132.8 ms` (`664.7–685.4 tok/s`, `39.6–39.8× RT`)** | `13.2 ms` encoder + `84.6 ms` decoder |
| **`IndexTTS-2.5`** | Zero-shot voice cloning (`--ref-audio` + GPT + CFM + BigVGANv2) | `5.487 s` | **`4.219–4.413 s`** | **1.28× faster** via 64×64×16 implicit-GEMM BigVGAN Conv1d/ConvTranspose1d |
| **`Unlimited-SVG`** (`Q8`) | DeepEncoder SAM+CLIP + 64-expert MoE SVG vectorization | `3.627 s` (`298.2 tok/s`) | **`3.018–3.220 s` (`303.8 tok/s` decode)** | **+35% faster decode** than M5 Pro (`225.1 tok/s`) |
| **On-Demand Memory Unload** | `tensa unload --all` (4 resident models) | `10.91 GiB -> 0.00 GiB` | **`10.91 GiB -> 0.00 GiB`** | Zero-leak GPU reclamation (`0/4` loaded) |

#### Shared `tensa-ops` CUDA Kernel Micro-Benchmarks (`cuda_bench`, A100-SXM4-40GB)

| Kernel | Shape | Round 1 Baseline | Final Optimized | Speedup | Key Optimization |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`bf16_gemm`** | `M=2048, K=4096, N=4096` | `2,255 µs` (`30.47 TFLOPS`) | **`470.0 µs` (`146.20 TFLOPS`)** | **4.80×** | `128×128×32`, 3-stage `cp.async`, single sync, `ldmatrix.x4` double-buffer, CTA L2 swizzle |
| **`bf16_gemm`** | `M=1024, K=2048, N=4096` | `462.9 µs` (`37.11 TFLOPS`) | **`157.2 µs` (`109.32 TFLOPS`)** | **2.95×** | Same |
| **`bf16_gemm`** | `M=512, K=2048, N=2048` | `135.3 µs` (`31.75 TFLOPS`) | **`64.26 µs` (`66.84 TFLOPS`)** | **2.11×** | Same |
| **`qmm_8b`** | `M=512, K=4096, N=4096` | `1,488 µs` (`11.55 TFLOPS`) | **`337.0 µs` (`50.97 TFLOPS`)** | **4.41×** | `128×128×32` vectorized `uint2` dequant + `cvt.rn.bf16x2` + Tensor Core MMA |
| **`qmm_4b`** | `M=512, K=4096, N=4096` | `900.9 µs` (`19.07 TFLOPS`) | **`283.7–317.1 µs` (`54.19–60.55 TFLOPS`)** | **2.84–3.18×** | Vectorized `uint` 8-nibble dequant + 3-stage `cp.async` + Tensor Core MMA |
| **`qmv_8b`** | `M=1, K=4096, N=4096` | `49.86 µs` (`357.9 GB/s`) | **`18.37–18.67 µs` (`955.6–971.1 GB/s`)** | **2.67–2.71×** | Parallel-across-groups `uint4`+`uint2` loads (100% active lanes, zero div) |
| **`qmv_4b`** | `M=1, K=4096, N=4096` | `35.27 µs` (`268.0 GB/s`) | **`18.00 µs` (`525.2 GB/s`)** | **1.96×** | Parallel-across-groups 16-nibble `uint2` + `uint4×2` loads |
| **`rmsnorm_bf16`** | `R=1024, D=4096` | `20.90 µs` (`803.1 GB/s`) | **`9.92–12.89 µs` (`1,302–1,692 GB/s`)** | **1.62–2.11×** | 128-bit `uint4` vectorized loads/stores + `cvt.rn.bf16x2` |
| **`bf16_gemv`** | `M=1, K=4096, N=4096` | `20.68 µs` (`1,623 GB/s`) | **`21.31 µs` (`1,575 GB/s`)** | Saturated | HBM2e + L2 bandwidth ceiling (`1,555 GB/s` HBM peak) |
| **`f32_gemv`** | `M=1, K=1024, N=4096` | `8.02 µs` (`2,095 GB/s`) | **`10.07 µs` (`1,669 GB/s`)** | Saturated | HBM2e + L2 bandwidth ceiling |

### 2. Apple M5 Pro 64 GB (Native Metal 4 NAX AOT)

Measured on an **Apple M5 Pro (64 GB unified memory, 307 GB/s LPDDR5X, macOS 27.0.1, Native Metal 4 NAX AOT)** with zero MLX and zero Python:

| Model / Workload | Metric | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| **`Qwen4-35B-A3B`** (`--dense-bits 4`, `K=2`) | Greedy HTTP/SSE decode (256t) | **132.2 tok/s** | `+33.0%` vs prior MLX (`99.4 tok/s`), `5.1–5.7 s` cold load |
| **`Qwen4-35B-A3B`** (`--dense-bits 4`, `K=2`) | Anthropic `<think>` SSE (`/v1/messages`) | **122.2 tok/s** | `+58.7%` vs prior MLX (`77.0 tok/s`) |
| **`Qwen4-35B-A3B`** (`--dense-bits 4`, `K=2`) | Ultra-long context prefill (`6.4K` / `67.4K`) | **1,135 / 1,058 tok/s** | `7.97×` faster M5 NAX grouped MoE prefill; `119.9 tok/s` decode at `67.4K` (100% needle recall) |
| **`Qwen4-35B-A3B`** (`--profile compact`) | Load-time pruning (`zh-en`, 4b `lm_head`, 3b PLE, unwired PLE) | **19.6 GiB wired** (`-38.8%`) | `7.14 s` cold load, `119.4 tok/s` LRU / `105.5 tok/s` ZH-Rust |
| **`Qwen4-35B-A3B`** | GPU Hybrid State Fork (`/v1/state/fork`) | **6.51 ms** (2 branches) | Lossless `ushort4` GPU copy of DeltaNet + QSA KV + PLE + MTP |
| **`Qwen4-35B-A3B`** | JSON Schema (`llguidance` GPU bitmask) | **81.6 tok/s** | 100% strict schema valid |
| **`Unlimited-SVG`** (`Q8`) | Semantic SVG decode + on-demand unload | **225.1 tok/s** | `0.00 GiB` cold -> `5.03 GiB` resident -> `0.00 GiB` after `tensa unload --all` |

---

## Quick Start

### Apple Silicon (macOS — Native Metal 4 NAX)

Prerequisites: Apple Silicon Mac (Xcode CLI tools for `xcrun metal`), Rust stable toolchain (`rustup`), and `pnpm` (optional, for rebuilding the embedded Studio UI).

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# Build the embedded 7-tab Tensa Studio UI (optional) & install `tensa`
make studio-build
cargo install --path apps/cli

# Verify hardware & Metal 4 NAX backend
tensa hardware

# Start unified server + Studio UI at 0.00 GiB idle GPU memory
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
./target/release/tensa serve --bind 0.0.0.0:8080
```

---

## Unified `tensa` CLI Reference

```bash
# Server & GPU lifecycle
tensa serve --open                         # Start unified HTTP/SSE API + embedded Tensa Studio UI
tensa hardware                             # Show GPU backend (Metal 4 NAX / CUDA SM), VRAM, capabilities
tensa models                               # List all registered models & loaded/unloaded state
tensa ps                                   # Show resident models, GPU memory usage, leases, idle time
tensa load qwen4-35b-a3b                   # Preload a model into GPU memory
tensa unload --all                         # Immediately unload all models and reclaim GPU memory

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
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_AUTH_TOKEN=local \
claude --model qwen4-35b-a3b
```

```bash
curl -N http://127.0.0.1:8080/v1/messages \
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
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","messages":[{"role":"user","content":"Write quicksort in Rust."}]}'

# Text-to-Speech (VoxCPM2 or IndexTTS-2.5)
curl http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"voxcpm2-8bit","input":"Native GPU inference in pure Rust.","response_format":"wav"}' \
  --output speech.wav

# Speech-to-Text (Cohere Transcribe 2.0 Nano)
curl -F "file=@speech.wav" -F "model=cohere-transcribe-nano" \
  http://127.0.0.1:8080/v1/audio/transcriptions
```

### Multimodal Async Media Jobs (`/v1/svg/vectorize`, `/v1/music/generations`, `/v1/video/generations`)

```bash
# Submit an SVG vectorization job, stream SSE progress, and download the SVG artifact
JOB_ID=$(curl -sf -X POST -F "image=@icon.png" -F "max_tokens=1024" \
  http://127.0.0.1:8080/v1/svg/vectorize | jq -r '.id')
curl -N "http://127.0.0.1:8080/v1/jobs/${JOB_ID}/events"
```

### Zero-Prefill GPU State Forking (`/v1/state/fork`)

```bash
STATE_ID=$(curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","save_state":true,"max_tokens":1,"messages":[{"role":"user","content":"<128K doc>..."}]}' \
  | jq -r '.state_id')
FORK_ID=$(curl -s -X POST http://127.0.0.1:8080/v1/state/fork \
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
