<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/tensa/">Interactive Multi-Tab Benchmarks</a> · <a href="https://github.com/tyrchen/tensa/releases">Releases</a>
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
| **`qwen4`** | **LLM / Reasoning / Code** | `Qwen4-35B-A3B-oQ4e-mtp` | 40-layer hybrid GDN+QSA+HC+PLE+MoE, single-graph Batched MTP (`K=1/K=2`), packed multi-prompt prefill, `llguidance` GPU JSON Schema, 6.51 ms `/v1/state/fork`, load-time pruning (`--profile fast/compact`) |
| **`cohere-asr`** | **Speech Recognition (ASR)** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer encoder + autoregressive decoder, 10 ms forced alignment, single-encode dual-track verbatim/clean filler diff |
| **`voxcpm`** | **Zero-Shot TTS (48 kHz)** | `mlx-community/VoxCPM2-8bit` | Streaming 48 kHz neural speech synthesis, natural-language voice design (`--instruct`), zero-shot & continuation voice cloning |
| **`index-tts`** | **Expressive TTS + Cloning** | `yunfengwang/IndexTTS-2.5-mlx` | 8-class emotion control (`[[emo=...]]` director scripts), `.itts_voice` profiles, GPT + CFM DiT + implicit-GEMM BigVGANv2 vocoder |
| **`ace-music`** | **Music & Lyrics Generation** | `ACE-Music-V1-Flash` | Full-song 48 kHz stereo music generation from prompt/lyrics, curated style presets, LM + DiT + Stereo Audio VAE |
| **`ltx`** | **Joint Audio-Video Generation** | `LTX-2.5` (`22B` INT8) | Synchronized video + 48 kHz stereo AAC diffusion, Gemma text encoder, INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`unlimited-svg`** | **Image-to-SVG Vectorization** | `baidu/Unlimited-SVG` (`Q8`) | DeepEncoder (SAM-ViT-B + CLIP-L-14) + 64-expert top-6 MoE LLM producing clean semantic multi-layer `<svg>` with live SSE streaming |

---

## Highlights

- **Single `tensa` CLI & Zero-Idle On-Demand Model Lifecycle**: Start `tensa serve` with **0.00 GiB** allocated. Models load automatically on first request (`singleflight` coalesced), stay warm with configurable TTL (`--keep-alive-s`), and unload explicitly (`tensa unload --all`) or via LRU eviction under your GPU memory budget — verified on both Apple M5 Pro and NVIDIA A100 to reclaim back to `0.00 GiB`. Non-`serve` CLI commands stay clean and quiet by default (`--verbose` or `RUST_LOG=info` enables diagnostic logs).
- **Dual-GPU Native Kernels (`tensa-metal` + `tensa-cuda` + `tensa-ops`)**:
  - **Apple Silicon**: AOT-compiled Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) + Metal 3.2 portable fallback, tight `BM=8/16` batched kernels, `MTLResidencySet` weight wiring, direct-`pread` safetensors loading.
  - **NVIDIA CUDA**: Runtime NVRTC compilation (zero CUDA toolkit needed to build), **249+ CUDA kernels** across `tensa-ops` and all 7 models featuring SM80+ `lop3.b32 + fma.rn.bf16x2` vectorized 4-bit dequant, split-queue hybrid persistent Marlin MoE (`12.16 ms` = **84.6% A100-40GB HBM2e peak**), 3-stage `cp.async` pipelining, `ldmatrix.x4` double buffering, `mma.sync.aligned.m16n8k16`, implicit-GEMM tiled `Conv1d`/`ConvTranspose1d`, and 100% constant indirect slot-table **CUDA Graph DAG replay**.
- **Open-Closed Plugin Architecture**: Every modality registers as a self-contained `CapabilityPlugin` (`crates/server/src/plugin.rs`) on top of the backend-neutral `ModelRuntime<B>` (`crates/core/src/model_runtime.rs`), so adding a new model family requires zero changes to `tensa-core`, `tensa-runtime`, or `tensa-server`.
- **Embedded 7-Tab Tensa Studio UI**: Single-binary React 19 + Tailwind CSS v4 studio (`apps/studio`, embedded via `rust-embed`) with dedicated workspaces for **Chat**, **Speech (TTS)**, **Transcribe (ASR)**, **Music**, **Video**, **SVG**, and **Models** (live GPU residency & unload controls), plus light/dark theme toggle.
- **Drop-In API Compatibility** (default bind `127.0.0.1:8420`):
  - **OpenAI**: `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`
  - **Anthropic (Claude Code ready)**: `/v1/messages` (`thinking`, `redacted_thinking`, `signature_delta`), `/v1/messages/count_tokens`
  - **Multimodal Media & Runtime**: `/v1/music/generations`, `/v1/videos/generations`, `/v1/svg/vectorize`, `/v1/svg/trace/stream`, `/v1/jobs/{id}` (SSE progress + cancel), `/v1/artifacts/{id}` (zero-copy async file streaming), `/v1/state/fork`, `/v1/runtime/status`, `/v1/runtime/models`, `/v1/runtime/models/load`, `/v1/runtime/models/unload`.

---

## Performance Benchmarks (Strict Apples-to-Apples Cohorts)

Browse per-model interactive charts and usage guides on the **[Multi-Tab Tensa GitHub Pages](https://tyrchen.github.io/tensa/#models-hub)**. Every figure below is **directly measured on real hardware** and archived in [`benchmarks/results/`](benchmarks/README.md).

> **How to read our benchmark cohorts (zero mixed methodologies):**
> - **Hardware never mixes:** `A100-SXM4-80GB` (`2,039 GB/s`), `A100-SXM4-40GB` (`1,555 GB/s`), and `Apple M5 Pro 64 GB` (`307 GB/s`) are always reported separately.
> - **Protocol never mixes:** End-to-end **HTTP/SSE** (`tensa serve`, including tokenization, prefill, scheduling, and streaming) is always kept separate from **Pure Engine** (128-step decode-loop ceiling).
> - **Workload never mixes:** **Distinct** means `B` independent prompts hitting diverse MoE experts (realistic multi-user serving); **SamePrompt** means `B` concurrent copies of one prompt (shared-prefix burst). Competitor baselines always match the exact same workload type.

### 1. All 7 Model Families — Verified End-to-End Real-Hardware Overview

All 7 models ran end-to-end through the single unified Rust binary and verified zero-leak GPU memory reclamation (`-> 0.00 GiB`) via `tensa unload --all`:

| Model Family | Warm Workload | Apple M5 Pro 64 GB (Metal 4 NAX) | NVIDIA A100-SXM4-80GB (CUDA SM80) | Resident → Unload VRAM |
| :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B-A3B`** | HTTP/SSE `B=1` / `B=16` Distinct | **`132.2`** (`B=1` MTP) · **`240.8`** (`B=8` HTTP) | **`257.5`** (`B=1`) · **`1,075.0`** (`B=16`) · **`1,428.2`** (`B=32`) | `33.0 GiB -> 0.00 GiB` |
| **`Cohere Transcribe 2.0 Nano`** | Dual-track verbatim + clean ASR | **`48.4–50.5 ms`** (`99–103× RT`, BF16 eng) · **`43.2 ms`** (`116×`, Q4) · `130.7×` (9.97 s) | **`125.3 ms`** eng (40GB, `39.8×`) · **`291.8 ms`** HTTP / **`309.3 ms`** CLI e2e (80GB) | `1.17–1.57 GiB -> 0.00 GiB` |
| **`VoxCPM2-8bit`** | 48 kHz TTS synthesis (4.6–7.2 s) | **`1.06–1.64 s`** (**`4.36–4.42× RT`**, `1.44×` vs `mlx-audio`) | **`1.17–1.56 s`** (**`4.30–4.40× RT`** on 80GB & 40GB) | `3.06–3.58 GiB -> 0.00 GiB` |
| **`IndexTTS-2.5`** | Zero-shot voice clone + BigVGANv2 | **`1.99 s`** / `6.40 s` audio (**`3.21× RT`**, `3.52×` speedup) | **`1.40 s`** / `5.12 s` audio (**`3.65× RT`**, `3.44×` speedup · `3.66×` on 40GB) | `2.15–3.59 GiB -> 0.00 GiB` |
| **`ACE-Music-V1-Flash`** | 48 kHz stereo song generation | **`6.21–6.47 s`** / `10 s` stereo (**`1.55–1.61× RT`**, `4.0×` speedup) | **`7.25 s`** (`10 s`, `1.38×`) · **`12.07 s`** (`15 s`, `4.06×`) · **`20.11 s`** (`30 s`, **`1.49× RT`**) | `7.10–7.26 GiB -> 0.00 GiB` |
| **`LTX-2.5`** (`22B INT8`) | Joint video + 48 kHz stereo AAC | Metal 4 NAX (23/23 GPU kernel & DiT/VAE tests verified) | **`14.9 s`** (`draft 25f`) · **`29.7 s`** (`balanced 49f`) | `37.1 GiB -> 0.00 GiB` |
| **`Unlimited-SVG`** (`Q8` / `Q4`) | DeepEncoder + 64-expert MoE SVG | **`2.60 s`** Q8 (`276.4 tok/s`) · **`2.18 s`** Q4 (`368.4 tok/s`) | **`1.66 s`** Q8 CLI e2e (**`1.94×` faster** vs `3.22 s`) | `5.03–5.74 GiB -> 0.00 GiB` |

---

### 2. Cohort A — NVIDIA A100-SXM4-80GB (`2,039 GB/s`): Same-Machine HTTP/SSE vs `vLLM 0.35.0`

Identical host (`NVIDIA A100-SXM4-80GB`, CUDA `13.0`), identical OpenAI streaming HTTP/SSE client (`max_tokens=256`, `temperature=0.0`). Source: [`2026-12-13-a100-80gb-marlin-batched-mtp.json`](benchmarks/results/2026-12-13-a100-80gb-marlin-batched-mtp.json).

| Exact Same-Workload Comparison (HTTP/SSE) | **`tensa serve 0.1.0`** (Lossless 8b dense + Marlin MoE + Batched MTP) | **`vllm serve 0.35.0`** (`AWQ-INT4` Marlin) | Same-Cohort Ratio |
| :--- | ---: | ---: | :--- |
| **Warm Startup / Load Time** | **`19.8 s`** (incl. `4.79 s` Marlin repack) | `176.8 s` (`131.9 s` repack + `44.9 s` init) | **`tensa` 8.9× faster** |
| **Resident VRAM → After Unload** | **`33.0 GiB -> 0.00 GiB`** | `77.0 GiB` (permanently locked) | **`tensa` frees 100%** |
| **Distinct `B = 1` Solo** | **`231.8–257.5 tok/s`** (`16.1–23.4 ms` TTFT) | `127.0 tok/s` (`62.5 ms` TTFT) | **`tensa` 1.83–2.03×** |
| **Distinct `B = 4` Concurrent** | **`495.6 tok/s`** (`123.9 /user`, `63.0 ms` TTFT) | `268.4 tok/s` (`67.1 /user`) | **`tensa` 1.85×** |
| **Distinct `B = 8` Concurrent** | **`745.5 tok/s`** (`93.2 /user`, `99.1 ms` TTFT) | `501.7 tok/s` (`62.7 /user`) | **`tensa` 1.49×** |
| **Distinct `B = 16` Concurrent** | **`1,075.0 tok/s`** (`67.2 /user`, `203.6 ms` TTFT) | `867.3 tok/s` (`54.2 /user`) | **`tensa` 1.24×** |
| **Distinct `B = 32` Concurrent** | **`1,428.2 tok/s`** (`44.6 /user`, `378.6 ms` TTFT) | — | Scales past 1.4k HTTP |
| **SamePrompt `B = 8` Burst** | **`1,161.0 tok/s`** (`145.1 /user`, `52.3 ms` TTFT) | `782.4 tok/s` (`97.8 /user`) | **`tensa` 1.48×** |
| **SamePrompt `B = 16` Burst** | **`1,760.6 tok/s`** (`110.0 /user`, `96.8 ms` TTFT) | `1,417.5 tok/s` (`88.6 /user`) | **`tensa` 1.24×** |
| **SamePrompt `B = 32` Burst** | **`2,260.8 tok/s`** (`70.7 /user`, `184.2 ms` TTFT) | — | Scales past 2.26k HTTP |

---

### 3. Cohort B — NVIDIA A100-SXM4-40GB (`1,555 GB/s`): CUDA Roofline v2

Source: [`2026-12-14-a100-40gb-roofline-v2.json`](benchmarks/results/2026-12-14-a100-40gb-roofline-v2.json) and same-host baselines in [`2026-12-13-a100-cuda.json`](benchmarks/results/2026-12-13-a100-cuda.json). End-to-end **HTTP/SSE** and **Pure Engine** are strictly separated below.

#### B1. End-to-End HTTP/SSE (`256t`, Greedy, `tensa serve` vs same-host `vLLM 0.35.0` & `Ollama 0.40.22`)

| Workload (A100-40GB HTTP/SSE) | `tensa` Native 8b + FP32 GDN *(default)* | `tensa` Native 8b + FP16 GDN (`TENSA_GDN_STATE_DTYPE=fp16`) | Same-Host Competitor (Exact Same Workload) |
| :--- | ---: | ---: | :--- |
| **Solo `B = 1`** | **`238.7 tok/s`** (`29.3 ms` TTFT, MTP `K=2`) | — | `vLLM 0.35.0`: `117.1` (**2.04×**) · `Ollama 0.40.22`: `96.2` (**2.48×**) |
| **Distinct `B = 4` / `B = 8`** | **`504.5`** (`68.5 ms`) / **`775.7 tok/s`** (`146.0 ms`) | — | *(Auto single-graph Batched MTP `K=2`)* |
| **Distinct `B = 16`** | **`1,132.7 tok/s`** (`192.7 ms` TTFT) | **`1,185.1 tok/s`** (`211.5 ms` TTFT) | Packed prefill `B=16` (443 tok): **`103.5 ms`** (`6.47 ms/req`) |
| **SamePrompt `B = 16`** | **`1,589.3 tok/s`** (`165.6 ms` TTFT) | — | `vLLM 0.35.0` SamePrompt `B=16`: `1,174.4` (**`tensa` 1.35×**) |
| **Distinct `B = 32`** | — | **`1,648.1 tok/s`** (`356.7 ms` TTFT) | `tensa` unloads to `0.00 GiB` (`565 ms` SIGINT drain) |
| **SamePrompt `B = 32`** | — | **`2,275.1 tok/s`** (`267.3 ms` TTFT) | Surpasses prior 80GB A100 on 31% less bandwidth |

#### B2. Pure Engine Decode Ceiling (`m5_batched_decode_bench`, 128 steps, no HTTP/prefill)

| Engine Config (A100-40GB, `1,555 GB/s`) | Batch | Non-MTP Distinct | MTP Distinct (`K=1` / `K=2`) | MTP SamePrompt (`K=1` / `K=2`) | Roofline Highlights |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Lossless Native 8b + FP32 GDN** | `B = 16` | `1,019.9 tok/s` (`15.69 ms`) | **`1,361.0`** / `1,287.4` | `1,922.0` / **`2,122.7`** | `B=4 K=2` `606.7 tok/s` (`EXACT`), 40L MoE `7.85 ms` |
| **Native 8b + FP16 GDN** | `B = 32` | `1,680.0 tok/s` (`19.05 ms`) | **`2,099.0 tok/s`** (`K=1`) | **`3,061.9 tok/s`** (`K=1`) | 40L MoE `10.01 ms`, GDN core `2.07 ms` |
| **4-bit Dense Marlin + FP16 GDN** | `B = 64` | **`2,365.5 tok/s`** (`27.06 ms`) | — | **`3,295.2 tok/s`** (`K=1`, `EXACT`) | 40L cold MoE **`12.16 ms` = `1,316 GB/s` (84.6% HBM2e peak!)** |

---

### 4. Cohort C — Apple M5 Pro 64 GB (`307 GB/s`, Metal 4 NAX): Exact Same-Weight Benchmarks

Source: [`2026-12-13-m5-pro-metal.json`](benchmarks/results/2026-12-13-m5-pro-metal.json). All LLM rows use the **exact same `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` weights**:

| Protocol & Workload (Apple M5 Pro 64 GB) | Engine / Configuration | Measured Throughput | Notes |
| :--- | :--- | ---: | :--- |
| **HTTP/SSE `B = 1` Solo** | **`tensa 0.1.0`** (Metal 4 NAX, MTP `K=2`) | **`132.2 tok/s`** (`122.2` `<think>`) | **3.86× faster** than `mlx-vlm`; `5.22 s` load; `19.6 GiB` compact |
| **HTTP/SSE `B = 1` Solo** | **`tensa 0.1.0`** (Metal 4 NAX, Greedy no-MTP) | **`89.5 tok/s`** | **2.62× faster** than `mlx-vlm` without speculative decoding |
| **HTTP/SSE `B = 1` Solo** | **Prior Rust+MLX 0.32.5** / **`mlx-vlm 0.8.4`** | `99.4 tok/s` / `31.9–34.2 tok/s` | `mlx-vlm`: `7.07 s` load, `34.92 GiB` peak RAM |
| **HTTP/SSE `B = 2 / 4 / 8` Concurrent** | **`tensa serve`** (lossless 8b dense, `32.2 -> 0.00 GiB`) | **`139.3 / 166.7 / 240.8 tok/s`** *(Distinct)* | SamePrompt: **`209.8`** (`B=4`) / **`338.6 tok/s`** (`B=8`) |
| **Pure Engine `B = 2 / 4 / 8` MTP `K=1`** | **`tensa`** (Metal 4 NAX tight tiles, `dense_bits=4`) | **`176.0 / 221.4 / 310.0 tok/s`** *(Distinct)* | SamePrompt: **`203.4 / 270.7 / 370.6 tok/s`** (**4.33×** vs `B=1` no-MTP) |

---

### 5. Same-Machine Multimodal Shootouts & Deep-Optimization Gains

Sources: [`2026-12-14-a100-80gb-multimodal-opt.json`](benchmarks/results/2026-12-14-a100-80gb-multimodal-opt.json), [`2026-12-14-m5-pro-metal-multimodal-opt.json`](benchmarks/results/2026-12-14-m5-pro-metal-multimodal-opt.json), [`2026-12-13-m5-pro-metal.json`](benchmarks/results/2026-12-13-m5-pro-metal.json), and [`2026-12-13-a100-cuda.json`](benchmarks/results/2026-12-13-a100-cuda.json).

| Modality & Hardware Cohort | `tensa 0.1.0` (Optimized) | Same-Machine Baseline(s) / Prior | Notes |
| :--- | :--- | :--- | :--- |
| **ASR — Apple M5 Pro (`5.0 s` / `9.97 s` engine)** | **`48.4–50.5 ms` (`99–103× RT`)** BF16 Dual · **`43.2 ms` (`116×`)** Q4 Dual | Prior `tensa` BF16 Dual: `128.1 ms` (`39×`) · `whisper.cpp` Metal (`5.76 s`): `262.8 ms` (`21.9×`) | `2,116 tok/s` decoder (`3.65×`); `9.97 s` `filler_en.wav` in **`76.3 ms` (`130.7× RT`)** |
| **ASR — NVIDIA A100 (`5.12–5.76 s` WAV)** | **`125.3 ms` (`39.8× RT`)** eng (40GB) · **`291.8 ms`** HTTP / **`309.3 ms`** CLI (80GB) | `faster-whisper 1.2.1`: `158.1 ms` (`beam=1`), `218.9 ms` (`beam=5`); prior A100 CLI: `390.0 ms` | Single-encode dual-track verbatim + clean + filler diff (`-21%` CLI e2e) |
| **48 kHz TTS — Apple M5 Pro & A100 (`VoxCPM2-8bit`)** | M5 Pro: **`4.36–4.42× RT`** (`0.65 s` cold+1st) · A100: **`4.40× RT`** (80GB & 40GB) | M5 `mlx-audio 0.6.10`: `2.36–3.08× RT` (`2.00 s` load) · prior A100: `3.96× RT` | **`tensa` beats `mlx-audio` by 1.44×** (`2.15×` vs prior M5); `0.00 GiB` unload |
| **Voice Clone — M5 Pro & A100 (`IndexTTS-2.5`)** | M5 Pro: **`1.99 s` (`3.21× RT`)** · A100-80GB: **`1.40 s` (`3.65× RT`)** · 40GB: **`1.18 s` (`3.66×`)** | Prior M5: `7.01 s` (`0.91×`) · Prior A100-80GB: `5.19 s` (`1.06×`) | **`3.52×` on M5 Pro & `3.44×` on A100** — CFM DiT `5.21×`, BigVGANv2 `7.05×` |
| **48 kHz Music — M5 Pro & A100 (`ACE-Music-V1-Flash`)** | M5 Pro `10 s`: **`6.21 s` (`1.61× RT`)** · A100-80GB `15 s` / `30 s`: **`12.07 s` (`1.24×`)** / **`20.11 s` (`1.49× RT`)** | Prior M5 `10 s`: `25.00 s` (`0.40×`) · Prior A100 `15 s` / `30 s`: `49.02 s` / `79.56 s` (`0.31–0.38×`) | **`4.03×` on M5 Pro & `3.96–4.06×` on A100-80GB** — faster than realtime on both! |
| **Image→SVG — M5 Pro & A100 (`Unlimited-SVG`)** | M5 Pro: **`2.60 s` (Q8)** / **`2.18 s` (Q4)** · A100-80GB Q8: **`1.66 s`** (CLI e2e) | Prior M5 Q8: `8.14 s` · Prior A100-80GB Q8: `3.22 s` (exact same `364 B` output) | **`3.13–3.73×` on M5 Pro & `1.94×` on A100-80GB** — Vision Tower `6.46×`, Prefill `7.49×` |

**Shared `tensa-ops` CUDA Kernel Micro-Benchmarks (`cuda_bench`, A100-SXM4-40GB / A100-SXM4-80GB):**

| Kernel | Shape | A100-40GB R1 | A100-40GB Final | A100-80GB Final | Speedup | Key Optimization |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`bf16_gemm`** | `2048×4096×4096` | `30.47 TFLOPS` | **`147.10 TFLOPS`** | **`154.38 TFLOPS`** | **4.83–5.07×** | `128×128×32`, 3-stage `cp.async`, `ldmatrix.x4` double-buffer, L2 swizzle |
| **`qmm_4b` / `qmm_8b`** | `512×4096×4096` | `19.07` / `11.55` | **`60.55`** / **`50.97 TFLOPS`** | **`53.69`** / **`50.01 TFLOPS`** | **3.18–4.41×** | Vectorized nibble/byte dequant + 3-stage `cp.async` + Tensor Core MMA |
| **`qmv_8b`** | `1×4096×4096` | `357.9 GB/s` | **`978.9 GB/s`** | **`1,006.2 GB/s`** | **2.73–2.81×** | Parallel-across-groups `uint4+uint2` loads |
| **`f32_gemv` / `bf16_gemv`** | `1×1024×4096` / `1×4096×4096` | `803.1 GB/s` | **`1,712.6`** / **`1,598.5 GB/s`** | **`1,763.1`** / **`1,723.3 GB/s`** | **Sat. HBM+L2** | 128-bit `uint4` vectorized loads/stores |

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
tensa music --preset lofi-rain --duration 30 -o track.wav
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

### Multimodal Async Media Jobs & Runtime Lifecycle

```bash
# Submit an SVG vectorization job & stream SSE progress
JOB_ID=$(curl -sf -X POST -F "image=@icon.png" -F "max_tokens=1024" \
  http://127.0.0.1:8420/v1/svg/vectorize | jq -r '.id')
curl -N "http://127.0.0.1:8420/v1/jobs/${JOB_ID}/events"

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
│   ├── cuda/          # NVIDIA CUDA backend (cudarc driver API, NVRTC JIT, stream-ordered MemPool, GraphCache)
│   ├── ops/           # Shared BF16/FP32/Q8/Q4 operator library (Metal 4 NAX + CUDA SM80 cp.async/ldmatrix MMA)
│   ├── runtime/       # On-demand ModelManager (singleflight load, TTL/LRU eviction, leases, Jobs, Artifacts)
│   ├── server/        # Unified Axum HTTP/SSE server + OCP CapabilityPlugin & PluginRegistry
│   └── tensa/         # Unified facade crate & DefaultBackend selector (Metal on macOS, CUDA with --features cuda)
├── models/
│   ├── qwen4/         # Qwen4-35B-A3B LLM (GDN + QSA + HC + PLE + 256-expert MoE + Lightning MTP)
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
