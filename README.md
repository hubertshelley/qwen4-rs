<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/qwen4-rs/">Website</a> · <a href="https://github.com/tyrchen/qwen4-rs/releases">Releases</a>
</p>

# qwen4-rs

[![Release](https://img.shields.io/github/v/release/tyrchen/qwen4-rs?color=D97757&label=release)](https://github.com/tyrchen/qwen4-rs/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/qwen4-rs/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**A pure Rust, Zero-MLX, zero-Python local inference engine, HTTP/SSE server, unified CLI, and embedded Anthropic-style Web UI purpose-built for `Qwen4-35B-A3B` on Apple Silicon (Native Metal 4 AOT).**

`qwen4-rs` ships as a **single ~8.6 MB self-contained release archive** (`qwen4` binary with an embedded **522 KB AOT Metal 4 shader library**, linking Apple system frameworks only — **zero MLX, zero `mlx.metallib`, zero Python**). It automatically downloads `Qwen4-35B-A3B` weights from Hugging Face Hub on first run, boots in **7.0 s**, prefills up to **67K+ tokens at `1,058–1,135 tok/s`** (via M5 NAX sorted-grouped MoE + GQA-8 shared-KV QSA), supports zero-disk-modification load-time pruning (`--vocab-filter zh-en`, `--lm-head-bits 4`, `--ple-bits 3`, `--ple-resident false` — cutting wired RAM by **38.8%** to **19.6 GiB** and `lm_head` bandwidth by **49%**), serves full **OpenAI** + **Anthropic** APIs plus **GPU hybrid state forking**, and bundles an **Anthropic-style React Web Chat UI** right inside the binary — reaching **132.2 tok/s** end-to-end HTTP/SSE decode (**122.2 tok/s** Anthropic `<think>`, **117.8 tok/s** stochastic `top_p`, **119.9 tok/s** at **67.4K context**) on a 64 GB Apple M5 Pro.

---

## Highlights

- **Zero-MLX Native Apple Metal 4 Engine (`521 KB` Embedded AOT Metallib)**: Custom Metal 4.0 compute shaders (`qmv_affine.metal` with M5 NAX `mpp::tensor_ops::matmul2d` + Metal 3.2 portable fallback, mega-fused `hc_ops.metal`, M5 NAX sorted-grouped MoE prefill in `moe_ops.metal` — **7.97× faster** 40L MoE prefill, 4-kernel `gdn_ops.metal`, GQA-8 shared-KV prefill + Flash-Decoding `qsa_ops.metal`, 16-block register-resident `qsa_indexer.metal`, `ple_and_sample.metal`, `sampler.metal`) execute all 40 layers in a single `MTLCommandBuffer` (`~265 µs` CPU encode/cycle) with `MTLResidencySet` weight wiring and direct-`pread` parallel loading (**5.1–5.7 s** cold 35B load).
- **Safe Load-Time Pruning & Memory Governance (`clade:DES-399`, `clade:RES-166`)**: Zero-disk-modification CLI switches: `--vocab-filter zh-en` prunes ~65K non-EN/ZH output rows (`248K -> 183K`) on GPU while preserving original token IDs for the 12.23 GiB PLE n-gram hash table; `--lm-head-bits 4` halves per-token `lm_head` bandwidth (`394 -> 201 MiB`, **+10–16.7% decode** & higher Chinese MTP acceptance); `--ple-resident false` releases **12.16 GiB** wired GPU lock (`32.1 -> 19.6 GiB`); `--ple-bits 3` streams PLE to 3-bit `g64` (**-3.58 GiB RAM**, **`7.14 s`** cold load).
- **Single-CommandBuffer Lossless Lightning MTP + 6-gram Prompt Lookup**: Built-in 1-layer native-precision Multi-Token Prediction (`K=2` optimal on M5 Pro) + 3-bit `151,680` shortlist `draft_lm_head` + `~0.35 ms` GPU partial rollback delivers **116.0–132.2 tok/s** (`--dense-bits 4`) and **96.6–111.7 tok/s** (`native`) with exact greedy parity and lossless Leviathan stochastic verification.
- **Standalone 8.6 MB Distribution (`qwen4` CLI + Auto HF Downloads)**: No `mlx.metallib` (was 215 MB), no C++ runtime, no Python. Run `qwen4 serve --open` and start chatting; missing weights (`oq4e-mtp`, `4bit`, `oq6e-mtp`, or any `org/repo`) and companion tokenizers are fetched automatically into standard `~/.cache/huggingface/hub` with HTTP `Range` resume, integrity verification, and `HF_ENDPOINT` mirror support.
- **Embedded Anthropic-Style Web Chat UI + Local SQLite Persistence**: Warm editorial React 19 UI bundled directly into `qwen4` via `rust-embed` (warm cream light default + warm dark toggle, native Anthropic `/v1/messages` + OpenAI Chat + OpenAI Responses switching, collapsible `<think>` viewer, Claude Artifacts HTML/React/Mermaid preview + sandboxed Python/Rust runner, up to 128K output with seamless auto-continue, live TTFT / tok/s / cache-hit telemetry, JSON Schema editor, and one-click `/v1/state/fork` branching).
- **GPU Grammar-Constrained Decoding (`llguidance`)**: Native GPU bitmask application (`logits_bf16_to_f32_mask_native`) achieves **81.6 tok/s** end-to-end HTTP/SSE on strict JSON Schema with delayed activation after `</think>` in reasoning mode.
- **Sub-10 ms GPU Hybrid State Forking (`/v1/state/fork`)**: Snapshot the complete DeltaNet + QSA KV + PLE + MTP GPU state once and branch parallel agent trajectories via lossless `ushort4` GPU slicing in **6.51 ms** with dynamic KV capacity growth up to 128K and O(1) QSA sparse indexing (`kv_len > 2048`).
- **Drop-In OpenAI + Anthropic + Claude Code Compatibility**:
  - OpenAI: `/v1/chat/completions`, `/v1/responses` (`store=true`, `previous_response_id`), `/v1/completions`, `/v1/models`, `/v1/models/{id}`
  - Anthropic: `/v1/messages` (`thinking`, `redacted_thinking`, `signature_delta`, `output_config`, `stop_sequences`), `/v1/messages/count_tokens`
  - Virtual model aliases (`qwen4-instant`, `qwen4-35b-a3b`, `qwen4-reasoner`) sharing one resident weight copy.

---

## Performance Benchmarks

All `qwen4-rs` numbers below were measured on an **Apple M5 Pro (64 GB unified memory, 307 GB/s LPDDR5X, macOS 27.0.1, Native Metal 4 AOT)** using `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`clade:RES-164`, `clade:RES-165`, `clade:RES-166`).

### 1. Native Metal 4 vs Prior MLX & Mainstream Apple Silicon Runtimes

| Runtime / Tool | Stack & Backend | Single-Stream Decode (4-bit / oQ4e, Apple Silicon Pro-class) | Cold 35B Load | Lossless Lightning MTP | JSON Schema (`llguidance`) | GPU Hybrid State Fork (`/v1/state/fork`) | Native Anthropic `/v1/messages` + `thinking` | Release Size & External Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-rs` (Native Metal 4)** | **Pure Rust + Native Metal 4 AOT (Zero-MLX, `#![forbid(unsafe_code)]` model)** | **117.8–132.2 tok/s** *(HTTP/SSE `--dense-bits 4`; **96.6–111.7 tok/s** `native`; **89.5 tok/s** w/o MTP)* | **5.1–5.7 s** *(7.0 s to `/health`)* | **Yes** (single-CB `K=2` + Prompt Lookup) | **Yes** (**81.6 tok/s** GPU bitmask) | **Yes** (**6.51 ms** 2-way GPU fork) | **Yes** (**122.2 tok/s** SSE + `<think>`) | **8.6 MB** single binary (466 KB embedded metallib) |
| `qwen4-rs` *(prior MLX 0.32.5)* | Pure Rust + MLX Metal 4 NAX | 92.2–100.1 tok/s *(79.2 tok/s w/o MTP `4b`)* | ~14–16 s | Yes (`K=2`) | Yes (65.8 tok/s) | Yes (14.9 ms) | Yes (77.0 tok/s) | ~55 MB + 215 MB `mlx.metallib` |
| **Ollama** | Go + llama.cpp / MLX runner | ~58–77 tok/s *(published M4/M5 Pro community ref.)* | ~10–15 s | Partial / backend-dependent | Grammar only | No | Partial compatibility layer | Go binary (no embedded Chat UI) |
| **LM Studio** | Electron Desktop + llama.cpp / MLX | ~40–65 tok/s *(published 4-bit GGUF/MLX ref.)* | ~10–20 s | Backend-dependent | GBNF / grammar only | No | Partial | Closed-source desktop app |
| **llama.cpp (`llama-server`)** | C++ + GGUF Metal | ~43–65 tok/s *(M-series Pro/Max 4-bit GGUF ref.)* | ~8–15 s | Separate draft model | GBNF | File-based slot save | Partial | C++ binary + basic UI |
| **`mlx-lm` / `oMLX`** | Python + MLX Metal | ~55–95+ tok/s *(depends on MTP & quant; Python overhead)* | ~12–18 s | `mlx-lm` / `oMLX` | Outlines / Python logits | Prefix cache only | `oMLX` partial | Requires Python + venv + 215 MB `mlx.metallib` |

> **Transparency note**: All `qwen4-rs` figures are directly measured on our Apple M5 Pro 64 GB host (full methodology and raw logs archived in `clade:RES-164`). Reference ranges for Ollama, LM Studio, `llama.cpp`, and `mlx-lm` reflect published Apple Silicon Pro/Max-class community benchmarks for 4-bit Qwen4-35B-A3B / Qwen3.5-35B-A3B weights and vary with exact chip bandwidth and quantization format.

### 2. End-to-End Standalone `qwen4 serve` HTTP/SSE Benchmarks (`--dense-bits 4`, Apple M5 Pro 64 GB)

| Scenario | Protocol / Endpoint | TTFT | End-to-End SSE | Prior MLX SSE | Speedup vs MLX | Verification |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Cold server startup** | `GET /health` | **7.00 s** | — | ~20+ s | **~3× faster** | 35B `pread` load + GPU requant + warmup |
| **Greedy coding (256t)** | `POST /v1/chat/completions` | 220.2 ms | **132.2 tok/s** | 99.4 tok/s | **+33.0%** | `qwen4-instant`, `temp=0.0`, `K=2` |
| **Stochastic coding (256t)** | `POST /v1/chat/completions` | **35.1 ms** *(prefix hit)* | **117.8 tok/s** | 91.5 tok/s | **+28.7%** | `temp=0.6, top_p=0.95`, Leviathan MTP |
| **Anthropic reasoning (`<think>`)** | `POST /v1/messages` | 190.7 ms | **122.2 tok/s** | 77.0 tok/s | **+58.7%** | `qwen4-reasoner`, native `thinking` blocks |
| **JSON Schema (`llguidance`)** | `POST /v1/chat/completions` | 211.7 ms | **81.6 tok/s** | 65.8 tok/s | **+24.0%** | 100% strict schema valid |
| **GPU State Fork & Continuation** | `POST /v1/state/fork` | **6.51 ms** *(2 branches)* | **288.2 ms** *(20t reply)* | 14.9 ms | **2.3× faster** | 100% exact recall (`cached_tokens=45`) |

### 3. Precision & Workload Shootout (`m3_mtp_shootout`, `K=2`, Apple M5 Pro 64 GB)

| Mode & Precision | Cold Load | Base `S=1` Decode | LRU 256t Greedy (`K=2`) | Refactor 384t Greedy (`K=2`) | LRU 256t Stoch (`t=0.6, p=0.95`) | LongCtx 6.4K QSA-Sparse (`K=2`) | Host Encode / Cycle |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Native Metal 4 (`native`)** | **5.10 s** | **73.4 tok/s** *(MLX 63.6, +15.4%)* | **96.6 tok/s** *(MLX 88.0, +9.8%)* | **111.7 tok/s** | **89.4 tok/s** *(MLX 84.6, +5.7%)* | **104.1 tok/s** (PASS) | **269 µs** |
| **Native Metal 4 (`--dense-bits 6`)** | **5.70 s** | **78.6 tok/s** *(+11.5%)* | **109.0 tok/s** | **119.1 tok/s** | **111.1 tok/s** | **104.6 tok/s** (PASS) | **259 µs** |
| **Native Metal 4 (`--dense-bits 4`)** | **5.22 s** | **89.5 tok/s** *(MLX 79.2, +13.0%)* | **116.0 tok/s** *(MLX 102.4, +13.3%)* | **130.9 tok/s** *(MLX 111.9, +17.0%)* | **120.2 tok/s** *(MLX 97.2, +23.7%)* | **123.3 tok/s** (PASS) | **265 µs** |

> Pass `--dense-bits 6` (near-lossless) or `--dense-bits 4` (max speed) to `qwen4 serve` to compress 8-bit dense projections on GPU at load time while keeping routed 4-bit MoE, 6-bit `lm_head`, and the 1-layer MTP draft head at full native precision.

### 4. Ultra-Long Context Prefill & Sparse QSA Decode (`v0.3.0`, `clade:RES-165`, Apple M5 Pro 64 GB)

| Context Length & Precision | `v0.2.0` Prefill TTFT | `v0.3.0` Prefill TTFT (Speed) | Prefill Speedup | `v0.3.0` Decode (`K=2`) | Needle Recall (`TITAN-M5-4096`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **6,420 tokens (`--dense-bits 6`)** | `14.45 s` (`444 tok/s`) | **`5.77 s` (`1,114 tok/s`)** | **2.51×** | **`109.4 tok/s`** | **100% PASS** |
| **6,420 tokens (`--dense-bits 4`)** | `14.45 s` (`444 tok/s`) | **`5.66 s` (`1,135 tok/s`)** | **2.55×** | **`124.0 tok/s`** | **100% PASS** |
| **67,390 tokens (`--dense-bits 6`)** | `~177.5 s` (`380 tok/s`) | **`67.88 s` (`993 tok/s`)** | **2.62×** | **`90.7 tok/s`** | **100% PASS** |
| **67,390 tokens (`--dense-bits 4`)** | `~177.5 s` (`380 tok/s`) | **`63.68 s` (`1,058 tok/s`)** | **2.79×** | **`119.9 tok/s`** | **100% PASS** |

> 40-layer 256-expert MoE prefill (`S=512`) drops from **`1,167 ms` -> `146 ms` (7.97× faster)** via M5 NAX `TM=32, BN=64, BK=64` grouped kernels, and 10-layer QSA Sparse prefill drops from **`124 ms` -> `86 ms` (1.44×)** via GQA-8 shared-KV SRAM tiling.

### 5. Load-Time Safe Model Pruning & Memory Governance (`v0.4.0`, `clade:DES-399`, `clade:RES-166`)

| Mode (`--dense-bits 4, K=2`) | Active Vocab | `lm_head` | PLE RAM | Wired RAM | Cold Load | LRU 256t | ZH-Rust 256t (Accept) | LongCtx 6.4K | Needle |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Baseline (`all, 6b, 4b, res=true`)** | `248,320` | `394 MiB` | `12,207 MiB` | `32,084 MiB` | `12.49 s` | `102.3 tok/s` | `95.0 tok/s` (`53.0%`) | `107.0 tok/s` | **PASS** |
| **`--vocab-filter zh-en`** *(100% lossless EN/ZH)* | **`183,075`** | **`290 MiB`** | `12,207 MiB` | `31,927 MiB` | `10.42 s` | `100.6 tok/s` | **`98.1 tok/s`** (`53.0%`) | **`112.0 tok/s`** | **PASS** |
| **`+ --lm-head-bits 4`** *(halves `lm_head`)* | **`183,075`** | **`201 MiB`** | `12,207 MiB` | `31,837 MiB` | `9.71 s` | `103.8 tok/s` | **`99.6 tok/s`** (`53.3%`) | **`120.9 tok/s`** | **PASS** |
| **`+ --ple-resident false`** *(-12.2 GiB wired)* | **`183,075`** | **`201 MiB`** | `12,207 MiB` | **`19,630 MiB`** | **`8.48 s`** | `104.8 tok/s` | **`103.5 tok/s`** (`58.1%`) | **`121.1 tok/s`** | **PASS** |
| **Full Compact (`+ --ple-bits 3`)** *(-3.6 GiB RAM)* | **`183,075`** | **`201 MiB`** | **`8,545 MiB`** | **`19,630 MiB`** | **`7.14 s`** | **`119.4 tok/s`** | **`105.5 tok/s`** (`60.2%`) | **`117.7 tok/s`** | **PASS** |

> Recommended one-flag profiles: `qwen4 serve --open --profile balanced` (near-lossless daily driver, ~20 GiB wired), `--profile fast` (max speed, 19.6 GiB wired, -49% `lm_head`), or `--profile compact` (36 GB Macs, -3.58 GiB RAM, 7.14 s cold load). Individual flags override any profile setting (e.g., `--profile fast --vocab-filter all`).

---

## Quick Start

### Option A: Download Prebuilt Binary (Apple Silicon, Single 8.6 MB Archive)

Download the latest self-contained release tarball from [GitHub Releases](https://github.com/tyrchen/qwen4-rs/releases):

```bash
# 1. Extract the single standalone `qwen4` binary (Zero-MLX, embedded 522 KB Metal 4 metallib + Web UI)
tar -xzf qwen4-v0.4.1-aarch64-apple-darwin.tar.gz
cd qwen4-v0.4.1-aarch64-apple-darwin

# 2. Verify Apple Silicon hardware, Native Metal 4 AOT engine, and embedded Web UI
./qwen4 doctor

# 3. Start server + Anthropic-style Web UI (pick profile: balanced | fast | compact | native)
./qwen4 serve --profile fast --open
```

> Completely self-contained: copy `./qwen4` anywhere on your `PATH` (e.g. `~/.local/bin/qwen4`). Zero external `.metallib` or dylib files required.

### Option B: Build from Source

Prerequisites: Apple Silicon Mac (recommended 48–64 GB unified memory, Xcode CLI tools for `xcrun metal`), Rust toolchain (`rustup`), and `pnpm` (for building the embedded Web UI). No CMake or MLX checkout required!

```bash
git clone https://github.com/tyrchen/qwen4-rs.git
cd qwen4-rs

# 1. Build embedded React Web UI & install standalone `qwen4` to ~/.cargo/bin
make web-install
make install

# 2. Launch server + browser UI (automatically pulls missing weights from Hugging Face)
qwen4 serve --dense-bits 4 --open
```

---

## CLI Reference

```bash
# Auto-download default preset (`oq4e-mtp`) if missing, start API + embedded Web UI, and open browser
qwen4 serve --open --profile balanced   # near-lossless daily driver (~20 GiB wired)
qwen4 serve --open --profile fast       # max speed EN+ZH (-49% lm_head, 19.6 GiB wired)
qwen4 serve --open --profile compact    # 36 GB Macs (-3.58 GiB RAM, 7.1 s cold load)
qwen4 serve --open --profile fast --vocab-filter all   # override any single flag

# Use a Hugging Face mirror (e.g., China mainland) or private token
HF_ENDPOINT=https://hf-mirror.com qwen4 serve --open
HF_TOKEN=hf_xxx qwen4 pull mlx-community/Qwen4-35B-A3B-oQ4e-mtp

# Choose a built-in preset (`oq4e-mtp`, `4bit`, `oq6e-mtp`) or local directory
qwen4 serve --model 4bit --listen 127.0.0.1:8080
qwen4 serve --model /path/to/local/weights --offline

# Inspect presets, disk usage in ~/.cache/huggingface/hub, and virtual aliases
qwen4 models

# Check chip, unified memory, Metal 4 NAX metallib, and embedded Web UI status
qwen4 doctor

# One-shot or interactive terminal chat streaming from a running `qwen4 serve`
qwen4 chat --model qwen4-instant "Explain Rust's borrow checker in two sentences."
qwen4 chat --model qwen4-reasoner   # interactive REPL (/model, /clear, /exit)
```

---

## API Examples

### Anthropic Messages API (Claude Code / Anthropic SDK Compatible)

```bash
curl -N http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-reasoner",
    "max_tokens": 512,
    "stream": true,
    "thinking": { "type": "enabled", "budget_tokens": 2048 },
    "messages": [
      { "role": "user", "content": "Prove why sqrt(2) is irrational." }
    ]
  }'
```

Point **Claude Code** directly at your local `qwen4-rs` instance:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_AUTH_TOKEN=local \
claude --model qwen4-35b-a3b
```

### OpenAI Chat Completions & Responses API

```bash
# OpenAI Chat Completions
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-instant",
    "messages": [{ "role": "user", "content": "Write a quicksort in Rust." }],
    "temperature": 0.2
  }'

# OpenAI Responses API (stateful chaining via previous_response_id)
curl http://127.0.0.1:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "store": true,
    "input": "Remember my favorite mountain is Mount Fuji."
  }'
```

### Zero-Prefill GPU State Forking (`/v1/state/fork`)

```bash
# 1. Save hybrid DeltaNet + QSA KV + PLE state after prefilling a huge document
STATE_ID=$(curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","save_state":true,"max_tokens":1,"messages":[{"role":"user","content":"<128K document>..."}]}' \
  | jq -r '.state_id')

# 2. Fork into parallel branches in ~15 ms (zero re-prefill!)
FORK_ID=$(curl -s -X POST http://127.0.0.1:8080/v1/state/fork \
  -H "Content-Type: application/json" \
  -d "{\"state_id\":\"$STATE_ID\"}" | jq -r '.state_id')

# 3. Continue generation directly from the forked GPU state
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"qwen4-instant\",\"state_id\":\"$FORK_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Summarize section 3.\"}]}"
```

---

## Architecture

```text
qwen4-rs/
├── apps/
│   ├── cli/            # Standalone Zero-MLX `qwen4` binary (serve, pull, models, chat, doctor, HF hub, rust-embed UI)
│   ├── server/         # Zero-MLX Axum HTTP/SSE server runtime (OpenAI + Anthropic + /v1/state + SQLite + sandbox)
│   └── web/            # Anthropic-style React 19 + Vite + Tailwind CSS v4 studio UI (Artifacts preview + 128K auto-continue)
├── crates/
│   ├── backend/        # GPU backend traits (Backend/DeviceBuffer/CommandList/KernelEncoder), shared Qwen4Kernels launchers, kernel param ABI, scratch arena, quantized weights, direct-pread loader
│   ├── metal-runtime/  # Apple Metal 4 backend (embedded AOT metallib, MTLResidencySet, QMV/NAX/MoE/GDN/QSA/PLE/Sampler kernels)
│   ├── backend-cuda/   # NVIDIA CUDA backend (cudarc driver API, NVRTC-compiled CUDA C++ ports of every kernel, managed-memory buffers)
│   ├── conformance/    # Backend-generic GPU conformance suite (every kernel vs the CPU oracle), run by each backend's integration tests
│   ├── engine/         # #![forbid(unsafe_code)] backend-generic 40-layer Qwen4-35B-A3B engine, single-command-list Lightning MTP, QSA sparse indexer, GPU cache cloning
│   ├── reference/      # Backend-agnostic pure Rust CPU oracle (MLX-compatible affine quantization, matmul, softmax, top-k, RMSNorm) for GPU kernel parity tests
│   ├── core/           # Config, typed errors, sampling params, DenseBits, virtual model aliases, validation
│   └── tokenizer/      # HF tokenizer, Qwen4 MiniJinja chat template, llguidance grammar factory
```

### NVIDIA CUDA backend

The engine is generic over `qwen4_rs_backend::Backend`; `qwen4_rs_engine::DefaultBackend` is Metal on macOS and CUDA everywhere else, so `qwen4`, `qwen4-rs-server`, and the examples build unchanged on Linux. The CUDA backend loads the driver and NVRTC libraries at runtime (no toolkit needed to build), compiles the embedded kernels for the device's compute capability on first use (~0.3 s), and keeps weights in managed memory prefetched to the GPU. It needs a Pascal-or-newer GPU on Linux with enough device memory for the checkpoint (≈33 GB native; A100 40 GB or larger).

Measured on an NVIDIA A100-SXM4-40GB (`native` dense bits, same checkpoint):

| Metric | CUDA (A100 40 GB) | Metal (M5 Pro) |
| --- | --- | --- |
| Greedy decode (256 tok) | 195.4 tok/s *(200.1 tok/s @ 64t)* | 75.1 tok/s |
| MTP `K=2` greedy (LRU 256t / Refactor 384t) | 236.9 / 247.1 tok/s *(251.8 tok/s ZH-Rust)* | 105.5 / 114.6 tok/s |
| TTFT (41-token prompt) | 273 ms | 86 ms |
| Teacher-forced top-1 agreement with the Metal golden decode | ≥ 0.95 (PASS; own fixture exact) | 96 / 96 |

Decode replays each recurring step as a cached concurrent CUDA Graph DAG (`QWEN4_CUDA_GRAPHS=0` disables it) over fused, occupancy-tuned kernels: zero-SMEM register-direct `hc_inject_norm_down` (`NR = 3`, pre-SiLU) paired with barrier-free `hc_up_post_mix_presilu`, multi-block fused `moe_router_topk` overlapped with `moe_shared_fused`, fused `moe_down_shared_combine`, multi-block `gpu_argmax_bf16`, split-K matrix-vector products for `M = 1..4` (keeping MTP verification bit-identical to single-token decode), 64-register launch bounds on `qmv_affine`, pooled zero-allocation batch recording, and host-preferred managed memory for per-step CPU buffers. `make cuda-bench-kernels` times the decode kernels in isolation.

`make cuda-test` runs the 14-check conformance suite and `make cuda-golden-check` the real-checkpoint regression on a colt-managed GPU (`CUDA_SESSION`).

---

## License

MIT License — see [LICENSE.md](LICENSE.md).

Copyright © 2025–2026 Tyr Chen
