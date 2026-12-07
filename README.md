<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/qwen4-rs/">Website</a> · <a href="https://github.com/tyrchen/qwen4-rs/releases">Releases</a>
</p>

# qwen4-rs

[![Release](https://img.shields.io/github/v/release/tyrchen/qwen4-rs?color=D97757&label=release)](https://github.com/tyrchen/qwen4-rs/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/qwen4-rs/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**A pure Rust, zero-Python local inference engine, HTTP/SSE server, unified CLI, and embedded Anthropic-style Web UI purpose-built for `Qwen4-35B-A3B` on Apple Silicon (Metal 4 NAX).**

`qwen4-rs` ships as a single native binary (`qwen4`) that automatically downloads `Qwen4-35B-A3B` weights from Hugging Face Hub on first run, serves full **OpenAI** + **Anthropic** APIs plus **zero-prefill 128K GPU state forking**, and bundles an **Anthropic-style React Web Chat UI** right inside the binary — reaching **100.1 tok/s** single-stream decode and **158.2 tok/s** concurrent batch throughput on a 64 GB Apple M5 Pro.

---

## Highlights

- **Single-Binary `qwen4` CLI with Automatic Hugging Face Downloads**: Run `qwen4 serve --open` and start chatting. Missing model weights (`oq4e-mtp`, `4bit`, `oq6e-mtp`, or any `org/repo`) and companion tokenizers are fetched automatically into standard `~/.cache/huggingface/hub` with HTTP `Range` resume, `Content-Range` & byte-count verification, atomic `.part` renames, and `HF_ENDPOINT` mirror support — reusing existing `hf` / `mlx-lm` / `oMLX` caches with 0 bytes re-downloaded.
- **Embedded Anthropic-Style Web Chat UI**: Warm editorial React 19 UI bundled directly into `qwen4` via `rust-embed` (warm cream light default + warm dark toggle, native Anthropic `/v1/messages` + OpenAI Chat + OpenAI Responses switching, collapsible `<think>` viewer, live TTFT / tok/s / cache-hit telemetry, JSON Schema editor, and one-click `/v1/state/fork` branching).
- **Purpose-Built for Qwen4-35B-A3B Hybrid Architecture**: Native Metal kernels (`gated_delta_step`, `ple_ngram_hash`, fused `qk_norm_rope`) for all 40 layers (30 Gated DeltaNet + 10 QSA + Layer 2 PLE N-gram + 256-expert Top-8 MoE) with M5+ **Metal 4 NAX** startup verification.
- **Lossless Lightning MTP Speculative Decoding**: Built-in 1-layer Multi-Token Prediction (`K=2` optimal on M5 Pro) delivers **92.2–100.1 tok/s** end-to-end HTTP/SSE with 72–74% acceptance rate and bit-exact target distribution.
- **Adaptive Continuous Batching**: Seamlessly switches between single-stream Lightning MTP (`B=1`, 92–100 tok/s) and heterogeneous continuous batching (`B=2..8`, up to **158.2 tok/s** total with zero-copy DeltaNet scatter), with `<20 ms` cooperative preemption for control-plane calls and automatic MTP recovery when concurrency drops back to 1.
- **Grammar-Aware Lightning MTP (`llguidance`)**: JSON Schema constrained decoding runs **with** Lightning MTP enabled (**66.4 tok/s**), including delayed grammar activation after `</think>` in reasoning mode (**63.9 tok/s**).
- **Zero-Prefill 128K GPU State Forking (`/v1/state/fork`)**: Snapshot the hybrid DeltaNet + QSA KV + PLE state once and branch new parallel agent trajectories in **14.9 ms** (**483.8 ms** warm TTFT vs 93.2 s full 128K prefill).
- **Drop-In OpenAI + Anthropic + Claude Code Compatibility**:
  - OpenAI: `/v1/chat/completions`, `/v1/responses` (`store=true`, `previous_response_id`), `/v1/completions`, `/v1/models`, `/v1/models/{id}`
  - Anthropic: `/v1/messages` (`thinking`, `redacted_thinking`, `signature_delta`, `output_config`, `stop_sequences`), `/v1/messages/count_tokens`
  - Virtual model aliases (`qwen4-instant`, `qwen4-35b-a3b`, `qwen4-reasoner`) sharing one resident weight copy.

---

## Performance Benchmarks

All `qwen4-rs` numbers below were measured **end-to-end over HTTP/SSE** on an **Apple M5 Pro (64 GB unified memory, macOS 26.2, Metal 4 NAX verified)** using `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`--wired-limit-gib 48`).

### 1. Comparison with Ollama, LM Studio, llama.cpp, and mlx-lm / oMLX

| Runtime / Tool | Stack & Backend | Single-Stream Decode (4-bit / oQ4e, Apple Silicon Pro-class) | Multi-Request Batching (`B=8`) | Lossless Lightning MTP | JSON Schema w/ Speculative Decode | 128K Hybrid State Fork (`/v1/state/fork`) | Native Anthropic `/v1/messages` + `thinking` | OpenAI `/v1/responses` | Zero-Python Single Binary + Embedded UI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-rs` (this project)** | Pure Rust + MLX 0.32.5 Metal 4 NAX + custom Qwen4 Metal kernels | **92.2–100.1 tok/s** *(measured on M5 Pro 64 GB w/ MTP `K=2`; 54.9 tok/s w/o MTP)* | **158.2 tok/s** *(heterogeneous `B=8`, 3.74× scaling post-M4)* | **Yes** (built-in `K=2`, 74% accept) | **Yes** (`llguidance` **66.4 tok/s**) | **Yes** (**14.9 ms** CoW fork, 484 ms warm TTFT) | **Yes** (native SSE + `thinking` + `count_tokens`) | **Yes** (`store` + `previous_response_id`) | **Yes** (`qwen4` binary + Anthropic-style Web UI) |
| **Ollama** | Go + llama.cpp / MLX runner | ~58–77 tok/s *(published M4/M5 Pro community ref.)* | Limited slot batching | Partial / backend-dependent | Grammar only (no MTP fusion) | No | Partial compatibility layer | No | Go binary (no embedded Chat UI) |
| **LM Studio** | Electron Desktop + llama.cpp / MLX | ~40–65 tok/s *(published 4-bit GGUF/MLX ref.)* | Single-user focus | Backend-dependent | GBNF / grammar only | No | Partial | Partial | Closed-source desktop app |
| **llama.cpp (`llama-server`)** | C++ + GGUF Metal | ~43–65 tok/s *(M-series Pro/Max 4-bit GGUF ref.)* | Static slots (no MTP switch) | Separate draft model | GBNF (no native MTP) | Slot save/restore (file-based) | Partial | No | C++ binary + basic UI |
| **`mlx-lm` / `oMLX`** | Python + MLX Metal | ~55–95+ tok/s *(depends on MTP & quant; Python event loop overhead)* | `oMLX` batching | `mlx-lm` / `oMLX` (varies by version) | Outlines / Python logits processors | Prefix cache only | `oMLX` partial | Partial | Requires Python + venv |

> **Transparency note**: `qwen4-rs` figures are directly measured on our Apple M5 Pro 64 GB host (full methodology and raw logs archived in this project). Reference ranges for Ollama, LM Studio, `llama.cpp`, and `mlx-lm` reflect published Apple Silicon Pro/Max-class community benchmarks for 4-bit Qwen4-35B-A3B / Qwen3.5-35B-A3B weights and vary with exact chip bandwidth, quantization format (GGUF `Q4_K_M` vs MLX `oQ4e-mtp`), and whether MTP speculative decoding is enabled.

### 2. End-to-End Scenarios (Apple M5 Pro 64 GB, HTTP/SSE)

| Scenario | Alias / Sampling | TTFT | Engine Decode | End-to-End SSE | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Cold first request (code)** | `qwen4-instant`, `temp=0.0` | **122.8 ms** | **100.1 tok/s** | **99.4 tok/s** | MTP accept rate 74.1%, 32.36 GB active GPU |
| **Stochastic coding (`top_p`)** | `qwen4-instant`, `temp=0.2, top_p=0.9` | **29.4 ms** | **92.2 tok/s** | **91.5 tok/s** | Sort-free 14-step GPU bisection `top_p` (+9.6% vs sort) |
| **Reasoning (`<think>`)** | `qwen4-reasoner`, `temp=0.6, top_p=0.95` | 112.5 ms | **77.5 tok/s** | **77.0 tok/s** | Full chain-of-thought prose, MTP accept 72.2% |
| **Multi-turn reasoning cache** | `qwen4-reasoner` Turn 1 → Turn 2 | 157.1 → **95.4 ms** | 54.5 tok/s | 54.5 tok/s | `223 / 247` tokens cached (**90.3% prefix hit**) |
| **State save & resume** | `save_state=true` → `state_id` | **57.3 ms** | **91.4 tok/s** | **91.4 tok/s** | Zero redundant system-prompt prefill |
| **JSON Schema + MTP** | `qwen4-reasoner` + `json_schema` | 154.3 ms | **66.4 tok/s** | **65.8 tok/s** | 100% valid schema via `llguidance` + MTP |
| **Think-then-JSON + MTP** | `enable_thinking=true` + `json_schema` | 138.8 ms | **63.9 tok/s** | **63.1 tok/s** | Free `<think>` followed by constrained JSON |

### 3. Long-Context Scaling (1K → 128K + 128K `/v1/state/fork`)

End-to-end HTTP/SSE with `qwen4-instant` (`temp=0.0`, Needle-in-a-Haystack placed in the middle of each document):

| Context Window | Prompt Tokens | Prefill Time | Prefill Throughput | Decode (Engine / SSE) | Active GPU RAM | Needle Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **1K** | 1,137 | 0.74 s | **1,534.1 tok/s** | **80.6 / 79.9 tok/s** | 32.92 GB | PASS |
| **8K** | 8,770 | 4.74 s | **1,851.3 tok/s** | **74.9 / 74.3 tok/s** | 33.44 GB | PASS |
| **32K** | 34,979 | 21.47 s | **1,629.0 tok/s** | 46.3–**83.0 tok/s** | 35.09 GB | PASS |
| **64K** | 69,875 | 44.66 s | **1,564.5 tok/s** | **52.7 / 51.9 tok/s** | 33.76 GB | PASS |
| **128K** | 122,243 | 93.18 s | **1,311.8 tok/s** | **71.6 / 71.6 tok/s** | 34.89 GB | PASS |
| **128K `/v1/state/fork`** | 122,199 base + turn | **fork 14.9 ms** | **warm TTFT 483.8 ms** | **73.0 tok/s** *(cold-host)* / 31.4 *(heat-soaked)* | 37.77 GB | PASS |

### 4. Adaptive Continuous Batching (`B = 1..8`, Heterogeneous Prompts)

8 completely unrelated prompts running concurrently (MTP disabled in batch mode; automatically switches back to 92–100 tok/s MTP when concurrency drops to 1):

| Concurrent Batch `B` | Step Latency | Per-Request Speed | Aggregate Throughput | Speedup vs `B=1` | Active GPU RAM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 18.21 ms | 54.9 tok/s | 54.9 tok/s | 1.00× | 31.57 GB |
| **2** | 21.96 ms | 45.5 tok/s | **91.1 tok/s** | 1.66× | 31.64 GB |
| **4** | 28.70 ms | 34.8 tok/s | **139.4 tok/s** | 2.54× | 31.79 GB |
| **6** | 41.93 ms | 23.9 tok/s | **143.1 tok/s** | 2.61× | 31.94 GB |
| **8** | 50.58 ms | 19.8 tok/s | **158.2 tok/s** | **2.88×** *(3.74× post-M4 zero-copy)* | 32.09 GB |

### 5. Quantization Kernel Study on Apple M5 Pro NAX (`make m4-mxfp4`)

| Quantization | Heavy-Tail Cosine Sim | Dense QSA `B=1` (us) | 256-Expert MoE `gather_qmm` `B=1` (us) | MoE Prefill `S=512` (TFLOP/s) | Bytes / Param |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `affine_4b_g64` *(MoE in `oQ4e-mtp`)* | 0.990898 | **27.4** | **55.3** | **6.21** | 0.562 |
| `mxfp4_g32` | 0.986346 | 27.6 | 57.3 | 6.05 | **0.531** |
| `affine_6b_g64` *(Dense/Embed in `oQ4e-mtp`)* | 0.999419 | 36.9 | 75.2 | 4.87 | 0.812 |
| `mxfp8_g32` | **0.999644** | 57.5 | 111.6 | 4.53 | 1.031 |

This confirms why `oQ4e-mtp` (4-bit `g64` routed MoE + 6-bit `g64` dense/embeddings + 1-layer MTP) is the Pareto-optimal default preset on 64 GB Apple M5 Pro.

---

## Quick Start

### Option A: Download Prebuilt Binary (Apple Silicon, macOS 26.2+)

Download the latest release tarball from [GitHub Releases](https://github.com/tyrchen/qwen4-rs/releases):

```bash
# 1. Extract the release bundle (contains `qwen4` + colocated Metal 4 NAX `mlx.metallib`)
tar -xzf qwen4-v0.1.0-aarch64-apple-darwin.tar.gz
cd qwen4-v0.1.0-aarch64-apple-darwin

# 2. Verify Apple Silicon hardware, Metal 4 NAX kernels, and embedded Web UI
./qwen4 doctor

# 3. Start server + Anthropic-style Web UI (auto-downloads `oq4e-mtp` on first run)
./qwen4 serve --open
```

> Keep `mlx.metallib` in the same directory as `qwen4` (or install both to the same prefix, e.g. `~/.local/bin/`).

### Option B: Build from Source

Prerequisites: Apple Silicon Mac (recommended 48–64 GB unified memory, macOS 26.2+ for M5 Metal 4 NAX), Rust toolchain (`rustup`), CMake, and `pnpm` (for building the embedded Web UI).

```bash
git clone https://github.com/tyrchen/qwen4-rs.git
cd qwen4-rs

# 1. Fetch & patch MLX 0.32.5 (enables M5 Metal 4 NAX + sorted gather_qmm)
make setup-mlx-0325

# 2. Install frontend dependencies and install `qwen4` (with embedded Web UI) to ~/.cargo/bin
make web-install
make install

# 3. Launch server + browser UI (automatically pulls missing weights from Hugging Face)
qwen4 serve --open
```

---

## CLI Reference

```bash
# Auto-download default preset (`oq4e-mtp`) if missing, start API + embedded Web UI, and open browser
qwen4 serve --open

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
│   ├── cli/          # Unified `qwen4` binary (serve, pull, models, chat, doctor, HF hub, rust-embed UI)
│   ├── server/       # Reusable Axum HTTP/SSE server runtime (OpenAI + Anthropic + /v1/state + SIGHUP)
│   └── web/          # Anthropic-style React 19 + Vite + Tailwind CSS v4 local studio UI
├── crates/
│   ├── core/         # Config, typed errors, sampling params, virtual model aliases, validation
│   ├── mlx-bridge/   # Apple Silicon hardware probe, Metal 4 NAX metallib audit, RAII Metal claim
│   ├── kernels/      # Custom Metal kernels: gated_delta_step, ple_ngram_hash, fused qk_norm_rope
│   ├── loader/       # SafeTensors sharded weight loader & affine/MXFP quantization specs
│   ├── tokenizer/    # HF tokenizer, Qwen4 MiniJinja chat template, llguidance grammar factory
│   └── model/        # 40-layer Qwen4-35B-A3B, Lightning MTP, adaptive continuous batcher, StatePool
└── patches/          # MLX 0.32.5 Metal 4 NAX patch for mlx-rs
```

---

## License

MIT License — see [LICENSE.md](LICENSE.md).

Copyright © 2025–2026 Tyr Chen
