# Changelog

All notable changes to `qwen4-rs` are documented in this file.

## [0.3.0] - 2026-12-07

### Added
- **Apple M5 NAX Expert-Grouped Sorted MoE Prefill (`crates/metal-runtime/shaders/moe_ops.metal`, `clade:RES-165`)**:
  - `moe_bucket_sort_native` (single-threadgroup GPU counting sort across 256 experts, `< 5 µs`), `moe_grouped_gate_up_swiglu_4b`, `moe_grouped_down_4b` (`TM=32, BN=64, BK=64` hardware M5 NAX `mpp::tensor_ops::matmul2d<16, 32, 16>`, coalesced 32-byte weight loads matching exact group size `G=64`, `13.8 KiB` SRAM for 2 TGs/core, fused in-register SwiGLU, portable Metal 3.2 `#else` fallback), and vectorized `bfloat4` `moe_combine_shared_native`.
  - Cuts 40-layer 256-expert MoE prefill at `S=512` from **`1,013–1,167 ms` -> `141–146 ms` (`7.19–7.97x` speedup)**; `S=256` from **`528–577 ms` -> `128–131 ms` (`4.11–4.41x`)**.
  - Raised `PREFILL_CHUNK` from `256` to `512` and kept `logits`/`logits_f32` sized to `logits_rows = 1` when `max_s > 8` (saving 253 MiB Private GPU RAM and fixing `llguidance`/penalties on prompts > 8 tokens).
- **Prefill GQA-8 Shared-KV Dense & Sparse QSA Attention (`crates/metal-runtime/shaders/qsa_ops.metal`)**:
  - `qsa_dense_sdpa_prefill_gqa8_native` and `qsa_indexed_sdpa_prefill_gqa8_native` (`S >= 8`): 8 query heads per KV group cooperatively cache 8 K/V vectors once into `8 KiB` SRAM -> 8x DRAM traffic reduction, accelerating 10-layer QSA Sparse prefill (`kv=6656`) from **`124 ms` -> `86 ms` (`1.44x`)**.
- **16-Block Register-Resident QSA Sparse Indexer (`crates/metal-runtime/shaders/qsa_indexer.metal`)**:
  - Caches all 4 indexer query heads once into 16 FP32 registers and sweeps `16` consecutive `block_keys` per simdgroup (16x fewer `q_idx` reads and threadgroups at 64K–128K contexts).

### Performance (`Qwen4-35B-A3B-oQ4e-mtp`, Apple M5 Pro 64 GB, `clade:RES-165`)
- **6,420-token Prefill TTFT**: dropped from **`14.45 s` (`444 tok/s`)** -> **`5.66 s` (`1,135 tok/s`, `--dense-bits 4`, 2.55x faster)** / **`5.77 s` (`1,114 tok/s`, `--dense-bits 6`, 2.51x faster)** with 100% needle recall.
- **67,390-token Ultra-Long Context Prefill TTFT**: dropped from **`~177.5 s` (`380 tok/s`)** -> **`63.68 s` (`1,058 tok/s`, `--dense-bits 4`, 2.79x faster)** / **`67.88 s` (`993 tok/s`, `--dense-bits 6`, 2.62x faster)** — saving **> 106–113 seconds** per 67K prompt.
- **67,390-token Sparse QSA Decode (`K=2`)**: sustains **`119.9 tok/s`** (`--dense-bits 4`, flat O(1) scaling vs `124.0 tok/s` at 6.4K) with 100% verbatim needle-in-a-haystack recall at token position #10 out of 67,390.

## [0.2.0] - 2026-12-07

### Added
- **Zero-MLX Native Apple Metal 4 AOT Engine (`clade:DES-398` M0–M4, `clade:RES-164`)**:
  - `crates/metal-runtime`: 466 KB embedded AOT Metal 4.0 compute shader library (with automatic Metal 3.2 portable fallback), direct-`pread` parallel SafeTensors loader (**5.1–5.7 s** cold 35B load), `MTLResidencySet` weight wiring, single-encoder `CommandBatch`, 3/4/6/8-bit QMV/QMM + Apple M5 NAX GEMM, on-GPU requantization, mega-fused `S=1` Hyper-Connections & MoE kernels, 4-kernel Gated DeltaNet, single-pass 8-simdgroup/head Flash-Decoding QSA dense/sparse attention, Layer-1 PLE n-gram lookup, and GPU Top-P / Leviathan samplers.
  - `crates/model-metal` (`#![forbid(unsafe_code)]`): complete 40-layer `Qwen4-35B-A3B` inference engine with double-buffered async `S=1` decode, single-`MTLCommandBuffer` Lightning MTP (`K=2` + native 8-bit 1-layer MTP draft head + 3-bit `151,680` shortlist + `~0.35 ms` GPU partial rollback + 6-gram Prompt Lookup), long-context QSA sparse indexer (`kv_len > 2048`), dynamic KV capacity growth, bitwise-exact `ushort4` GPU state cloning, and native GPU `llguidance` bitmasking.
- **Standalone Zero-MLX `qwen4` Server & CLI (`apps/server`, `apps/cli`)**:
  - Removed all `mlx-rs`, `libmlx`, and `mlx.metallib` runtime dependencies from `qwen4-rs-server` and `qwen4-rs-cli` — release tarball shrunk to **8.6 MB** linking Apple system frameworks only.
  - Apple M5 Pro 64 GB HTTP/SSE throughput (`oQ4e-mtp`, `--dense-bits 4`): **132.2 tok/s** Greedy Code (+33.0% vs MLX), **122.2 tok/s** Anthropic `/v1/messages` + `<think>` (+58.7%), **117.8 tok/s** Stochastic (`temp=0.6, top_p=0.95`), **81.6 tok/s** JSON Schema (`llguidance`), **6.51 ms** GPU `/v1/state/fork`, and **7.00 s** cold boot to `/health`.
- **Web Studio Upgrades (`apps/web`, `apps/server`)**:
  - Claude Artifacts live HTML/React/Mermaid preview with stable iframe rendering + sandboxed Python/Rust script runner.
  - Bundled SQLite conversation persistence, up to 128K output limit, and seamless auto-continue.
- **`--dense-bits` Load-Time GPU Compression (`native` | `6` | `4`)**:
  - On-GPU affine requantization of 8-bit dense projections while preserving 4-bit routed MoE, 6-bit `lm_head`, and full native-precision 1-layer MTP head.

## [0.1.0] - 2026-12-06

### Added
- **Pure Rust + Apple Metal 4 NAX Qwen4-35B-A3B Engine** (`crates/model`, `crates/kernels`, `crates/mlx-bridge`, `crates/loader`, `crates/tokenizer`):
  - Native 40-layer hybrid Qwen4 architecture (30 Gated DeltaNet + 10 QSA + Layer 2 PLE N-gram + 256-expert Top-8 MoE) with custom Metal kernels (`gated_delta_step`, `ple_ngram_hash`, fused `qk_norm_rope`).
  - Built-in 1-layer **Lightning MTP** lossless speculative decoding (`K=2` optimal on Apple M5 Pro: **92.2–100.1 tok/s** single-stream HTTP/SSE).
  - **Adaptive Continuous Batching** (`B=1` Lightning MTP ↔ heterogeneous `B=2..8` batching up to **158.2 tok/s** with zero-copy DeltaNet scatter and `<20 ms` control-plane preemption).
  - **Grammar-Aware Lightning MTP** (`llguidance` JSON Schema constrained decoding at **66.4 tok/s** + delayed activation after `<think>`).
  - **Hybrid GPU State Snapshots & Zero-Prefill Forking** (`/v1/state`, `/v1/state/fork` — **14.9 ms** copy-on-write 128K branch fork, **483.8 ms** warm TTFT).
- **Full OpenAI & Anthropic HTTP/SSE Server** (`apps/server`):
  - OpenAI `/v1/chat/completions`, `/v1/responses` (with `store=true` and `previous_response_id`), `/v1/completions`, `/v1/models`, `/v1/models/{id}`.
  - Anthropic `/v1/messages` (with `thinking`, `redacted_thinking`, `signature_delta`, `output_config`, `stop_sequences`) and `/v1/messages/count_tokens`.
  - Virtual model aliases (`qwen4-instant`, `qwen4-35b-a3b`, `qwen4-reasoner`) sharing a single resident model weight copy.
  - Production hardening: `governor` GCRA rate limiting, `SIGHUP` live YAML reload, DNS-rebinding `Host` guard, constant-time API key verification, Prometheus `/metrics`, and live actor `/health` probe.
- **Unified `qwen4` CLI with Auto Hugging Face Download** (`apps/cli`):
  - Subcommands: `serve`, `pull`, `models`, `chat`, `doctor`.
  - Zero-Python Hugging Face Hub downloader compatible with `~/.cache/huggingface/hub` (reuses `hf` / `mlx-lm` / `oMLX` caches, HTTP Range resume with `Content-Range` verification, atomic `.part` renames, companion tokenizer-only fetch, `HF_TOKEN` & `HF_ENDPOINT` mirrors).
- **Embedded Anthropic-Style React Web Chat UI** (`apps/web`):
  - Bundled directly into the single `qwen4` binary via `rust-embed`.
  - Warm parchment light mode + warm obsidian dark toggle, native Anthropic `/v1/messages` + OpenAI Chat + Responses switching, collapsible `<think>` viewer, JSON Schema controls, live TTFT / tok/s telemetry, and one-click `/v1/state/fork` branching.
