# Changelog

All notable changes to `qwen4-rs` are documented in this file.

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
