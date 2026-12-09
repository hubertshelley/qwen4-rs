# Changelog

All notable changes to `qwen4-rs` are documented in this file.

## [0.5.5] - 2026-12-09

### Fixed & Hardened
- **Workspace-Wide Arithmetic, Alignment, Buffer-Slicing & Division-by-Zero Hardening (#13)**:
  - Hardened Metal GPU runtime (`arena.rs`, `buffer.rs`, `ops.rs`, `quant.rs`, `encoder.rs`, `safetensors_loader.rs`) with `checked_align_up`, `checked_add` on buffer/view offsets, zero-divisor guards (`params.r == 0`, `group_size == 0`, `src_g == 0`), checked GPU dispatch grid & byte-size multiplications, and saturating command-batch counters.
  - Hardened model, loader, and cache arithmetic (`crates/loader`, `crates/model`, `crates/model-metal`) with overflow-free `ceil_div_i32_nonneg` / `align_up_i32_saturating`, safe `trim_to` clamping on negative offsets and non-positive `compress_ratio`, `checked_add(1)` on layer indices, and checked/saturating dimension, capacity, and token-count calculations.
  - Hardened server capacity and SSE sequence-number arithmetic (`apps/server`) with saturating operations, verified locally with Lean 4 whole-repo scanning (`cargo anneal scan`, 0 refuted bugs across all 10 crates) and expanded boundary unit tests.

## [0.5.4] - 2026-12-08

### Added & Improved
- **Incremental Hugging Face Model Updates (`qwen4 pull --update` / `-u`, #11)**:
  - Queries `/api/models/<org>/<repo>/revision/<rev>?blobs=true` to inspect LFS SHA256 and git `blobId` digests, stores files under content-addressed `blobs/<digest>`, and links `snapshots/<sha>/` using standard `huggingface_hub`-compatible relative symlinks.
  - Upgrading `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` to the 2026-12-07 MTP weight refresh reuses all 8 unchanged files (18.88 GiB) instantly with zero re-download and zero duplicate disk usage, downloading only the 3 updated MTP shards.
- **Default Lightning MTP Depth `K=3` (`crates/core/src/config.rs`, `config/server.yaml`, #11)**:
  - Raised default `mtp_draft_depth` from `2` to `3` (`K+1=4` tokens per verify step, aligned with Metal 4-row verify tiles) to take full advantage of the 2026-12-07 Qwen4 MTP weights (up to 149.3 tok/s on Rust refactoring and 126.4 tok/s on Chinese explanation on Apple M5 Pro; pass `--mtp-depth 2` if running older 2026-12-04 checkpoints).

## [0.5.3] - 2026-12-08

### Fixed & Improved
- **Web Studio Concurrent Multi-Tab Conversations & Free Tab Switching (`apps/web/src/App.tsx`, #9)**:
  - Replaced the single global streaming lock (`streamingMsgId` / `abortRef`) with per-conversation streaming state and abort controllers so switching sidebar tabs, clicking **New chat**, and running concurrent chats across multiple tabs all work seamlessly while one or more conversations are generating.
  - Added per-conversation composer drafts (`draftsByConv`), automatic scroll-to-bottom on tab switch, sidebar live activity indicators (`N active` badge, spinning emblem, inline per-tab Stop button), and an unread completion dot when a background chat finishes while viewing another tab.
  - Updated SQLite persistence to save every mutated conversation as soon as its own stream finishes (including background tabs) while guarding against deleted-conversation write races, and debounced `localStorage` writes to keep multi-stream rendering smooth.

## [0.5.2] - 2026-12-08

### Added
- **Snapshot-to-PrefixCache Dual-Write Bridge (`POST /v1/state/snapshot`, #6)**:
  - Added an opt-in `share_to_prefix_cache` boolean field (defaults to `false`) to `SnapshotRequest` so callers can pre-warm a fixed `system + tools` header once via `/v1/state/snapshot` and automatically seed it into `PrefixCache` as a protected `PrefixKind::SystemHeader` entry.
  - Subsequent standard OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) requests without `state_id` immediately reuse the prefilled header (including synchronized Lightning MTP state), cutting cold first-turn TTFT on M1–M4 Macs from tens of seconds down to sub-second incremental prefill.

## [0.5.1] - 2026-12-08

### Fixed & Improved
- **Multi-Agent Cooperative Round-Robin Scheduling & SSE Timeout Guard (`crates/model-metal/src/session.rs`, `apps/server`)**:
  - Refactored streaming generation into a stepwise `MetalStreamSession` (`Prefill` chunks + `Decode` quanta), releasing the 47 MiB prefill scratch immediately upon transitioning to decode.
  - Replaced strict FIFO single-request blocking in `qwen4-metal` with cooperative round-robin scheduling across up to 2–4 concurrently active sessions (16-step quanta when multiple agents run concurrently; 256-step zero-overhead mode when solo) and immediate cancellation checks before GPU allocation.
  - Added `request_timeout_secs` deadline enforcement (`tokio::time::timeout_at`) to all streaming SSE endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`), tripping actor cancellation and terminating stalled streams cleanly instead of keeping them open forever on 15s keep-alives.
- **Multi-Agent `PrefixCache` Anti-Thrashing & MTP Cache Alignment (`apps/server/src/actor.rs`, `crates/core/src/config.rs`, `crates/model-metal/src/session.rs`)**:
  - Raised default `max_prefix_cache` to `16` and made total cached-token budget scale automatically with GPU working-set size (`128K` on 36–48 GB Macs, `256K` on 64 GB Macs, `512K` on 96–128 GB Macs, `1M` on 192 GB+ Ultra Macs; overridable via YAML `maxPrefixCacheTokens`).
  - Classified prefix entries into `SystemHeader` / `PreGen` / `Conversation`: superseded same-session parent prefixes are pruned automatically on turn advance, and LRU eviction protects shared `system+tools` headers so concurrent agents no longer evict each other.
  - Fixed MTP `mtp_layer` KV offset synchronization on session exit (including terminal `cur_k == 0` `max_tokens` boundary steps) with an alignment invariant guard, preventing MTP KV drift on prefix-cache hits.
  - Added `#[serde(alias = "reasoning")]` on OpenAI `reasoning_content` to prevent multi-turn prefix divergence for clients using `reasoning`.
- **Agent Protocol Hardening (Pi, Claude Code `2.1.x`, Codex CLI `0.174.x`) & Loop Breaker (`crates/tokenizer/src/parser.rs`, `crates/model-metal/src/mtp.rs`, `apps/server/src/routes/`)**:
  - Added a zero-GPU-overhead `DegenerateLoopDetector` sliding-window breaker (halting runaway 1-token / short / long verbatim loops cleanly without disabling Lightning MTP) and raised `qwen4-35b-a3b` default temperature from `0.3` to `0.6`.
  - Hardened `StreamEventParser` to recover `<tool_call>` blocks emitted without a closing `</think>`, parse multiple `<function=...>` calls inside one `<tool_call>`, strip Markdown code fences, parse stringified JSON `arguments`, and preserve non-JSON historical tool arguments instead of dropping them to `{}`.
  - Added Claude Code `[1m]` model suffix stripping, automatic `claude-*` alias mapping, inline `role: "system"`/`"developer"` support inside Anthropic `messages`, and OpenAI `/v1/responses` `type: "namespace"` nested tool flattening + hosted tool (`web_search`, etc.) tolerance (`MAX_TOOLS` raised to `256`).
- **Wide-GPU Occupancy Tuning & Accurate Hardware Probing (M1/M2/M3 Max & Ultra) (`crates/metal-runtime`)**:
  - Added `GpuProfile` probing (`MTLGPUFamily` + device name) for accurate `has_nax`, `has_native_bf16`, and `is_wide_gpu` detection (fixing hardcoded `nax_verified: true` on non-M5 Macs and logging Apple7 software-BF16 notes).
  - Widened `qmv_narrow` (`NR = 1`) thresholds on Max (`N <= 1024`) and Ultra (`N <= 2048`) dies so 32–80 GPU cores receive 4× more threadgroups on medium-`N` decode projections while keeping M5 Pro dispatch identical.

## [0.5.0] - 2026-12-08

### Added & Improved
- **Zero-Hazard Untracked Metal 4 Runtime & Hybrid Dispatch (`clade:RFC-69`, `clade:RES-167`)**:
  - Switched `ScratchArena`, QSA KV caches, DeltaNet states, and `MetalVerifyTrace` to `StorageMode::PrivateUntracked` (`MTLHazardTrackingModeUntracked`), eliminating Metal's false whole-buffer serialization stalls across the unified scratch arena.
  - Added `commandBufferWithUnretainedReferences`, pipeline deduplication, and hybrid scheduling: `MTLDispatchType::Concurrent` for Prefill (`S > 8`) & parallel GPU memory copies, paired with `Serial + unretained + PrivateUntracked` for Decode & MTP Verify (`S <= 4`), cutting host CPU encoding to **`196–222 µs`** (-11% to -21%).
  - Hardened `crates/metal-runtime/build.rs` to fail loudly on Metal 4.0 shader compilation errors instead of silently falling back to Metal 3.2 scalar loops.
- **1.78× Faster Apple M5 NAX Prefill GEMM & Zero-SRAM NAX Router (`crates/metal-runtime/shaders/`)**:
  - Rewrote `qmm_nax` to `BM=64, BN=64, BK=64` (`execution_simdgroups<4>`) with direct `device bfloat A` tensor reads, 9.2 KiB `Bs[64×72]` SRAM (3 TGs/core), 128-bit `uint4` dequantization, and coalesced `bfloat4` epilogue (`1,934 µs -> 1,088 µs` at `S=512 4b`, `MaxDiff = 0.0000`).
  - Added zero-SRAM `moe_router_gemm_bf16_nax` (`S >= 16`), `M = 2..4` mega-fused Hyper-Connections (`hc_up_post_mix_m{2,3,4}_{8,6,4}b`) and MoE shared experts (`moe_shared_gate_up_swiglu_m{2,3,4}_{8,6,4}b`), fused `gdn_conv_silu_qknorm_gbeta_native` (-30 dispatches/step), `K=512` `uint2` zero-loop `moe_down_combine_qmv_4b` (`101.6 µs -> 67.1 µs` S=1 MoE, 1.51×), tile-level `exp2` online softmax in GQA-8 QSA prefill, `>> ctz(G)` division elimination, 2-way ILP FMAs, and vectorized `bfloat4`/`float4` samplers.
- **Memory Footprint & Zero-Syscall Engine Optimizations (`crates/model-metal`, `apps/server`)**:
  - **-73% Prefill Scratch Arena**: phase-overlaid `ScratchArena` (`checkpoint`/`rewind_to`) sized by `active_vocab` cuts `S=512` scratch from `~172 MiB -> ~47 MiB` (SLC-resident).
  - **-50% Per-Session DeltaNet RAM**: single-copy `recurrent_state` per session (`120 MiB -> 60 MiB`) with O(1) handle swap against `MetalVerifyTrace::rec_next` on full MTP accept.
  - **0 ms Deferred Partial Rollback**: folds partial-accept DeltaNet + PLE rollback into the start of the next cycle's `CommandBatch` (flushed automatically on EOS/cancel/limit), eliminating extra synchronous GPU round-trips.
  - **Zero-Allocation Decode Loops & Batched Cold Load**: pre-allocated reusable `Shared` staging buffers (`write_slice`/`read_scalar`/`read_into`), non-last prefill chunks & `prefill_only` skip wasted `final_hc + lm_head + argmax`, `draft_lm_head` slices to `shortlist_vocab` before 3-bit requantization (-78 MiB in full-vocab mode), single-batch concurrent dense compression at cold load (`6.25 s -> 5.88 s`), and dynamic lazy KV growth in `generate_server_stream` & `apps/server/src/actor.rs` (+4096 stepped growth past 8K, compact `clone_on_gpu`, no eager 2.6 GiB `max_tokens=131072` spike).

### Benchmarks (`Qwen4-35B-A3B-oQ4e-mtp`, Apple M5 Pro 64 GB, `--profile fast`, `clade:RES-167`)
- **Single-Token Base Decode (`S=1`, no MTP)**: **`98.8–100.2 tok/s`** (up from `63.4 tok/s`, **+55.8%**); full-vocab `m2_metal_vs_mlx`: **`92.3 tok/s`** (up from `64.4 tok/s`, **+43.3%**).
- **Lightning MTP (`K=2`, 100% `exact_match=true`)**: **`137.6 tok/s`** Refactor 384t (+9.6%, TTFT `251 -> 197 ms`), **`127.2 tok/s`** 6.4K LongCtx QSA-Sparse (100% `TITAN-M5-4096` needle recall), **`121.5 tok/s`** LRU 256t Greedy (TTFT `108 -> 82 ms`), **`118.9 tok/s`** Chinese Rust, **`112.5 tok/s`** Stochastic (`t=0.6, p=0.95`, +10.5%).
- **Long-Context 6,420-Token Prefill**: **`1,400 tok/s`** (`TTFT 4.58 s`, down from `5.62 s`, **-18.4%**).

## [0.4.1] - 2026-12-07

### Added
- **One-Flag Runtime Profiles (`--profile` / `-p`, `QWEN4_PROFILE`, YAML `profile`)**:
  - `balanced`: `dense=6`, `vocab=zh-en`, `lm_head=native`, `ple=native`, `ple_resident=false` (recommended daily driver, near-lossless, `~20 GiB` wired RAM).
  - `fast`: `dense=4`, `vocab=zh-en`, `lm_head=4`, `ple=native`, `ple_resident=false` (max speed, `-49% lm_head`, `19.6 GiB` wired RAM).
  - `compact` (aliases `low-mem`, `36gb`): `dense=4`, `vocab=zh-en`, `lm_head=4`, `ple=3`, `ple_resident=false` (`-3.58 GiB` physical RAM, `19.6 GiB` wired RAM, `~7.1 s` cold load).
  - `native` (alias `lossless`): original checkpoint defaults.
  - Explicit individual flags (e.g., `--profile fast --vocab-filter all`) always override specific profile settings; `qwen4 models` now lists all runtime profiles.

## [0.4.0] - 2026-12-07

### Added
- **Load-Time Safe Model Pruning & Memory/Bandwidth Compression (`clade:DES-399`, `clade:RES-166`)** — zero disk checkpoint modification, 100% opt-in CLI & YAML switches:
  - **`--vocab-filter zh-en`**: compacts ONLY output-head rows (`lm_head` + 3-bit MTP `draft_lm_head`) from `248,320 -> 183,075` (-26.3%), retaining all English/ASCII/Code, Chinese CJK, universal symbols/emoji, 944 incomplete UTF-8 byte-fallback fragments, and all special/`added_tokens`. GPU kernels (`gpu_argmax_bf16_native`, `gpu_sample_top_p_native`, `gpu_target_prob_of_token_native`, `logits_bf16_to_f32_mask_native`) remap compact indices <-> original token IDs directly on GPU so `embed_tokens`, the 12.23 GiB Layer-1 PLE n-gram hash table, single-CommandBuffer Lightning MTP, and `llguidance` grammar masks stay 100% untouched. Also eliminates the old `151,680` shortlist Chinese truncation in MTP drafting.
  - **`--lm-head-bits 4`**: on-GPU 6-bit -> 4-bit `g64` requantization of `lm_head` (built after 3-bit `draft_lm_head` quantizes from the full 6-bit source). Combined with `--vocab-filter zh-en`, halves per-token `lm_head` bandwidth (`394 MiB -> 201 MiB`, **-49.0%**).
  - **`--ple-resident false`**: excludes the 3 giant Layer-1 PLE table buffers from `MTLResidencySet` wired GPU locking, releasing **12.16 GiB** of wired RAM (`32,084 MiB -> 19,630 MiB`, **-38.8%**) with zero slowdown (PLE reads only ~1 KB/token).
  - **`--ple-bits 3`**: streams PLE shards through GPU `requantize_affine_g64` (`4-bit g32 -> 3-bit g64`) with zero peak-RAM spike (`12,207 MiB -> 8,545 MiB`, saving **3.58 GiB** physical RAM and accelerating cold load to **`7.14 s`**) + 3-bit unpack support in `ple_ngram_hash_lookup_native`.
  - **Lossless MTP Draft-Layer Dense Compression**: synchronizes `mtp.layers.0` dense projections with `--dense-bits` (main model strictly verifies all drafted tokens, preserving exact output distribution).

### Benchmarks (`Qwen4-35B-A3B-oQ4e-mtp`, Apple M5 Pro 64 GB, `--dense-bits 4, K=2`, `clade:RES-166`)
- **`--vocab-filter zh-en --lm-head-bits 4 --ple-resident false`**: wired RAM **`19,630 MiB`** (-38.8%), `lm_head` **`201 MiB`** (-49%), **`121.1 tok/s`** 6.4K LongCtx (+13.2%), **`103.5 tok/s`** Chinese Rust (+8.9%, MTP accept `58.1%`), 100% needle recall.
- **Full Compact (`+ --ple-bits 3`)**: **`7.14 s`** cold load (-42.8%), **`8,545 MiB`** PLE (-3.58 GiB RAM), **`19,630 MiB`** wired RAM (-12.16 GiB), **`119.4 tok/s`** LRU (+16.7%), **`105.5 tok/s`** Chinese Rust (+11.1%, MTP accept `60.2%`), **`117.7 tok/s`** 6.4K LongCtx (+10.0%), 100% needle recall.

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
