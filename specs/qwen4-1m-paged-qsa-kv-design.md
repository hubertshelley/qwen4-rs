# Qwen4 1M Context Paged QSA KV Cache (< 1 GiB RAM/VRAM) — Design & Implementation Plan

- **Status**: Active
- **Target Crates**: `qwen4-rs-backend`, `qwen4-rs-engine`, `qwen4-rs-conformance`, `tensa-server`
- **Applies To**: Apple Silicon Metal (M1–M5) and NVIDIA CUDA (SM80+)
- **Goal**: Support **1,048,576-token (1M)** contexts on `Qwen4-35B-A3B` with **< 1 GiB total RAM + VRAM cache footprint**, **zero performance regression** for short/medium contexts (`kv_len <= hot_capacity`), and **100% full-context sparse recall** (no irreversible token eviction).

---

## 1. Motivation & Memory Budget

`Qwen4-35B-A3B` has 40 decoder layers:
- **30 Gated DeltaNet (GDN)** linear-attention layers: **O(1)** recurrent + conv state (~40–60 MiB total, independent of sequence length).
- **10 QSA sparse-attention** layers (`HQ = 16`, `HK = 2`, `D = 256`, plus optional 11th MTP QSA layer): each layer already maintains a compact sparse block indexer (`r = 4`, `idx_head_dim = 128`, `block_topk = 512` → **2,048 active tokens** per attention step).

Today (`models/qwen4/crates/engine/src/cache.rs`), each QSA layer pre-allocates a contiguous BF16 `[HK, max_ctx, D]` KV cache in GPU memory. At `1,048,576` tokens:

| Component (1M tokens, 10 QSA layers + 30 GDN layers) | Current Contiguous BF16 | Target Paged Q4 + INT8 Indexer + NVMe Cold Store |
| --- | ---: | ---: |
| 30× GDN recurrent + conv state (BF16) | ~40 MiB | **~40 MiB** |
| 10× QSA `block_keys` (`262,144` blocks × `128`) | 640 MiB (BF16) | **330 MiB** (per-block INT8 + BF16 scale) |
| 10× QSA GPU KV Cache (`HK = 2, D = 256, K+V`) | 20,480 MiB (20 GiB) | **102 MiB** (16,384 hot tokens in Q4, 256 pages × 64 tok) |
| Page tables, LRU tables, I/O staging, indexer scratch (`S <= 64`) | ~20 MiB | **~84 MiB** |
| **Total GPU + Host RAM** | **~21.2 GiB** | **~556 MiB (~0.54 GiB, < 1 GiB)** |
| NVMe Cold Page Store (1M tokens, Q4 group-32) | 0 | **~6.4 GiB on SSD** (sequential write during prefill, random 40 KiB block read on miss) |

*(Adding the optional 11th MTP QSA layer adds ~43 MiB RAM/VRAM → **~600 MiB total**, still well under 1 GiB.)*

---

## 2. Core Invariants & Non-Negotiables

1. **Zero Regression on Short/Medium Contexts**:
   - Whenever `PagedQsaConfig` is disabled OR `max_ctx <= hot_tokens` (default threshold: `16,384`–`32,768` tokens), `LayerCache::Qsa` continues to use the existing contiguous single-`CommandList` BF16 fast path with zero page-table indirection, zero mid-pass CPU synchronization, and zero disk I/O.
2. **Exact Recall via QSA Indexer (No Irreversible Token Eviction)**:
   - All `1M / 4 = 262,144` QSA `block_keys` remain resident in GPU memory (quantized to INT8 with per-block BF16 scale, max cosine error < `1e-3`).
   - Cold KV pages are never discarded; they are persisted to NVMe and faulted back into the GPU hot pool on demand whenever the QSA indexer selects them.
3. **Cross-Backend Parity (Metal + CUDA)**:
   - Every new kernel (INT8 indexer update/score, Q4 KV pack/write, Q4 paged sparse SDPA) has matching Metal and CUDA implementations verified against FP32 CPU reference in `qwen4-rs-conformance`.
4. **Safety & Bounded Resources**:
   - `#![forbid(unsafe_code)]`, checked arithmetic on all byte offsets, strict page-index bounds validation, deterministic cleanup of temporary cold-store files on session drop (and CoW/refcounted sharing for `/v1/state/fork`).

---

## 3. Architecture & Data Flow

### 3.1 System Layout

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  ModelCache<B> (1M-capable session, < 600 MiB RAM/VRAM)                      │
│                                                                              │
│  ┌────────────────────────────────────┐   ┌───────────────────────────────┐  │
│  │ 30× GDN Layers (O(1), ~40 MiB)     │   │ 10× PagedQsaLayerCache        │  │
│  │ - recurrent_state, conv_state      │   │                               │  │
│  │ - unchanged single-batch execution │   │ ┌───────────────────────────┐ │  │
│  └────────────────────────────────────┘   │ │ GPU Resident (per layer): │ │  │
│                                           │ │ - block_keys_q8  (33 MiB) │ │  │
│                                           │ │ - pending_k      (1 KiB)  │ │  │
│                                           │ │ - k_hot_q4      (5.1 MiB) │ │  │
│                                           │ │ - v_hot_q4      (5.1 MiB) │ │  │
│                                           │ └─────────────┬─────────────┘ │  │
│                                           │               │               │  │
│                                           │ ┌─────────────▼─────────────┐ │  │
│                                           │ │ Host Page Table & LRU:    │ │  │
│                                           │ │ - logical_page -> hot_slot│ │  │
│                                           │ │ - dirty/pinned flags      │ │  │
│                                           │ │ - clock LRU eviction      │ │  │
│                                           │ └─────────────┬─────────────┘ │  │
│                                           └───────────────┼───────────────┘  │
└───────────────────────────────────────────────────────────┼──────────────────┘
                                                            │ 40 KiB aligned I/O
                                              ┌─────────────▼───────────────┐
                                              │  NvmeColdStore (per session)│
                                              │  - sparse/flat page file    │
                                              │  - 10 layers × 16,384 pages │
                                              │  - ~6.4 GiB @ 1M tokens     │
                                              │  - async flush on prefill   │
                                              │  - pread() fetch on miss    │
                                              │  - refcounted CoW on fork   │
                                              └─────────────────────────────┘
```

### 3.2 Decode Step Sequence (Paged Mode, `kv_len > hot_tokens`)

```text
Engine (CPU)                       GPU (Metal / CUDA)                  NvmeColdStore (SSD)
 │                                      │                                     │
 │ 1. Run GDN layers (3 layers) ───────▶│ single CommandList                  │
 │                                      │                                     │
 │ 2. QSA layer: in_proj + QK-norm/RoPE │                                     │
 │    + write active token into hot slot│                                     │
 │    + indexer update + score + topk ─▶│ emits tok_indices[1, 2052]          │
 │                                      │                                     │
 │ 3. Commit & read tok_indices (8 KB)◀─│ (~0.25 ms sync)                     │
 │                                      │                                     │
 │ 4. Resolve unique logical pages      │                                     │
 │    - hot hit (~75-95%): touch LRU    │                                     │
 │    - hot miss: evict LRU clean/flush │                                     │
 │      dirty page, read 40 KiB page ───┼────────────────────────────────────▶│
 │                                      │◀─── upload missing Q4 pages ────────│
 │ 5. Remap tok_indices -> phys_slots   │                                     │
 │    (logical t -> phys_page*64 + t%64)│                                     │
 │                                      │                                     │
 │ 6. Run Q4 sparse SDPA + o_proj + MoE │                                     │
 │    + next 3 GDN layers ─────────────▶│ single CommandList                  │
```

---

## 4. Key Data Formats & Binary Layouts

### 4.1 Page Geometry (`PAGE_TOKENS = 64`)
- `PAGE_TOKENS = 64` tokens per logical KV page (exact multiple of QSA indexer block ratio `r = 4`, i.e. 16 indexer blocks per page).
- Maximum pages at 1M (`1,048,576` tokens): `16,384` pages/layer.
- Page-local offset: `slot_in_page = t & 63`, logical page index: `logical_page = t >> 6`.
- Active tail page (the page currently receiving appends) is **pinned** in the GPU hot pool and never evicted until filled and flushed.

### 4.2 INT8 Per-Block `block_keys` (`BlockKeysQ8`)
- Each QSA indexer block key has `idx_head_dim = 128` elements.
- Quantization: symmetric per-vector INT8 (`scale = max(|x|) / 127.0`, stored as `bf16`; `q_i = clamp(round(x_i / scale), -127, 127)` as `i8`).
- Storage per block: `128 × 1 B` (`i8`) + `2 B` (`bf16` scale, padded to 4 B alignment → **`132 bytes/block`** or split arrays `block_keys_i8: [max_blocks, 128]` + `block_scales_bf16: [max_blocks]`).
  - Split arrays keep `int8x4` / `char4` 16-byte aligned vectorized loads in `qsa_indexer_score_blocks_q8` with zero struct padding!
  - Size for 10 layers × 262,144 blocks: `10 × 262,144 × (128 + 2) B` = **`325 MiB`**.

### 4.3 Group-32 Affine Q4 KV Layout (`KvPoolQ4`)
- Each KV vector has `D = 256` elements = **8 groups of 32 elements**.
- For each group `g ∈ 0..8` of 32 values `v[0..32]`:
  - `min_g = min(v)`, `max_g = max(v)`, `scale_g = (max_g - min_g) / 15.0` (0 if flat).
  - 32 unsigned 4-bit nibbles packed into **16 bytes** (`u8[16]`, low nibble = even index, high nibble = odd index).
  - Per-group metadata: `(scale_g: bf16, zero_g: bf16)` = **4 bytes**.
  - Total per `[head, token]` vector: `8 × (16 + 4) = 160 bytes` (vs `512 bytes` BF16 → **3.2× compression**).
- Storage layout inside each page (contiguous per-page for single-syscall NVMe read/write):
  - Page payload size: `2 (K/V) × HK (2) × 64 (tokens) × 160 B` = **`40,960 bytes` (40 KiB, exact 4 KiB NVMe block multiple)**.
  - Within GPU hot pool: `k_hot_q4` `[num_hot_pages, HK, 64, 160 B]` and `v_hot_q4` `[num_hot_pages, HK, 64, 160 B]` (or split `data[...][128 B]` + `meta[...][32 B]` for 16-byte coalesced GPU loads — **we use split page-contiguous layout `[K_data(16 KiB), K_meta(4 KiB), V_data(16 KiB), V_meta(4 KiB)] = 40 KiB`** so both NVMe I/O is a single 40 KiB `pread`/`pwrite` AND GPU loads are 16-byte coalesced!).

---

## 5. Phased Implementation Plan

### Phase 1: Paged QSA KV Cache & Hot-Slot Remapping (In-Memory BF16, Zero Regression)
**Goal**: Introduce `PagedQsaCache` (`PAGE_TOKENS = 64`, `PageTable`, clock-LRU hot slot allocator, virtual→physical `tok_indices` remapper) and wire it into `qwen4-rs-engine` behind an explicit `QsaKvMode` (`ContiguousBf16` default vs `PagedBf16` / `PagedQ4` / `PagedNvme`).

**Deliverables**:
- New module `models/qwen4/crates/engine/src/paged_kv.rs`:
  - `PAGE_TOKENS = 64`, `QsaKvMode`, `PagedKvConfig`, `PageTable`, `HotPagePool` (LRU eviction, pin/unpin active page, dirty tracking, virtual→physical `tok_indices` remapper).
  - Comprehensive unit tests for LRU eviction, pinning, page-boundary wrap, remapping, and capacity bounds.
- `models/qwen4/crates/engine/src/cache.rs`:
  - Add `LayerCache::QsaPaged` variant (or `QsaStorage` enum inside `LayerCache::Qsa`) while keeping `ContiguousBf16` untouched as the fast path for `max_ctx <= hot_tokens`.
- `models/qwen4/crates/backend/` (Metal + CUDA):
  - Add `qsa_qk_norm_rope_kv_write_paged_native` accepting a `phys_pages[num_touched_pages]` lookup so multi-token prefill crossing page boundaries writes directly into physical hot pages.
  - Reuse existing `qsa_indexed_sdpa_gated_native` and `qsa_indexed_sdpa_prefill_gqa8_native` over remapped physical `tok_indices`!
- `models/qwen4/crates/engine/src/model.rs`:
  - Wire single-slot prefill + decode through `QsaPaged` when enabled.

**Exit Criteria**:
- All existing `qwen4-rs-backend`, `qwen4-rs-engine`, `qwen4-rs-conformance` tests pass with zero regression.
- New parity test: `ContiguousBf16` vs `PagedBf16` produces **bit-for-bit identical** logits across prefill + decode spanning multiple pages (`> 2048` tokens, exercising sparse top-k).

---

### Phase 2: INT8 `block_keys` + Group-32 Q4 KV Kernels (Metal & CUDA)
**Goal**: Cut GPU/disk KV footprint by 3.2× and indexer footprint by 2× with full Metal + CUDA kernels and conformance parity tests.

**Deliverables**:
- `models/qwen4/crates/backend/shaders/qsa_indexer.metal` & `kernels/qsa_indexer.cu`:
  - `qsa_indexer_update_blocks_q8_native` (writes `block_keys_i8` + `block_scales_bf16`).
  - `qsa_indexer_score_blocks_q8_native` (vectorized `char4` load + scale multiply + ReLU dot).
- `models/qwen4/crates/backend/shaders/qsa_ops.metal` & `kernels/qsa_ops.cu`:
  - `qsa_qk_norm_rope_kv_write_q4_paged_native` (quantizes each 32-element group on the fly into split `40 KiB` Q4 pages).
  - `qsa_indexed_sdpa_gated_q4_native` and `qsa_indexed_sdpa_prefill_gqa8_q4_native` (on-the-fly group-32 Q4 dequantization inside the sparse SDPA loop).
- `models/qwen4/crates/conformance/`:
  - CPU reference parity tests for `q8` indexer update/score (max block-score error `< 2e-2`, top-512 recall `> 99%`) and `q4` paged sparse SDPA (max output error `< 3e-2`).

**Exit Criteria**:
- Metal + CUDA shaders compile cleanly across all tiers (`metal3`, `metal4`, `cuda`).
- All conformance tests pass; 256K in-memory Q4 + INT8 context fits in ~1.4 GiB (down from ~5.3 GiB).

---

### Phase 3: NVMe Cold Page Store & On-Demand QSA Paging (< 1 GiB at 1M)
**Goal**: Persist evicted cold Q4 pages to NVMe and fault missing top-k pages into the GPU hot pool on demand, achieving **< 1 GiB RAM/VRAM at 1,048,576 tokens**.

**Deliverables**:
- New module `models/qwen4/crates/engine/src/nvme_store.rs`:
  - `NvmeColdStore`: pread/pwrite 40 KiB aligned page storage under configurable cache directory (temp file deleted on `Drop`, atomic/refcounted CoW page mapping for `/v1/state/fork`).
  - Background async writer channel for non-blocking prefill chunk flushes.
  - Strictly bounded file size + path validation (no path traversal, safe `0600` permissions).
- `models/qwen4/crates/engine/src/model.rs`:
  - Prefill chunking (`chunk = 256..512` tokens) flushing completed cold pages to NVMe once hot pool reaches watermark.
  - Decode QSA step: commit indexer top-k → read 8 KiB `tok_indices` → batch-fetch missing pages from `NvmeColdStore` into LRU hot slots → remap indices → dispatch Q4 sparse SDPA.
  - Configurable via `tensa` YAML config / CLI flag (`--qwen4-paged-kv`, `--qwen4-kv-hot-tokens`, `--qwen4-kv-spill-dir`).

**Exit Criteria**:
- Unit + integration tests simulating `hot_tokens = 256` with `kv_len = 8,192` (32× spill ratio) verify **exact probability/token parity** vs in-memory Q4 and **zero file descriptor / temp file leaks** on drop.
- Memory accounting test asserts `1,048,576`-token allocation stays strictly `< 1 GiB` RAM + VRAM.

---

### Phase 4: Batched / MTP / Fork Integration & 1M Verification
**Goal**: Extend paged NVMe support to MTP speculative decoding, `/v1/state/fork` CoW sharing, and server configuration; verify on real `Qwen4-35B-A3B` hardware.

**Deliverables**:
- Wire MTP 11th QSA layer (`models/qwen4/crates/engine/src/mtp.rs`) and batched decode fallback/routing cleanly.
- Support CoW `NvmeColdStore` snapshot sharing in `/v1/state/fork`.
- End-to-end real-model verification on Apple M4 Max:
  - Short context (`4K`) benchmark proving **0% regression** vs `master`.
  - Long context (`64K` / `256K` / `1M` synthetic needle-in-a-haystack) proving **< 1 GiB KV RAM/VRAM** and accurate needle recall.
