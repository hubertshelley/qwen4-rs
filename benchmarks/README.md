# Tensa Verified Benchmarks

Every number published in `README.md`, `README.zh-CN.md`, and GitHub Pages (`docs/index.html`) comes directly from the archived hardware runs in [`results/`](results/). Zero estimated ranges or synthetic projections are included.

## Archived Hardware Runs

- **[`results/2026-12-13-m5-pro-metal.json`](results/2026-12-13-m5-pro-metal.json)** — Apple M5 Pro 64 GB (`307 GB/s` LPDDR5X, Metal 4 NAX):
  - **LLM (exact same `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` weights, 256t greedy)**: `tensa` Native Metal 4 NAX (`132.2 tok/s` MTP `K=2` / `89.5 tok/s` greedy no-MTP) vs Prior Rust+MLX 0.32.5 (`99.4 tok/s`) vs Python `mlx-vlm 0.8.4` (`31.88–34.22 tok/s`, `34.92 GiB` peak RAM).
  - **LLM Continuous Batching (`Qwen4-35B-A3B` `oQ4e-mtp`, `dense_bits=4`, distinct prompts, `7.50 s` load)**: `tensa` Native Metal 4 NAX scales from `84.4 tok/s` (`batch=1`) -> `133.1 tok/s` (`batch=2`) -> **`185.7 tok/s` (`batch=4`, `2.20×` over B=1, `parity_16=EXACT`)** (`162.5 tok/s` @ `batch=8`). End-to-end `tensa serve` HTTP/SSE: `101.5 tok/s` solo MTP `K=2` unpruned (`24.7 ms` TTFT), `108.3` / **`156.5 tok/s`** (`batch=2/4` distinct), unloading to `0.00 GiB`.
  - **ASR (exact same `5.76 s` audio)**: `tensa` Cohere Dual ASR (`197.6–210.3 ms`, `27.4–29.1× RT`; `31.7× RT` on `6.24 s`) vs `whisper.cpp` Metal `large-v3-turbo-q5_0` (`262.8–318.7 ms` compute-only / `18.1–21.9× RT`; `547–607 ms` CLI e2e / `9.5–10.5× RT`).
  - **48 kHz TTS (exact same `mlx-community/VoxCPM2-8bit` weights)**: `mlx-audio 0.6.10` (`2.36–3.08× RT`, `2.00 s` load) vs `tensa` Metal 4 (`2.05–2.06× RT`, `1.19 s` cold load + 1st clip, `0.00 GiB` unload).
- **[`results/2026-12-13-a100-cuda.json`](results/2026-12-13-a100-cuda.json)** — NVIDIA A100-SXM4-40GB (`SM 8.0`, `1,555 GB/s` HBM2e, CUDA `13.0`, Driver `580.82.07`):
  - **LLM (35B-A3B 4-bit MoE, 256t greedy)**: `tensa` Native CUDA (`236.9–251.8 tok/s` MTP `K=2` / `195.4–200.1 tok/s` greedy) vs `vLLM 0.35.0` (`Brian6145/Qwen4-35B-A3B-AWQ-INT4`, `batch=1`: `116.52–117.06 tok/s`, `batch=8`: `697.69 tok/s`, `batch=16`: `1,174.39 tok/s`, `38.67 s` engine init, `36.14 GiB` VRAM) vs `Ollama 0.40.22` (`qwen3.5:35b` 40L 256-expert `Q4_K_M`, `96.13–96.21 tok/s`).
  - **LLM Continuous Batching (`Qwen4-35B-A3B` `oQ4e-mtp`, 16 genuinely distinct prompts, `16.39 s` load)**: `tensa` Native CUDA SM80+ Tensor Core + batched slot-table CUDA Graph (zero per-step node updates) scales from `179.1 tok/s` (`batch=1`) -> `277.7` (`batch=2`) -> `374.6` (`batch=4`) -> `521.4` (`batch=8`, `parity_16=EXACT`) -> **`740.5 tok/s` (`batch=16`, `9.69×` vs R0)** -> **`864.3 tok/s` (`batch=32`)**. End-to-end `tensa serve` OpenAI HTTP/SSE (`256t` streaming): `226.6 tok/s` solo MTP `K=2` (`15.3 ms` TTFT), `325.6` / `441.8` / `593.6 tok/s` (`batch=4/8/16` distinct), `647.5 tok/s` (`batch=16` same-prompt), unloading to `0.00 GiB`.
  - **ASR (exact same `5.76 s` audio)**: `tensa` Cohere Dual ASR (`125.3–132.8 ms`, `39.6–39.8× RT`) vs `faster-whisper 1.2.1` `large-v3-turbo` (`beam=1`: `158.1–168.3 ms` / `34.2–36.4× RT`; `beam=5`: `218.9–226.0 ms` / `25.5–26.3× RT`) vs `PyTorch 2.14.0 + Transformers 5.24.1` `whisper-large-v3-turbo` bf16 (`166.1–176.6 ms` / `32.6–34.7× RT`, `13.11 s` load).
  - **Shared `tensa-ops` CUDA micro-benchmarks**: `bf16_gemm` `146.20 TFLOPS` (`4.80×`), `qmm_4b` `60.55 TFLOPS`, `qmm_8b` `50.97 TFLOPS`, `qmv_8b` `971.1 GB/s`, `rmsnorm_bf16` `1,691.8 GB/s`.

## Re-Running Benchmarks Periodically

```bash
# Apple Silicon (Metal) shootout
make bench-metal-shootout

# NVIDIA GPU (CUDA) shootout (run on a Linux CUDA host)
make bench-cuda-shootout
```
