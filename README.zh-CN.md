<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/tensa/">项目官网与对比图表</a> · <a href="https://github.com/tyrchen/tensa/releases">发布版本</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM80%2B%20Tensor%20Cores-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**纯 Rust、零 Python、零 MLX 的原生多模态 GPU 推理平台——原生支持 Apple Silicon（Metal 2/3/4 NAX）与 NVIDIA GPU（CUDA SM80+ Tensor Cores），将 7 大多模态模型家族统一收敛到单个 `tensa` CLI、按需显存调度引擎、OpenAI/Anthropic/多模态统一 API 服务与内嵌 7 标签页 Tensa Studio 前端中。**

`tensa` 冷启动仅占 **0.00 GiB GPU 显存**，在首次请求时按需拉起任意模型家族，全仓共享同一套 GPU 设备上下文（macOS 上为 `MetalContext`，Linux 上为 `CudaContext`）与共享算子库（`tensa-ops`），默认监听 `http://127.0.0.1:8420`，支持按空闲 TTL、显存预算 LRU 自动驱逐或 `tensa unload --all` 即时释放显存至 `0.00 GiB`。

---

## 支持的 7 大多模态模型家族

全部 7 个模型家族均原生支持 **Apple Metal（Metal 2/3/4 NAX）** 与 **NVIDIA CUDA（NVRTC + SM80+ Tensor Cores + CUDA Graph）**，所有模型、运行时、服务端与 CLI crate 均强制开启 `#![forbid(unsafe_code)]`。

| 模型家族 | 核心能力 | 默认权重 | 关键特性 |
| :--- | :--- | :--- | :--- |
| **`qwen4`** | **大语言模型 / 推理 / 编程** | `Qwen4-35B-A3B-oQ4e-mtp` | 40 层 GDN+QSA+PLE+MoE 混合架构、单 CB Lightning MTP（`K=2`）、`llguidance` GPU 语法约束、6.51 ms `/v1/state/fork` 状态分叉、加载期中英词表裁剪 |
| **`cohere-asr`** | **语音识别与精准对齐（ASR）** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer 编码器 + 自回归解码器、10 ms 词级强制对齐、单次编码双轨逐字/净化对比与口癖提取 |
| **`voxcpm`** | **零样本高保真语音合成（48 kHz）** | `mlx-community/VoxCPM2-8bit` | 48 kHz 流式神经语音合成、自然语言音色设计（`--instruct`）、零样本与续写克隆 |
| **`index-tts`** | **情感导演语音合成（TTS）** | `yunfengwang/IndexTTS-2.5-mlx` | 8 类情绪向量控制与 `[[emo=...]]` 导演脚本、`.itts_voice` 音色库、GPT + CFM DiT + BigVGANv2 声码器 |
| **`ace-music`** | **全曲立体声音乐生成** | `ACE-Music-V1-Flash` | 提示词与歌词驱动完整音乐生成、精选风格预设、LM + DiT + Audio VAE |
| **`ltx`** | **音视频联合生成** | `LTX-2.5` | 同步视频与音频扩散生成、Gemma 文本编码器、INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`unlimited-svg`** | **图像语义矢量化（Image-to-SVG）** | `baidu/Unlimited-SVG` | DeepEncoder（SAM-ViT-B + CLIP-L-14）+ 64 专家 Top-6 MoE 语言模型，直接输出语义分组的矢量 `<svg>` |

---

## 核心亮点

- **单一 `tensa` CLI 与按需加载/卸载显存治理**：`tensa serve` 启动时零模型常驻（`0.00 GiB`），首请求自动并发合并加载（`singleflight`），空闲超期或触及显存预算自动 LRU 卸载，支持随时执行 `tensa unload --all` 将显存彻底归还系统。普通 CLI 命令默认安静输出（不打 `INFO` 日志），需要诊断时传入 `--verbose` 或 `RUST_LOG=info`。
- **Apple Metal 4 NAX 与 NVIDIA CUDA SM80+ 双后端算子复用**：
  - **Apple Silicon**：AOT 编译 Metal 4.0 NAX（`mpp::tensor_ops::matmul2d`）+ Metal 3.2 便携回退、`MTLResidencySet` 权重锁定、直接 `pread` 并行加载。
  - **NVIDIA CUDA**：运行期 NVRTC 即时编译（编译期无需安装 CUDA Toolkit），全仓覆盖 **249+ 个 CUDA 内核**，集成 SM80+ 3 级 `cp.async` 流水线、XOR 无 Bank 冲突共享内存、`ldmatrix.x4` 寄存器双缓冲、`mma.sync.aligned.m16n8k16`、CTA L2 swizzling、Implicit-GEMM 分块 `Conv1d`/`ConvTranspose1d` 以及自动 **CUDA Graph DAG 捕获与回放**。
- **面向开闭原则（OCP）的可扩展插件架构**：通过后端无关的泛型 `ModelRuntime<B>`（`crates/core/src/model_runtime.rs`）与 `CapabilityPlugin` / `PluginRegistry`（`crates/server/src/plugin.rs`）注册新模型家族，无需修改核心运行时与服务端路由。
- **内嵌 7 标签页 Tensa Studio 工作台**：React 19 + Tailwind CSS v4 统一底座（`apps/studio`，经 `rust-embed` 内嵌进单一二进制），一处集成 **Chat / Speech / Transcribe / Music / Video / SVG / Models** 七大页面与浅色/深色主题切换。
- **开箱即用的标准协议兼容**（默认监听 `127.0.0.1:8420`）：
  - **OpenAI**：`/v1/chat/completions`、`/v1/responses`、`/v1/completions`、`/v1/audio/speech`、`/v1/audio/transcriptions`、`/v1/models`
  - **Anthropic（直连 Claude Code）**：`/v1/messages`（原生 `thinking` / `redacted_thinking`）、`/v1/messages/count_tokens`
  - **多模态媒体与运行时**：`/v1/music/generations`、`/v1/videos/generations`、`/v1/svg/vectorize`、`/v1/jobs/{id}`（SSE 进度流与取消）、`/v1/artifacts/{id}`、`/v1/state/fork`、`/v1/runtime/status`、`/v1/runtime/models`、`/v1/runtime/models/load`、`/v1/runtime/models/unload`。

---

## 性能实测与主流方案横向对比

完整可视化柱状图与双端横向对比图表请查看 **[Tensa GitHub Pages](https://tyrchen.github.io/tensa/#benchmarks)**。

### 1. Apple M5 Pro（Metal 4 NAX）与 NVIDIA A100（CUDA）双平台端到端实测

以下 `tensa` 数据均在真实硬件上以零 Python、零 MLX 原生运行相同负载直接测得，并在每次测试后验证显存彻底回收至 `0.00 GiB`：

| 模型家族 | 实测负载（温启动） | Apple M5 Pro 64 GB（Metal 4 NAX） | NVIDIA A100-SXM4-40GB（CUDA） | 亮点与说明 |
| :--- | :--- | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`** | 贪心 / Lightning MTP `K=2` 解码 | **89.5 / 132.2 tok/s**（HTTP/SSE） | **195.4–200.1 / 236.9–251.8 tok/s** | M5 较原 MLX（99.4）**+33.0%**，1,135 tok/s prefill，19.6 GiB 裁剪显存，6.51 ms 状态分叉 |
| **`Qwen4-35B-A3B`** | Anthropic `<think>` 推理流 | **122.2 tok/s**（较 MLX 77.0 **+58.7%**） | **236.9–251.8 tok/s** | 原生 `thinking` / `signature_delta` 流式输出 + 81.6 tok/s `llguidance` JSON 约束 |
| **`VoxCPM2-8bit`** | 48 kHz 语音合成（5.0–6.7s 音频） | **`3.04–3.28 s`（`2.05–2.06×` 实时，`3.06 GiB`）** | **`1.27–1.35 s`（`3.91–3.92×` 实时）** | A100 跨分组并行 QMV 提速 1.91×；M5 冷加载+首句仅 1.19 s |
| **`Cohere Transcribe 2.0 Nano`** | 单次编码双轨逐字+净化 ASR | **`196.7–199.7 ms`（`31.2–31.7×` 实时，`1.17 GiB`）** | **`125.3–132.8 ms`（`685.4 tok/s`，`39.8×` 实时）** | 单次编码同时输出逐字/净化与口癖 Diff；M5 冷加载+首句仅 412 ms |
| **`IndexTTS-2.5`** | 零样本音色克隆（`--ref-audio` + BigVGANv2） | **`4.37–4.40 s`（`0.84×` 实时，`2.15 GiB`）** | **`4.22–4.41 s`（较第 1 轮提速 1.28×）** | 64×64×16 Implicit-GEMM 分块卷积声码器；M5 模型初始化 380 ms |
| **`Unlimited-SVG`**（`Q8`） | DeepEncoder SAM+CLIP + 64 专家 MoE 矢量化 | **`225.1 tok/s` 解码（总耗时 `7.25 s`，`5.03 GiB`）** | **`303.8 tok/s` 解码（总耗时 `3.02–3.22 s`）** | A100 凭借 SM80 Tensor Core 视觉编码使端到端总耗时快 2.4× |
| **按需显存回收** | `tensa unload --all` | **`5.03 GiB -> 0.00 GiB`**（`0/5` 驻留） | **`10.91 GiB -> 0.00 GiB`**（`0/4` 驻留） | Metal 与 CUDA 双端均实现零泄漏彻底回收 |

### 2. 同机实测竞品横向对比（原始 JSON 存档于 [`benchmarks/results/`](benchmarks/README.md)）

以下每一条数字均为 **2026-12-13 在真实硬件上亲自实测所得**（零估算，支持通过 `make bench-metal-shootout` / `make bench-cuda-shootout` 复测）：

#### NVIDIA A100-SXM4-40GB（CUDA SM 8.0，1,555 GB/s HBM2e）

| 类别 | 引擎与版本 | 权重 / 精度 | 实测吞吐 / 延迟 | 说明 |
| :--- | :--- | :--- | ---: | :--- |
| **LLM（`batch=1`）** | **`tensa 0.1.0`**（原生 CUDA，MTP `K=2`） | `Qwen4-35B-A3B`（`oQ4e-mtp`） | **236.9–251.8 tok/s** | 较 `vLLM` 单路快 **2.15×**；空闲显存 `0.00 GiB` |
| **LLM（`batch=1`）** | **`tensa 0.1.0`**（原生 CUDA，贪心无 MTP） | `Qwen4-35B-A3B`（`oQ4e-mtp`） | **195.4–200.1 tok/s** | 较 `vLLM` 单路快 **1.71×**，较 `Ollama` 快 **2.08×** |
| **LLM（`batch=8 / 16 / 32`）** | **`tensa 0.1.0`**（原生 CUDA 连续批处理） | `Qwen4-35B-A3B`（`oQ4e-mtp`，8-bit Dense） | **521.4 / 740.5 / 864.3 tok/s** | 16 条异构 Prompt（每层激活约 101 专家）；HTTP/SSE `b=16` 为 `593.6`（异构）/ `647.5 tok/s`（同构）；`16.4 s` 加载且可卸载回 `0.00 GiB` |
| **LLM（`batch=1`）** | **`vLLM 0.35.0`**（torch 2.14.0+cu130，CUDA Graph） | `Brian6145/Qwen4-35B-A3B-AWQ-INT4` | **116.5–117.1 tok/s** | 引擎初始化 `38.67 s`；常驻显存 `36.14 GiB` |
| **LLM（`batch=8 / 16`）** | **`vLLM 0.35.0`**（高并发批处理） | `Brian6145/Qwen4-35B-A3B-AWQ-INT4` | **697.7 / 1,174.4 tok/s** | `[prompt] * B` 同构 AWQ-INT4 Marlin Tensor Core MoE（单路 `87.2 / 73.4 tok/s`） |
| **LLM（`batch=1`）** | **`Ollama 0.40.22`**（libggml-cuda v13，全层 GPU） | `qwen3.5:35b`（40L 256 专家 Q4_K_M） | **96.1–96.2 tok/s** | 256t 贪心，CUDA Graph 复用 521 次 |
| **ASR（同一 `5.76 s` 音频）** | **`tensa 0.1.0`**（原生 CUDA 双轨） | `cohere-transcribe-2.0-nano` | **125.3–132.8 ms（`39.8×` 实时）** | 单次编码同时产出逐字+净化+口癖 Diff |
| **ASR（同一 `5.76 s` 音频）** | **`faster-whisper 1.2.1`**（CTranslate2 fp16） | `large-v3-turbo`（`beam=1 / 5`） | **158.1 / 218.9 ms（`36.4× / 26.3×` 实时）** | 模型加载 `2.16 s` |
| **ASR（同一 `5.76 s` 音频）** | **`PyTorch 2.14.0 + Transformers 5.24.1`** | `whisper-large-v3-turbo`（bf16） | **166.1–176.6 ms（`34.7×` 实时）** | 模型加载 `13.11 s` |

#### Apple M5 Pro 64 GB（Metal 4 NAX，307 GB/s LPDDR5X）

| 类别 | 引擎与版本 | 权重 / 精度 | 实测吞吐 / 延迟 | 说明 |
| :--- | :--- | :--- | ---: | :--- |
| **LLM（`batch=1`）** | **`tensa 0.1.0`**（原生 Metal 4，MTP `K=2`） | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **132.2 tok/s**（`<think>` `122.2`） | 较 `mlx-vlm` 快 **3.86×**；冷加载 `5.22 s`；`19.6 GiB` 裁剪显存 |
| **LLM（`batch=1`）** | **`tensa 0.1.0`**（原生 Metal 4，贪心无 MTP） | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **89.5 tok/s** | 不开 MTP 亦较 `mlx-vlm` 快 **2.62×** |
| **LLM（`batch=2 / 4`）** | **`tensa 0.1.0`**（原生 Metal 4 连续批处理） | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`（`dense_bits=4`） | **133.1 / 185.7 tok/s** | 较单路聚合吞吐提升 **2.20×**（16 步全一致）；HTTP/SSE `b=4` 实测 **`156.5 tok/s`**，卸载归零 `0.00 GiB` |
| **LLM（`batch=1`）** | **原 Rust+MLX 0.32.5**（同机实测） | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **99.4 tok/s**（`<think>` `77.0`） | 冷加载 `~15 s`；JSON Schema `65.8 tok/s` |
| **LLM（`batch=1`）** | **`mlx-vlm 0.8.4`**（Python，mlx 0.32.5） | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **31.9–34.2 tok/s** | 热缓存加载 `7.07 s`；峰值内存 `34.92 GiB` |
| **ASR（同一 `5.76 s` 音频）** | **`tensa 0.1.0`**（原生 Metal 4 双轨） | `cohere-transcribe-2.0-nano` | **197.6–210.3 ms（`29.1×` 实时）** | `6.24 s` 音频达 `31.7×` 实时；卸载回 `0.00 GiB` |
| **ASR（同一 `5.76 s` 音频）** | **`whisper.cpp`**（Homebrew Metal CLI） | `ggml-large-v3-turbo-q5_0.bin` | **262.8 ms 纯推理（`21.9×` 实时）** | 端到端 CLI（含 156 ms 加载）为 `547–607 ms`（`10.5×`） |
| **48 kHz TTS** | **`mlx-audio 0.6.10`**（Python，mlx 0.32.5） | `mlx-community/VoxCPM2-8bit` | **1.72–2.44 s（`2.36–3.08×` 实时）** | 加载 `2.00 s`；峰值 `3.09 GiB`（热态略快于当前 Metal 版） |
| **48 kHz TTS** | **`tensa 0.1.0`**（原生 Metal 4） | `mlx-community/VoxCPM2-8bit` | **3.04–3.28 s（`2.05–2.06×` 实时）** | 冷加载+首句 `1.19 s`；卸载彻底回收至 `0.00 GiB` |

### 3. 主流本地推理引擎架构与能力对比

| 引擎 | 运行时 / 二进制 | GPU 后端 | 单运行时覆盖模态 | 空闲显存占用 |
| :--- | :--- | :--- | :--- | ---: |
| **`tensa`** | 纯 Rust、零 Python、单一二进制 | Apple Metal 2/3/4 NAX + NVIDIA CUDA（NVRTC） | **7 大模态**（LLM/ASR/2×TTS/音乐/视频/SVG） | **0.00 GiB**（自动卸载） |
| **`Ollama`** | Go + llama.cpp / MLX | Metal + CUDA | LLM / VLM | TTL 卸载 |
| **`llama.cpp`** | C++（`llama-server`） | Metal + CUDA + Vulkan | LLM / VLM | 手动 / 槽位 |
| **`vLLM` / `SGLang`** | Python + PyTorch | CUDA（专注多卡高并发） | LLM / VLM | 预占 KV 显存池 |
| **`mlx-lm` / `mlx-audio`** | Python + MLX | 仅 Apple Silicon | 按模态分仓库 | 进程常驻 |
| **`LM Studio`** | Electron 桌面应用 | Metal + CUDA | LLM / VLM | 手动 |

### 3. 共享 `tensa-ops` CUDA 算子微基准（`cuda_bench`，A100-SXM4-40GB）

| 算子 | 维度 | 第 1 轮基线 | 最终优化版 | 加速比 | 核心优化手段 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`bf16_gemm`** | `M=2048, K=4096, N=4096` | `2,255 µs`（`30.47 TFLOPS`） | **`470.0 µs`（`146.20 TFLOPS`）** | **4.80×** | `128×128×32`、3 级 `cp.async` 单同步、`ldmatrix.x4` 寄存器双缓冲、CTA L2 swizzle |
| **`bf16_gemm`** | `M=1024, K=2048, N=4096` | `462.9 µs`（`37.11 TFLOPS`） | **`157.2 µs`（`109.32 TFLOPS`）** | **2.95×** | 同上 |
| **`qmm_8b`** | `M=512, K=4096, N=4096` | `1,488 µs`（`11.55 TFLOPS`） | **`337.0 µs`（`50.97 TFLOPS`）** | **4.41×** | `128×128×32` 向量化 `uint2` 反量化 + `cvt.rn.bf16x2` + Tensor Core MMA |
| **`qmm_4b`** | `M=512, K=4096, N=4096` | `900.9 µs`（`19.07 TFLOPS`） | **`283.7–317.1 µs`（`54.19–60.55 TFLOPS`）** | **2.84–3.18×** | `uint` 8-nibble 向量化反量化 + 3 级 `cp.async` + Tensor Core MMA |
| **`qmv_8b`** | `M=1, K=4096, N=4096` | `49.86 µs`（`357.9 GB/s`） | **`18.37–18.67 µs`（`955.6–971.1 GB/s`）** | **2.67–2.71×** | 跨分组并行 `uint4`+`uint2` 读取（100% 活跃通道、零除法） |
| **`qmv_4b`** | `M=1, K=4096, N=4096` | `35.27 µs`（`268.0 GB/s`） | **`18.00 µs`（`525.2 GB/s`）** | **1.96×** | 跨分组 16-nibble `uint2` + `uint4×2` 并行读取 |
| **`rmsnorm_bf16`** | `R=1024, D=4096` | `20.90 µs`（`803.1 GB/s`） | **`9.92–12.89 µs`（`1,302–1,692 GB/s`）** | **1.62–2.11×** | 128-bit `uint4` 向量化读写 + `cvt.rn.bf16x2` |
| **`bf16_gemv`** | `M=1, K=4096, N=4096` | `20.68 µs`（`1,623 GB/s`） | **`21.31 µs`（`1,575 GB/s`）** | 带宽打满 | 触及 A100 HBM2e（1,555 GB/s）+ L2 理论上限 |

---

## 快速开始

### Apple Silicon（macOS — 原生 Metal 4 NAX）

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# 构建内嵌 7 标签页 Tensa Studio 前端并安装统一 CLI 至 ~/.cargo/bin
make install

# 检查硬件与 Metal 4 NAX 后端（默认安静输出，无多余 INFO 日志）
tensa hardware

# 启动统一 API 服务（默认 127.0.0.1:8420，0.00 GiB 空闲显存）并自动打开 Studio
tensa serve --open
```

### NVIDIA GPU（Linux — 原生 CUDA SM80+ Tensor Cores）

仅需 NVIDIA 显卡驱动与运行时 `libnvrtc.so` + Rust 工具链，**编译期无需安装 CUDA SDK 或 `nvcc`**。

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# 编译支持全部 7 个模型家族原生 CUDA 的发布版
cargo build --release -p tensa-cli --features cuda

# 检查 NVIDIA 显卡、计算能力与 Tensor Core 支持
./target/release/tensa hardware

# 运行 tensa-ops CUDA 算子微基准测试
cargo run --release -p tensa-ops --features cuda --example cuda_bench

# 启动统一推理服务
./target/release/tensa serve --bind 0.0.0.0:8420
```

---

## 常用 CLI 命令

`README.md`、`README.zh-CN.md` 与 `docs/index.html` 中列出的每一条 `tensa` 命令都会在 `cargo test -p tensa-cli` 时自动经过 `clap` 真实解析校验，保证文档与 CLI 始终同步。

```bash
# 服务与显存生命周期管理
tensa serve --open                         # 启动统一服务（127.0.0.1:8420）并打开 Tensa Studio
tensa hardware                             # 查看 GPU 后端、显存与硬件能力
tensa --verbose hardware                   # 任一 CLI 命令附加 --verbose 开启 INFO 诊断日志
tensa models                               # 查看已注册模型与驻留状态
tensa ps                                   # 查看常驻模型、显存占用、租约与空闲时间
tensa load qwen4-35b-a3b                   # 手动预加载指定模型
tensa unload --all                         # 卸载全部模型并释放显存
tensa pull --list                          # 查看内置可下载模型预设

# 多模态推理命令
tensa chat "用两句话解释 Rust 的所有权机制。"
tensa tts --model voxcpm2-8bit "你好，这是纯 Rust 原生 GPU 推理平台 Tensa。" -o out.wav
tensa tts --model indextts-2.5 --ref-audio out.wav --emo "happy:0.7" "支持八维情绪控制与音色克隆。" -o cloned.wav
tensa asr out.wav --dual                   # 单次编码双轨逐字/净化转写与口癖提取
tensa music --preset lofi-chill -o track.wav
tensa video "金色阳光穿过秋日森林" --frames 97 -o clip.mp4
tensa svg icon.png --max-tokens 1024 -o icon.svg
tensa jobs                                 # 查看或管理异步生成任务
```

---

## 仓库架构

```text
tensa/
├── crates/
│   ├── core/          # 后端抽象 Trait、后端无关泛型 ModelRuntime<B>、ScratchArena、直接 pread SafetensorsRepo
│   ├── metal/         # Apple Metal 2/3/4 NAX 后端（AOT metallib、MTLResidencySet、CommandBatch）
│   ├── metal-build/   # 编译期 Metal 3.2 + Metal 4.0 NAX 着色器构建器
│   ├── cuda/          # NVIDIA CUDA 后端（cudarc 驱动 API、NVRTC 即时编译、统一 HBM 管理、CUDA Graph DAG 缓存）
│   ├── ops/           # 共享 BF16/FP32/Q8/Q4 算子库（Metal 4 NAX + CUDA SM80 cp.async/ldmatrix MMA）
│   ├── runtime/       # 按需 ModelManager（singleflight 加载、TTL/LRU 驱逐、租约、Jobs 与 Artifacts）
│   ├── server/        # 统一 Axum HTTP/SSE 服务端 + 开闭原则 CapabilityPlugin / PluginRegistry
│   └── tensa/         # 统一门面与 DefaultBackend 选择器（macOS 为 Metal，--features cuda 为 CUDA）
├── models/            # 7 大模型家族（qwen4 / cohere-asr / voxcpm / index-tts / ace-music / ltx / unlimited-svg）
└── apps/
    ├── cli/           # 统一 `tensa` 单二进制 CLI
    └── studio/        # 内嵌 7 标签页 React 19 + Tailwind CSS v4 Tensa Studio
```

---

## 许可证

MIT License — 详见 [LICENSE.md](LICENSE.md)。

Copyright © 2025–2026 Tyr Chen
