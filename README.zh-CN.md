<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/tensa/">项目官网</a> · <a href="https://github.com/tyrchen/tensa/releases">发布版本</a>
</p>

# tensa

[![Release](https://img.shields.io/github/v/release/tyrchen/tensa?color=D97757&label=release)](https://github.com/tyrchen/tensa/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/tensa/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-SM80%2B%20Tensor%20Cores-76B900)](https://tyrchen.github.io/tensa/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**纯 Rust、零 Python、零 MLX 的原生多模态 GPU 推理平台——原生支持 Apple Silicon（Metal 2/3/4 NAX）与 NVIDIA GPU（CUDA SM80+ Tensor Cores），将 7 大多模态模型家族统一收敛到单个 `tensa` CLI、按需显存调度引擎、OpenAI/Anthropic/多模态统一 API 服务与内嵌 7 标签页 Tensa Studio 前端中。**

`tensa` 冷启动仅占 **0.00 GiB GPU 显存**，在首次请求时按需拉起任意模型家族，全仓共享同一套 GPU 设备上下文（macOS 上为 `MetalContext`，Linux 上为 `CudaContext`）与共享算子库（`tensa-ops`），支持按空闲 TTL、显存预算 LRU 自动驱逐或 `tensa unload --all` 即时释放显存至 `0.00 GiB`。

---

## 支持的 7 大多模态模型家族

全部 7 个模型家族均原生支持 **Apple Metal（Metal 2/3/4 NAX）** 与 **NVIDIA CUDA（NVRTC + SM80+ Tensor Cores + CUDA Graph）**，所有模型、运行时、服务端与 CLI crate 均强制开启 `#![forbid(unsafe_code)]`。

| 模型家族 | 核心能力 | 默认权重 | 关键特性 |
| :--- | :--- | :--- | :--- |
| **`qwen4`** | **大语言模型 / 推理 / 编程** | `Qwen4-35B-A3B-oQ4e-mtp` | 40 层 GDN+QSA+PLE+MoE 混合架构、单 CB Lightning MTP（`K=2`）、`llguidance` GPU 语法约束、6.5 ms `/v1/state/fork` 状态分叉、加载期中英词表裁剪 |
| **`cohere-asr`** | **语音识别与精准对齐（ASR）** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer 编码器 + 自回归解码器、10 ms 词级强制对齐、单次编码双轨逐字/净化对比与口癖提取 |
| **`voxcpm`** | **零样本高保真语音合成（48 kHz）** | `mlx-community/VoxCPM2-8bit` | 48 kHz 流式神经语音合成、自然语言音色设计（`--instruct`）、零样本与续写克隆 |
| **`index-tts`** | **情感导演语音合成（TTS）** | `yunfengwang/IndexTTS-2.5-mlx` | 8 类情绪向量控制与 `[[emo=...]]` 导演脚本、`.itts_voice` 音色库、GPT + CFM DiT + BigVGANv2 声码器 |
| **`ace-music`** | **全曲立体声音乐生成** | `ACE-Music-V1-Flash` | 提示词与歌词驱动完整音乐生成、精选风格预设、LM + DiT + Audio VAE |
| **`ltx`** | **音视频联合生成** | `LTX-2.5` | 同步视频与音频扩散生成、Gemma 文本编码器、INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`unlimited-svg`** | **图像语义矢量化（Image-to-SVG）** | `baidu/Unlimited-SVG` | DeepEncoder（SAM-ViT-B + CLIP-L-14）+ 64 专家 Top-6 MoE 语言模型，直接输出语义分组的矢量 `<svg>` |

---

## 核心亮点

- **单一 `tensa` CLI 与按需加载/卸载显存治理**：`tensa serve` 启动时零模型常驻（`0.00 GiB`），首请求自动并发合并加载（`singleflight`），空闲超期或触及显存预算自动 LRU 卸载，支持随时执行 `tensa unload --all` 将显存彻底归还系统。
- **Apple Metal 4 NAX 与 NVIDIA CUDA SM80+ 双后端算子复用**：
  - **Apple Silicon**：AOT 编译 Metal 4.0 NAX（`mpp::tensor_ops::matmul2d`）+ Metal 3.2 便携回退、`MTLResidencySet` 权重锁定、直接 `pread` 并行加载。
  - **NVIDIA CUDA**：运行期 NVRTC 即时编译（编译期无需安装 CUDA Toolkit），全仓覆盖 **249+ 个 CUDA 内核**，集成 SM80+ 3 级 `cp.async` 流水线、XOR 无 Bank 冲突共享内存、`ldmatrix.x4` 寄存器双缓冲、`mma.sync.aligned.m16n8k16`、CTA L2 swizzling、Implicit-GEMM 分块 `Conv1d`/`ConvTranspose1d` 以及自动 **CUDA Graph DAG 捕获与回放**。
- **面向开闭原则（OCP）的可扩展插件架构**：通过后端无关的泛型 `ModelRuntime<B>`（`crates/core/src/model_runtime.rs`）与 `CapabilityPlugin` / `PluginRegistry`（`crates/server/src/plugin.rs`）注册新模型家族，无需修改核心运行时与服务端路由。
- **内嵌 7 标签页 Tensa Studio 工作台**：React 19 + Tailwind CSS v4 统一底座（`apps/studio`，经 `rust-embed` 内嵌进单一二进制），一处集成 **Chat / Speech / Transcribe / Music / Video / SVG / Models** 七大页面与浅色/深色主题切换。
- **开箱即用的标准协议兼容**：
  - **OpenAI**：`/v1/chat/completions`、`/v1/responses`、`/v1/audio/speech`、`/v1/audio/transcriptions`、`/v1/models`
  - **Anthropic（直连 Claude Code）**：`/v1/messages`（原生 `thinking` / `redacted_thinking`）、`/v1/messages/count_tokens`
  - **多模态媒体与运行时**：`/v1/music/generations`、`/v1/video/generations`、`/v1/svg/vectorize`、`/v1/jobs/{id}`（SSE 进度流与取消）、`/v1/artifacts/{id}`、`/v1/state/fork`、`/v1/models/{id}/{load,unload}`。

---

## 性能实测

### 1. NVIDIA A100-SXM4-40GB（原生 CUDA SM80+ Tensor Cores）

以下数据均在 **NVIDIA A100-SXM4-40GB**（`SM 8.0，108 SMs，40 GiB HBM2e`）单进程 `tensa serve --features cuda` 下真实权重端到端实测获得（4 个模型依次按需加载驻留，最后 `tensa unload --all` 彻底回收至 `0.00 GiB`）。

#### 多模态端到端吞吐对比（优化前 → 优化后）

| 模型家族 | 实测负载（温启动） | 第 1 轮 CUDA 基线 | 最终优化版 CUDA | 加速比 / 说明 |
| :--- | :--- | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`**（`native`） | 贪心解码（256t / 64t） | — | **195.4–200.1 tok/s** | CUDA Graph DAG + 融合 HC/MoE 内核 |
| **`Qwen4-35B-A3B`**（`native`） | Lightning MTP `K=2`（LRU / 重构 / 中文 Rust） | — | **236.9–251.8 tok/s** | 与 Metal 黄金基准一致（Top-1 ≥ 0.95） |
| **`VoxCPM2-8bit`** | 48 kHz 语音合成（5.0–5.8s 音频） | `2.805 s`（`2.05×` 实时） | **`1.270–1.346 s`（`3.91–3.92×` 实时）** | **提速 1.91×**（并行分组量化 QMV） |
| **`Cohere Transcribe 2.0 Nano`** | 双轨逐字+净化 ASR（5.0–5.8s 音频） | `164.1 ms`（`519.5 tok/s`，`35.1×` 实时） | **`125.3–132.8 ms`（`664.7–685.4 tok/s`，`39.6–39.8×` 实时）** | 编码器 13.2 ms + 解码器 84.6 ms |
| **`IndexTTS-2.5`** | 零样本音色克隆（`--ref-audio` + GPT + CFM + BigVGANv2） | `5.487 s` | **`4.219–4.413 s`** | **提速 1.28×**（64×64×16 Implicit-GEMM 分块卷积） |
| **`Unlimited-SVG`**（`Q8`） | DeepEncoder SAM+CLIP + 64 专家 MoE 矢量化 | `3.627 s`（`298.2 tok/s`） | **`3.018–3.220 s`（解码 `303.8 tok/s`）** | 解码速度较 M5 Pro（225.1 tok/s）**快 35%** |
| **按需显存回收** | `tensa unload --all`（4 模型并发驻留） | `10.91 GiB -> 0.00 GiB` | **`10.91 GiB -> 0.00 GiB`** | 零泄漏彻底释放（`0/4` 驻留） |

#### 共享 `tensa-ops` CUDA 算子微基准（`cuda_bench`，A100-SXM4-40GB）

| 算子 | 维度 | 第 1 轮基线 | 最终优化版 | 加速比 | 核心优化手段 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`bf16_gemm`** | `M=2048, K=4096, N=4096` | `2,255 µs`（`30.47 TFLOPS`） | **`470.0 µs`（`146.20 TFLOPS`）** | **4.80×** | `128×128×32`、3 级 `cp.async` 单同步、`ldmatrix.x4` 寄存器双缓冲、CTA L2 swizzle |
| **`bf16_gemm`** | `M=1024, K=2048, N=4096` | `462.9 µs`（`37.11 TFLOPS`） | **`157.2 µs`（`109.32 TFLOPS`）** | **2.95×** | 同上 |
| **`bf16_gemm`** | `M=512, K=2048, N=2048` | `135.3 µs`（`31.75 TFLOPS`） | **`64.26 µs`（`66.84 TFLOPS`）** | **2.11×** | 同上 |
| **`qmm_8b`** | `M=512, K=4096, N=4096` | `1,488 µs`（`11.55 TFLOPS`） | **`337.0 µs`（`50.97 TFLOPS`）** | **4.41×** | `128×128×32` 向量化 `uint2` 反量化 + `cvt.rn.bf16x2` + Tensor Core MMA |
| **`qmm_4b`** | `M=512, K=4096, N=4096` | `900.9 µs`（`19.07 TFLOPS`） | **`283.7–317.1 µs`（`54.19–60.55 TFLOPS`）** | **2.84–3.18×** | `uint` 8-nibble 向量化反量化 + 3 级 `cp.async` + Tensor Core MMA |
| **`qmv_8b`** | `M=1, K=4096, N=4096` | `49.86 µs`（`357.9 GB/s`） | **`18.37–18.67 µs`（`955.6–971.1 GB/s`）** | **2.67–2.71×** | 跨分组并行 `uint4`+`uint2` 读取（100% 活跃通道、零除法） |
| **`qmv_4b`** | `M=1, K=4096, N=4096` | `35.27 µs`（`268.0 GB/s`） | **`18.00 µs`（`525.2 GB/s`）** | **1.96×** | 跨分组 16-nibble `uint2` + `uint4×2` 并行读取 |
| **`rmsnorm_bf16`** | `R=1024, D=4096` | `20.90 µs`（`803.1 GB/s`） | **`9.92–12.89 µs`（`1,302–1,692 GB/s`）** | **1.62–2.11×** | 128-bit `uint4` 向量化读写 + `cvt.rn.bf16x2` |
| **`bf16_gemv`** | `M=1, K=4096, N=4096` | `20.68 µs`（`1,623 GB/s`） | **`21.31 µs`（`1,575 GB/s`）** | 带宽打满 | 触及 A100 HBM2e（1,555 GB/s）+ L2 理论上限 |
| **`f32_gemv`** | `M=1, K=1024, N=4096` | `8.02 µs`（`2,095 GB/s`） | **`10.07 µs`（`1,669 GB/s`）** | 带宽打满 | 触及 HBM2e + L2 理论上限 |

### 2. Apple M5 Pro 64 GB（原生 Metal 4 NAX AOT）

以下数据在 **Apple M5 Pro（64 GB 统一内存，307 GB/s LPDDR5X，macOS 27.0.1，零 MLX 原生 Metal 4 AOT）** 上实测获得：

| 模型 / 场景 | 指标 | 实测结果 | 说明 |
| :--- | :--- | ---: | :--- |
| **`Qwen4-35B-A3B`**（`--dense-bits 4, K=2`） | HTTP/SSE 贪心解码（256t） | **132.2 tok/s** | 相比原 MLX（99.4 tok/s）**+33.0%**，冷加载 5.1–5.7 s |
| **`Qwen4-35B-A3B`**（`--dense-bits 4, K=2`） | Anthropic `<think>` 推理流 | **122.2 tok/s** | 相比原 MLX（77.0 tok/s）**+58.7%** |
| **`Qwen4-35B-A3B`**（`--dense-bits 4, K=2`） | 超长上下文 Prefill（`6.4K` / `67.4K`） | **1,135 / 1,058 tok/s** | M5 NAX 分组 MoE 提速 7.97×；67.4K 下解码仍达 `119.9 tok/s`（100% 召回） |
| **`Qwen4-35B-A3B`**（`--profile compact`） | 加载期安全裁剪（`zh-en` + 4b `lm_head` + 3b PLE） | **19.6 GiB Wired**（`-38.8%`） | 冷加载 7.14 s，LRU 119.4 / 中文 Rust 105.5 tok/s |
| **`Qwen4-35B-A3B`** | GPU 混合状态分叉（`/v1/state/fork`） | **6.51 ms**（2 路） | 无损 `ushort4` 拷贝 DeltaNet + QSA KV + PLE + MTP 状态 |
| **`Qwen4-35B-A3B`** | JSON Schema（`llguidance` GPU 掩码） | **81.6 tok/s** | 100% 严格符合 Schema |
| **`Unlimited-SVG`**（`Q8`） | 语义 SVG 解码与按需卸载 | **225.1 tok/s** | `0.00 GiB` 冷启动 -> `5.03 GiB` 驻留 -> `tensa unload --all` 归零 |

---

## 快速开始

### Apple Silicon（macOS — 原生 Metal 4 NAX）

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# 构建内嵌 7 标签页 Tensa Studio 前端（可选）并安装统一 CLI
make studio-build
cargo install --path apps/cli

# 检查硬件与 Metal 4 NAX 后端
tensa hardware

# 启动统一 API 服务与 Studio（0.00 GiB 空闲显存）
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
./target/release/tensa serve --bind 0.0.0.0:8080
```

---

## 常用 CLI 命令

```bash
# 服务与显存生命周期管理
tensa serve --open                         # 启动统一服务并打开 Tensa Studio
tensa hardware                             # 查看 GPU 后端、显存与硬件能力
tensa models                               # 查看已注册模型与驻留状态
tensa ps                                   # 查看常驻模型、显存占用、租约与空闲时间
tensa load qwen4-35b-a3b                   # 手动预加载指定模型
tensa unload --all                         # 卸载全部模型并释放显存

# 多模态推理命令
tensa chat "用两句话解释 Rust 的所有权机制。"
tensa tts --model voxcpm2-8bit "你好，这是纯 Rust 原生 GPU 推理平台 Tensa。" -o out.wav
tensa tts --model indextts-2.5 --ref-audio out.wav --emo "happy:0.7" "支持八维情绪控制与音色克隆。" -o cloned.wav
tensa asr out.wav --dual                   # 单次编码双轨逐字/净化转写与口癖提取
tensa music --preset lofi-chill -o track.wav
tensa video "金色阳光穿过秋日森林" --frames 97 -o clip.mp4
tensa svg icon.png --max-tokens 1024 -o icon.svg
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
