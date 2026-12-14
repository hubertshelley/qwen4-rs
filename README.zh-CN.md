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

### 1. 全部 7 大模型家族真机端到端实测（Apple M5 Pro Metal 4 NAX 与 NVIDIA A100-SXM4-80GB CUDA）

以下 `tensa` 数据均通过单一零 Python Rust 二进制在真实硬件上直接测得，且每个模型均已验证 `tensa unload --all` 彻底回收至 `0.00 GiB`（原始日志存档于 [`benchmarks/results/2026-12-13-a100-80gb-full-7models.json`](benchmarks/results/2026-12-13-a100-80gb-full-7models.json)）：

| 模型家族 | 实测负载（温启动） | Apple M5 Pro 64 GB（Metal 4 NAX） | NVIDIA A100-SXM4-80GB（CUDA SM80） | 显存与亮点 |
| :--- | :--- | ---: | ---: | :--- |
| **`Qwen4-35B-A3B`** | HTTP/SSE 单路与连续批处理 | **132.2（`B=1`）· 310.0 / 370.6（`B=8` MTP）· 240.8 / 338.6（HTTP）** | **257.5（`B=1`）· 1,185.1（`B=16`）· 1,648.1 / 2,275.1（`B=32` HTTP）· 3,295.2（引擎）** | `0.00 GiB` 彻底卸载 · 40GB A100 冷 MoE 达 **84.6% 带宽峰值**（`1,316 GB/s`）· 全档位大幅领先 vLLM |
| **`VoxCPM2-8bit`** | 48 kHz 语音合成（5.3–6.4 s 音频） | **`3.04–3.28 s`（`2.06×` 实时，`3.06 GiB`）** | **`1.34–1.62 s`（`3.94–3.96×` 实时）** | `3.58 GiB -> 0.00 GiB` · 跨分组并行 QMV 使 A100 速度翻倍 |
| **`Cohere Transcribe 2.0 Nano`** | 单次编码双轨逐字+净化 ASR | **`196.7–199.7 ms`（`31.7×` 实时，`1.17 GiB`）** | **`125.3 ms` 引擎（`39.8×`）· `390 ms` CLI 端到端** | `1.57 GiB -> 0.00 GiB` · 一字不差转写 + 双轨口癖 Diff |
| **`IndexTTS-2.5`** | 零样本音色克隆 + BigVGANv2 | **`4.37–4.40 s`（`0.84×` 实时，`2.15 GiB`）** | **`5.19 s` / `5.50 s` 音频（`1.06×` 实时）** | `2.07 GiB -> 0.00 GiB` · A100 上零样本克隆突破实时倍率 |
| **`Unlimited-SVG`**（`Q8`） | DeepEncoder SAM+CLIP + 64 专家 MoE | **`225.1 tok/s`（`7.25 s`，`5.03 GiB`）** | **`303.8 tok/s`（端到端 `3.02–3.22 s`）** | `5.78 GiB -> 0.00 GiB` · SM80 Tensor Core 视觉编码提速 2.4× |
| **`ACE-Music-V1-Flash`** | 48 kHz 立体声音乐生成 | 原生 Metal 4 NAX 支持 | **`49.0 s`（15 s）· `79.6 s`（30 s，`0.38×` 实时）** | `7.35 GiB -> 0.00 GiB` · 48 kHz 立体声 WAV，LM + DiT + Audio VAE |
| **`LTX-2.5`**（`22B INT8`） | 音视频联合扩散 + 48 kHz 立体声 AAC | 原生 Metal 4 NAX 支持 | **`14.9 s`（`draft 25f`）· `29.7 s`（`balanced 49f`）** | `37.1 GiB -> 0.00 GiB` · `384×256` 与 `768×512` @ 24 fps + 立体声 AAC MP4 |
| **按需显存回收** | `tensa unload --all` | **`-> 0.00 GiB`**（`0` 驻留） | **`-> 0.00 GiB`**（`deviceAllocatedBytes: 0`） | 全部 7 大模型均验证零泄漏彻底回收 |

### 2. 同机实测竞品横向对比（原始 JSON 存档于 [`benchmarks/results/`](benchmarks/README.md)）

以下每一条数字均为 **2026-12-13 在真实硬件上亲自实测所得**（零估算，支持通过 `make bench-metal-shootout` / `make bench-cuda-shootout` 复测）：

#### NVIDIA A100-SXM4-80GB — 同机 OpenAI HTTP/SSE 并发大比拼（`tensa serve` vs `vllm serve 0.35.0`）

同一台机器（`NVIDIA A100-SXM4-80GB`，CUDA `13.0`）、同一个 OpenAI 流式 HTTP/SSE 客户端（`max_tokens=256`，`temperature=0.0`，完整归档见 [`benchmarks/results/2026-12-13-a100-80gb-marlin-batched-mtp.json`](benchmarks/results/2026-12-13-a100-80gb-marlin-batched-mtp.json)）：

| 并发负载（HTTP/SSE） | **`tensa serve 0.1.0`**（Marlin + 融合单图 Batched MTP `K=1`，无损 8-bit Dense） | **`vllm serve 0.35.0`**（`AWQ-INT4` Marlin） | 对比结论 |
| :--- | ---: | ---: | :--- |
| **启动 / 加载耗时** | **`19.8 s`**（含 `4.79 s` GPU Marlin 权重重排） | `176.8 s`（`131.9 s` 重排 + `44.9 s` 初始化） | **`tensa` 热加载快 8.9×** |
| **常驻显存 / 卸载** | **`33.0 GiB -> 0.00 GiB`**（`cuMemPoolTrimTo(0)`） | `77.0 GiB`（永久锁定） | **`tensa` 可 100% 释放显存** |
| **`B = 1` 单路** | **`231.8–257.5 tok/s`**（TTFT `16.1–23.4 ms`，MTP `K=2`） | `127.0 tok/s`（`2.015 s`） | **`tensa` 快 1.83–2.03×** |
| **`B = 4` 异构并发** | **`495.6 tok/s`**（`123.9 /路`，TTFT `63.0 ms`） | `268.4 tok/s`（`67.1 /路`） | **`tensa` 快 1.85×** |
| **`B = 8` 异构并发** | **`745.5 tok/s`**（`93.2 /路`，TTFT `99.1 ms`） | `501.7 tok/s`（`62.7 /路`） | **`tensa` 快 1.49×** |
| **`B = 16` 异构并发** | **`1,075.0 tok/s`**（`67.2 /路`，TTFT `203.6 ms`） | `867.3 tok/s`（`54.2 /路`） | **`tensa` 快 1.24×** |
| **`B = 32` 异构并发** | **`1,428.2 tok/s`**（`44.6 /路`，TTFT `378.6 ms`） | — | 端到端 HTTP/SSE 突破 1.4k tok/s |
| **`B = 8` 同构突发** | **`1,161.0 tok/s`**（`145.1 /路`，TTFT `52.3 ms`） | `782.4 tok/s`（`97.8 /路`） | **`tensa` 快 1.48×** |
| **`B = 16` 同构突发** | **`1,760.6 tok/s`**（`110.0 /路`，TTFT `96.8 ms`） | `1,417.5 tok/s`（`88.6 /路`） | **`tensa` 快 1.24×** |
| **`B = 32` 同构突发** | **`2,260.8 tok/s`**（`70.7 /路`，TTFT `184.2 ms`） | — | 端到端 HTTP/SSE 突破 2.26k tok/s |
| **`B = 32` 原生引擎峰值** | **`1,951.3` 异构 / `2,811.7 tok/s` 同构**（MTP `K=1`） | — | 非 MTP：`1,725.5` 异构 / `2,419.0` 同构（`EXACT`） |

#### NVIDIA A100-SXM4-40GB（`1,555 GB/s`）— CUDA Roofline v2（`2026-12-14`，[`benchmarks/results/2026-12-14-a100-40gb-roofline-v2.json`](benchmarks/results/2026-12-14-a100-40gb-roofline-v2.json)）

即使在带宽比 A100-80GB 低 **31%** 的 A100-40GB（`1,555 GB/s`）上，**CUDA Roofline v2**（SM80 `lop3.b32 + fma.rn.bf16x2` 向量化 4-bit 反量化、Split-Queue 4-Warp `BN_OUT=32/BN=64` Marlin MoE + L2 热点 FP32 `atomicAdd`、单图 Batched MTP `K=2`、槽表间接 `last_h` gather/scatter 永恒稳定图、Packed Multi-Prompt Batch Prefill，以及可选 `TENSA_GDN_STATE_DTYPE=fp16` 与 4-bit Dense Marlin）全面反超上一轮 80GB A100 的端到端 HTTP/SSE 与引擎峰值：

| 负载（A100-SXM4-40GB，`1,555 GB/s`） | 默认无损 8b + FP32 GDN | Native 8b + FP16 GDN (`TENSA_GDN_STATE_DTYPE=fp16`) | 4b Dense Marlin + FP16 GDN | 同机 `vLLM 0.35.0`（`AWQ-INT4`） |
| :--- | ---: | ---: | ---: | ---: |
| **HTTP/SSE `B = 1` 单路（MTP `K=2`）** | **`238.7 tok/s`**（TTFT `29.3 ms`） | — | — | `117.1 tok/s`（`tensa` **2.04–2.15×**） |
| **HTTP/SSE `B = 4` 异构（自动 `K=2`）** | **`504.5 tok/s`**（TTFT `68.5 ms`） | — | — | — |
| **HTTP/SSE `B = 8` 异构（自动 `K=2`）** | **`775.7 tok/s`**（TTFT `146.0 ms`） | — | — | `697.7 tok/s` *（同题）* |
| **HTTP/SSE `B = 16` 异构 / 同题** | **`1,132.7` / `1,589.3 tok/s`** | **`1,185.1 tok/s`**（异构） | — | `1,174.4 tok/s` *（同题）* |
| **HTTP/SSE `B = 32` 异构 / 同题** | — | **`1,648.1` / `2,275.1 tok/s`** | — | *（vLLM 加载即占 `36.1 GiB`）* |
| **原生引擎峰值（`B = 16 / 32 / 64`）** | **`1,361.0` 异 / `2,122.7` 同（`B=16`）** | **`2,102.4` 异 / `3,061.9` 同（`B=32`）** | **`2,365.5` 异 / `3,295.2` 同（`B=64`）** | 40 层冷 MoE **`12.16 ms`（84.6% 带宽）** |
| **Packed Prefill（`B=16`, 443 tok）/ 卸载** | **`103.5 ms`（`6.47 ms/路`）· `0.00 GiB`** | **`0.00 GiB`**（`565 ms` 优雅退出） | **`0.00 GiB`** | 永久锁定 `36.14 GiB` |

A100-SXM4-40GB 同机基线补充：`Ollama 0.40.22`（`qwen3.5:35b` Q4_K_M 单路）：**`96.2 tok/s`**（`tensa` 快 `2.7×`）；**ASR（同一 `5.76 s` 音频）**：`tensa` Cohere 双轨 **`125.3 ms`（`39.8×` 实时）** vs `faster-whisper 1.2.1`（`beam=1`：`158.1 ms` / `36.4×`；`beam=5`：`218.9 ms` / `26.3×`）vs `PyTorch 2.14 + Transformers`（`166.1 ms` / `34.7×`，仅加载耗时 `13.11 s`）。

#### Apple M5 Pro 64 GB（Metal 4 NAX，307 GB/s LPDDR5X）

| 类别 | 引擎与版本 | 权重 / 精度 | 实测吞吐 / 延迟 | 说明 |
| :--- | :--- | :--- | ---: | :--- |
| **LLM（`batch=1`）** | **`tensa 0.1.0`**（原生 Metal 4，MTP `K=2`） | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **132.2 tok/s**（`<think>` `122.2`） | 较 `mlx-vlm` 快 **3.86×**；冷加载 `5.22 s`；`19.6 GiB` 裁剪显存 |
| **LLM（`batch=1`）** | **`tensa 0.1.0`**（原生 Metal 4，贪心无 MTP） | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **89.5 tok/s** | 不开 MTP 亦较 `mlx-vlm` 快 **2.62×** |
| **LLM（`batch=2 / 4 / 8`）** | **`tensa 0.1.0`**（原生 Metal 4 NAX + Batched MTP `K=1`） | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | **176.0 / 221.4 / 310.0 tok/s**（同 Prompt **370.6**） | 较单路聚合提升 **3.63–4.33×**（非 MTP `237.3`）；HTTP/SSE `b=8`（无损 8b 稠密）实测 **`240.8` 异构 / `338.6` 同 Prompt**，卸载归零 `0.00 GiB` |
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

### 4. 共享 `tensa-ops` CUDA 算子微基准（`cuda_bench`，A100-SXM4-40GB）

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
