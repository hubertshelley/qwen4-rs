<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/tensa/">多 Tab 交互式评测官网</a> · <a href="https://github.com/tyrchen/tensa/releases">发布版本</a>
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
| **`qwen4`** | **大语言模型 / 推理 / 编程** | `Qwen4-35B-A3B-oQ4e-mtp` | 40 层 GDN+QSA+HC+PLE+MoE 混合架构、贪心与非贪心（`temp>0`）无损单图 Batched MTP（`K∈{0,1,2}`）、Per-Row INT8 GDN 状态（`-74.6%`）、Fork/Join 双分支 MoE CUDA 图、1-Step CPU-GPU 异步重叠、打包预填充、`llguidance` GPU 语法约束、6.51 ms `/v1/state/fork` |
| **`cohere-asr`** | **语音识别与精准对齐（ASR）** | `CohereLabs/cohere-transcribe-2.0-nano` | Conformer 编码器 + 自回归解码器、10 ms 词级强制对齐、单次编码双轨逐字/净化对比与口癖提取 |
| **`voxcpm`** | **零样本高保真语音合成（48 kHz）** | `mlx-community/VoxCPM2-8bit` | 48 kHz 流式神经语音合成、自然语言音色设计（`--instruct`）、零样本与续写克隆 |
| **`index-tts`** | **情感导演语音合成（TTS）** | `yunfengwang/IndexTTS-2.5-mlx` | 8 类情绪向量控制与 `[[emo=...]]` 导演脚本、`.itts_voice` 音色库、GPT + CFM DiT + Implicit-GEMM BigVGANv2 声码器 |
| **`ace-music`** | **全曲立体声音乐生成** | `ACE-Music-V1-Flash` | 提示词与歌词驱动 48 kHz 立体声完整音乐生成、精选风格预设、LM + DiT + 立体声 Audio VAE |
| **`ltx`** | **音视频联合生成** | `LTX-2.5`（`22B` INT8） | 同步视频与 48 kHz 立体声 AAC 扩散生成、Gemma 文本编码器、INT8-ConvRot + FWHT + Tensor Core FlashAttention-2 + 3D VAE |
| **`unlimited-svg`** | **图像语义矢量化（Image-to-SVG）** | `baidu/Unlimited-SVG`（`Q8`） | DeepEncoder（SAM-ViT-B + CLIP-L-14）+ 64 专家 Top-6 MoE 解码器，直接输出语义分层 `<svg>` 并支持 SSE 实时流式绘制 |

---

## 核心亮点

- **单一 `tensa` CLI 与零常驻按需显存治理**：`tensa serve` 启动时零模型常驻（`0.00 GiB`），首请求自动并发合并加载（`singleflight`），空闲超期或触及显存预算自动 LRU 卸载，支持随时执行 `tensa unload --all` 将显存彻底归还系统。普通 CLI 命令默认安静输出（不打 `INFO` 日志），需要诊断时传入 `--verbose` 或 `RUST_LOG=info`。
- **Apple Metal 4 NAX 与 NVIDIA CUDA SM80+ 双后端算子复用**：
  - **Apple Silicon**：AOT 编译 Metal 4.0 NAX（`mpp::tensor_ops::matmul2d`）+ Metal 3.2 便携回退、紧凑 `BM=8/16` 批处理内核、`MTLResidencySet` 权重锁定、直接 `pread` 并行加载。
  - **NVIDIA CUDA**：运行期 NVRTC 即时编译（编译期无需安装 CUDA Toolkit），全仓覆盖 **249+ 个 CUDA 内核**，集成 SM80+ `lop3.b32 + fma.rn.bf16x2` 向量化 4-bit 反量化、Split-Queue 混合持久 Marlin MoE（`12.16 ms` = **84.6% A100-40GB HBM2e 峰值带宽**）、3 级 `cp.async` 流水线、`ldmatrix.x4` 寄存器双缓冲、`mma.sync.aligned.m16n8k16`、Implicit-GEMM 分块 `Conv1d`/`ConvTranspose1d` 以及 100% 恒定槽表间接 **CUDA Graph DAG 捕获与回放**。
- **面向开闭原则（OCP）的可扩展插件架构**：通过后端无关的泛型 `ModelRuntime<B>`（`crates/core/src/model_runtime.rs`）与 `CapabilityPlugin` / `PluginRegistry`（`crates/server/src/plugin.rs`）注册新模型家族，无需修改核心运行时与服务端路由。
- **内嵌 7 标签页 Tensa Studio 工作台**：React 19 + Tailwind CSS v4 统一底座（`apps/studio`，经 `rust-embed` 内嵌进单一二进制），一处集成 **Chat / Speech / Transcribe / Music / Video / SVG / Models** 七大页面与浅色/深色主题切换。
- **开箱即用的标准协议兼容**（默认监听 `127.0.0.1:8420`）：
  - **OpenAI**：`/v1/chat/completions`、`/v1/responses`、`/v1/completions`、`/v1/audio/speech`、`/v1/audio/transcriptions`、`/v1/models`
  - **Anthropic（直连 Claude Code）**：`/v1/messages`（原生 `thinking` / `redacted_thinking`）、`/v1/messages/count_tokens`
  - **多模态媒体与运行时**：`/v1/music/generations`、`/v1/videos/generations`、`/v1/svg/vectorize`、`/v1/svg/trace/stream`、`/v1/jobs/{id}`（SSE 进度流与取消）、`/v1/artifacts/{id}`（异步流式文件传输）、`/v1/state/fork`、`/v1/runtime/status`、`/v1/runtime/models`、`/v1/runtime/models/load`、`/v1/runtime/models/unload`。

---

## 性能实测（严格同口径分队列对比）

完整多 Tab 交互式可视化图表与各模型用法指南请查看 **[Tensa GitHub Pages](https://tyrchen.github.io/tensa/#models-hub)**。下文所有数据均在**真实硬件直接实测**并归档于 [`benchmarks/results/`](benchmarks/README.md)。

> **同口径阅读原则（绝不混用口径）：**
> - **硬件绝不混比**：`A100-SXM4-80GB`（`2,039 GB/s`）、`A100-SXM4-40GB`（`1,555 GB/s`）与 `Apple M5 Pro 64 GB`（`307 GB/s`）始终分队列独立呈现。
> - **协议层绝不混排**：端到端 **HTTP/SSE**（`tensa serve`，含分词、Prefill、调度与流式传输）始终与 **纯引擎解码循环**（128 步微基准上限）分开制表。
> - **并发负载绝不交叉对比**：**异构（Distinct）**指 `B` 个不同用户的独立 Prompt（MoE 专家高度分散，贴近真实多租户服务）；**同题（SamePrompt）**指 `B` 路相同 Prompt 的突发流量（专家重叠度高）。竞品基线严格匹配相同负载类型。

### 1. 全部 7 大模型家族端到端真机总览

全部 7 个模型均已通过单一纯 Rust 二进制端到端跑通，并验证 `tensa unload --all` 彻底归零显存（`-> 0.00 GiB`）：

| 模型家族 | 温态实测负载 | Apple M5 Pro 64 GB（Metal 4 NAX） | NVIDIA A100-SXM4-40GB（CUDA SM80+） | 常驻 → 卸载显存 |
| :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B-A3B`** | HTTP/SSE 单路与异构并发 | **`132.2`**（`B=1` MTP）· **`258.9`**（`B=8` HTTP，`254.4` `temp=0.7`） | **`261.5`**（`B=1`，`2.23×` vLLM）· **`1,197.1`**（`B=16`）· **`1,668.2`**（`B=32`） | `33.0 GiB -> 0.00 GiB` |
| **`Cohere Transcribe 2.0 Nano`** | 单次编码双轨逐字+净化 ASR | **`48.4–50.5 ms`**（`99–103×`，BF16 引擎）· **`43.2 ms`**（`116×`，Q4）· `130.7×`（9.97 s） | **`125.3 ms`** 引擎（`39.8×`，40GB）· **`291.8 ms`** HTTP / **`309.3 ms`** CLI（`80GB`） | `1.17–1.57 GiB -> 0.00 GiB` |
| **`VoxCPM2-8bit`** | 48 kHz 语音合成（4.6–7.2 s） | **`1.06–1.64 s`**（**`4.36–4.42×` 实时**，快于 `mlx-audio` `1.44×`） | **`4.40×` 实时**（40GB `4.404×` · 80GB `1.17–1.56 s`） | `3.06–3.58 GiB -> 0.00 GiB` |
| **`IndexTTS-2.5`** | 零样本音色克隆 + BigVGANv2 | **`1.99 s`** / `6.40 s` 音频（**`3.21×` 实时**，提速 `3.52×`） | **`3.66×` 实时**（`1.18 s` / `4.32 s`，40GB）· `3.65×`（`1.40 s`，`80GB`，`3.44×`） | `2.15–3.59 GiB -> 0.00 GiB` |
| **`ACE-Music-V1-Flash`** | 48 kHz 立体声音乐生成 | **`6.21–6.47 s`** / `10 s` 立体声（**`1.55–1.61×` 实时**，提速 `4.0×`） | **`1.49×` 实时**（`20.11 s` / `30 s`，`80GB`）· `7.25 s`（10 s）· `12.07 s`（15 s，`4.06×`） | `7.10–7.26 GiB -> 0.00 GiB` |
| **`LTX-2.5`**（`22B INT8`） | 音视频联合扩散 + 48 kHz AAC | 原生 Metal 4 NAX（23/23 GPU 核与 DiT/VAE 测试全通过） | **`14.9 s`**（`draft 25f`）· **`29.7 s`**（`balanced 49f`，`80GB`） | `37.1 GiB -> 0.00 GiB` |
| **`Unlimited-SVG`**（`Q8` / `Q4`） | DeepEncoder + 64 专家 MoE | **`2.60 s`** Q8（`276.4 tok/s`）· **`2.18 s`** Q4（`368.4 tok/s`） | **`303.8 tok/s`** Q8 解码（`40GB`）· **`1.66 s`** Q8 CLI 端到端（`80GB`，`1.94×`） | `5.03–5.74 GiB -> 0.00 GiB` |

---

### 2. 队列 A — 最新 NVIDIA A100-SXM4-40GB（`1,555 GB/s`）：RFC-129 M0–M3 与 CUDA Roofline

原始数据：[`2026-12-14-a100-40gb-qwen4-rfc129.json`](benchmarks/results/2026-12-14-a100-40gb-qwen4-rfc129.json)、[`2026-12-14-a100-40gb-roofline-v2.json`](benchmarks/results/2026-12-14-a100-40gb-roofline-v2.json) 及同机基线 [`2026-12-13-a100-cuda.json`](benchmarks/results/2026-12-13-a100-cuda.json)。下文将 **端到端 HTTP/SSE** 与 **纯引擎峰值** 严格分离，并明确单列 **贪心（`temp=0`）** 与 **无损随机采样（`temp=0.7, top_p=0.95`）** Batched MTP 成绩。

#### A1. 端到端 HTTP/SSE（`256t` 流式，`tensa serve` vs 同机 `vLLM 0.35.0` / `Ollama 0.40.22`）

| 负载（A100-40GB HTTP/SSE） | `tensa` 无损 8b + FP32 GDN *（默认）* | `tensa` 无损 8b + INT8 GDN（`TENSA_GDN_STATE_DTYPE=int8`，贪心 / `temp=0.7`） | 同机竞品（严格相同负载） |
| :--- | ---: | ---: | :--- |
| **单路 `B = 1`** | **`261.5 tok/s`**（TTFT `22.8 ms`，MTP `K=2`） | `235.3 tok/s`（TTFT `22.5 ms`） | `vLLM 0.35.0`: `117.1`（**2.23×**）· `Ollama 0.40.22`: `96.2`（**2.72×**） |
| **异构 `B = 4`** | **`574.1`** / `533.5`（`temp=0.7`） | `533.9` / **`554.5 tok/s`**（TTFT `58.4 ms`） | *（自动单图 Batched MTP，贪心与非贪心均无损）* |
| **异构 `B = 8`** | `797.5` / `698.3`（`temp=0.7`） | **`805.4`**（`119.8 ms`）/ **`753.5 tok/s`**（`132.6 ms`） | 异构多用户已反超同机 `vLLM` 同题 `B=8`（`697.7`） |
| **异构 `B = 16`** | `1,169.3` / `1,040.6`（`temp=0.7`） | **`1,197.1`**（`181.1 ms`）/ **`1,156.8 tok/s`**（`184.4 ms`） | 无损 8b 异构反超同机 `vLLM` 4b AWQ 同题（`1,174.4`） |
| **同题 `B = 16`** | **`1,589.3 tok/s`** *（Roofline v2；M0–M3 `1,495.1`）* | **`1,522.8`**（`138.0 ms`）/ **`1,425.5 tok/s`**（`112.7 ms`） | 同机 `vLLM 0.35.0` 同题 `B=16`: `1,174.4`（**`tensa` 快 1.30–1.35×**） |
| **异构 `B = 32`** | — *（FP16 GDN: `1,648.1`）* | **`1,668.2`**（`353.5 ms`）/ **`1,595.1 tok/s`**（`355.4 ms`） | API 与 `nvidia-smi` 双重验证卸载归零 `0 MiB` |
| **同题 `B = 32`** | — *（FP16 GDN: **`2,275.1`**）* | **`2,166.4`**（`185.9 ms`）/ **`2,000.0 tok/s`**（`191.8 ms`） | 生产级 `temp=0.7` 随机采样 HTTP/SSE 冲上 **2,000 tok/s** |

#### A2. 纯引擎解码上限（`m5_batched_decode_bench`，128 步，不含 HTTP 与 Prefill）

| 引擎配置（A100-40GB，`1,555 GB/s`） | Batch | 非 MTP 异构 | MTP 异构（贪心 / `temp=0.7`） | MTP 同题（贪心 / `temp=0.7`） | 硬件 Roofline 亮点 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **无损 8b + INT8 GDN** | `B = 1 / 4 / 8` | **`176.6` / `423.3` / `745.3`** | `B=8 K=2`: **`1,002.1`** / **`965.9`** | — | `B=1` `5.66 ms`（`EXACT`），`B=8` 异构破千 |
| **无损 8b + INT8 GDN** | `B = 16` | **`1,154.3 tok/s`**（`13.86 ms`） | `K=1`: **`1,425.9`** / **`1,403.1`** · `K=2`: **`1,406.7`** / `1,381.0` | `K=1`: **`2,261.6`** · `K=2`: **`2,197.3`**（`EXACT`） | `temp=0.7` 随机采样仅差贪心 1.6% |
| **无损 8b + INT8 GDN** | `B = 32` | **`1,808.6 tok/s`**（`17.69 ms`） | `K=1`: **`2,130.0`** / **`2,068.1 tok/s`** | `K=1`: **`3,285.3 tok/s`**（`18.52 ms/cyc`） | GDN 状态 `-74.6%`（`15.23 MiB/路`），较 FP16 再涨 +7.3% |
| **4-bit Dense Marlin + INT8 GDN** | `B = 64` | **`2,651.6 tok/s`**（`24.14 ms`） | `K=1`: **`3,013.4 tok/s`**（`37.29 ms/cyc`） | `K=1`: **`3,743.8`** / **`3,378.1 tok/s`**（`temp=0.7`） | **异构破 3,013 tok/s** · **峰值 3,744 tok/s**（较 v2 +13.6%） |

---

### 3. 队列 B — 早期 NVIDIA A100-SXM4-80GB（`2,039 GB/s`，12-13 RFC-129 之前）：全档位同机对决 `vLLM 0.35.0`

保留该队列用于提供 `B=1..16` 异构与同题的完整 `vLLM 0.35.0` 同机对照（`max_tokens=256`，`temperature=0.0`）。注：上方队列 A 中最新的 A100-40GB RFC-129 实测已在少 31% 显存带宽下全面超越此旧版 80GB 异构成绩。原始数据：[`2026-12-13-a100-80gb-marlin-batched-mtp.json`](benchmarks/results/2026-12-13-a100-80gb-marlin-batched-mtp.json)。

| 严格同负载对比（HTTP/SSE，12-13 RFC-129 之前） | **`tensa serve 0.1.0`**（无损 8b 稠密 + Marlin MoE + Batched MTP） | **`vllm serve 0.35.0`**（`AWQ-INT4` Marlin） | 同口径对比 |
| :--- | ---: | ---: | :--- |
| **热启动 / 加载耗时** | **`19.8 s`**（含 `4.79 s` Marlin 权重重排） | `176.8 s`（`131.9 s` 重排 + `44.9 s` 初始化） | **`tensa` 快 8.9×** |
| **常驻显存 → 卸载后** | **`33.0 GiB -> 0.00 GiB`** | `77.0 GiB`（永久锁定） | **`tensa` 100% 释放** |
| **异构 `B = 1` 单路** | **`231.8–257.5 tok/s`**（TTFT `16.1–23.4 ms`） | `127.0 tok/s`（TTFT `62.5 ms`） | **`tensa` 快 1.83–2.03×** |
| **异构 `B = 4` 并发** | **`495.6 tok/s`**（`123.9 /路`，TTFT `63.0 ms`） | `268.4 tok/s`（`67.1 /路`） | **`tensa` 快 1.85×** |
| **异构 `B = 8` 并发** | **`745.5 tok/s`**（`93.2 /路`，TTFT `99.1 ms`） | `501.7 tok/s`（`62.7 /路`） | **`tensa` 快 1.49×** |
| **异构 `B = 16` 并发** | **`1,075.0 tok/s`**（`67.2 /路`，TTFT `203.6 ms`） | `867.3 tok/s`（`54.2 /路`） | **`tensa` 快 1.24×** |
| **异构 `B = 32` 并发** | **`1,428.2 tok/s`**（`44.6 /路`，TTFT `378.6 ms`） | — | 端到端 HTTP 突破 1.4k |
| **同题 `B = 8` 突发** | **`1,161.0 tok/s`**（`145.1 /路`，TTFT `52.3 ms`） | `782.4 tok/s`（`97.8 /路`） | **`tensa` 快 1.48×** |
| **同题 `B = 16` 突发** | **`1,760.6 tok/s`**（`110.0 /路`，TTFT `96.8 ms`） | `1,417.5 tok/s`（`88.6 /路`） | **`tensa` 快 1.24×** |
| **同题 `B = 32` 突发** | **`2,260.8 tok/s`**（`70.7 /路`，TTFT `184.2 ms`） | — | 端到端 HTTP 突破 2.26k |

---

### 4. 队列 C — Apple M5 Pro 64 GB（`307 GB/s`，Metal 4 NAX）：完全一致权重实测

原始数据：[`2026-12-14-m5-pro-qwen4-rfc129.json`](benchmarks/results/2026-12-14-m5-pro-qwen4-rfc129.json) 与 [`2026-12-13-m5-pro-metal.json`](benchmarks/results/2026-12-13-m5-pro-metal.json)。以下 LLM 行全部运行**同一份 `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` 权重**：

| 协议与负载（Apple M5 Pro 64 GB） | 引擎 / 配置 | 实测吞吐 | 说明 |
| :--- | :--- | ---: | :--- |
| **HTTP/SSE `B = 1` 单路（`256t`）** | **`tensa 0.1.0`**（Metal 4 NAX，MTP `K=2` / 无 MTP） | **`132.2`** / **`89.5 tok/s`** | 较 `mlx-vlm` 快 **3.86× / 2.62×**；`5.22 s` 冷加载；`19.6 GiB` 裁剪显存 |
| **HTTP/SSE `B = 1` 单路（`256t`）** | **原 Rust+MLX 0.32.5** / **`mlx-vlm 0.8.4`** | `99.4 tok/s` / `31.9–34.2 tok/s` | `mlx-vlm` 加载 `7.07 s`，峰值内存 `34.92 GiB` |
| **HTTP/SSE `B = 4 / 8` 异构（`128t`）** | **`tensa serve`**（无损 8b + INT8 GDN，贪心 / `temp=0.7`） | **`190.5 / 258.9`** · `temp=0.7`: **`178.2 / 254.4 tok/s`** | 无损随机 Batched MTP 在 `B=8` 距贪心仅 `1.7%`（`0.00 GiB` 卸载） |
| **纯引擎 `B = 1 / 4 / 8` 非 MTP** | **`tensa`**（无损 8b + INT8 GDN + 1-Step Overlap） | **`78.1 / 194.1 / 251.6 tok/s`** *（异构）* | 无损 8b 稠密直接反超此前 4-bit 稠密（`237.3`）`+6.0%` |
| **纯引擎 `B = 2 / 4 / 8` MTP `K=1`** | **`tensa`**（无损 8b + INT8 GDN，贪心 / `temp=0.7`） | **`164.1 / 213.8 / 315.2`** · `temp=0.7`: **`167.3 / 214.6 / 310.1`** | 同题突发（`dense_bits=4`）：**`203.4 / 270.7 / 370.6 tok/s`**（较 `B=1` **4.33×**） |

---

### 5. 多模态同机横向对比与专项深度优化收益

原始数据：[`2026-12-14-a100-80gb-multimodal-opt.json`](benchmarks/results/2026-12-14-a100-80gb-multimodal-opt.json)、[`2026-12-14-m5-pro-metal-multimodal-opt.json`](benchmarks/results/2026-12-14-m5-pro-metal-multimodal-opt.json)、[`2026-12-13-m5-pro-metal.json`](benchmarks/results/2026-12-13-m5-pro-metal.json) 与 [`2026-12-13-a100-cuda.json`](benchmarks/results/2026-12-13-a100-cuda.json)。

| 模态与硬件队列 | `tensa 0.1.0`（优化后） | 同机基线 / 优化前 | 核心收益说明 |
| :--- | :--- | :--- | :--- |
| **ASR — Apple M5 Pro（`5.0 s` / `9.97 s` 引擎）** | **`48.4–50.5 ms`（`99–103×` 实时）** BF16 双轨 · **`43.2 ms`（`116×`）** Q4 双轨 | 优化前 BF16 双轨：`128.1 ms`（`39×`）· `whisper.cpp` Metal（`5.76 s`）：`262.8 ms`（`21.9×`） | 解码 `2,116 tok/s`（`3.65×`）；`9.97 s` `filler_en.wav` 仅 **`76.3 ms`（`130.7×` 实时）** |
| **ASR — NVIDIA A100（`5.12–5.76 s` 音频）** | **`125.3 ms`（`39.8×`）** 引擎（40GB）· **`291.8 ms`** HTTP / **`309.3 ms`** CLI（80GB） | `faster-whisper 1.2.1`: `158.1 ms`（`beam=1`）、`218.9 ms`（`beam=5`）；优化前 A100 CLI：`390.0 ms` | 单次编码同步输出逐字 + 净化 + 口癖 Diff（CLI 端到端降 `-21%`） |
| **48 kHz TTS — M5 Pro 与 A100（`VoxCPM2-8bit`）** | M5 Pro：**`4.36–4.42×` 实时**（`0.65 s` 冷+首句）· A100：**`4.40×` 实时**（80GB/40GB） | M5 `mlx-audio 0.6.10`: `2.36–3.08×`（`2.00 s` 仅加载）· 优化前 A100：`3.96×` | **`tensa` 领先 `mlx-audio` 1.44×**（M5 较前版 `2.15×`）；`0.00 GiB` 零残留卸载 |
| **音色克隆 — M5 Pro 与 A100（`IndexTTS-2.5`）** | M5 Pro：**`1.99 s`（`3.21×`）** · A100-80GB：**`1.40 s`（`3.65×`）** · 40GB：**`1.18 s`（`3.66×`）** | 优化前 M5：`7.01 s`（`0.91×`）· 优化前 A100-80GB：`5.19 s`（`1.06×`） | **M5 提速 `3.52×`，A100 提速 `3.44×`** — CFM DiT `5.21×`，BigVGANv2 `7.05×` |
| **48 kHz 音乐 — M5 Pro 与 A100（`ACE-Music-V1-Flash`）** | M5 Pro 10 s：**`6.21 s`（`1.61×`）** · A100-80GB 15 s / 30 s：**`12.07 s`（`1.24×`）** / **`20.11 s`（`1.49×`）** | 优化前 M5 10 s：`25.00 s`（`0.40×`）· 优化前 A100 15 s / 30 s：`49.02 s` / `79.56 s`（`0.31–0.38×`） | **M5 提速 `4.03×`，A100-80GB 提速 `3.96–4.06×`** — 双端均突破实时生成！ |
| **图像→SVG — M5 Pro 与 A100（`Unlimited-SVG`）** | M5 Pro：**`2.60 s`（Q8）** / **`2.18 s`（Q4）** · A100-80GB Q8：**`1.66 s`**（CLI 端到端） | 优化前 M5 Q8：`8.14 s` · 优化前 A100-80GB Q8：`3.22 s`（输出完全一致 `364 B`） | **M5 提速 `3.13–3.73×`，A100-80GB 提速 `1.94×`** — Vision Tower `6.46×`、Prefill `7.49×` |

**共享算子库 `tensa-ops` CUDA 微基准（`cuda_bench`，A100-SXM4-40GB / A100-SXM4-80GB）：**

| 算子内核 | 矩阵 / 张量形状 | A100-40GB 首轮 | A100-40GB 最终 | A100-80GB 最终 | 加速比 | 核心优化手段 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`bf16_gemm`** | `2048×4096×4096` | `30.47 TFLOPS` | **`147.10 TFLOPS`** | **`154.38 TFLOPS`** | **4.83–5.07×** | `128×128×32`、3 级 `cp.async`、`ldmatrix.x4` 双缓冲、L2 swizzle |
| **`qmm_4b` / `qmm_8b`** | `512×4096×4096` | `19.07` / `11.55` | **`60.55`** / **`50.97 TFLOPS`** | **`53.69`** / **`50.01 TFLOPS`** | **3.18–4.41×** | 向量化反量化 + 3 级 `cp.async` + Tensor Core MMA |
| **`qmv_8b`** | `1×4096×4096` | `357.9 GB/s` | **`978.9 GB/s`** | **`1,006.2 GB/s`** | **2.73–2.81×** | 跨分组并行 `uint4+uint2` 加载 |
| **`f32_gemv` / `bf16_gemv`** | `1×1024×4096` / `1×4096×4096` | `803.1 GB/s` | **`1,712.6`** / **`1,598.5 GB/s`** | **`1,763.1`** / **`1,723.3 GB/s`** | **打满 HBM+L2** | 128-bit `uint4` 向量化读写 |

---

## 快速开始

### Apple Silicon（macOS — 原生 Metal 4 NAX）

环境要求：Apple Silicon Mac（已安装 Xcode 命令行工具以提供 `xcrun metal`）、Rust 稳定版工具链（`rustup`）与 `pnpm`（用于构建内嵌 Studio 前端）。

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# 构建内嵌 7 标签页 Tensa Studio 前端并安装 `tensa` 到 ~/.cargo/bin
make install

# 查看本机硬件与 Metal 4 NAX 状态（干净输出，无 INFO 刷屏）
tensa hardware

# 以 0.00 GiB 空闲显存启动统一服务（127.0.0.1:8420）并自动打开 Studio 界面
tensa serve --open
```

### NVIDIA GPU（Linux — 原生 CUDA SM80+ Tensor Cores）

环境要求：NVIDIA GPU（推荐 Ampere SM80+ 以启用 BF16 Tensor Cores；最低支持 Pascal+）、NVIDIA 驱动及 NVRTC 运行库（`libnvrtc.so`）和 Rust 稳定版。**编译期无需安装 CUDA Toolkit 或 `nvcc`。**

```bash
git clone https://github.com/tyrchen/tensa.git
cd tensa

# 编译开启全 7 大模型原生 CUDA 能力的 Release 二进制
cargo build --release -p tensa-cli --features cuda

# 检查 NVIDIA GPU、SM 架构版本与 Tensor Core 支持情况
./target/release/tensa hardware

# 在你的 GPU 上运行共享算子库 tensa-ops CUDA 微基准
cargo run --release -p tensa-ops --features cuda --example cuda_bench

# 在 NVIDIA CUDA 上启动统一推理服务
./target/release/tensa serve --bind 0.0.0.0:8420
```

---

## 统一 `tensa` CLI 常用命令

`README.md`、`README.zh-CN.md` 与 `docs/index.html` 中的全部 `tensa` 命令示例都会由 `cargo test -p tensa-cli` 自动交给 `clap` 校验，确保文档与二进制始终保持同步。

```bash
# 服务启动与按需显存生命周期管理
tensa serve --open                         # 启动统一 HTTP/SSE 服务（127.0.0.1:8420）并打开 Studio UI
tensa hardware                             # 显示 GPU 后端（Metal 4 NAX / CUDA SM）、显存与能力
tensa --verbose hardware                   # 任意 CLI 命令可加 --verbose 开启 INFO 诊断日志
tensa models                               # 列出全部注册模型及当前加载状态
tensa ps                                   # 查看常驻模型、显存占用、租约与空闲时长
tensa load qwen4-35b-a3b                   # 预加载指定模型至显存
tensa unload --all                         # 立即卸载全部模型，将显存归零
tensa pull --list                          # 列出内置可下载模型预设

# 1. 大语言模型对话与深度推理（Qwen4-35B-A3B）
tensa chat "Explain Rust's borrow checker in two sentences."
tensa chat --model qwen4-reasoner          # 启动带思考过程显示的交互式 REPL

# 2. 语音合成与零样本音色克隆（VoxCPM2 & IndexTTS-2.5）
tensa tts --model voxcpm2-8bit "Hello from Tensa native GPU inference." -o hello.wav
tensa tts --model voxcpm2-8bit --instruct "warm radio host" "Welcome back." -o host.wav
tensa tts --model indextts-2.5 --ref-audio hello.wav --emo "happy:0.7" "Expressive voice cloning." -o cloned.wav

# 3. 语音识别、双轨口癖对比与强制对齐（Cohere Transcribe 2.0 Nano）
tensa asr hello.wav --timestamps           # 10 ms 词级时间戳
tensa asr hello.wav --dual                 # 单次编码双轨逐字 + 净化 + 口癖 Diff JSON
tensa asr hello.wav --align-text "Hello from Tensa."

# 4. 全曲立体声音乐生成（ACE-Music-V1-Flash）
tensa music --preset lofi-rain --duration 30 -o track.wav
tensa music "upbeat synthwave with warm analog bass" --lyrics "[verse] ..." -o synth.wav

# 5. 音视频联合生成（LTX-2.5）
tensa video "A golden retriever running through sunlit autumn leaves" --frames 97 -o clip.mp4

# 6. 图像语义矢量化（Unlimited-SVG）
tensa svg icon.png --max-tokens 1024 -o icon.svg

# 异步媒体任务查看
tensa jobs                                 # 列出与检查长时间运行的媒体生成任务
```

---

## API 调用示例

### 直连 Claude Code（Anthropic Messages API）

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8420 \
ANTHROPIC_AUTH_TOKEN=local \
claude --model qwen4-35b-a3b
```

```bash
curl -N http://127.0.0.1:8420/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-reasoner",
    "max_tokens": 512,
    "stream": true,
    "thinking": { "type": "enabled", "budget_tokens": 2048 },
    "messages": [{ "role": "user", "content": "Prove why sqrt(2) is irrational." }]
  }'
```

### OpenAI 兼容对话、语音合成（TTS）与语音转写（ASR）

```bash
# 对话补全
curl http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","messages":[{"role":"user","content":"Write quicksort in Rust."}]}'

# 语音合成（VoxCPM2 或 IndexTTS-2.5）
curl http://127.0.0.1:8420/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"voxcpm2-8bit","input":"Native GPU inference in pure Rust.","response_format":"wav"}' \
  --output speech.wav

# 语音识别（Cohere Transcribe 2.0 Nano）
curl -F "file=@speech.wav" -F "model=cohere-transcribe-nano" \
  http://127.0.0.1:8420/v1/audio/transcriptions
```

### 多模态异步任务、显存治理与 6.51 ms 状态分叉

```bash
# 提交 SVG 矢量化任务并监听 SSE 实时进度
JOB_ID=$(curl -sf -X POST -F "image=@icon.png" -F "max_tokens=1024" \
  http://127.0.0.1:8420/v1/svg/vectorize | jq -r '.id')
curl -N "http://127.0.0.1:8420/v1/jobs/${JOB_ID}/events"

# 查看实时显存占用并一键卸载全部空闲模型
curl -s http://127.0.0.1:8420/v1/runtime/status | jq
curl -s -X POST http://127.0.0.1:8420/v1/runtime/models/unload \
  -H "Content-Type: application/json" -d '{"all":true}' | jq

# 6.51 ms 零预填充 GPU 状态分叉（128K KV + DeltaNet 混合状态）
STATE_ID=$(curl -s http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","save_state":true,"max_tokens":1,"messages":[{"role":"user","content":"<128K doc>..."}]}' \
  | jq -r '.state_id')
FORK_ID=$(curl -s -X POST http://127.0.0.1:8420/v1/state/fork \
  -H "Content-Type: application/json" \
  -d "{\"state_id\":\"$STATE_ID\"}" | jq -r '.state_id')
```

---

## 仓库架构

```text
tensa/
├── crates/
│   ├── core/          # 后端抽象 Trait、泛型 ModelRuntime<B>、ScratchArena、直接 pread SafetensorsRepo
│   ├── metal/         # Apple Metal 2/3/4 NAX 后端（AOT metallib、MTLResidencySet、CommandBatch）
│   ├── metal-build/   # 构建期 Metal 3.2 + Metal 4.0 NAX metallib 编译器
│   ├── cuda/          # NVIDIA CUDA 后端（cudarc Driver API、NVRTC JIT、流顺序内存池、GraphCache）
│   ├── ops/           # 共享 BF16/FP32/Q8/Q4 算子库（Metal 4 NAX + CUDA SM80 cp.async/ldmatrix MMA）
│   ├── runtime/       # 按需 ModelManager（singleflight 并发合并、TTL/LRU 驱逐、租约、Jobs、Artifacts）
│   ├── server/        # 统一 Axum HTTP/SSE 服务端 + 遵循 OCP 的 CapabilityPlugin 与 PluginRegistry
│   └── tensa/         # 统一 Facade 与 DefaultBackend 自动选择器
├── models/
│   ├── qwen4/         # Qwen4-35B-A3B 大语言模型（GDN + QSA + HC + PLE + 256 专家 MoE + Lightning MTP）
│   ├── cohere-asr/    # Cohere Transcribe 2.0 Nano 语音识别（Conformer + 对齐 + 双轨对比）
│   ├── voxcpm/        # VoxCPM2 48 kHz 语音合成（LM + DiT + AudioVAE + 跨平台 WSOLA）
│   ├── index-tts/     # IndexTTS-2.5 情感语音克隆（GPT + CFM DiT + BigVGANv2 + 导演脚本 DSL）
│   ├── ace-music/     # ACE-Music-V1-Flash 立体声音乐生成（LM + DiT + Audio VAE）
│   ├── ltx/           # LTX-2.5 音视频联合生成（Gemma + INT8-ConvRot DiT + 3D VAE）
│   └── unlimited-svg/ # Unlimited-SVG 图像转 SVG（SAM-ViT-B + CLIP-L-14 + 64 专家 MoE）
└── apps/
    ├── cli/           # 单一 `tensa` 可执行文件（serve/ps/models/load/unload/chat/tts/asr/music/video/svg）
    └── studio/        # 内嵌 7 标签页 React 19 + Tailwind CSS v4 Tensa Studio 前端
```

---

## 许可证

MIT License — 详见 [LICENSE.md](LICENSE.md)。

Copyright © 2025–2026 Tyr Chen
