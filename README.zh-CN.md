<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/qwen4-rs/">项目主页</a> · <a href="https://github.com/tyrchen/qwen4-rs/releases">版本发布</a>
</p>

# qwen4-rs

[![Release](https://img.shields.io/github/v/release/tyrchen/qwen4-rs?color=D97757&label=release)](https://github.com/tyrchen/qwen4-rs/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/qwen4-rs/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**专为 Apple Silicon（Metal 4 NAX）打造的纯 Rust、零 Python 依赖 `Qwen4-35B-A3B` 本地推理引擎、HTTP/SSE 服务、统一 CLI 与内嵌 Anthropic 风格 Web UI。**

`qwen4-rs` 编译为单一原生可执行文件 `qwen4`：首次启动自动从 Hugging Face Hub 下载 `Qwen4-35B-A3B` 权重与配套分词器，同时提供完整的 **OpenAI** 与 **Anthropic** 协议接口、**128K 零重算 GPU 状态分叉（`/v1/state/fork`）**，并在二进制内部直接嵌入 **Anthropic / Claude.ai 风格 React 聊天前端**——在 64 GB Apple M5 Pro 上实测单流生成达 **100.1 tok/s**、8 路异构并发聚合吞吐达 **158.2 tok/s**。

---

## 核心特性

- **单二进制 `qwen4` CLI + 自动 Hugging Face 下载**：执行 `qwen4 serve --open` 即可开箱使用。若本地尚未下载权重（支持预设 `oq4e-mtp`、`4bit`、`oq6e-mtp` 或任意 `org/repo`），自动拉取模型及 companion tokenizer 至标准 `~/.cache/huggingface/hub` 目录，直接复用 `hf` / `mlx-lm` / `oMLX` 已有缓存（0 字节重复下载），支持 HTTP `Range` 断点续传、`Content-Range` 与字节长度完整性校验、`.part` 原子落盘以及 `HF_ENDPOINT` 国内镜像。
- **内嵌 Anthropic 风格 Web 聊天界面**：基于 React 19 + Tailwind CSS v4 构建并通过 `rust-embed` 直接打入 `qwen4` 单文件（默认温暖羊皮纸浅色 + 暖炭黑深色切换；原生切换 **Anthropic `/v1/messages`**、**OpenAI Chat** 与 **OpenAI Responses** 三协议；支持可折叠 `<think>` 思考过程、实时 TTFT / tok/s / 缓存命中率遥测、JSON Schema 受控解码面板与一键 `/v1/state/fork` 分支续写）。
- **深度定制 Qwen4-35B-A3B 混合架构**：为全部 40 层（30 层 Gated DeltaNet + 10 层 QSA + Layer 2 PLE N-gram + 256 专家 Top-8 MoE）编写专用 Metal 核（`gated_delta_step`、`ple_ngram_hash`、融合 `qk_norm_rope`），启动时强制校验 M5+ **Metal 4 NAX**（`steel_gemm_fused_nax`）加速内核。
- **无损 Lightning MTP 投机解码**：内置 1 层多 Token 预测草稿头（M5 Pro 最优草稿深度 `K=2`），端到端 HTTP/SSE 单流达 **92.2–100.1 tok/s**（72–74% 接受率），采样分布与目标模型严格等价。
- **自适应连续批处理（Adaptive Continuous Batching）**：单路请求走全速 Lightning MTP（92–100 tok/s），2–8 路并发自动切换零拷贝异构连续批处理（聚合吞吐 **158.2 tok/s**），控制面命令 `<20 ms` 协作抢占无队头阻塞，并发回落至 1 路时自动冷启动恢复 Lightning MTP。
- **语法感知 Lightning MTP（`llguidance`）**：JSON Schema 受控解码全程叠加 Lightning MTP（**66.4 tok/s**），并支持思考模式先自由 `<think>` 再自动激活 JSON 约束（**63.9 tok/s**）。
- **128K 零重算 GPU 状态分叉（`/v1/state/fork`）**：一次 Prefill 保存完整 DeltaNet + QSA KV + PLE 混合状态，**14.9 ms** Copy-on-Write 分叉出多条并行 Agent 推理轨迹（热 TTFT **483.8 ms**，对比 93.2 s 完整 128K Prefill 加速近 **200×**）。
- **完整双生态兼容（OpenAI / Anthropic / Claude Code）**：
  - OpenAI：`/v1/chat/completions`、`/v1/responses`（`store=true` + `previous_response_id`）、`/v1/completions`、`/v1/models`、`/v1/models/{id}`
  - Anthropic：`/v1/messages`（`thinking`、`redacted_thinking`、`signature_delta`、`output_config`、`stop_sequences`）、`/v1/messages/count_tokens`
  - 虚拟模型别名（`qwen4-instant`、`qwen4-35b-a3b`、`qwen4-reasoner`）共享同一份常驻 GPU 权重。

---

## 性能基准测试（Performance Benchmarks）

以下所有 `qwen4-rs` 数据均在 **Apple M5 Pro（64 GB 统一内存，macOS 26.2，Metal 4 NAX 已验证）** 上使用 `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`（`--wired-limit-gib 48`）通过 **HTTP/SSE 端到端实测** 获得。

### 1. 与 Ollama、LM Studio、llama.cpp、mlx-lm / oMLX 对比

| 工具 / 引擎 | 技术栈与后端 | 单流 Decode 速度（Apple Silicon Pro 级，4-bit / oQ4e） | 多路并发批处理（`B=8`） | 无损 Lightning MTP | JSON Schema + 投机解码 | 128K 混合状态分叉（`/v1/state/fork`） | 原生 Anthropic `/v1/messages` + `thinking` | OpenAI `/v1/responses` | 零 Python 单文件 + 内嵌 Web UI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-rs`（本项目）** | 纯 Rust + MLX 0.32.5 Metal 4 NAX + 自研 Qwen4 Metal 核 | **92.2–100.1 tok/s** *(M5 Pro 64 GB 实测，MTP `K=2`；关闭 MTP 为 54.9 tok/s)* | **158.2 tok/s** *(异构 8 路混批，M4 零拷贝优化后 3.74× 扩展)* | **支持**（内置 `K=2`，74% 接受率） | **支持**（`llguidance` **66.4 tok/s**） | **支持**（**14.9 ms** CoW 分叉，热 TTFT 484 ms） | **完整支持**（原生 SSE + `thinking` + `count_tokens`） | **完整支持**（`store` + `previous_response_id`） | **单文件 `qwen4` + Anthropic 风格 Web UI** |
| **Ollama** | Go + llama.cpp / MLX 运行时 | ~58–77 tok/s *(M4/M5 Pro 社区实测参考)* | 有限槽位批处理 | 部分 / 依赖后端 | 仅基础语法约束（无 MTP 融合） | 不支持 | 部分兼容层 | 不支持 | Go 二进制（无内置聊天前端） |
| **LM Studio** | Electron 桌面应用 + llama.cpp / MLX | ~40–65 tok/s *(4-bit GGUF/MLX 社区参考)* | 偏单用户交互 | 依赖底层后端 | 仅 GBNF 语法约束 | 不支持 | 部分支持 | 部分支持 | 闭源桌面客户端 |
| **llama.cpp (`llama-server`)** | C++ + GGUF Metal | ~43–65 tok/s *(M 系列 Pro/Max 4-bit GGUF 参考)* | 静态槽位（无自适应 MTP 切换） | 需外挂草稿模型 | GBNF（无原生 MTP） | 仅文件级槽位保存 | 部分支持 | 不支持 | C++ 二进制 + 基础前端 |
| **`mlx-lm` / `oMLX`** | Python + MLX Metal | ~55–95+ tok/s *(视 MTP 与量化版本而定，含 Python 事件循环开销)* | `oMLX` 批处理 | 视版本支持 | Outlines / Python logits 处理器 | 仅前缀缓存 | `oMLX` 部分支持 | 部分支持 | 依赖 Python + venv 环境 |

> **数据透明度说明**：`qwen4-rs` 所有数据均为本机 Apple M5 Pro 64 GB 端到端 HTTP/SSE 实测值。Ollama、LM Studio、`llama.cpp` 与 `mlx-lm` 栏位取自社区公开的 Apple Silicon Pro/Max 级别 Qwen4-35B-A3B / Qwen3.5-35B-A3B 4-bit 实测参考区间，实际速度会随芯片显存带宽、量化格式（GGUF `Q4_K_M` vs MLX `oQ4e-mtp`）及是否启用 MTP 投机解码而有所波动。

### 2. 全场景端到端实测（Apple M5 Pro 64 GB，HTTP/SSE）

| 场景 | 模型别名 / 采样配置 | TTFT | 引擎 Decode 吞吐 | HTTP/SSE 端到端 | 关键验证点 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **冷启动首请求（代码）** | `qwen4-instant`, `temp=0.0` | **122.8 ms** | **100.1 tok/s** | **99.4 tok/s** | MTP 接受率 74.1%，Active GPU 32.36 GB |
| **低温度随机采样（`top_p`）** | `qwen4-instant`, `temp=0.2, top_p=0.9` | **29.4 ms** | **92.2 tok/s** | **91.5 tok/s** | 无排序 14 步 GPU 二分 `top_p`（提速 +9.6%） |
| **深度思考模式（`<think>`）** | `qwen4-reasoner`, `temp=0.6, top_p=0.95` | 112.5 ms | **77.5 tok/s** | **77.0 tok/s** | 含 `<think>` 完整推理链，MTP 接受率 72.2% |
| **思考模式多轮缓存** | `qwen4-reasoner` 第 1 轮 → 第 2 轮 | 157.1 → **95.4 ms** | 54.5 tok/s | 54.5 tok/s | `223 / 247` token 命中（**90.3% 前缀缓存命中**） |
| **GPU 状态保存与续写** | `save_state=true` → `state_id` | **57.3 ms** | **91.4 tok/s** | **91.4 tok/s** | 零重复系统提示词 Prefill |
| **JSON Schema + MTP** | `qwen4-reasoner` + `json_schema` | 154.3 ms | **66.4 tok/s** | **65.8 tok/s** | 100% 合规 JSON，`llguidance` 叠加 MTP |
| **先思考后 JSON + MTP** | `enable_thinking=true` + `json_schema` | 138.8 ms | **63.9 tok/s** | **63.1 tok/s** | `<think>` 自由推理后延迟激活 Schema 约束 |

### 3. 长上下文窗口实测（1K → 128K + 128K `/v1/state/fork`）

使用 `qwen4-instant`（`temp=0.0`），在每个文档正中埋入唯一检索标识进行端到端 Needle-in-a-Haystack 验证：

| 上下文窗口 | 实测 Prompt Tokens | Prefill 耗时 | Prefill 吞吐 | Decode 吞吐（引擎 / SSE） | Active GPU 内存 | 大海捞针召回 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **1K** | 1,137 | 0.74 s | **1,534.1 tok/s** | **80.6 / 79.9 tok/s** | 32.92 GB | PASS |
| **8K** | 8,770 | 4.74 s | **1,851.3 tok/s** | **74.9 / 74.3 tok/s** | 33.44 GB | PASS |
| **32K** | 34,979 | 21.47 s | **1,629.0 tok/s** | 46.3–**83.0 tok/s** | 35.09 GB | PASS |
| **64K** | 69,875 | 44.66 s | **1,564.5 tok/s** | **52.7 / 51.9 tok/s** | 33.76 GB | PASS |
| **128K** | 122,243 | 93.18 s | **1,311.8 tok/s** | **71.6 / 71.6 tok/s** | 34.89 GB | PASS |
| **128K `/v1/state/fork`** | 122,199 基线 + 续写 | **分叉 14.9 ms** | **热 TTFT 483.8 ms** | **73.0 tok/s** *(冷机)* / 31.4 *(连续满载热节流)* | 37.77 GB | PASS |

### 4. 自适应异构连续批处理（`B = 1..8`）

8 个互不相关领域并发请求实测（批处理模式关闭 MTP；当并发回落至 1 时自动无缝切回 92–100 tok/s 的 Lightning MTP）：

| 并发批次 `B` | 单步延迟 | 单请求吞吐 | 系统聚合吞吐 | 相对 `B=1` 加速 | Active GPU 内存 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 18.21 ms | 54.9 tok/s | 54.9 tok/s | 1.00× | 31.57 GB |
| **2** | 21.96 ms | 45.5 tok/s | **91.1 tok/s** | 1.66× | 31.64 GB |
| **4** | 28.70 ms | 34.8 tok/s | **139.4 tok/s** | 2.54× | 31.79 GB |
| **6** | 41.93 ms | 23.9 tok/s | **143.1 tok/s** | 2.61× | 31.94 GB |
| **8** | 50.58 ms | 19.8 tok/s | **158.2 tok/s** | **2.88×** *(M4 零拷贝优化后达 3.74×)* | 32.09 GB |

### 5. Apple M5 Pro NAX 量化内核专项对比（`make m4-mxfp4`）

| 量化格式 | 重尾余弦相似度 | Dense QSA `B=1` (us) | 256 专家 MoE `gather_qmm` `B=1` (us) | MoE Prefill `S=512` (TFLOP/s) | 字节/参数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `affine_4b_g64` *(oQ4e-mtp MoE 权重)* | 0.990898 | **27.4** | **55.3** | **6.21** | 0.562 |
| `mxfp4_g32` | 0.986346 | 27.6 | 57.3 | 6.05 | **0.531** |
| `affine_6b_g64` *(oQ4e-mtp 稠密/嵌入层)* | 0.999419 | 36.9 | 75.2 | 4.87 | 0.812 |
| `mxfp8_g32` | **0.999644** | 57.5 | 111.6 | 4.53 | 1.031 |

数据实证了 `oQ4e-mtp`（路由 MoE 用 4-bit `g64` + 稠密/嵌入层用 6-bit `g64` + 内置 1 层 MTP）是 64 GB Apple M5 Pro 上的帕累托最优配方。

---

## 快速开始

### 方式 A：直接下载预编译 Release（Apple Silicon，macOS 26.2+）

从 [GitHub Releases](https://github.com/tyrchen/qwen4-rs/releases) 下载最新版本压缩包：

```bash
# 1. 解压发布包（包含单文件 `qwen4` 与同目录 Metal 4 NAX `mlx.metallib`）
tar -xzf qwen4-v0.1.0-aarch64-apple-darwin.tar.gz
cd qwen4-v0.1.0-aarch64-apple-darwin

# 2. 检查芯片、Metal 4 NAX 内核、内嵌前端与本地缓存
./qwen4 doctor

# 3. 启动服务并打开 Anthropic 风格 Web 界面（首次运行自动从 HF 下载模型）
./qwen4 serve --open
```

> 请保持 `mlx.metallib` 与 `qwen4` 位于同一目录下（例如同时放入 `~/.local/bin/`）。

### 方式 B：从源码编译安装

环境依赖：Apple Silicon Mac（推荐 48–64 GB 统一内存，M5 Metal 4 NAX 需 macOS 26.2+）、Rust 工具链（`rustup`）、CMake、以及 `pnpm`（用于构建内嵌前端）。

```bash
git clone https://github.com/tyrchen/qwen4-rs.git
cd qwen4-rs

# 1. 拉取并打补丁配置 MLX 0.32.5（开启 M5 Metal 4 NAX 与排序 gather_qmm）
make setup-mlx-0325

# 2. 安装前端依赖并编译安装带内嵌 Web UI 的 `qwen4` 到 ~/.cargo/bin
make web-install
make install

# 3. 一键启动服务与浏览器聊天界面（缺权重自动拉取）
qwen4 serve --open
```

---

## CLI 常用命令

```bash
# 启动服务与内嵌 Web UI 并自动打开浏览器（缺少模型时自动从 Hugging Face 下载）
qwen4 serve --open

# 国内镜像加速自动下载 / 私有仓库 Token
HF_ENDPOINT=https://hf-mirror.com qwen4 serve --open
HF_TOKEN=hf_xxx qwen4 pull mlx-community/Qwen4-35B-A3B-oQ4e-mtp

# 指定预设（oq4e-mtp / 4bit / oq6e-mtp）或本地目录离线运行
qwen4 serve --model 4bit --listen 127.0.0.1:8080
qwen4 serve --model /path/to/local/weights --offline

# 查看预设、~/.cache/huggingface/hub 本地缓存体积与虚拟别名
qwen4 models

# 硬件、Metal 4 NAX、内嵌前端与缓存自检
qwen4 doctor

# 终端直连对话（单次提问或交互式多轮 REPL）
qwen4 chat --model qwen4-instant "用两句话解释 Rust 所有权机制。"
qwen4 chat --model qwen4-reasoner   # 交互式 REPL，支持 /model、/clear、/exit
```

---

## API 调用示例

### Anthropic Messages API（原生支持 Claude Code）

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
      { "role": "user", "content": "请用反证法证明根号 2 是无理数。" }
    ]
  }'
```

直接将 **Claude Code** 指向本地 `qwen4-rs`：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_AUTH_TOKEN=local \
claude --model qwen4-35b-a3b
```

### OpenAI Chat Completions 与 Responses API

```bash
# OpenAI Chat Completions
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-instant",
    "messages": [{ "role": "user", "content": "用 Rust 写一个快速排序。" }],
    "temperature": 0.2
  }'

# OpenAI Responses API（通过 previous_response_id 多轮状态接续）
curl http://127.0.0.1:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "store": true,
    "input": "记住我最喜欢的山是富士山。"
  }'
```

### 128K 零重算 GPU 状态分叉（`/v1/state/fork`）

```bash
# 1. Prefill 长文档并保存混合 GPU 状态
STATE_ID=$(curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-instant","save_state":true,"max_tokens":1,"messages":[{"role":"user","content":"<128K 长文档>..."}]}' \
  | jq -r '.state_id')

# 2. ~15 ms Copy-on-Write 分叉出新轨迹（零重复 Prefill）
FORK_ID=$(curl -s -X POST http://127.0.0.1:8080/v1/state/fork \
  -H "Content-Type: application/json" \
  -d "{\"state_id\":\"$STATE_ID\"}" | jq -r '.state_id')

# 3. 从分叉状态直接继续生成
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"qwen4-instant\",\"state_id\":\"$FORK_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"总结第三章核心结论。\"}]}"
```

---

## 项目架构

```text
qwen4-rs/
├── apps/
│   ├── cli/          # 统一 `qwen4` 单文件 CLI（serve/pull/models/chat/doctor、HF 自动下载、内嵌前端）
│   ├── server/       # 可复用 Axum HTTP/SSE 服务端运行时（OpenAI + Anthropic + /v1/state + SIGHUP）
│   └── web/          # Anthropic 风格 React 19 + Vite + Tailwind CSS v4 本地工作室界面
├── crates/
│   ├── core/         # 配置管理、强类型错误、采样参数、虚拟模型别名与输入校验
│   ├── mlx-bridge/   # Apple Silicon 硬件检测、Metal 4 NAX metallib 审计与单进程 Metal 锁
│   ├── kernels/      # 自研 Metal 核：gated_delta_step、ple_ngram_hash、融合 qk_norm_rope
│   ├── loader/       # 分片 SafeTensors 加载器与 Affine/MXFP 量化规格
│   ├── tokenizer/    # HF 分词器、Qwen4 MiniJinja 对话模板与 llguidance 语法引擎
│   └── model/        # 40 层 Qwen4-35B-A3B、Lightning MTP、自适应连续批处理与 StatePool
└── patches/          # 面向 mlx-rs 的 MLX 0.32.5 Metal 4 NAX 补丁
```

---

## 开源协议

MIT License — 详见 [LICENSE.md](LICENSE.md)。

Copyright © 2025–2026 Tyr Chen
