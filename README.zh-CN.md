<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/qwen4-rs/">项目主页</a> · <a href="https://github.com/tyrchen/qwen4-rs/releases">版本发布</a>
</p>

# qwen4-rs

[![Release](https://img.shields.io/github/v/release/tyrchen/qwen4-rs?color=D97757&label=release)](https://github.com/tyrchen/qwen4-rs/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/qwen4-rs/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**专为 Apple Silicon（原生 Metal 4 AOT）打造的纯 Rust、零 MLX、零 Python `Qwen4-35B-A3B` 本地推理引擎、HTTP/SSE 服务、统一 CLI 与内嵌 Anthropic 风格 Web UI。**

`qwen4-rs` 打包为仅 **`~8.6 MB`** 的单个自包含原生发行压缩包（内嵌 **522 KB AOT Metal 4 着色器库**，仅链接 Apple 系统框架——**零 MLX、零 `mlx.metallib`、零 Python**）。首次启动自动从 Hugging Face Hub 下载 `Qwen4-35B-A3B` 权重，**7.0 秒**冷启动就绪，长上下文 Prefill 达 **`1,058–1,135 tok/s`**（67K 上下文提速 **2.6–2.8×**，省下 106–113 秒），内置零改盘加载期安全裁剪开关（`--vocab-filter zh-en`、`--lm-head-bits 4`、`--ple-bits 3`、`--ple-resident false`，wired 显存直降 **38.8%** 至 **19.6 GiB**，`lm_head` 带宽腰斩 **49%**），同时提供完整的 **OpenAI** 与 **Anthropic** 协议接口、**6.5 ms GPU 混合状态分叉（`/v1/state/fork`）**，并在二进制内部直接嵌入 **Anthropic 风格 React 聊天前端**——在 64 GB Apple M5 Pro 上实测端到端 HTTP/SSE 达 **132.2 tok/s**（Anthropic `<think>` 达 **122.2 tok/s**、随机采样 `top_p` 达 **117.8 tok/s**、**67.4K 超长上下文解码仍达 `119.9 tok/s`**）。

---

## 核心特性

- **零 MLX 原生 Apple Metal 4 静态重放引擎（内嵌 `521 KB` AOT Metallib）**：自研 Metal 4.0 计算着色器全套（含 M5 NAX `mpp::tensor_ops::matmul2d` 与 Metal 3.2 便携回退的 `qmv_affine.metal`、超融合 `hc_ops.metal`、M5 NAX 分组排序 MoE prefill 内核 `moe_ops.metal` 带来 **7.97× 加速**、4 核 `gdn_ops.metal`、GQA-8 共享 KV prefill 与单遍 Flash-Decoding `qsa_ops.metal`、16-block 寄存器驻留 `qsa_indexer.metal`、`ple_and_sample.metal`、`sampler.metal`），全 40 层编入单一 `MTLCommandBuffer`（CPU 编码仅 `~265 µs/周期`），配合 `MTLResidencySet` 权重常驻与并行直读 `pread` 加载（35B 冷加载仅 **5.1–5.7 秒**）。
- **零改盘加载期安全模型裁剪与显存治理（`clade:DES-399`, `clade:RES-166`）**：`--vocab-filter zh-en` 在 GPU 端精准裁剪 ~65K 非中英输出行（`248K -> 183K`）并原地还原原 `token_id`，**100% 不碰 12.23 GiB PLE 哈希表**；叠加 `--lm-head-bits 4` 将每步 `lm_head` 读取腰斩（`394 -> 201 MiB`，decode 提速 **+10–16.7%** 且提升中文 MTP 接受率至 `60.2%`）；`--ple-resident false` 释放 **12.16 GiB** wired 锁定显存（`32.1 -> 19.6 GiB`）；`--ple-bits 3` 流式 GPU 压至 3-bit `g64`（再省 **3.58 GiB** 物理内存，冷加载提速至 **`7.14 s`**）。
- **单 CommandBuffer 无损 Lightning MTP + 6-gram Prompt Lookup**：保留 1 层原生精度 MTP 草稿头（`K=2` 为 M5 Pro 最优）+ 3-bit `151,680` 短表 `draft_lm_head` + `~0.35 ms` GPU 局部回滚，实测 `--dense-bits 4` 达 **116.0–132.2 tok/s**、`native` 达 **96.6–111.7 tok/s**，支持贪婪精确一致与无损 Leviathan 随机采样校验。
- **8.6 MB 纯净单文件分发 + 自动 Hugging Face 下载**：彻底告别 215 MB `mlx.metallib`、C++ 运行时与 Python。执行 `qwen4 serve --dense-bits 4 --open` 即可开箱使用，自动拉取缺失权重与 companion tokenizer 至 `~/.cache/huggingface/hub`（支持 Range 断点续传、完整性校验与 `HF_ENDPOINT` 国内镜像）。
- **内嵌 Anthropic 风格 Web 工作室 + 本地 SQLite 持久化**：React 19 + Tailwind CSS v4 前端通过 `rust-embed` 直接打入单文件，支持原生切换 Anthropic `/v1/messages`、OpenAI Chat 与 Responses，内置可折叠 `<think>`、Claude Artifacts HTML/React/Mermaid 实时预览与沙箱 Python/Rust 运行器、最高 128K 输出与自动续写、实时 TTFT/tok/s 遥测与一键 `/v1/state/fork`。
- **GPU 原生语法受控解码（`llguidance`）**：通过 `logits_bf16_to_f32_mask_native` 在 GPU 侧直接掩码，严格 JSON Schema 端到端 HTTP/SSE 达 **81.6 tok/s**，并支持思考模式下 `</think>` 后延迟激活约束。
- **毫秒级 GPU 混合状态分叉（`/v1/state/fork`）**：一次 Prefill 保存 DeltaNet + QSA KV + PLE + MTP 完整状态，通过无损 `ushort4` GPU 切片在 **6.51 ms** 内分叉并行 Agent 轨迹，支持动态 KV 容量扩展至 128K 与 O(1) QSA 稀疏索引（`kv_len > 2048`）。
- **完整双生态兼容（OpenAI / Anthropic / Claude Code）**：
  - OpenAI：`/v1/chat/completions`、`/v1/responses`（`store=true` + `previous_response_id`）、`/v1/completions`、`/v1/models`、`/v1/models/{id}`
  - Anthropic：`/v1/messages`（`thinking`、`redacted_thinking`、`signature_delta`、`output_config`、`stop_sequences`）、`/v1/messages/count_tokens`
  - 虚拟模型别名（`qwen4-instant`、`qwen4-35b-a3b`、`qwen4-reasoner`）共享同一份常驻 GPU 权重。

---

## 性能基准测试（Performance Benchmarks）

以下所有 `qwen4-rs` 数据均在 **Apple M5 Pro（64 GB 统一内存，307 GB/s LPDDR5X，macOS 27.0.1，原生 Metal 4 AOT）** 上使用 `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` 实测获得（完整报告见 `clade:RES-164`、`clade:RES-165`、`clade:RES-166`）。

### 1. 原生 Metal 4 对比原 MLX 及主流 Apple Silicon 推理引擎

| 工具 / 引擎 | 技术栈与后端 | 单流 Decode 速度（Apple Silicon Pro 级，4-bit / oQ4e） | 35B 冷加载耗时 | 无损 Lightning MTP | JSON Schema（`llguidance`） | GPU 混合状态分叉（`/v1/state/fork`） | 原生 Anthropic `/v1/messages` + `thinking` | 发行包体积与外部依赖 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-rs`（原生 Metal 4）** | **纯 Rust + 原生 Metal 4 AOT（零 MLX，模型层 `#![forbid(unsafe_code)]`）** | **117.8–132.2 tok/s** *(HTTP/SSE `--dense-bits 4`；`native` **96.6–111.7 tok/s**；关 MTP **89.5 tok/s**)* | **5.1–5.7 s** *(7.0 s `/health` 就绪)* | **支持**（单 CB `K=2` + Prompt Lookup） | **支持**（**81.6 tok/s** GPU 掩码） | **支持**（**6.51 ms** 双分支 GPU 分叉） | **完整支持**（**122.2 tok/s** SSE + `<think>`） | **8.6 MB** 单文件（内嵌 466 KB metallib） |
| `qwen4-rs` *(旧版 MLX 0.32.5)* | 纯 Rust + MLX Metal 4 NAX | 92.2–100.1 tok/s *(关 MTP `4b` 79.2 tok/s)* | ~14–16 s | 支持（`K=2`） | 支持（65.8 tok/s） | 支持（14.9 ms） | 支持（77.0 tok/s） | ~55 MB + 215 MB `mlx.metallib` |
| **Ollama** | Go + llama.cpp / MLX 运行时 | ~58–77 tok/s *(M4/M5 Pro 社区实测参考)* | ~10–15 s | 部分 / 依赖后端 | 仅基础语法约束 | 不支持 | 部分兼容层 | Go 二进制（无内置聊天前端） |
| **LM Studio** | Electron 桌面应用 + llama.cpp / MLX | ~40–65 tok/s *(4-bit GGUF/MLX 社区参考)* | ~10–20 s | 依赖底层后端 | 仅 GBNF | 不支持 | 部分支持 | 闭源桌面客户端 |
| **llama.cpp (`llama-server`)** | C++ + GGUF Metal | ~43–65 tok/s *(M 系列 Pro/Max 4-bit GGUF 参考)* | ~8–15 s | 需外挂草稿模型 | GBNF | 仅文件级槽位保存 | 部分支持 | C++ 二进制 + 基础前端 |
| **`mlx-lm` / `oMLX`** | Python + MLX Metal | ~55–95+ tok/s *(视 MTP 与量化而定，含 Python 开销)* | ~12–18 s | 视版本支持 | Outlines / Python | 仅前缀缓存 | `oMLX` 部分支持 | 需 Python + venv + 215 MB `mlx.metallib` |

> **数据透明度说明**：`qwen4-rs` 所有数据均为本机 Apple M5 Pro 64 GB 端到端实测值（完整原始日志归档于 `clade:RES-164`）。Ollama、LM Studio、`llama.cpp` 与 `mlx-lm` 栏位取自社区公开的 Apple Silicon Pro/Max 级别 Qwen4-35B-A3B / Qwen3.5-35B-A3B 4-bit 参考区间。

### 2. 独立单文件 `qwen4 serve` 端到端 HTTP/SSE 实测（`--dense-bits 4`，Apple M5 Pro 64 GB）

| 场景 | 协议 / 接口 | TTFT | 端到端 HTTP/SSE | 原 MLX SSE | 相对 MLX 提升 | 验证结果 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **冷启动就绪** | `GET /health` | **7.00 s** | — | ~20+ s | **提速 ~3×** | 35B `pread` 并行加载 + GPU 重量化 + 预热 |
| **贪婪代码生成（256t）** | `POST /v1/chat/completions` | 220.2 ms | **132.2 tok/s** | 99.4 tok/s | **+33.0%** | `qwen4-instant`, `temp=0.0`, `K=2` |
| **随机采样代码（256t）** | `POST /v1/chat/completions` | **35.1 ms** *(前缀缓存命中)* | **117.8 tok/s** | 91.5 tok/s | **+28.7%** | `temp=0.6, top_p=0.95`, 无损 Leviathan MTP |
| **Anthropic 深度思考（`<think>`）** | `POST /v1/messages` | 190.7 ms | **122.2 tok/s** | 77.0 tok/s | **+58.7%** | `qwen4-reasoner`, 原生 `thinking` 块 |
| **JSON Schema（`llguidance`）** | `POST /v1/chat/completions` | 211.7 ms | **81.6 tok/s** | 65.8 tok/s | **+24.0%** | 100% 严格合规 JSON |
| **GPU 状态分叉与续写** | `POST /v1/state/fork` | **6.51 ms** *(2 分支)* | **288.2 ms** *(20t 回复)* | 14.9 ms | **提速 2.3×** | 100% 精确召回（`cached_tokens=45`） |

### 3. 多精度与多场景引擎基准对比（`m3_mtp_shootout`, `K=2`, Apple M5 Pro 64 GB）

| 引擎与精度模式 | 冷加载 | 基础 `S=1` 解码 | LRU 256t Greedy (`K=2`) | 代码重构 384t (`K=2`) | LRU 256t 随机 (`t=0.6, p=0.95`) | 6.4K 长上下文 QSA 稀疏 (`K=2`) | CPU 编码耗时 / 周期 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **原生 Metal 4 (`native`)** | **5.10 s** | **73.4 tok/s** *(MLX 63.6, +15.4%)* | **96.6 tok/s** *(MLX 88.0, +9.8%)* | **111.7 tok/s** | **89.4 tok/s** *(MLX 84.6, +5.7%)* | **104.1 tok/s** (PASS) | **269 µs** |
| **原生 Metal 4 (`--dense-bits 6`)** | **5.70 s** | **78.6 tok/s** *(+11.5%)* | **109.0 tok/s** | **119.1 tok/s** | **111.1 tok/s** | **104.6 tok/s** (PASS) | **259 µs** |
| **原生 Metal 4 (`--dense-bits 4`)** | **5.22 s** | **89.5 tok/s** *(MLX 79.2, +13.0%)* | **116.0 tok/s** *(MLX 102.4, +13.3%)* | **130.9 tok/s** *(MLX 111.9, +17.0%)* | **120.2 tok/s** *(MLX 97.2, +23.7%)* | **123.3 tok/s** (PASS) | **265 µs** |

> 通过 `qwen4 serve --dense-bits 6`（近无损）或 `--dense-bits 4`（极限速度），可在加载时于 GPU 原地压缩 8-bit 稠密线性层，同时完整保留 4-bit 路由 MoE、6-bit `lm_head` 与 1 层原生精度 MTP 草稿头。

### 4. 超长上下文 Prefill 与 QSA 稀疏解码实测（`v0.3.0`, `clade:RES-165`, Apple M5 Pro 64 GB）

| 上下文长度与精度 | `v0.2.0` Prefill TTFT | `v0.3.0` Prefill TTFT（速度） | Prefill 提速 | `v0.3.0` Decode（`K=2`） | 大海捞针召回（`TITAN-M5-4096`） |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **6,420 tokens (`--dense-bits 6`)** | `14.45 s` (`444 tok/s`) | **`5.77 s` (`1,114 tok/s`)** | **2.51×** | **`109.4 tok/s`** | **100% 通过** |
| **6,420 tokens (`--dense-bits 4`)** | `14.45 s` (`444 tok/s`) | **`5.66 s` (`1,135 tok/s`)** | **2.55×** | **`124.0 tok/s`** | **100% 通过** |
| **67,390 tokens (`--dense-bits 6`)** | `~177.5 s` (`380 tok/s`) | **`67.88 s` (`993 tok/s`)** | **2.62×** | **`90.7 tok/s`** | **100% 通过** |
| **67,390 tokens (`--dense-bits 4`)** | `~177.5 s` (`380 tok/s`) | **`63.68 s` (`1,058 tok/s`)** | **2.79×** | **`119.9 tok/s`** | **100% 通过** |

> 40 层 256 专家 MoE Prefill（`S=512`）借助 M5 NAX `TM=32, BN=64, BK=64` 分组内核从 **`1,167 ms` 降至 `146 ms`（7.97× 加速）**；10 层 QSA 稀疏 Prefill 借助 GQA-8 共享 KV SRAM 分块从 **`124 ms` 降至 `86 ms`（1.44× 加速）**。

### 5. 加载期安全模型裁剪与 PLE 显存治理实测（`v0.4.0`, `clade:DES-399`, `clade:RES-166`）

| 配置（`--dense-bits 4, K=2`） | 活跃词表 | `lm_head` | PLE 显存 | Wired 锁定 | 冷加载 | LRU 256t | 中文 Rust 256t（接受率） | 6.4K 长上下文 | 大海捞针 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **基线（`all, 6b, 4b, res=true`）** | `248,320` | `394 MiB` | `12,207 MiB` | `32,084 MiB` | `12.49 s` | `102.3 tok/s` | `95.0 tok/s` (`53.0%`) | `107.0 tok/s` | **通过** |
| **`--vocab-filter zh-en`** *(100% 无损中英)* | **`183,075`** | **`290 MiB`** | `12,207 MiB` | `31,927 MiB` | `10.42 s` | `100.6 tok/s` | **`98.1 tok/s`** (`53.0%`) | **`112.0 tok/s`** | **通过** |
| **`+ --lm-head-bits 4`** *(腰斩 `lm_head`)* | **`183,075`** | **`201 MiB`** | `12,207 MiB` | `31,837 MiB` | `9.71 s` | `103.8 tok/s` | **`99.6 tok/s`** (`53.3%`) | **`120.9 tok/s`** | **通过** |
| **`+ --ple-resident false`** *(省 12.2 GiB 锁)* | **`183,075`** | **`201 MiB`** | `12,207 MiB` | **`19,630 MiB`** | **`8.48 s`** | `104.8 tok/s` | **`103.5 tok/s`** (`58.1%`) | **`121.1 tok/s`** | **通过** |
| **极限精简（`+ --ple-bits 3`）** *(省 3.6 GiB)* | **`183,075`** | **`201 MiB`** | **`8,545 MiB`** | **`19,630 MiB`** | **`7.14 s`** | **`119.4 tok/s`** | **`105.5 tok/s`** (`60.2%`) | **`117.7 tok/s`** | **通过** |

> 一键推荐 Profile：`qwen4 serve --open --profile balanced`（近无损主力档，约 20 GiB Wired）、`--profile fast`（极限速度档，19.6 GiB Wired，lm_head 腰斩 49%）、`--profile compact`（36 GB Mac 省内存档，再省 3.58 GiB RAM，7.14 秒冷加载）。支持单项覆盖（如 `--profile fast --vocab-filter all`）。

---

## 快速开始

### 方式 A：直接下载预编译 Release（Apple Silicon，仅 8.6 MB 单文件包）

从 [GitHub Releases](https://github.com/tyrchen/qwen4-rs/releases) 下载最新版本自包含压缩包：

```bash
# 1. 解压单一独立可执行文件 `qwen4`（零 MLX，内嵌 522 KB Metal 4 metallib 与 Web UI）
tar -xzf qwen4-v0.4.1-aarch64-apple-darwin.tar.gz
cd qwen4-v0.4.1-aarch64-apple-darwin

# 2. 检查芯片、原生 Metal 4 AOT 引擎、内嵌前端与本地缓存
./qwen4 doctor

# 3. 启动服务并打开 Anthropic 风格 Web 界面（一键选择 balanced | fast | compact | native）
./qwen4 serve --profile fast --open
```

> 完全自包含：可将 `./qwen4` 直接复制到 `~/.local/bin/qwen4`，无需任何外部 `.metallib` 或动态库。

### 方式 B：从源码编译安装

环境依赖：Apple Silicon Mac（推荐 48–64 GB 统一内存，带 Xcode CLI 工具 `xcrun metal`）、Rust 工具链（`rustup`）以及 `pnpm`（用于构建内嵌前端）。无需 CMake，无需拉取 MLX！

```bash
git clone https://github.com/tyrchen/qwen4-rs.git
cd qwen4-rs

# 1. 构建内嵌前端并编译安装独立 `qwen4` 到 ~/.cargo/bin
make web-install
make install

# 2. 一键启动服务与浏览器聊天界面（缺权重自动拉取）
qwen4 serve --dense-bits 4 --open
```

---

## CLI 常用命令

```bash
# 启动服务与内嵌 Web UI 并自动打开浏览器（一键选择运行时 Profile）
qwen4 serve --open --profile balanced   # 近无损主力档（约 20 GiB Wired）
qwen4 serve --open --profile fast       # 极限速度档（19.6 GiB Wired，lm_head 腰斩 49%）
qwen4 serve --open --profile compact    # 36 GB Mac 省内存档（再省 3.58 GiB，7.1 秒冷加载）
qwen4 serve --open --profile fast --vocab-filter all   # 组合单项覆盖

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
│   ├── cli/            # 零 MLX 单文件 `qwen4` CLI（serve/pull/models/chat/doctor、HF 自动下载、内嵌前端）
│   ├── server/         # 零 MLX Axum HTTP/SSE 服务端运行时（OpenAI + Anthropic + /v1/state + SQLite + 沙箱）
│   └── web/            # Anthropic 风格 React 19 + Vite + Tailwind CSS v4 工作室前端（Artifacts 预览 + 128K 自动续写）
├── crates/
│   ├── backend/        # GPU 后端 trait（Backend/DeviceBuffer/CommandList/Qwen4Kernels）、内核参数 ABI、scratch arena、量化权重与 pread 直读加载器
│   ├── metal-runtime/  # Apple Metal 4 后端（内嵌 466 KB AOT metallib、MTLResidencySet、全套自研内核）
│   ├── engine/         # #![forbid(unsafe_code)] 与后端无关的 40 层 Qwen4-35B-A3B 引擎、单命令列表 Lightning MTP、QSA 稀疏索引与 GPU 状态克隆
│   ├── reference/      # 与后端无关的纯 Rust CPU 参照实现（兼容 MLX 的 affine 量化、matmul、softmax、top-k、RMSNorm），用于 GPU kernel 对比测试
│   ├── core/           # 配置管理、强类型错误、采样参数、DenseBits、虚拟模型别名与输入校验
│   └── tokenizer/      # HF 分词器、Qwen4 MiniJinja 对话模板与 llguidance 语法引擎
```

---

## 开源协议

MIT License — 详见 [LICENSE.md](LICENSE.md)。

Copyright © 2025–2026 Tyr Chen
