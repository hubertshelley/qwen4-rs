# Native Tensa Studio（nsh 纯 Rust 客户端）— 设计

- 状态：v2.1（Phase 0 已实现于 `apps/studio-native`，待评审后续阶段；基于 nsh **0.9.0**，2026-12-15）
- 分支：`test`（`master` 仅用于同步上游）
- 实施计划：[native-studio-impl-plan.md](native-studio-impl-plan.md)
- 参考实现：Web Studio [apps/studio](../apps/studio)（React 19，~15k 行 TSX，8 个 Tab）

## 1. 目标

1. 在 tensa 仓库内新增一个**可选**的原生桌面客户端 `tensa-studio`，用 [nsh](https://nsh.dev)（Native Shell）**纯 Rust** 编写，复用现有 `tensa serve` 的 HTTP/SSE API，布局与视觉参考 Web Studio。
2. 对上游零侵入：不进根 workspace、不进 `tensa-cli` 默认构建、不改服务端、不新增主二进制依赖。
3. 分阶段交付，最终以 PR 形式提交到 `tyrchen/tensa`。

## 2. 非目标

- 不替换 Web Studio；两者并存，共用同一套服务端 API 与数据（服务端 SQLite）。
- 不在 `tensa` 主二进制里内嵌 nsh（会把 wgpu/naga、syntect、resvg、objc2-* 全带进主包，Linux CI 还要装 GTK4，已否决）。
- Phase 0–1 不做麦克风录音（nsh 0.9 明确把录音列为 non-goal，用应用内 `cpal` 模块补，见 D3）。
- 不面向 iOS / Android / Web（nsh 具备能力，但不在本轮范围）。
- 不做像素级复刻：nsh 是平台原生视图，目标是"原生控件 + 同一套配色与布局"。

## 3. 调研结论

### 3.1 tensa 侧

- `tensa` 单二进制（[apps/cli](../apps/cli/Cargo.toml)），通过 [build.rs](../apps/cli/build.rs) + `rust-embed` 内嵌 Web Studio；根 [Cargo.toml](../Cargo.toml) 的 `apps/*` 是 workspace 成员，`apps/studio` 被 `exclude`。
- **客户端几乎无状态**：会话、设置、多用户都存服务端 SQLite，所有交互走 HTTP/SSE。原生客户端只是一个 HTTP/SSE 消费者，与 Web 平级。
- 客户端需要的端点：

| 分组 | 端点 |
|---|---|
| 推理 | `POST /v1/messages`（Anthropic SSE）、`POST /v1/chat/completions`、`POST /v1/responses`、`GET /v1/models`、`GET /health` |
| 会话/设置/用户 | `/v1/conversations[/{id}]`、`/v1/studio/settings`、`/v1/users[/{id}]`、`/v1/history` |
| 状态 | `GET /v1/state`、`/v1/state/{id}`、`POST /v1/state/fork` |
| 运行时 | `GET /v1/runtime/status`、`/v1/runtime/models`、`POST /v1/runtime/models/load|unload`、`GET /v1/runtime/events`（SSE） |
| 任务与产物 | `GET /v1/jobs`、`/v1/jobs/{id}`、`POST /v1/jobs/{id}/cancel`、`GET /v1/jobs/{id}/events`（SSE）、`GET /v1/artifacts/{id}[/meta]` |
| 媒体（Phase 2–3） | `POST /v1/audio/speech`、`/v1/audio/transcriptions`、`/v1/music/generations`、`/v1/videos/generations`、`/v1/svg/vectorize`、`/v1/images/generations`、`/v1/kids/*` |

### 3.2 nsh 侧（0.9.0）

版本事实：crates.io `nsh-core` 0.9.0 发布于 2026-12-09；本地 checkout 已对齐 `origin/main`（比 v0.9.0 多 689 个提交，本文 API 以 v0.9.0 为准，已核实 `element/audio.rs` 在 tag 中存在）。本机 `nsh` CLI 为 0.8.0，可升级。

- **纯 Rust 应用**：关闭平台 crate 的 `js` feature 后不链接 QuickJS；`cargo run` 直接跑在 AppKit / Win32 / GTK 4 原生视图上。MSRV 1.97（tensa 锁定 1.100.0，满足）。
- **组件模型**：组件体只运行一次，只有绑定（闭包 / signal / memo）会重跑；没有 re-render、没有 hook 顺序。`#[component]` + `Props` / `Event` / `Scope`，构造器是同名小写函数， setter 与字段同名。
- **项目布局**（规范 `skills/nsh/references/rust.md`）：`lib.rs`（`#[native_module]` + 根组件）、`main.rs`（`run_app`）、`shell.rs`、`store.rs`、`nav.rs`、`pages/`、`components/`、`ui/`、`tests/`；`nsh.json`（`"rust": "."`，`"root": "App"`）+ `theme.json`（shadcn `cssVars`）。
- **测试**：`nsh_testing::Headless`（真引擎、无窗口，60 Hz 帧）；`StubNetwork` 桩住 `fetch`、`MemoryStorage`、手动时钟；选择器 `role:button[Add]` / `text:...` / `id:...`；步骤 `press` / `type_text` / `wait_for` / `back` / `on_dialog`。`*.test.tsx` + `nsh test --target macos` 可在真平台截图。
- **音频（0.9 新增）**：`nsh_core::prelude::{load_sound, audio_player, audio_available}`；`AudioPlayer` 从 URL 流式播放，事件 `Load{duration}` / `Playing` / `Paused` / `Progress{position,duration}` / `Buffer` / `Ended` / `Failed`，macOS 用 AVPlayer。
- **Rust `fetch` 只返回完整 body**（流式仅 TSX 有）；`background(fut)` 在引擎的多线程 tokio runtime 上 `tokio::spawn`，`spawn(fut)` 在引擎线程运行且随 owner 取消；引擎线程可直接 await tokio channel。
- **原生组件**：`#[native_components(macos)]` 在 crate 根注册 `NativeComponent`，用于需要挂平台 NSView 的内容；录音不需要视图，不走这条路（见 D3）。
- **WebView / Video**：macOS 上 `WKWebView` 与 AVFoundation 视频均为平台内置，无额外 feature。

### 3.3 Web Studio → nsh 能力映射

| Web 实现 | nsh 0.9 对应 | 结论 |
|---|---|---|
| 左侧 rail + 顶栏 + 内容区（Tailwind flex） | `view().flex_row()...` + typed styles | ✅ |
| 暖色主题 `#FAF9F5`/`#D97757` + 暗色切换 | `theme.json` cssVars + 绑定里读 `theme()` | ✅ |
| react-markdown 流式渲染 | `text_view().markdown(..)` + `MarkdownOptions{streaming}` | ✅ |
| 代码块复制 | `TextViewCodeAction` 内置 | ✅ |
| Tab 保活（`mountedTabs`） | 首次选中时挂载，之后 `style_when(未选中, hidden)` | ✅ |
| `<img>` / `<video>` | `image` / `video`（AVFoundation） | ✅ |
| 文件选择 / 拖放 | `pick_paths(OpenDialog)` / file drop | ✅ |
| 剪贴板 / localStorage / 动画 / 模糊 | clipboard / `storage` / 动画图 / blur | ✅ |
| **SSE 流式响应**（`/v1/messages`、`/v1/runtime/events`、`/v1/jobs/{id}/events`） | Rust `fetch` 无流式 | ⚠️ D1 |
| **音频播放**（TTS / Music） | `audio_player(url)` | ✅（0.9 新增） |
| **麦克风录音**（Transcribe 页） | 无；`nsh-extra` 的 `Speech` 只出转写，拿不到原始音频 | ⚠️ D3 |
| 波形 / 频谱（Web Audio AnalyserNode） | 无 PCM 回调 | ⚠️ D3 |
| HTML artifact 预览（iframe sandbox） | `WebView`（WKWebView） | ✅ Phase 3 |

## 4. 关键决策

### D1 SSE 流式：自带 reqwest，不依赖 nsh `fetch`

- Rust `fetch` 返回完整 body，无法 incremental 消费 SSE。方案：`background(async move { reqwest SSE 读循环 })` → `tokio::sync::mpsc` → `spawn(async move { while let Some(ev) = rx.recv().await { signal.set(..) } })`（引擎线程）。
- 取消：`spawn` 返回的 task 随 owner（会话页 / 根 store）销毁而取消，task 被 drop 时关闭 `rx`，`background` 任务 `send` 失败即退出并断开连接。
- 抽象：定义 `EventStream` trait（`fn open(url, headers) -> Pin<Box<dyn Stream<Item = Result<SseEvent, SseError>>>` 之类的纯 Rust 抽象），reqwest 只是其中一个实现；headless 测试注入 fake 实现，`StubNetwork` 继续桩住普通 `fetch`。
- 可选：向 longbridge/nsh 提 `fetch_stream` PR（`FetchEvent::Data` 平台层已有，只差 Rust 面暴露）。不是前置条件。
- 选 reqwest 而非 ureq：tensa 已用 reqwest（`stream` feature），异步与 tokio channel 配合最直接；不混入第三套 HTTP 栈。
- **任务归属（Phase 0 实测踩坑）**：`spawn` 的任务归属于调用它的 owner。Send 按钮位于 `when(streaming, Stop).otherwise(Send)` 分支里，`send()` 一执行 `streaming` 翻转、分支被销毁，在按钮 handler 里 spawn 的回复任务随即被取消。因此回复任务由根组件启动的 runner（`store::start_replies`，经 unbounded channel 接收 job）代为 spawn，归属于根；页面代码只投递 job。规则：**长生命周期任务一律从根（或 store 的 runner）启动，不从会被 `when`/`each` 回收的分支里启动。**
- 回复完成的判定以 `message_stop` 事件为准（收到即释放 composer 并断开），不等 socket 关闭。

### D2 音频播放：直接用 `AudioPlayer`

- TTS / Music 产物通过 `GET /v1/artifacts/{id}` 提供，`audio_player("http://127.0.0.1:8420/v1/artifacts/{id}", PlayerSettings::default())` 让平台引擎自己流式拉取，不经过 nsh `fetch`。
- 进度条 / 拖动条读 `Progress` 事件，`Duration` 来自 `Load`。
- 需确认：macOS AVPlayer 对 48 kHz WAV 的支持（文档推荐 WAV / AAC，应无问题）。

### D3 麦克风录音：应用内普通 Rust 模块 + `cpal`，不需要原生组件

- nsh 0.9 设计文档明确 recording 为 non-goal；`Speech` 模块只给转写文本。
- 录音不需要任何屏幕视图，所以**不走** `#[native_components]`（那是给需要挂平台 NSView 的内容用的）。直接在应用 crate 里写 `audio/mic.rs`：`cpal`（0.18，CoreAudio / WASAPI / ALSA）在音频线程上采集 → 通道交给 `blocking()` 任务用 `hound` 编码 WAV → `nsh fetch` 上传 `/v1/audio/transcriptions`；电平（RMS）用信号喂给 canvas 画波形。`hound` / `rubato` / `realfft` 与 tensa 主 workspace 同版本复用。
- 采样率：设备给什么录什么（通常 48 kHz），上传前用 `rubato` 重采样到服务端要求的采样率（以 `/v1/audio/transcriptions` 实际要求为准）。
- macOS 权限坑：访问麦克风需要 `Info.plist` 里的 `NSMicrophoneUsageDescription`，裸 `cargo run` 的可执行文件没有它会被系统直接杀掉。开发期用链接器参数 `sectcreate __TEXT __info_plist` 把 plist 嵌进二进制；发布用 `nsh package --target macos` 打成 `.app`（它会写入该键）。
- 可选：`voice_activity_detector`（Silero VAD）做自动断句，非必需。
- 在此之前（Phase 0–1），Transcribe 页只提供"选择音频文件上传"（`pick_paths` + `FileFilter` wav/mp3/m4a/flac），覆盖 Web 页已有的上传路径。

### D4 依赖版本：所有 `nsh-*` 同版本 `=0.9.0`，Cargo.lock 锁定

- nsh 迭代很快（0.4 → 0.9 约六周，main 比 0.9.0 又多 689 提交）。所有 `nsh-*` 必须同版本；本模块用精确版本 + lockfile，升级作为显式动作。
- nsh 规范要求 `nsh_base` 组件在应用自己的 `ui/` 里**各包一层**（它本身无外观），这同时把 nsh API 变更的影响限制在 `ui/` 内。
- 平台 crate feature：`default-features = false, features = ["svg", "highlight"]`（图标 + 代码块高亮）；`math` 不开（Web Studio 无 KaTeX）；`js`/`zlib`/`crypto`/`websocket`/`shader`/`term`/`updater` 关闭。

### D5 仓库位置：`apps/studio-native/`，独立 workspace

- 与 `apps/studio`（已 exclude）并列；根 `Cargo.toml` 的 `exclude` 增加 `"apps/studio-native"`。`nsh init --template rust` 生成的应用本身就是独立 `[workspace]`（"an app inside another project builds on its own"），与 nsh 自身处理 `crates/gpui` 的方式一致。
- 包名 `tensa-studio-native`，二进制 `tensa-studio`。
- 工具链继承仓库根 `rust-toolchain.toml`（1.100.0）。
- Makefile 新增 `studio-native-build` / `studio-native-run` / `studio-native-test`，CI 单独 job（macOS runner），不进 `make lint` / `make test` 的默认集合。

### D6 服务端地址与鉴权

- `--server <url>`（默认 `http://127.0.0.1:8420`，环境变量 `TENSA_SERVER_URL`），持久化到 nsh `storage`；可选 `Authorization: Bearer <api key>`，与 Web Studio 的 `apiKey` 设置同义。Phase 1 提供设置面板。
- `main` 解析 `--server` / `--api-key`（env `TENSA_SERVER_URL` / `TENSA_API_KEY`）交给 store；不经 `main` 运行根组件的宿主（`nsh run`、`nsh test`）由 store 直接读 `TENSA_SERVER_URL`。

## 5. 架构

### 5.1 模块布局

```text
apps/studio-native/
  Cargo.toml            # [workspace]；nsh-core / nsh-base / nsh-platform-{macos,linux,windows} =0.9.0
  nsh.json              # name, id, "rust": ".", "root": "App", "theme": "theme.json"
  theme.json            # Tensa 暖色 / 暗色 → shadcn cssVars
  src/
    lib.rs              # #[native_module("tensa-studio/native")] + 根组件 App（仅此）
    main.rs             # run_app(AppSource::Rust(Root::of::<App>))，按平台 cfg 选 platform crate
    shell.rs            # 左 rail + 顶栏 + 内容区；tab 选择与保活
    store.rs            # 全局 store：server 配置、runtime status/models/jobs、users、active user
    api/                # 纯 Rust，不依赖 NSH（可单测）
      mod.rs
      dto.rs            # /v1/* 的 serde 类型（camelCase）
      client.rs         # nsh fetch 封装：request/response
      sse.rs            # SSE 解析器 + EventStream trait
      sse_reqwest.rs    # reqwest 实现（background + mpsc）
      anthropic.rs      # /v1/messages 事件 → 流事件归并
      openai.rs         # /v1/chat/completions、/v1/responses
    pages/
      chat.rs           # 会话列表、消息列表（TextView 流式）、输入框
      runtime.rs        # 设备/显存、模型 load/unload、jobs
    ui/
      theme.rs          # 对 theme() 的语义化别名（ACCENT、SURFACE…）
      controls.rs       # 包一层的 button / input / switch / tabs
      parts.rs          # pill、icon button、panel、telemetry chip
      icons.rs          # lucide 图标路径（svg）
    assets.rs
  tests/
    flows.rs            # Headless 流程：StubNetwork + fake EventStream
    sse.rs              # SSE 解析器与事件归并的单测
```

### 5.2 数据流

```text
Chat     composer → store.send(text)
         → spawn (engine thread) 持有 rx
         → background(reqwest POST /v1/messages, stream=true) → mpsc<StreamEvent>
         → rx.recv().await → Signal<ChatItem>.update(content | reasoning)
         → text_view(.markdown(move || ..).options(streaming))
         → 流结束后 PUT /v1/conversations/{id}（nsh fetch）

Runtime  根 store 启动常驻任务：fetch 初始快照
         → background(reqwest GET /v1/runtime/events) → mpsc<RuntimeEvent>
         → 断线按 1s/2s/5s/30s 退避重连，重连后重新 fetch 快照
         → status / models / jobs 的 Signal，顶栏与 Runtime 页绑定

其它 API 一律 nsh fetch（可被 StubNetwork 桩住），在 spawn / resource 中 await
```

### 5.3 UI 结构（对应 Web `StudioShell`）

- 左侧 68pt rail：Logo、Chat / Speech / Transcribe / Music / Video / SVG / Kids / Runtime 八个图标按钮（未实现的 Tab 显示为 disabled）、底部明暗切换。
- 顶栏：品牌字标、设备名、显存用量、常驻模型 pill（loading 时计时，ready 时短暂高亮）、jobs 计数、用户菜单（Phase 1）。
- 内容区：首次选中才挂载，切换后 `hidden` 保活，Chat 流不中断。
- 主题：`theme.json` 把 Tensa 配色映射到 shadcn token（background `#FAF9F5` / `#141413`，foreground `#141413` / `#F4F3EE`，primary `#D97757`，border `#E5E2D9` / `#2A2A27`，muted `#F2EFE7` / `#181816`），组件内一律在绑定里读 `theme()`，不写死颜色。

## 6. 测试策略

| 层 | 方式 |
|---|---|
| SSE 解析器、Anthropic/OpenAI 事件归并、DTO | 普通 Rust 单测（`tests/sse.rs`），不起引擎 |
| store 逻辑 | 纯函数为主；需要引擎的用 `Headless` + fake `EventStream` |
| 页面流程 | `Headless::start(EngineConfig{ network: StubNetwork, storage: MemoryStorage, clock: manual, ..})`，`press` / `type_text` / `wait_for` 断言用户可见结果 |
| 视觉 | 一个 `*.test.tsx` 用 `nsh test --target macos` 截图（明/暗），人眼检查 |
| 平台 | `nsh test --target macos`（Phase 4 进 CI） |

Headless 不验证颜色、间距、图片加载、原生输入；这些靠截图与真机。

## 7. 风险与缓解

| 风险 | 缓解 |
|---|---|
| nsh API 快速漂移 | 锁 `=0.9.0`；nsh 组件统一在 `ui/` 包一层；升级作为独立 PR |
| SSE 自管（取消、重连、背压） | `EventStream` trait 隔离；单测覆盖分片/多行 `data:`/中断；task drop 即断连 |
| 上游 PR 接受度（扩 scope） | 独立 workspace 零侵入；主包零新依赖；单独 CI job；分阶段 PR |
| Linux 客户端需 GTK 4.14+ / GStreamer | CUDA 服务器通常 headless，Linux 列为编译门禁而非交付目标；Windows 客户端用于连远程 `--bind 0.0.0.0` |
| `#![forbid(unsafe_code)]` | 新 crate 沿用；nsh Rust API 不要求应用侧 unsafe（gallery-rs / tasks-rs 均无） |
| 许可证 | nsh Apache-2.0 与 tensa MIT 兼容；关闭 `js` 不链 QuickJS |
| 录音/波形无原生支持 | Phase 2 应用内 `cpal` 模块（非原生组件）；之前文件上传兜底 |

## 8. 对上游 PR 的考虑

- PR #1（Phase 0–1）：`apps/studio-native` 独立 workspace + Makefile 目标 + README 段落（英文）+ macOS CI job。强调"可选、零侵入、与 Web Studio 共用 API"。
- 后续 PR：语音（Phase 2）、媒体（Phase 3）、`tensa studio` 子命令拉起 `tensa-studio`（可选）。
- PR 前需 `git fetch` 上游 `tyrchen/tensa` 并 rebase；提交信息遵循仓库的 conventional commits 风格，不带 AI 署名。

## 9. 待确认事项

1. 目录与命名：`apps/studio-native/`，包 `tensa-studio-native`，二进制 `tensa-studio` —— 是否接受？
2. Phase 0/1 以 macOS 为交付目标、Windows/Linux 仅保证编译 —— 是否接受？
3. SSE 自带 reqwest（D1）而非等待 nsh 上游 —— 是否接受？
4. `tensa studio` 子命令是否纳入 PR 范围，还是保持完全独立？
5. 提 PR 时设计文档是否需要英文版（本文档当前为中文）。
