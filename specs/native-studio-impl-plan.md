# Native Tensa Studio — 实施计划

- 设计：[native-studio-design.md](native-studio-design.md)
- 原则：每个 Phase 结束时 `cd apps/studio-native && cargo clippy --all-targets -- -D warnings && cargo nextest run` 全绿，macOS 真机能跑；每个 Phase 可独立成一个上游 PR。

## Phase 0 — 脚手架 + 两条 SSE 打通（PoC）

状态：**已完成**（2026-12-15，`apps/studio-native`）。`make studio-native-check` 与 `make studio-native-test` 全绿（20 个测试：SSE 解析器、事件归并、DTO、store 纯逻辑，加 3 条 headless 流程）；`nsh test --target macos` 在真机 macOS 上对服务端完成流式回复并截图（明/暗）。0.4 的 `/health`、`/v1/models` 调用因 Phase 0 无调用方而未加，归入 Phase 1。

目的：验证 D1（SSE 自管）、`TextView` 流式、独立 workspace 零侵入，三者成立再铺页面。

| # | 任务 | 完成标准 |
|---|---|---|
| 0.1 | 根 `Cargo.toml` `exclude` 增加 `apps/studio-native`；创建独立 workspace、`nsh.json`、`theme.json`、`.gitignore`（`target/`、`.nsh/`） | `cargo build --workspace` 在根目录不编译新 crate；`cd apps/studio-native && cargo check` 通过 |
| 0.2 | `nsh-core` / `nsh-base` / `nsh-platform-*` 锁 `=0.10.0`，平台 crate `default-features = false, features = ["svg", "highlight"]`；`[lints]` 沿用 tensa（`unsafe_code = forbid`、`unwrap_used`/`expect_used` 仅测试允许） | `cargo tree` 无 QuickJS（`rquickjs` 不出现） |
| 0.3 | `src/main.rs`（三平台 cfg → `run_app`）、`src/lib.rs`（`#[native_module]` + `App` 根，`app_window().id("main")`）、`shell.rs`（rail + 顶栏 + 内容区，8 个 tab，未实现的 disabled） | `cargo run` 打开窗口，切换明暗主题生效，Chat / Runtime 可切换 |
| 0.4 | `api/dto.rs` + `api/client.rs`：`/health`、`/v1/models`、`/v1/runtime/status`、`/v1/runtime/models` 走 nsh `fetch`；server url 来自 `--server` / `TENSA_SERVER_URL` / storage | headless 测试用 `StubNetwork` 桩住，断言 store 状态 |
| 0.5 | `api/sse.rs`：SSE 解析器（跨 chunk 的分片、多行 `data:`、`event:` 字段、注释行）+ `EventStream` trait；`api/sse_reqwest.rs`：reqwest `bytes_stream` 实现，运行在 `background()`，经 `tokio::sync::mpsc` 交给 `spawn()` | `tests/sse.rs` 覆盖解析器；fake 实现可供测试注入 |
| 0.6 | `api/anthropic.rs`：`/v1/messages` 事件（`message_start` / `content_block_delta` 的 `text_delta`、`thinking_delta` / `message_stop` / `error`）归并为 `StreamEvent` | 单测覆盖归并逻辑 |
| 0.7 | `pages/chat.rs`（最小版）：单会话、输入框、发送、停止；`text_view` 流式 Markdown，thinking 块可折叠 | 与 `tensa serve` 对话，流式输出可见；Stop 立即中断；headless 测试：fake 流 → 屏幕出现回复 |
| 0.8 | Runtime 页（最小版）+ 顶栏 pill：常驻 SSE `/v1/runtime/events`，`snapshot` / `modelLoading` / `modelLoaded` / `modelUnloaded` 驱动 status / models 信号；断线退避重连 | `tensa load` / `tensa unload --all` 时顶栏 pill 与页面实时变化；headless 测试覆盖至少 `modelLoaded` 事件 |
| 0.9 | Makefile：`studio-native-build` / `studio-native-run` / `studio-native-test` | 三个目标可用 |

验收：`make studio-native-test` 全绿；macOS 上 Chat 对话流式 + Runtime 实时事件；根仓库 `make lint` / `make test` 不受影响。

## Phase 1 — Chat + Runtime/Models 完整

| # | 任务 | 完成标准 |
|---|---|---|
| 1.1 | 会话列表：`GET/PUT/DELETE /v1/conversations`，新建 / 删除 / 重命名，按用户隔离；服务端为真，本地仅缓存草稿 | 刷新后会话仍在；多会话并行流式互不打断（对应 Web 的 `streamingByConv`） |
| 1.2 | 多用户：`/v1/users` CRUD、用户菜单、active user 持久化到 `storage` | 切换用户后会话列表随之切换 |
| 1.3 | 设置面板：`/v1/studio/settings`（模型别名、API 模式 anthropic/openai/responses、maxTokens、温度、thinking、apiKey、server url） | 设置持久化到服务端；apiKey 不落日志 |
| 1.4 | Chat 完整：模型别名选择、thinking 展示与耗时、`max_tokens` 自动续写（Assistant Prefill，≤3 次）、复制、fork（`/v1/state/fork`）、停止 | headless 覆盖续写与 fork 的状态 |
| 1.5 | Runtime 页完整：设备与显存、模型列表 load/unload 按钮（`/v1/runtime/models/load|unload`）、jobs 列表与 cancel（`/v1/jobs`、`/v1/jobs/{id}/cancel`）、`/v1/state` 计数、health 轮询 | 操作结果实时反映；错误以用户可见方式呈现 |
| 1.6 | `ui/` 组件库成型：button / input / switch / tabs / tooltip / dialog / menu 各包一层，Tensa 配色 | 页面不再直接写颜色与圆角 |

## Phase 2 — 语音

状态：**已完成**（2026-12-15）。Speech 页：VoxCPM / IndexTTS 引擎选择、voice / instruct / speed / language、参考音频（文件 → base64）、生成后用 `AudioPlayer` 播放 artifact（AVPlayer 流式，服务端需支持 Range）、进度与耗时、保存为 WAV、历史列表（`/v1/history?capability=tts`）。Transcribe 页：文件选择（`pick_paths`）、cpal 录音（独立线程持有输入流，RMS 电平 → 波形）→ 手写 WAV 头 → multipart 上传、`verbose_json` 转写与 dual（as said / as written）、词级时间戳、指标。macOS 麦克风权限与 HTTP ATS 例外通过 `build.rs` 把 `Info.macos.plist` 嵌入可执行文件。50 个测试全绿；macOS 真机验证了 AVPlayer 对 artifact 的 Range 流式播放与进度事件。录音链路无法在自动化中验证（无麦克风），需真机点一次。

| # | 任务 | 完成标准 |
|---|---|---|
| 2.1 | Speech 页：VoxCPM / IndexTTS 工作台（`/v1/audio/speech`、`/v1/audio/indextts/stream`），产物用 `audio_player` 播放 `/v1/artifacts/{id}`，进度条读 `Progress` | 生成后可播放、暂停、拖动 |
| 2.2 | Transcribe 页（上传路径）：`pick_paths` + `FileFilter` 选音频 → `POST /v1/audio/transcriptions`（multipart），展示 verbatim / clean 双轨与时间戳 | 上传 wav 后出现转写 |
| 2.3 | `audio/mic.rs`：`cpal` 0.18 采集（音频线程）→ `blocking()` 里 `hound` 编码 WAV → `rubato` 重采样 → 上传；RMS 电平信号驱动 canvas 波形；macOS 开发期用 `sectcreate __TEXT __info_plist` 嵌入 `NSMicrophoneUsageDescription` | Transcribe 页可录音、看到波形并上传；无权限时给出可见错误而非崩溃 |
| 2.4 | 引用音频上传（IndexTTS 音色克隆）：文件选择 → multipart | 克隆流程可完成 |

## Phase 3 — Media

状态：**已完成**（2026-12-15）。Music（presets / 歌词 / 时长 / 模式，`/v1/music/generations` job 经 `/v1/jobs/{id}/events` 跟随，生成完自动播放、保存到 library、删除）；Video（quality / frames / fps / seed / two-stage / sound，首尾帧 I2V 文件选择，`video` 元素播放与保存）；SVG（`/v1/svg/trace/stream` 流式 token，`svg` 元素渲染，复制与保存）；Kids（`/v1/kids/schema` + `/v1/chat/completions` 写 storyboard，`/v1/kids/render` 渲染并播放）；Chat 回复里的 HTML/SVG 代码块可用 `WebView` / `svg` 元素预览。通用：`store::media`（root 任务运行器 + job 事件跟随）、`ui::form`（双向绑定表单字段）、`ui::playback`（播放按钮与进度）。66 个测试全绿；macOS 真机截图覆盖 Music / Video / SVG / Kids 页面。

| # | 任务 | 完成标准 |
|---|---|---|
| 3.1 | Music 页：presets（`/v1/music/presets`）、歌词、时长、异步 job 进度（`/v1/jobs/{id}/events`）、`audio_player` 播放 | 生成 10 s 片段可播放 |
| 3.2 | Video 页：`/v1/videos/generations`（含 I2V 首帧上传），`video` 元素播放 MP4 | 生成后可播放 |
| 3.3 | SVG 页：`/v1/svg/vectorize` / `/v1/svg/trace/stream`，`svg` feature 渲染结果，保存到文件（`pick_save_path`） | 图片转 SVG 并可保存 |
| 3.4 | Kids 页：`/v1/kids/schema`、`/v1/kids/render` | 渲染结果可预览 |
| 3.5 | Chat 的 HTML artifact 预览：`WebView` 替代 iframe sandbox | 生成的 HTML/React artifact 可预览 |

## Phase 4 — 打包与上游 PR

状态：**进行中**（2026-12-15）。4.1 CI job（`.github/workflows/build.yml` 的 `studio-native`：nightly fmt check、clippy pedantic、nextest、doc tests，macOS runner，独立 workspace 缓存）；4.2 `nsh package --target macos` 验证通过，产物 `.nsh/out/Tensa Studio.app`，`nsh.json` 的 `macos.infoPlist` 带上麦克风用途与 ATS 例外；4.3 根 README 增补 “Native Tensa Studio” 小节，`apps/studio-native/README.md` 更新布局/打包/状态。4.4 `tensa studio` 子命令已加入 `apps/cli`：定位 `tensa-studio`（`--bin` / `TENSA_STUDIO_BIN` / 与 `tensa` 同目录 / `PATH`），以 `--server <url>`、`--api-key` 拉起，缺失时给出构建提示；README / README.zh-CN 的 CLI 参考已同步（文档命令解析测试覆盖）；4.5 rebase 与 PR 等用户本地验收后决定。

| # | 任务 | 完成标准 |
|---|---|---|
| 4.1 | CI：`build.yml` 增加独立 job（macOS runner）：`cargo clippy --all-targets -- -D warnings` + `cargo nextest run`，不触碰主 workspace | CI 绿 |
| 4.2 | `nsh package --target macos` 产出 `.app`（可选，验证 `nsh.json` 正确） | 产物可启动 |
| 4.3 | 文档：README 增补 "Native Studio" 小节（英文）、`apps/studio-native/README.md` | 文档与实际命令一致 |
| 4.4 | （待确认）`tensa studio` 子命令：定位并拉起 `tensa-studio`，不存在时提示安装 | 可选 |
| 4.5 | fetch 上游并 rebase，按 Phase 拆分 PR | PR 描述含：零侵入说明、截图、测试命令 |

## Phase 5 — 对齐 web Studio（收尾）

状态：**已完成**（2026-12-15）。

| # | 任务 | 说明 |
|---|---|---|
| 5.1 | `tensa studio` 子命令（原 4.4） | `apps/cli`：`--bin` / `TENSA_STUDIO_BIN` / 与 `tensa` 同目录 / `PATH` 定位 `tensa-studio`，传 `--server`、`--api-key`；缺失时给出构建提示。README / README.zh-CN 的 CLI 参考同步，docs 解析测试覆盖。 |
| 5.2 | `tensa studio` 缺失提示 | `find_studio_binary` 与 `studio_missing_message` 有单测。 |
| 5.3 | Speech 对齐 web | `/v1/audio/voices`（presets / saved / indexttsVoices）做 Voice 选择；tone 预设（11 个）填 instruct；pitch / preservePitch、CFG、steps、temperature、seed、max patches、chunk units、stream patches、autoChunk、trimSilenceVad、CFG-Zero*、IndexTTS emo / emoAlpha / topK；表单可滚动。 |
| 5.4 | Transcribe 对齐 web | 模式：as said and as written（dual）/ one way（verbatim 或 clean）/ place a script（`/v1/audio/align`）；结果复制按钮；ASR 历史（列表、加载、删除）；metrics 兼容 snake_case 与 camelCase。 |
| 5.5 | Chat 对齐 web | 空会话 starter prompts（4 个）；最后一条回复 Retry（`store::retry_last`）；设置补 presence / frequency penalty 与 JSON schema。 |
| 5.6 | Video 对齐 web | prompt 预设（5 个）、fastStage2、textContextLen；表单可滚动。 |
| 5.7 | SVG 对齐 web | 状态行显示 vision / prefill / preprocess 耗时（metrics）。 |
| 5.8 | 录音真机验证 | `tests/microphone.rs`（ignored，本机运行，实录音频 1.00 s @ 48 kHz 单声道）+ `Microphone.test.tsx`（macOS host：Record → Stop → 进入转写）。Record 按钮的 accessibility label 现随状态变化。 |

测试：`cargo nextest run` 85 passed（1 skipped 为真机录音用例）。

补充（对齐 web 的收尾）：真实服务联调修复（语音请求头、artifact 下载后播放）；Speech 流式合成播放（cpal 输出）、声音克隆保存/删除、chunk 预览；语音**录制工作室**（datasets 列表/创建/删除，clips 添加/录音/删除，导出训练集）；Transcribe 音频播放与按词定位；Music 分类筛选/Library 搜索/复制 CLI 命令；Video Stage-1 尺寸与帧数预设；SVG 示例图与源码视图；Kids 可编辑分镜与三套预设故事板；Transcribe 与 SVG 支持把文件拖进窗口。

收尾二轮（对齐 web 的细节）：
- Speech：IndexTTS NDJSON 逐句流式（`/v1/audio/indextts/stream`，逐句显示「n/N: 文本」）；情绪参考音频（`emoAudioBase64`）选择器；8 维情绪滑杆（`emoVector`，带 Reset）与段落停顿、48 kHz、跨句延续、贪心采样开关；样本文本两条、克隆示例句填充；Annotate 支持自备 DeepSeek key；已存声音参考音频试听与 voices 刷新。保存声音支持「参考音频的文本」（Ultimate Cloning，promptAudioBase64 + promptText）。
- Transcribe：dual 结果的词级 diff（`− 删去 · + 新增`）。
- SVG：Compare（源图与矢量并排）、Source/Drawing 视图与缩放；模板导出。
- Music：seed 随机骰子。
- Kids：场景新增/删除与每场景时长（1–60 s）。
- Runtime：Saved states 列表与释放（`DELETE /v1/state/{id}`）、模型 `Load and pin`；顶栏 resident 模型 pill 显示 `· pin` 并带卸载按钮（Power 图标）。
- Chat：侧栏折叠/展开；设置对话框的 Reset to defaults、8K/32K/64K/128K 预设与 JSON schema 预设（Summary / CityInfo），默认 schema 与 web 一致。
- 录制工作室：录音时显示计时与电平条；Delivery 说明文案；已录 clip 回放（复用播放器，下载到本地文件）。
- 上游修复：`tensa pull indextts` 现在按精确文件清单下载（含 `spk_proj.npz`、`tiktoken` 与 `raw/*`），之前 `FullModel` 过滤会漏掉这些文件导致模型注册失败（`apps/cli/src/hub.rs` 的 `INDEXTTS_REQUIRED_FILES` + 单测）。

真实服务联调：权重放在外接盘（`HF_HOME` 指向它；`HF_HOME` 对 hub.rs / index-tts / cohere-asr / unlimited-svg 均生效，ace-music / ltx 另有 `ACEMUSIC_MODELS_DIR` / `LTX_MODELS_DIR`）。本机 `./target/debug/tensa serve`（worktree 构建）注册了 `cohere-transcribe-nano`、`voxcpm2-8bit`、`indextts-2.5`、`unlimited-svg`、`ace-music-v1-flash`、`qwen4-35b-a3b`（`4bit` 预设，29 GB）。

已验证真实服务（curl）：Speech 非流式与 IndexTTS NDJSON 流式、Transcribe（单声道与 dual/align）、SVG `/v1/svg/vectorize` 与 `/v1/svg/trace/stream`（SSE 8.5 s）、Music `/v1/music/generations`（8 s 48 kHz 立体声 24-bit WAV，模型首次加载 ~2 min）、Chat `/v1/messages` 流式（热态首事件 0.3 s；外接盘冷加载 ~7 min）、Kids `/v1/chat/completions` + `json_schema`（5 s）与 `/v1/kids/render` 离线渲染。

已验证原生客户端（`nsh test --target macos`，真机 + 真实服务）：Chat 发送并收到回复（`37 tok/s · end_turn`）、Music 选预设生成并出现在 Latest、Kids 预设→Render episode。Kids 的 Write storyboard 在真机上因 `nsh test` 定位不到 `bound_field` 输入框未能自动化（headless flows 可覆盖；服务端端点已单独验证）。

上游修复：`tensa serve` 不加参数时只探测默认 `oq4e-mtp`，拉了 `4bit` 不注册 chat；现改为按预设依次离线探测（`4bit` → `oq4e-mtp` → `oq6e-mtp`），`apps/cli/src/plugins.rs` 附单测。Video（`ltx` ~40 GB）未拉取，Video 页仍只经替身服务验证。

Video 页代码审计（无法真机验证 LTX，逐字段对照 `apps/studio/src/pages/VideoPage.tsx` → 原生 store/page → 服务端 `VideoGenerationApiRequest`）后补齐的差异：
- 默认 prompt 为第一条预设（web 一致），5 条预设文案改为 web 原文；Quality 预设联动 Stage-1 尺寸 / twoStage / fastStage2 / textContextLen（Draft 384×256 单阶段、Balanced 768×512 两步快、Cinema 1536×1024 三步 + ctx 1024）。
- Text Context 改为 256/512/1024 下拉（服务端要求 128 的倍数，原为自由输入可能 400）；Seed 随机骰子；Fast 2-Step 在关闭 Two-Stage 时禁用（新增 `toggle_field_enabled`）。
- 摘要 pill：`{最终尺寸} · {帧数}f ({时长}s) · {1-stage|2-step S2|3-step S2} · ctx N`。
- 三阶段进度条（Stage A · Gemma 4 12B / Stage B · 22B DiT / Stage C · VAE & MP4），由服务端 `stageKey`（`stage_a_*` / `stage_b_*` / `stage_c_*` / `decode` / `mux`）判定，已完成打勾。
- Gallery（`/v1/history?capability=video&limit=40`，解析 `metadata`）：每条显示 尺寸 · 帧数 · 生成秒数 / prompt / seed · AV|Video · 时间；点击切换、删除（`DELETE /v1/artifacts/{id}`）、刷新；完成后用 `GET /v1/artifacts/{id}/meta` 取服务端条目替换本地临时条目。
- 元信息栏：`尺寸 · 帧数 @ fps · seed · 生成秒数 · 48kHz Stereo|Silent · Metal 4 NAX`；Reuse Seed 把 prompt/seed/帧数/声音/阶段/ctx 填回表单；播放器 `repeat` + 自动播放（web 的 `loop` + `autoPlay`）。
- 新增 3 条 flows 测试：请求体逐字段断言（`quality/stage1Width/Height/numFrames/frameRate/seed/twoStage/fastStage2/textContextLen/enableAudio`，未选的 `image/lastImage/loopImage` 不发送）、Gallery/Reuse Seed/Delete、三阶段进度条；`StubNetwork` 请求记录通过 `network_requests` / `last_request_body` 暴露给测试。
- 仍为原生超集（web 没有、服务端支持）：首帧/尾帧 I2V 选择、Loop first frame。未移植：Cmd/Ctrl+Enter 生成、进度条里的 GPU GiB 读数。

跟随上游（2026-12-16，合并 `fe2fc4f`）：上游 #79 把 kids-pipeline 拆出 tensa（`/v1/kids/*` 路由与 web Kids 页一并移除），原生 Kids 页随之删除（页面、store、预设故事板、3 条 flows）；上游新增 Realtime 页（Fish Audio Realtime1-Mini，`/v1/realtime` WebSocket + `/v1/realtime/chat`），原生端已实现（见下）。合并同时带入了 `tensa realtime` 命令、FluxPlugin、fish-realtime 模型 crate；上游 shader 升到 `metal3.2`，构建需安装 Xcode 的 Metal Toolchain（`xcodebuild -downloadComponent MetalToolchain`）。

第三轮对齐（2026-12-16）：按官方 web Studio 逐页重做原生页面外观——页头（serif 标题 + 副标题）、小写字号的小节标签、分段切换、虚线拖放区、等宽字体的 id 与数字；Shell（64px 导航栏、logo、品牌字、设备/显存/模型 pill）、Chat（侧栏、可折叠思考条、卡片式输入区）、Runtime（四张统计卡）、Transcribe（模式切换 + 拖放 + 15 语言）、SVG（示例缩略图 + 参数卡 + 分栏对比工具栏）、Music（Studio/Library、Style Inspiration、Generation Pipeline、Equivalent CLI）、Video（Quality 三卡、Final Output、三张开关卡、暗色舞台）、Speech（引擎 pill、三 Tab、声音卡、速度/音调滑杆、Speak Now / Generate & Save WAV）均已对齐。新增 **Realtime** 页：`src/api/realtime.rs`（`WS /v1/realtime` 事件编解码、`POST /v1/realtime/chat`）、`src/audio/mic.rs`（麦克风 → 24 kHz PCM 分块流）、`PcmPlayer::clear`（打断时清空播放队列）、`src/store/realtime.rs`（通话状态机、时间线、WAV 推理测试）、`src/pages/realtime.rs`（模型三卡、通话控制、System Instructions、实时转写、事件时间线）；flows 覆盖无模型时的时间线报错。真机验证（2026-12-16，权重已拉到外接盘：`fish-atd` 9.1 GB、`fish-thinker` 19 GB）：`WS /v1/realtime` 会话在 14–24 s 内建立（三模型复合租约，常驻 32.9 GB）；用 WAV 按麦克风节奏推流，ATD 正确给出 `speech_started`（t=1023 ms）与 `speech_stopped`（t=5811 ms，与音频片段吻合），`response.created`/`response.done` 事件链完整；`POST /v1/realtime/chat` 对同一片段回答正确（"The capital of France is Paris."）。原生页面 live 测试（`Live.test.tsx`）对真实服务端显示三张模型卡的真实 id 与状态。**服务端侧遗留**：双工路径里 Thinker 没有说出任何句子（`response.done` 在 `response.created` 后约 0.8 s，`heard` 为空，debug 与 release 构建均如此，服务端无告警），且 ATD 每步远慢于实时（release 下约 0.25–6 s / 85 ms 分块，64 GB 机器常驻 32.9 GB 时）；`crates/server/src/realtime.rs` 原先吞掉了 `generate_stream` 的错误，已补日志（`bf7817c`）。探针：`cargo run --example realtime_probe -- --wav <wav> --out <wav>`。

## 暂不纳入

- iOS / Android / Web 目标；Windows/Linux 的视觉打磨；自动更新（`nsh/updater`）；i18n。
