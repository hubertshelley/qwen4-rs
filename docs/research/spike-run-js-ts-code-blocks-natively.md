# Spike: how a JS/TS code block runs locally in the NSH client

Status: Done · Owner: studio-native · Date: 2026-12-16 · Outcome: **PASS-with-caveat**

## Question

The web Studio runs a reply's JavaScript / TypeScript block in a browser
`Worker` (`apps/studio/src/sandbox.ts:157-262`: `sucrase` strips the types,
a Blob-URL worker overrides `console`, wraps the code in an `AsyncFunction`,
`terminate()`s it after 5 s, and answers `{ ok, stdout, stderr }`). The
native client (`apps/studio-native`, Rust on NSH 0.9) has no JS engine of its
own. **Which engine runs that code natively, and what strips the types** —
without adding a second JS runtime to the binary? If no engine is reachable,
JS/TS blocks cannot run in the client at all (the gap the Chat page reports
today).

## Method

- Read the NSH 0.9 crates the client already links (`nsh-core-0.9.0`,
  `nsh-platform-apple-0.9.0`, `nsh-js-0.9.0` from `~/.cargo/registry`): the
  web view's script API and its Apple implementation, and the QuickJS host.
- Runnable artefact for the type strip: `/tmp/tensa-spikes/ts-strip`
  (`oxc_{allocator,parser,transformer,codegen,semantic,span}` 0.163.0, the
  current crates.io release; release build, Apple M5 Max, `rustc` 1.100.0).
- The web's own runner read for its exact contract (`sandbox.ts`, above).

## Findings

1. ✅ **NSH already embeds a full JS engine the client can script: the web
   view.** `WebView` (`nsh-core-0.9.0/src/element/host.rs:1743`) loads HTML
   with a base URL (`html(html, base_url)`), runs JavaScript by default, and
   a bound `ElementRef` runs a script in the page and **answers with the
   settled value of a returned Promise, as JSON, under a timeout**:
   `ElementRef::evaluate(script, EvaluateOptions { timeout })`
   (`element_ref.rs:660`, options at `:914`, default 30 s). Errors carry
   codes: `WEBVIEW_SCRIPT` (throw / rejection), `TIMED_OUT`, `WEBVIEW_ABORTED`
   (navigation), `UNAVAILABLE` (no engine). On macOS the Apple platform
   implements it on `WKWebView.evaluateJavaScript`
   (`nsh-platform-apple-0.9.0/src/web_evaluation.rs:150-200`), i.e.
   **JavaScriptCore** — the same engine class as the web's Chrome worker, not
   a second runtime. `ElementRef::reload()` / `inject_java_script()` /
   `post_message()` sit beside it (`element_ref.rs:620-700`).
2. ✅ **A page can be given an origin**, so Blob-URL workers work as in the
   browser: macOS loads the HTML with `loadHTMLString:baseURL:`
   (`nsh-platform-macos-0.9.0/src/native.rs:2738-2745`); a base such as
   `https://tensa.sandbox/` is not a real host, and `allow_navigation([])`
   refuses every `http(s)` page (`host.rs:1775-1781`) — network egress from
   the sandbox stays closed at the platform level, with `fetch` /
   `XMLHttpRequest` / `WebSocket` / `importScripts` overridden in the page as
   the web does (`sandbox.ts:184-186`).
3. ✅ **The capability is already granted**: `nsh.json` declares no
   `capabilities`, and the app's HTML artifact preview already renders a
   `web_view_html`, so `web_evaluate_available()` (`ambient.rs:1307`) holds.
4. ✅ **TypeScript stripping is a pure-Rust, in-process step**: `oxc` 0.163.0
   (`Parser` → `SemanticBuilder` → `Transformer::build_with_scoping` →
   `Codegen`) erases interfaces, type aliases, generics, `enum` (compiled to
   the `Color || {}` IIFE, as `tsc` and `sucrase` do), `satisfies`, `as`,
   parameter properties and `declare`s. Spike output (release):

   ```text
   == types, generics, enums, interfaces: OK in 1.33ms (442 -> 391 bytes)   [first run, allocator warm-up]
   == async, narrowing, decorators-free class fields: OK in 54.7µs (354 -> 258 bytes)
   == invalid TypeScript: ERR in 72.5µs   "Unexpected token"
   100 strips: 1.58ms
   ```

   A block is stripped in well under a millisecond; `spawn_blocking` is not
   needed for blocks of chat size. The oxc crates compile in ~25 s cold and
   add no C code (`cargo run --release` of the spike).
5. ⚠ **The QuickJS host nsh-js ships is not a sandbox for user code.**
   `nsh_js::Host` (`nsh-js-0.9.0/src/host.rs:173`) is `!Send`, owns the
   *application's* runtime, installs nsh's own modules and `fetch`, and
   `eval_script` answers a `bool`, not a value (`host.rs:469`). Using it
   would mean a second host on a private thread, `set_refuse_connections`
   to close the network, and a side channel for the result — and a second
   QuickJS (or `rquickjs` with its own C build) in the binary next to
   `quickjs-jit-sys`, with the duplicate-symbol risk that implies.
6. ⚠ **Headless `nsh test` cannot exercise the web view** (the flows harness
   has no WebKit and never answers `web_evaluate_available`), so the JS
   runner's proof is the macOS TSX test (`nsh test --target macos`), where
   `role:button[Run] >> nth=1` reaches the second code block.
7. ✅ **Verified in a bare `WKWebView`** (`/tmp/tensa-spikes/wk-sandbox`, a
   Swift probe loading the page with `loadHTMLString:baseURL:` on
   `https://tensa.sandbox/`): a Blob-URL worker runs under that origin and
   answers `{"ok":true,"stdout":"HI"}` for `console.log("hi".toUpperCase())`
   (31 ms in the app); `while (true) {}` is terminated at 5000 ms with
   `{"ok":false,"timedOut":true}`; a thrown error answers its stack in
   `stderr`. The probe also caught the bootstrap's one bug: a `\n` inside
   the page's template literal must be written `\\n`, or the worker's
   source holds a real newline inside a string and fails to parse
   ("Unexpected EOF").

## Decision

**GO-with-amendments**: run JS/TS blocks in a hidden NSH `web_view` (a
"script sandbox" page) through `ElementRef::evaluate`, and strip TypeScript
with oxc. Implementation rules:

- One `web_view_html(SANDBOX_HTML, Some("https://tensa.sandbox/"))`, 1×1 px,
  `.allow_navigation([])`, mounted once in the shell with
  `.element_ref(&view_ref)`; the ref lives in a `global` so the store's Run
  path reaches it from a task. `on_load` marks it ready; a Run before that
  waits, and past a short grace says so.
- `SANDBOX_HTML` is the web's bootstrap (`sandbox.ts:176-207`) almost
  verbatim: a Blob `Worker`, console capture into `logs` / `errs`, the
  `AsyncFunction` wrapper, the return value appended to stdout, the 5 s
  `terminate()` timer, `fetch`/`importScripts` refused, and the result
  posted back as the Promise's value `{ ok, stdout, stderr, timedOut }`.
  `evaluate` runs with a 6 s timeout as the backstop; `TIMED_OUT` →
  `view_ref.reload()` (a stuck page is replaced) and `timedOut: true`.
- TypeScript (`ts`, `typescript`, `tsx`, `jsx`) is stripped in-process by
  oxc before it is sent; a strip error answers `exitCode: 1`, runtime
  `JavaScriptCore (TS)`, stderr `TypeScript compile error: …` — the web's
  shape (`sandbox.ts:158-171`). `runtime` reads `JavaScriptCore (Worker)`
  for JS and `JavaScriptCore (TS)` for TS; `sandboxed: true` (the WebContent
  process).
- Where `web_evaluate_available()` is false (headless harness, a platform
  without a web engine), Run answers "JavaScript needs the web view; it does
  not run here" rather than failing silently.

```text
 Chat reply ── Run ──▶ store::run_code(block)
                         │
          ┌──────────────┴───────────────┐
          │ Python/Bash/Rust/Node        │ JS / TS
          ▼                              ▼
 POST /v1/sandbox/run        (TS) oxc strip ──▶ JS source
 (server sandbox-exec)                    │
                                          ▼
                               hidden web_view (WKWebView, origin
                               https://tensa.sandbox/, no navigation)
                                          │ ElementRef::evaluate(
                                          │   "__tensaRun(source)", 6 s)
                                          ▼
                               Blob Worker: console capture,
                               AsyncFunction, 5 s terminate()
                                          │ { ok, stdout, stderr, timedOut }
                                          ▼
                               run_panel under the reply
```

## Risks identified

- **Blob-URL workers under the synthetic base URL** work (finding 7), and
  need the base URL's host: `allow_navigation(["tensa.sandbox"])` (an empty
  list refuses every page, the page's own origin included, and the page
  never loads). The page keeps an inline fallback (the same wrapper in the
  page's own context, `reload()` on a timeout) for a web engine without
  workers.
- **WebKit process cost**: one `WKWebView` is one WebContent process
  (~30–50 MB); the view is created once and kept for the app's life.
- **oxc's API moves between releases** (`Semantic` → `Scoping` already
  changed since 0.16x began); pin `=0.163.0` and keep the strip in one
  function (`api::sandbox::strip_typescript`) with a unit test.
- **Headless coverage** is limited to the strip and the request shaping; the
  worker path is proven only by the macOS TSX test. Follow-up:
  `spike-nsh-webview-worker.md` if the TSX step shows the fallback in use.
