import { transform } from "sucrase";

export interface SandboxRunResult {
  language: string;
  runtime: string;
  sandboxed: boolean;
  exitCode: number | null;
  timedOut: boolean;
  durationMs: number;
  stdout: string;
  stderr: string;
  truncated: boolean;
}

const PREVIEW_LANGS = new Set([
  "html",
  "htm",
  "svg",
  "jsx",
  "tsx",
  "react",
  "css",
]);

const SERVER_SCRIPT_LANGS = new Set([
  "python",
  "py",
  "python3",
  "bash",
  "sh",
  "shell",
  "zsh",
  "rust",
  "rs",
  "node",
]);

const BROWSER_SCRIPT_LANGS = new Set([
  "javascript",
  "js",
  "mjs",
  "typescript",
  "ts",
]);

export function normalizeLang(raw?: string): string {
  return (raw ?? "").trim().toLowerCase();
}

export function isPreviewableLang(lang: string): boolean {
  return PREVIEW_LANGS.has(normalizeLang(lang));
}

export function isRunnableLang(lang: string): boolean {
  const n = normalizeLang(lang);
  return SERVER_SCRIPT_LANGS.has(n) || BROWSER_SCRIPT_LANGS.has(n);
}

export function isBrowserRunnableLang(lang: string): boolean {
  return BROWSER_SCRIPT_LANGS.has(normalizeLang(lang));
}

export function canRunOnServer(lang: string): boolean {
  const n = normalizeLang(lang);
  return SERVER_SCRIPT_LANGS.has(n) || n === "javascript" || n === "js" || n === "mjs";
}

export function fileExtensionForLang(lang: string): string {
  switch (normalizeLang(lang)) {
    case "html":
    case "htm":
      return "html";
    case "svg":
      return "svg";
    case "jsx":
    case "react":
      return "jsx";
    case "tsx":
      return "tsx";
    case "css":
      return "css";
    case "python":
    case "py":
    case "python3":
      return "py";
    case "bash":
    case "sh":
    case "shell":
    case "zsh":
      return "sh";
    case "rust":
    case "rs":
      return "rs";
    case "typescript":
    case "ts":
      return "ts";
    case "javascript":
    case "js":
    case "mjs":
    case "node":
      return "js";
    default:
      return "txt";
  }
}

/**
 * Executes a script on the local `qwen4` backend inside a macOS `sandbox-exec` (no network,
 * ephemeral write-only tmpdir, stripped env) or isolated tmpdir runner.
 */
export async function runServerSandbox(
  language: string,
  code: string,
  apiKey: string,
  signal?: AbortSignal,
): Promise<SandboxRunResult> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (apiKey.trim()) {
    headers.Authorization = `Bearer ${apiKey.trim()}`;
  }
  const res = await fetch("/v1/sandbox/run", {
    method: "POST",
    headers,
    body: JSON.stringify({
      language: normalizeLang(language),
      code,
      timeoutMs: 15000,
    }),
    signal,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status} ${res.statusText}`;
    try {
      const err = (await res.json()) as { error?: { message?: string } };
      if (err.error?.message) msg = err.error.message;
    } catch {
      // ignore non-JSON body
    }
    throw new Error(msg);
  }
  return (await res.json()) as SandboxRunResult;
}

/**
 * Runs JavaScript or TypeScript inside an isolated browser Web Worker with a hard timeout.
 */
export function runInBrowserWorker(
  language: string,
  code: string,
  timeoutMs = 5000,
): Promise<SandboxRunResult> {
  const norm = normalizeLang(language);
  const t0 = performance.now();
  let compiled = code;
  if (norm === "typescript" || norm === "ts") {
    try {
      compiled = transform(code, { transforms: ["typescript"] }).code;
    } catch (err) {
      return Promise.resolve({
        language: norm,
        runtime: "Browser Web Worker (TS)",
        sandboxed: true,
        exitCode: 1,
        timedOut: false,
        durationMs: Math.round(performance.now() - t0),
        stdout: "",
        stderr: `TypeScript compile error: ${err instanceof Error ? err.message : String(err)}`,
        truncated: false,
      });
    }
  }

  const workerBootstrap = `
    const logs = [];
    const errs = [];
    const fmt = (v) => {
      if (typeof v === "string") return v;
      try { return JSON.stringify(v, null, 2); } catch { return String(v); }
    };
    const origConsole = self.console;
    self.console = {
      log: (...a) => logs.push(a.map(fmt).join(" ")),
      info: (...a) => logs.push(a.map(fmt).join(" ")),
      debug: (...a) => logs.push(a.map(fmt).join(" ")),
      warn: (...a) => errs.push("[warn] " + a.map(fmt).join(" ")),
      error: (...a) => errs.push(a.map(fmt).join(" ")),
      assert: (cond, ...a) => { if (!cond) errs.push("Assertion failed: " + a.map(fmt).join(" ")); },
    };
    // Prevent network egress from the browser worker as defense in depth.
    self.fetch = () => Promise.reject(new Error("Network access disabled in browser sandbox"));
    self.importScripts = () => { throw new Error("importScripts disabled in browser sandbox"); };
    self.onmessage = async (ev) => {
      try {
        const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
        const fn = new AsyncFunction(ev.data);
        const ret = await fn();
        if (ret !== undefined) logs.push(fmt(ret));
        self.postMessage({ ok: true, stdout: logs.join("\\n"), stderr: errs.join("\\n") });
      } catch (e) {
        const msg = e && e.stack ? String(e.stack) : String(e);
        errs.push(msg);
        self.postMessage({ ok: false, stdout: logs.join("\\n"), stderr: errs.join("\\n") });
      }
      void origConsole;
    };
  `;

  return new Promise<SandboxRunResult>((resolve) => {
    const blob = new Blob([workerBootstrap], { type: "application/javascript" });
    const url = URL.createObjectURL(blob);
    const worker = new Worker(url);
    let settled = false;

    const cleanup = () => {
      worker.terminate();
      URL.revokeObjectURL(url);
    };

    const timer = window.setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve({
        language: norm,
        runtime: `Browser Web Worker (${norm.toUpperCase()})`,
        sandboxed: true,
        exitCode: null,
        timedOut: true,
        durationMs: Math.round(performance.now() - t0),
        stdout: "",
        stderr: `Execution timed out after ${timeoutMs} ms`,
        truncated: false,
      });
    }, timeoutMs);

    worker.onmessage = (ev: MessageEvent<{ ok: boolean; stdout: string; stderr: string }>) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      cleanup();
      resolve({
        language: norm,
        runtime: `Browser Web Worker (${norm.toUpperCase()})`,
        sandboxed: true,
        exitCode: ev.data.ok ? 0 : 1,
        timedOut: false,
        durationMs: Math.round(performance.now() - t0),
        stdout: ev.data.stdout ?? "",
        stderr: ev.data.stderr ?? "",
        truncated: false,
      });
    };

    worker.onerror = (ev) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      cleanup();
      resolve({
        language: norm,
        runtime: `Browser Web Worker (${norm.toUpperCase()})`,
        sandboxed: true,
        exitCode: 1,
        timedOut: false,
        durationMs: Math.round(performance.now() - t0),
        stdout: "",
        stderr: ev.message || "Worker runtime error",
        truncated: false,
      });
    };

    worker.postMessage(compiled);
  });
}

function bridgeScript(channelId: string): string {
  const safeId = JSON.stringify(channelId);
  return `<script>
(function(){
  const CID = ${safeId};
  const send = (level, args) => {
    try {
      const text = args.map((v) => {
        if (typeof v === "string") return v;
        if (v instanceof Error) return v.stack || v.message;
        try { return JSON.stringify(v); } catch { return String(v); }
      }).join(" ");
      window.parent.postMessage({ __qwen4Artifact: CID, level, text }, "*");
    } catch {}
  };
  const notifyPhase = (phase) => {
    try {
      window.parent.postMessage({ __qwen4Artifact: CID, phase }, "*");
    } catch {}
  };
  ["log","info","warn","error"].forEach((lvl) => {
    const orig = console[lvl];
    console[lvl] = function(...a){ send(lvl, a); if (orig) orig.apply(console, a); };
  });
  window.addEventListener("error", (e) => {
    if (e.target && e.target !== window) {
      const tag = e.target.tagName;
      const url = e.target.src || e.target.href;
      if (tag === "SCRIPT" && url) {
        send("warn", ["Failed to load external script: " + url]);
      }
      return;
    }
    send("error", [e.message + (e.lineno ? " (line " + e.lineno + ")" : "")]);
  }, true);
  window.addEventListener("unhandledrejection", (e) => {
    send("error", ["Unhandled rejection:", e.reason]);
  });
  document.addEventListener("DOMContentLoaded", () => notifyPhase("dom"));
  window.addEventListener("load", () => notifyPhase("load"));
})();
</script>`;
}

/**
 * Self-contained offline mini-React runtime (supports createElement, Fragment, useState,
 * useEffect, useMemo, useCallback, useRef, SVG elements, className, style objects, and DOM events)
 * so JSX/TSX artifacts render interactively with zero external CDN requests.
 */
const OFFLINE_REACT_RUNTIME = `
(function(){
  const SVG_NS = "http://www.w3.org/2000/svg";
  const SVG_TAGS = new Set(["svg","path","circle","rect","line","polygon","polyline","ellipse","g","defs","linearGradient","radialGradient","stop","text","tspan","clipPath","mask","use"]);
  const Fragment = Symbol("Fragment");
  let rootComp = null;
  let rootContainer = null;
  let hooks = [];
  let hookIdx = 0;
  let pendingEffects = [];
  let effectCleanups = [];
  let renderQueued = false;

  function createElement(type, props, ...children) {
    const flat = [];
    const push = (c) => {
      if (c === null || c === undefined || typeof c === "boolean") return;
      if (Array.isArray(c)) { for (const x of c) push(x); }
      else flat.push(c);
    };
    push(children);
    return { type, props: { ...(props || {}), children: flat.length === 1 ? flat[0] : flat } };
  }

  function scheduleRender() {
    if (renderQueued) return;
    renderQueued = true;
    queueMicrotask(() => {
      renderQueued = false;
      performRender();
    });
  }

  function useState(init) {
    const idx = hookIdx++;
    if (!(idx in hooks)) {
      hooks[idx] = typeof init === "function" ? init() : init;
    }
    const setState = (next) => {
      const val = typeof next === "function" ? next(hooks[idx]) : next;
      if (!Object.is(hooks[idx], val)) {
        hooks[idx] = val;
        scheduleRender();
      }
    };
    return [hooks[idx], setState];
  }

  function useRef(init) {
    const idx = hookIdx++;
    if (!(idx in hooks)) hooks[idx] = { current: init };
    return hooks[idx];
  }

  function depsChanged(prev, next) {
    if (!prev || !next || prev.length !== next.length) return true;
    for (let i = 0; i < prev.length; i++) {
      if (!Object.is(prev[i], next[i])) return true;
    }
    return false;
  }

  function useMemo(factory, deps) {
    const idx = hookIdx++;
    const rec = hooks[idx];
    if (!rec || depsChanged(rec.deps, deps)) {
      const value = factory();
      hooks[idx] = { value, deps };
      return value;
    }
    return rec.value;
  }

  function useCallback(fn, deps) {
    return useMemo(() => fn, deps);
  }

  function useEffect(fn, deps) {
    const idx = hookIdx++;
    const rec = hooks[idx];
    if (!rec || deps === undefined || depsChanged(rec.deps, deps)) {
      hooks[idx] = { deps };
      pendingEffects.push({ idx, fn });
    }
  }

  function mountNode(vnode, isSvg) {
    if (vnode === null || vnode === undefined || typeof vnode === "boolean") {
      return document.createTextNode("");
    }
    if (typeof vnode === "string" || typeof vnode === "number") {
      return document.createTextNode(String(vnode));
    }
    if (Array.isArray(vnode)) {
      const frag = document.createDocumentFragment();
      for (const c of vnode) frag.appendChild(mountNode(c, isSvg));
      return frag;
    }
    if (vnode.type === Fragment) {
      const frag = document.createDocumentFragment();
      const ch = vnode.props?.children;
      if (Array.isArray(ch)) ch.forEach((c) => frag.appendChild(mountNode(c, isSvg)));
      else if (ch !== undefined) frag.appendChild(mountNode(ch, isSvg));
      return frag;
    }
    if (typeof vnode.type === "function") {
      return mountNode(vnode.type(vnode.props || {}), isSvg);
    }
    const tag = String(vnode.type);
    const nextSvg = isSvg || SVG_TAGS.has(tag);
    const el = nextSvg ? document.createElementNS(SVG_NS, tag) : document.createElement(tag);
    const props = vnode.props || {};
    for (const [k, v] of Object.entries(props)) {
      if (k === "children" || k === "key" || v === undefined || v === null) continue;
      if (k === "ref" && typeof v === "object") { v.current = el; continue; }
      if (k === "className") {
        el.setAttribute("class", String(v));
      } else if (k === "htmlFor") {
        el.setAttribute("for", String(v));
      } else if (k === "style" && typeof v === "object") {
        for (const [sk, sv] of Object.entries(v)) {
          if (sv !== undefined && sv !== null) el.style[sk] = typeof sv === "number" && !/^(opacity|zIndex|fontWeight|lineHeight|flex|flexGrow|flexShrink|order|gridColumn|gridRow)$/.test(sk) ? sv + "px" : String(sv);
        }
      } else if (k === "dangerouslySetInnerHTML" && v && v.__html !== undefined) {
        el.innerHTML = String(v.__html);
      } else if (k.startsWith("on") && typeof v === "function") {
        const evt = k.slice(2).toLowerCase();
        el.addEventListener(evt === "doubleclick" ? "dblclick" : evt, v);
      } else if (k === "value" && ("value" in el)) {
        el.value = String(v);
      } else if (k === "checked" && ("checked" in el)) {
        el.checked = Boolean(v);
      } else if (typeof v === "boolean") {
        if (v) el.setAttribute(k, "");
      } else {
        el.setAttribute(k, String(v));
      }
    }
    const ch = props.children;
    if (Array.isArray(ch)) ch.forEach((c) => el.appendChild(mountNode(c, nextSvg)));
    else if (ch !== undefined) el.appendChild(mountNode(ch, nextSvg));
    return el;
  }

  function performRender() {
    if (!rootComp || !rootContainer) return;
    hookIdx = 0;
    pendingEffects = [];
    // Preserve focus/selection across simple controlled input updates
    const active = document.activeElement;
    const activeTag = active && active.tagName;
    const activeIdx = active ? Array.from(rootContainer.querySelectorAll(activeTag || "*")).indexOf(active) : -1;
    const selStart = active && "selectionStart" in active ? active.selectionStart : null;

    const tree = typeof rootComp === "function" ? rootComp({}) : rootComp;
    rootContainer.innerHTML = "";
    rootContainer.appendChild(mountNode(tree, false));

    if (activeTag && activeIdx >= 0) {
      const nextEl = rootContainer.querySelectorAll(activeTag)[activeIdx];
      if (nextEl && typeof nextEl.focus === "function") {
        nextEl.focus();
        if (selStart !== null && "setSelectionRange" in nextEl) {
          try { nextEl.setSelectionRange(selStart, selStart); } catch {}
        }
      }
    }

    for (const eff of pendingEffects) {
      if (typeof effectCleanups[eff.idx] === "function") {
        try { effectCleanups[eff.idx](); } catch {}
      }
      const cleanup = eff.fn();
      effectCleanups[eff.idx] = typeof cleanup === "function" ? cleanup : null;
    }
  }

  window.React = { createElement, Fragment, useState, useEffect, useMemo, useCallback, useRef };
  window.useState = useState;
  window.useEffect = useEffect;
  window.useMemo = useMemo;
  window.useCallback = useCallback;
  window.useRef = useRef;
  window.Fragment = Fragment;
  window.ReactDOM = {
    createRoot(container) {
      rootContainer = container;
      return {
        render(el) {
          rootComp = el && typeof el.type === "function" ? () => el.type(el.props || {}) : el;
          performRender();
        },
      };
    },
  };
  window.__mountArtifact = function(comp) {
    rootContainer = document.getElementById("root");
    rootComp = comp;
    performRender();
  };
})();
`;

function compileJsxForPreview(raw: string): { js?: string; error?: string } {
  try {
    // Strip ESM imports (react / lucide etc.) and rewrite `export default` so the code runs cleanly
    // inside our offline sandboxed iframe without a bundler.
    let src = raw
      .replace(/^\s*import\s+[\s\S]*?from\s+["'][^"']+["'];?\s*$/gm, "")
      .replace(/^\s*import\s+["'][^"']+["'];?\s*$/gm, "");

    const hasExportDefault = /\bexport\s+default\b/.test(src);
    if (hasExportDefault) {
      src = src
        .replace(/\bexport\s+default\s+function\s+([A-Za-z_$][\w$]*)/, "function $1")
        .replace(/\bexport\s+default\s+/, "window.__DefaultExport = ");
      const fnMatch = /\bexport\s+default\s+function\s+([A-Za-z_$][\w$]*)/.exec(raw);
      if (fnMatch?.[1]) {
        src += `\nwindow.__DefaultExport = ${fnMatch[1]};`;
      }
    }
    src = src.replace(/\bexport\s+(?=(?:const|let|var|function|class)\b)/g, "");

    const compiled = transform(src, {
      transforms: ["typescript", "jsx"],
      jsxRuntime: "classic",
      jsxPragma: "React.createElement",
      jsxFragmentPragma: "React.Fragment",
    }).code;

    // Fallback auto-discovery for `function App()` / `const App =` when `export default` is omitted.
    const fallbackMount = `
      if (typeof window.__DefaultExport !== "undefined") {
        window.__mountArtifact(window.__DefaultExport);
      } else if (typeof App !== "undefined") {
        window.__mountArtifact(App);
      } else if (typeof Component !== "undefined") {
        window.__mountArtifact(Component);
      } else if (typeof Demo !== "undefined") {
        window.__mountArtifact(Demo);
      } else {
        document.getElementById("root").innerHTML =
          '<p style="color:#6B685E;font-size:13px">Define <code>export default function App()</code> to preview this React component.</p>';
      }
    `;

    return { js: `${compiled}\n${fallbackMount}` };
  } catch (err) {
    return {
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

function escapeCloseScript(code: string): string {
  return code.replace(/<\/script/gi, "<\\/script");
}

/**
 * Builds an isolated `srcDoc` HTML document for rendering HTML, SVG, CSS, or React JSX/TSX
 * inside `<iframe sandbox="allow-scripts">`.
 */
export function buildPreviewSrcDoc(
  language: string,
  code: string,
  channelId: string,
): { srcDoc: string; compileError?: string } {
  const norm = normalizeLang(language);
  const bridge = bridgeScript(channelId);

  if (norm === "html" || norm === "htm") {
    const trimmed = code.trim();
    const isFullDoc = /^<!doctype\s+html/i.test(trimmed) || /<html[\s>]/i.test(trimmed);
    if (isFullDoc) {
      if (/<head[\s>]/i.test(trimmed)) {
        return {
          srcDoc: trimmed.replace(
            /<head([^>]*)>/i,
            (_match, attrs: string) => `<head${attrs}>${bridge}`,
          ),
        };
      }
      return { srcDoc: `${bridge}${trimmed}` };
    }
    return {
      srcDoc: `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  ${bridge}
  <style>
    body { margin: 0; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #141413; background: #FAF9F5; line-height: 1.5; }
  </style>
</head>
<body>${code}</body>
</html>`,
    };
  }

  if (norm === "svg") {
    return {
      srcDoc: `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  ${bridge}
  <style>
    html, body { margin: 0; height: 100%; background: #FAF9F5; display: flex; align-items: center; justify-content: center; padding: 16px; box-sizing: border-box; }
    svg { max-width: 100%; max-height: 100%; height: auto; }
  </style>
</head>
<body>${code}</body>
</html>`,
    };
  }

  if (norm === "css") {
    return {
      srcDoc: `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  ${bridge}
  <style>
    body { margin: 0; padding: 24px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #FAF9F5; color: #141413; }
    .demo-wrap { max-width: 560px; margin: 0 auto; display: grid; gap: 14px; }
    ${code}
  </style>
</head>
<body>
  <div class="demo-wrap">
    <div class="card">
      <h2>CSS Preview Card</h2>
      <p>Live preview canvas applying your stylesheet to sample elements.</p>
      <div style="display:flex;gap:10px;margin-top:12px;">
        <button class="btn primary">Primary Action</button>
        <button class="btn secondary">Secondary</button>
      </div>
    </div>
  </div>
</body>
</html>`,
    };
  }

  // JSX / TSX / React
  const compiled = compileJsxForPreview(code);
  if (compiled.error || !compiled.js) {
    return {
      compileError: compiled.error ?? "Failed to compile JSX",
      srcDoc: `<!doctype html>
<html><body style="margin:0;padding:18px;font-family:monospace;font-size:13px;color:#b91c1c;background:#fef2f2;">
  <strong>JSX Compile Error</strong><pre style="white-space:pre-wrap;margin-top:8px;">${
    (compiled.error ?? "").replace(/[<>&]/g, (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;" })[c] ?? c)
  }</pre>
</body></html>`,
    };
  }

  return {
    srcDoc: `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  ${bridge}
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; background: #FAF9F5; color: #141413; line-height: 1.5; }
    button { font: inherit; cursor: pointer; }
    input, textarea, select { font: inherit; }
  </style>
</head>
<body>
  <div id="root"></div>
  <script>${escapeCloseScript(OFFLINE_REACT_RUNTIME)}</script>
  <script>${escapeCloseScript(compiled.js)}</script>
</body>
</html>`,
  };
}
