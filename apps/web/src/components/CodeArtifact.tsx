import {
  Check,
  Code2,
  Copy,
  Download,
  Eye,
  Maximize2,
  Play,
  RotateCw,
  Square,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { memo, useEffect, useId, useMemo, useRef, useState } from "react";
import { copyTextToClipboard } from "../clipboard";
import {
  buildPreviewSrcDoc,
  canRunOnServer,
  fileExtensionForLang,
  isBrowserRunnableLang,
  isPreviewableLang,
  isRunnableLang,
  normalizeLang,
  runInBrowserWorker,
  runServerSandbox,
  type SandboxRunResult,
} from "../sandbox";

interface ConsoleEntry {
  level: string;
  text: string;
}

export const CodeArtifact = memo(function CodeArtifact({
  lang,
  code,
  apiKey,
  isStreaming,
}: {
  lang: string;
  code: string;
  apiKey: string;
  isStreaming: boolean;
}) {
  const normLang = normalizeLang(lang) || "text";
  const previewable = isPreviewableLang(normLang);
  const runnable = isRunnableLang(normLang);
  const browserRunnable = isBrowserRunnableLang(normLang);
  const serverRunnable = canRunOnServer(normLang);

  // Default to Preview for complete frontend artifacts (HTML/SVG/JSX/TSX),
  // staying on Code while tokens are still streaming to avoid half-parsed flashes.
  const autoPreview =
    previewable && normLang !== "css" && code.trim().length > 0 && !isStreaming;
  const [userView, setUserView] = useState<"preview" | "code" | null>(null);
  const activeView: "preview" | "code" =
    userView ?? (autoPreview ? "preview" : "code");

  const [expanded, setExpanded] = useState(false);
  const [expandedLayout, setExpandedLayout] = useState<"preview" | "split" | "code">("split");
  const [reloadNonce, setReloadNonce] = useState(0);
  const [copied, setCopied] = useState(false);

  // Iframe console capture & loading state
  const channelId = useId();
  const [consoleLogs, setConsoleLogs] = useState<ConsoleEntry[]>([]);
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [iframeLoading, setIframeLoading] = useState(true);

  // Script runner state
  const [runTarget, setRunTarget] = useState<"browser" | "server">(
    browserRunnable ? "browser" : "server",
  );
  const [running, setRunning] = useState(false);
  const [runResult, setRunResult] = useState<SandboxRunResult | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!previewable) return;
    const onMsg = (ev: MessageEvent) => {
      const data = ev.data as
        | {
            __qwen4Artifact?: string;
            level?: string;
            text?: string;
            phase?: string;
          }
        | null;
      if (!data || data.__qwen4Artifact !== channelId) return;
      if (data.phase === "dom" || data.phase === "load") {
        setIframeLoading(false);
        return;
      }
      const level = data.level ?? "log";
      const text = String(data.text ?? "");
      setConsoleLogs((prev) => [...prev.slice(-99), { level, text }]);
      if (level === "error") {
        setConsoleOpen(true);
      }
    };
    window.addEventListener("message", onMsg);
    return () => window.removeEventListener("message", onMsg);
  }, [channelId, previewable]);

  const needsPreview = previewable && (activeView === "preview" || expanded);
  const previewDoc = useMemo(() => {
    if (!needsPreview) {
      return null;
    }
    return buildPreviewSrcDoc(normLang, code, channelId);
  }, [needsPreview, normLang, code, channelId]);

  // Reset captured console logs and loading badge whenever preview content reloads.
  useEffect(() => {
    setConsoleLogs([]);
    if (previewDoc) {
      setIframeLoading(true);
    }
  }, [previewDoc, reloadNonce, activeView]);

  const handleCopy = () => {
    void copyTextToClipboard(code).then((ok) => {
      if (!ok) return;
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    });
  };

  const handleDownload = () => {
    const ext = fileExtensionForLang(normLang);
    const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `qwen4-artifact.${ext}`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleRun = async () => {
    if (running) {
      abortRef.current?.abort();
      setRunning(false);
      return;
    }
    setRunning(true);
    setRunError(null);
    setRunResult(null);

    try {
      if (runTarget === "browser" && browserRunnable) {
        const res = await runInBrowserWorker(normLang, code);
        setRunResult(res);
      } else {
        const ctrl = new AbortController();
        abortRef.current = ctrl;
        const res = await runServerSandbox(normLang, code, apiKey, ctrl.signal);
        setRunResult(res);
      }
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setRunError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  };

  const errorCount = consoleLogs.filter((l) => l.level === "error").length;

  const htmlLooksTruncated = useMemo(() => {
    if (isStreaming || (normLang !== "html" && normLang !== "htm")) {
      return false;
    }
    const lower = code.toLowerCase();
    const unclosedHtml = lower.includes("<html") && !lower.includes("</html>");
    const unclosedStyle =
      lower.includes("<style") && !lower.includes("</style>");
    const unclosedScript =
      lower.includes("<script") && !lower.includes("</script>");
    return unclosedHtml || unclosedStyle || unclosedScript;
  }, [code, isStreaming, normLang]);

  return (
    <>
      <div className="my-3.5 overflow-hidden rounded-xl border border-[#E5E2D9] bg-[#1C1B19] text-[#F4F3EE] dark:border-[#3D3C38]">
        {/* Header Bar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 bg-[#262522] px-3 py-1.5 font-sans text-xs text-[#A6A39A]">
          <div className="flex items-center gap-2">
            <span className="font-mono lowercase text-[#D5D2C9]">{normLang}</span>
            {previewable && (
              <div
                role="tablist"
                aria-label="Artifact view mode"
                className="flex items-center rounded-lg bg-black/30 p-0.5"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeView === "preview"}
                  onClick={() => setUserView("preview")}
                  className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                    activeView === "preview"
                      ? "bg-[#D97757] text-white"
                      : "text-[#A6A39A] hover:text-[#F4F3EE]"
                  }`}
                >
                  <Eye className="h-3 w-3" />
                  <span>Preview</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeView === "code"}
                  onClick={() => setUserView("code")}
                  className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                    activeView === "code"
                      ? "bg-[#3D3C38] text-[#F4F3EE]"
                      : "text-[#A6A39A] hover:text-[#F4F3EE]"
                  }`}
                >
                  <Code2 className="h-3 w-3" />
                  <span>Code</span>
                </button>
              </div>
            )}
          </div>

          <div className="flex items-center gap-1">
            {runnable && !isStreaming && (
              <>
                {browserRunnable && serverRunnable && (
                  <select
                    aria-label="Execution runtime"
                    value={runTarget}
                    disabled={running}
                    onChange={(e) =>
                      setRunTarget(e.target.value as "browser" | "server")
                    }
                    className="rounded-md border border-white/10 bg-black/30 px-1.5 py-0.5 text-[11px] text-[#D5D2C9] outline-none"
                  >
                    <option value="browser">Browser</option>
                    <option value="server">Node Sandbox</option>
                  </select>
                )}
                <button
                  type="button"
                  onClick={() => void handleRun()}
                  className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                    running
                      ? "bg-red-500/80 text-white hover:bg-red-500"
                      : "bg-[#D97757] text-white hover:bg-[#C66647]"
                  }`}
                >
                  {running ? (
                    <>
                      <Square className="h-3 w-3 fill-current" />
                      <span>Stop</span>
                    </>
                  ) : (
                    <>
                      <Play className="h-3 w-3 fill-current" />
                      <span>Run</span>
                    </>
                  )}
                </button>
              </>
            )}

            {previewable && activeView === "preview" && (
              <button
                type="button"
                onClick={() => setReloadNonce((n) => n + 1)}
                title="Reload preview"
                aria-label="Reload preview"
                className="rounded-md p-1 text-[#A6A39A] transition hover:bg-white/10 hover:text-[#F4F3EE]"
              >
                <RotateCw className="h-3.5 w-3.5" />
              </button>
            )}

            {previewable && (
              <button
                type="button"
                onClick={() => setExpanded(true)}
                title="Expand artifact view"
                aria-label="Expand artifact view"
                className="rounded-md p-1 text-[#A6A39A] transition hover:bg-white/10 hover:text-[#F4F3EE]"
              >
                <Maximize2 className="h-3.5 w-3.5" />
              </button>
            )}

            {(previewable || runnable) && (
              <button
                type="button"
                onClick={handleDownload}
                title="Download file"
                aria-label="Download file"
                className="rounded-md p-1 text-[#A6A39A] transition hover:bg-white/10 hover:text-[#F4F3EE]"
              >
                <Download className="h-3.5 w-3.5" />
              </button>
            )}

            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[#A6A39A] transition hover:bg-white/10 hover:text-[#F4F3EE]"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-[#D97757]" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Body: Live Preview iframe OR Source Code */}
        {previewable && activeView === "preview" && previewDoc ? (
          <div className="bg-[#FAF9F5]">
            {htmlLooksTruncated && (
              <div className="flex items-center justify-between gap-2 border-b border-amber-500/30 bg-amber-500/15 px-3 py-1.5 font-sans text-[11.5px] text-amber-900 dark:text-amber-200">
                <span>
                  HTML appears incomplete (truncated before closing tags).
                  Increase <strong>Max Tokens</strong> or click{" "}
                  <strong>Continue</strong> below.
                </span>
                <button
                  type="button"
                  onClick={() => setUserView("code")}
                  className="shrink-0 rounded-md bg-amber-600/20 px-2 py-0.5 font-medium hover:bg-amber-600/30"
                >
                  View Code
                </button>
              </div>
            )}
            <div className="relative">
              {iframeLoading && (
                <div className="pointer-events-none absolute top-2.5 right-2.5 z-10 inline-flex items-center gap-1.5 rounded-full border border-[#E5E2D9] bg-[#FAF9F5]/90 px-2.5 py-1 font-sans text-[11px] font-medium text-[#57544C] shadow-xs backdrop-blur-xs">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#D97757]" />
                  <span>Loading preview...</span>
                </div>
              )}
              <iframe
                key={`${channelId}-${reloadNonce}`}
                title={`Preview (${normLang})`}
                sandbox="allow-scripts allow-forms allow-modals"
                referrerPolicy="no-referrer"
                srcDoc={previewDoc.srcDoc}
                onLoad={() => setIframeLoading(false)}
                className="h-[380px] w-full border-0 bg-[#FAF9F5]"
              />
            </div>
            {consoleLogs.length > 0 && (
              <div className="border-t border-[#E5E2D9] bg-[#1C1B19] font-mono text-[11.5px] text-[#E5E2D9]">
                <button
                  type="button"
                  onClick={() => setConsoleOpen((o) => !o)}
                  className="flex w-full items-center justify-between px-3 py-1.5 text-left text-[#A6A39A] hover:text-[#F4F3EE]"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <Terminal className="h-3 w-3" />
                    <span>Console ({consoleLogs.length})</span>
                    {errorCount > 0 && (
                      <span className="rounded-full bg-red-500/20 px-1.5 text-[10px] text-red-400">
                        {errorCount} error{errorCount > 1 ? "s" : ""}
                      </span>
                    )}
                  </span>
                  <span>{consoleOpen ? "Hide" : "Show"}</span>
                </button>
                {consoleOpen && (
                  <div className="max-h-36 space-y-1 overflow-y-auto border-t border-white/10 px-3 py-2">
                    {consoleLogs.map((entry, i) => (
                      <div
                        key={i}
                        className={
                          entry.level === "error"
                            ? "text-red-400"
                            : entry.level === "warn"
                              ? "text-amber-300"
                              : "text-[#D5D2C9]"
                        }
                      >
                        {entry.text}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        ) : (
          <pre className="overflow-x-auto p-3.5 text-[13px] leading-relaxed">
            <code>{code}</code>
          </pre>
        )}

        {/* Sandbox Script Execution Output Terminal */}
        {(runResult || runError || running) && (
          <div className="border-t border-white/10 bg-[#141311] font-mono text-xs">
            <div className="flex items-center justify-between border-b border-white/10 px-3 py-1.5 font-sans text-[11px] text-[#A6A39A]">
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1 font-medium text-[#D5D2C9]">
                  <Terminal className="h-3 w-3 text-[#D97757]" />
                  <span>
                    {running
                      ? "Running in sandbox..."
                      : (runResult?.runtime ?? "Sandbox Output")}
                  </span>
                </span>
                {runResult && (
                  <>
                    {runResult.timedOut ? (
                      <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-medium text-amber-300">
                        timed out
                      </span>
                    ) : runResult.exitCode === 0 ? (
                      <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                        exit 0
                      </span>
                    ) : (
                      <span className="rounded-full bg-red-500/20 px-2 py-0.5 text-[10px] font-medium text-red-400">
                        exit {runResult.exitCode ?? "signal"}
                      </span>
                    )}
                    <span>{runResult.durationMs} ms</span>
                    {runResult.truncated && (
                      <span className="text-amber-300">(output truncated)</span>
                    )}
                  </>
                )}
              </div>
              {!running && (
                <button
                  type="button"
                  onClick={() => {
                    setRunResult(null);
                    setRunError(null);
                  }}
                  title="Clear output"
                  aria-label="Clear sandbox output"
                  className="rounded p-0.5 text-[#A6A39A] hover:bg-white/10 hover:text-[#F4F3EE]"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              )}
            </div>

            <div className="max-h-72 overflow-y-auto p-3 leading-relaxed">
              {running && (
                <div className="animate-pulse text-[#A6A39A]">
                  Executing safely in isolated sandbox...
                </div>
              )}
              {runError && (
                <pre className="whitespace-pre-wrap text-red-400">{runError}</pre>
              )}
              {runResult && (
                <>
                  {runResult.stdout && (
                    <pre className="whitespace-pre-wrap text-[#F4F3EE]">
                      {runResult.stdout}
                    </pre>
                  )}
                  {runResult.stderr && (
                    <pre className="mt-1.5 whitespace-pre-wrap text-red-400">
                      {runResult.stderr}
                    </pre>
                  )}
                  {!runResult.stdout && !runResult.stderr && (
                    <span className="text-[#8C887D]">(no output)</span>
                  )}
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Fullscreen Claude Artifacts Modal (Preview / Split / Code) */}
      {expanded && previewable && previewDoc && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Expanded artifact preview"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-xs"
          onClick={() => setExpanded(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="flex h-[88vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-[#E5E2D9] bg-[#FAF9F5] shadow-2xl dark:border-[#3A3935] dark:bg-[#1F1E1C]"
          >
            <div className="flex items-center justify-between border-b border-[#E5E2D9] bg-[#F0EEE6] px-4 py-2.5 text-xs dark:border-[#3A3935] dark:bg-[#262522]">
              <div className="flex items-center gap-3">
                <span className="font-mono font-semibold uppercase text-[#D97757]">
                  {normLang} artifact
                </span>
                <div className="flex items-center rounded-lg border border-[#DFDCD2] bg-[#FAF9F5] p-0.5 dark:border-[#3D3C38] dark:bg-[#1C1B19]">
                  {(["preview", "split", "code"] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setExpandedLayout(mode)}
                      className={`rounded-md px-2.5 py-0.5 font-medium capitalize transition ${
                        expandedLayout === mode
                          ? "bg-[#D97757] text-white"
                          : "text-[#6B685E] hover:text-[#141413] dark:text-[#A6A39A] dark:hover:text-[#F4F3EE]"
                      }`}
                    >
                      {mode}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setReloadNonce((n) => n + 1)}
                  title="Reload preview"
                  aria-label="Reload preview"
                  className="rounded-lg p-1.5 text-[#6B685E] hover:bg-black/5 dark:text-[#A6A39A] dark:hover:bg-white/10"
                >
                  <RotateCw className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={handleDownload}
                  title="Download artifact"
                  aria-label="Download artifact"
                  className="rounded-lg p-1.5 text-[#6B685E] hover:bg-black/5 dark:text-[#A6A39A] dark:hover:bg-white/10"
                >
                  <Download className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setExpanded(false)}
                  title="Close"
                  aria-label="Close expanded view"
                  className="rounded-lg p-1.5 text-[#6B685E] hover:bg-black/5 dark:text-[#A6A39A] dark:hover:bg-white/10"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
              {(expandedLayout === "code" || expandedLayout === "split") && (
                <div
                  className={`${
                    expandedLayout === "split" ? "lg:w-1/2 lg:border-r" : "w-full"
                  } min-h-0 flex-1 overflow-auto border-[#E5E2D9] bg-[#1C1B19] p-4 font-mono text-[13px] leading-relaxed text-[#F4F3EE] dark:border-[#3A3935]`}
                >
                  <pre className="whitespace-pre">
                    <code>{code}</code>
                  </pre>
                </div>
              )}
              {(expandedLayout === "preview" || expandedLayout === "split") && (
                <div
                  className={`${
                    expandedLayout === "split" ? "lg:w-1/2" : "w-full"
                  } min-h-0 flex-1 bg-[#FAF9F5]`}
                >
                  <iframe
                    key={`exp-${channelId}-${reloadNonce}`}
                    title={`Expanded Preview (${normLang})`}
                    sandbox="allow-scripts allow-forms allow-modals"
                    referrerPolicy="no-referrer"
                    srcDoc={previewDoc.srcDoc}
                    className="h-full w-full border-0 bg-[#FAF9F5]"
                  />
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
});
