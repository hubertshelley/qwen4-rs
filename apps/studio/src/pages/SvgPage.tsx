import {
  Check,
  Code2,
  Columns2,
  Copy,
  Download,
  Image as ImageIcon,
  Layers,
  Loader2,
  RefreshCw,
  Shapes,
  Square,
  Trash2,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { copyTextToClipboard } from "../clipboard";
import {
  deleteArtifact,
  fetchHistory,
  formatBytes,
  type HistoryEntry,
  type RuntimeStatus,
} from "../runtimeApi";

interface SvgPageProps {
  status: RuntimeStatus | null;
  onModelActivity: () => void;
}

type ViewMode = "split" | "vector" | "source";
type CanvasBg = "checker" | "light" | "dark";

interface SvgStats {
  element_count?: number;
  elementCount?: number;
  svg_bytes?: number;
  svgBytes?: number;
  tag_counts?: Record<string, number>;
  tagCounts?: Record<string, number>;
}

interface SvgMetrics {
  preprocess_ms?: number;
  preprocessMs?: number;
  vision_ms?: number;
  visionMs?: number;
  prefill_ms?: number;
  prefillMs?: number;
  decode_ms?: number;
  decodeMs?: number;
  total_ms?: number;
  totalMs?: number;
  output_tokens?: number;
  outputTokens?: number;
  decode_tps?: number;
  decodeTps?: number;
}

const SAMPLE_IMAGES = [
  {
    id: "prism-icon",
    title: "Prism Icon",
    tag: "App Icon",
    url: "/samples/prism-icon.jpg",
    filename: "prism-icon.jpg",
    temp: 0.0,
  },
  {
    id: "alpine-sunset",
    title: "Alpine Sunset",
    tag: "Illustration",
    url: "/samples/alpine-sunset.jpg",
    filename: "alpine-sunset.jpg",
    temp: 0.6,
  },
  {
    id: "neural-chip",
    title: "Neural Chip",
    tag: "Isometric",
    url: "/samples/neural-chip.jpg",
    filename: "neural-chip.jpg",
    temp: 0.2,
  },
  {
    id: "bauhaus-poster",
    title: "Bauhaus Arch",
    tag: "Geometric",
    url: "/samples/bauhaus-poster.png",
    filename: "bauhaus-poster.png",
    temp: 0.0,
  },
];

const TEMP_PRESETS = [
  { label: "Diagram", temp: 0.0 },
  { label: "Balanced", temp: 0.2 },
  { label: "Scene", temp: 0.6 },
];

/**
 * Turns a partially streamed `<svg ...>...` token string into a renderable SVG document so users
 * can watch vector paths draw live on canvas before `</svg>` is reached.
 */
function makeProgressiveSvg(rawText: string): string | null {
  const start = rawText.indexOf("<svg");
  if (start < 0) return null;
  let snippet = rawText.slice(start);
  const closeIdx = snippet.indexOf("</svg>");
  if (closeIdx >= 0) {
    return snippet.slice(0, closeIdx + 6);
  }
  const lastGt = snippet.lastIndexOf(">");
  if (lastGt < 0) return null;
  snippet = snippet.slice(0, lastGt + 1);

  // Close unclosed `<defs>` or `<g>` containers gracefully.
  const openDefs = (snippet.match(/<defs\b[^>]*>/gi) ?? []).length;
  const closeDefs = (snippet.match(/<\/defs>/gi) ?? []).length;
  for (let i = 0; i < Math.max(0, openDefs - closeDefs); i++) {
    snippet += "</defs>";
  }
  const openG = (snippet.match(/<g\b[^>]*>/gi) ?? []).length;
  const closeG = (snippet.match(/<\/g>/gi) ?? []).length;
  for (let i = 0; i < Math.max(0, openG - closeG); i++) {
    snippet += "</g>";
  }
  return `${snippet}</svg>`;
}

function computeClientSvgStats(svg: string): {
  elementCount: number;
  svgBytes: number;
  tagCounts: [string, number][];
} {
  const counts: Record<string, number> = {};
  const matches = svg.matchAll(/<([a-zA-Z][\w:-]*)(?=[\s/>])/g);
  let total = 0;
  for (const m of matches) {
    const tag = m[1].toLowerCase();
    if (tag === "svg") continue;
    counts[tag] = (counts[tag] ?? 0) + 1;
    total++;
  }
  const sorted = Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6);
  return {
    elementCount: total,
    svgBytes: new TextEncoder().encode(svg).length,
    tagCounts: sorted,
  };
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(reader.error ?? new Error("Failed reading image"));
    reader.readAsDataURL(blob);
  });
}

export function SvgPage({ status, onModelActivity }: SvgPageProps) {
  const [sourceDataUrl, setSourceDataUrl] = useState<string | null>(null);
  const [filename, setFilename] = useState<string>("image.png");
  const [dragOver, setDragOver] = useState(false);

  const [temperature, setTemperature] = useState(0.0);
  const [maxTokens, setMaxTokens] = useState(16384);
  const [topP, setTopP] = useState(0.95);
  const [seed, setSeed] = useState("");
  const [stopOnSvgClose, setStopOnSvgClose] = useState(true);

  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [canvasBg, setCanvasBg] = useState<CanvasBg>("checker");
  const [zoom, setZoom] = useState(100);
  const [splitPos, setSplitPos] = useState(50);

  const [streaming, setStreaming] = useState(false);
  const [phaseLabel, setPhaseLabel] = useState("Ready");
  const [rawText, setRawText] = useState("");
  const [finalSvg, setFinalSvg] = useState<string | null>(null);
  const [tokensGenerated, setTokensGenerated] = useState(0);
  const [tokensPerSec, setTokensPerSec] = useState(0);
  const [metrics, setMetrics] = useState<SvgMetrics | null>(null);
  const [stats, setStats] = useState<SvgStats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshHistory = useCallback(async () => {
    const items = await fetchHistory("svg", 50);
    setHistory(items);
  }, []);

  useEffect(() => {
    void refreshHistory();
    return () => {
      abortRef.current?.abort();
    };
  }, [refreshHistory]);

  const loadImageBlob = useCallback(async (blob: Blob, name: string) => {
    const dataUrl = await blobToDataUrl(blob);
    setSourceDataUrl(dataUrl);
    setFilename(name);
    setFinalSvg(null);
    setRawText("");
    setMetrics(null);
    setStats(null);
    setActiveHistoryId(null);
    setError(null);
    setPhaseLabel("Ready");
  }, []);

  // Global clipboard paste support (Cmd+V anywhere on SVG page).
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            void loadImageBlob(file, file.name || "pasted-image.png");
            return;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [loadImageBlob]);

  const loadSample = async (sample: (typeof SAMPLE_IMAGES)[number]) => {
    try {
      const resp = await fetch(sample.url);
      if (!resp.ok) throw new Error(`Failed loading sample ${sample.title}`);
      const blob = await resp.blob();
      setTemperature(sample.temp);
      await loadImageBlob(blob, sample.filename);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setStreaming(false);
    setPhaseLabel("Stopped");
  };

  const handleTrace = async () => {
    if (!sourceDataUrl || streaming) return;
    setError(null);
    setStreaming(true);
    setFinalSvg(null);
    setRawText("");
    setTokensGenerated(0);
    setTokensPerSec(0);
    setMetrics(null);
    setStats(null);
    setPhaseLabel("Loading model & encoding image…");

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const parsedSeed = seed.trim() ? Number(seed.trim()) : undefined;
      const resp = await fetch("/v1/svg/trace/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          imageBase64: sourceDataUrl,
          filename,
          temperature,
          maxTokens,
          topP,
          stopOnSvgClose,
          seed:
            parsedSeed !== undefined && Number.isFinite(parsedSeed)
              ? Math.max(0, Math.floor(parsedSeed))
              : undefined,
        }),
      });
      if (!resp.ok || !resp.body) {
        const body = (await resp.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error ?? `HTTP ${resp.status}`);
      }
      onModelActivity();

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let currentEvent = "message";
      let accumulated = "";

      const processLine = (rawLine: string) => {
        const line = rawLine.replace(/\r$/, "");
        if (line === "") {
          currentEvent = "message";
          return;
        }
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
          return;
        }
        if (!line.startsWith("data:")) return;
        const dataStr = line.slice(5).trim();
        if (!dataStr) return;
        try {
          const data = JSON.parse(dataStr) as Record<string, unknown>;
          if (currentEvent === "status") {
            if (typeof data.message === "string") setPhaseLabel(data.message);
          } else if (currentEvent === "vision_complete") {
            const vMs = typeof data.visionMs === "number" ? data.visionMs.toFixed(0) : "0";
            const pMs = typeof data.prefillMs === "number" ? data.prefillMs.toFixed(0) : "0";
            setPhaseLabel(`Decoding SVG (vision ${vMs}ms · prefill ${pMs}ms)`);
          } else if (currentEvent === "token") {
            if (typeof data.text === "string") {
              accumulated += data.text;
              setRawText(accumulated);
            }
            if (typeof data.tokensGenerated === "number") {
              setTokensGenerated(data.tokensGenerated);
            }
            if (typeof data.tokensPerSec === "number") {
              setTokensPerSec(data.tokensPerSec);
            }
          } else if (currentEvent === "done") {
            const svgStr =
              typeof data.svg === "string"
                ? data.svg
                : typeof data.rawText === "string"
                  ? data.rawText
                  : accumulated;
            setFinalSvg(svgStr);
            if (typeof data.rawText === "string") setRawText(data.rawText);
            if (data.stats && typeof data.stats === "object") {
              setStats(data.stats as SvgStats);
            }
            if (data.metrics && typeof data.metrics === "object") {
              setMetrics(data.metrics as SvgMetrics);
            }
            if (typeof data.artifactId === "string") {
              setActiveHistoryId(data.artifactId);
            }
            setPhaseLabel("Completed");
            void refreshHistory();
            onModelActivity();
          } else if (currentEvent === "error") {
            setError(typeof data.error === "string" ? data.error : "SVG tracing failed");
            setPhaseLabel("Error");
          }
        } catch {
          // Ignore malformed JSON chunk.
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const l of lines) processLine(l);
      }
      if (buffer.trim()) processLine(buffer);
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError(err instanceof Error ? err.message : String(err));
        setPhaseLabel("Error");
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  };

  const handleSelectHistory = async (entry: HistoryEntry) => {
    try {
      setError(null);
      setActiveHistoryId(entry.id);
      setFilename(entry.title || "traced.svg");
      const resp = await fetch(entry.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const svgXml = await resp.text();
      setFinalSvg(svgXml);
      setRawText(svgXml);

      const meta = (entry.metadata ?? {}) as Record<string, unknown>;
      setSourceDataUrl(typeof meta.sourceDataUrl === "string" ? meta.sourceDataUrl : null);
      setStats((meta.stats as SvgStats | undefined) ?? null);
      setMetrics((meta.metrics as SvgMetrics | undefined) ?? null);
      setPhaseLabel("Loaded from history");
      if (!meta.sourceDataUrl && viewMode === "split") {
        setViewMode("vector");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeleteHistory = async (id: string) => {
    try {
      await deleteArtifact(id);
      if (activeHistoryId === id) {
        setActiveHistoryId(null);
      }
      await refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const displaySvg = useMemo(() => {
    if (finalSvg) return finalSvg;
    if (rawText) return makeProgressiveSvg(rawText);
    return null;
  }, [finalSvg, rawText]);

  const svgDataUri = useMemo(() => {
    if (!displaySvg) return null;
    return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(displaySvg)}`;
  }, [displaySvg]);

  const computedStats = useMemo(() => {
    if (stats) {
      const tagMap = stats.tagCounts ?? stats.tag_counts ?? {};
      const sorted = Object.entries(tagMap)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 6);
      return {
        elementCount: stats.elementCount ?? stats.element_count ?? 0,
        svgBytes:
          stats.svgBytes ??
          stats.svg_bytes ??
          (displaySvg ? new TextEncoder().encode(displaySvg).length : 0),
        tagCounts: sorted,
      };
    }
    if (displaySvg) return computeClientSvgStats(displaySvg);
    return null;
  }, [stats, displaySvg]);

  const handleCopySvg = async () => {
    if (!displaySvg) return;
    const ok = await copyTextToClipboard(displaySvg);
    if (ok) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  const handleExportSvg = () => {
    if (!displaySvg) return;
    const blob = new Blob([displaySvg], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const stem = filename.replace(/\.[^.]+$/, "") || "vector";
    a.href = url;
    a.download = `${stem}.svg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const totalSecs =
    metrics && (metrics.totalMs ?? metrics.total_ms)
      ? (((metrics.totalMs ?? metrics.total_ms) as number) / 1000).toFixed(2)
      : null;
  const finalTps = metrics?.decodeTps ?? metrics?.decode_tps ?? tokensPerSec;
  const finalToks = metrics?.outputTokens ?? metrics?.output_tokens ?? tokensGenerated;

  const canvasBgClass =
    canvasBg === "checker"
      ? "checker-bg"
      : canvasBg === "light"
        ? "bg-white"
        : "bg-[#121210]";

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 overflow-hidden bg-[#FAF9F5] dark:bg-[#141413]">
      {/* Left Control & History Sidebar */}
      <aside className="flex w-80 shrink-0 flex-col overflow-hidden border-r border-[#E5E2D9] bg-[#F5F3EC]/70 dark:border-[#2A2A27] dark:bg-[#181816]">
        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="font-serif-editorial text-lg font-semibold tracking-tight text-[#141413] dark:text-[#F4F3EE]">
                Unlimited-SVG
              </h1>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Live streaming raster-to-vector tracing
              </p>
            </div>
            <span className="rounded-full border border-[#D97757]/35 bg-[#D97757]/10 px-2 py-0.5 font-mono text-[10px] font-medium text-[#C66545] dark:text-[#E89174]">
              {status?.metalTier ?? status?.backend ?? "GPU"}
            </span>
          </div>

          {/* Dropzone + Clipboard Paste */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const file = e.dataTransfer.files?.[0];
              if (file && file.type.startsWith("image/")) {
                void loadImageBlob(file, file.name);
              }
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-3.5 text-center transition ${
              dragOver
                ? "border-[#D97757] bg-[#D97757]/10"
                : "border-[#DFDCD2] bg-white hover:border-[#D97757]/60 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void loadImageBlob(file, file.name);
              }}
            />
            {sourceDataUrl ? (
              <div className="space-y-2">
                <img
                  src={sourceDataUrl}
                  alt={filename}
                  className="mx-auto max-h-32 rounded-lg object-contain shadow-xs"
                />
                <div className="truncate font-mono text-[11px] text-[#57564F] dark:text-[#B5B3AB]">
                  {filename}
                </div>
                <div className="text-[10px] text-[#8C8A82]">
                  Click, drop, or press ⌘V to replace
                </div>
              </div>
            ) : (
              <div className="py-2">
                <Upload className="mx-auto mb-1.5 h-6 w-6 text-[#D97757]" />
                <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                  Drop image, click, or paste (⌘V)
                </div>
                <div className="mt-0.5 text-[10px] text-[#8C8A82]">
                  PNG, JPG, WebP · up to 32 MiB
                </div>
              </div>
            )}
          </div>

          {/* 4 Built-in Sample Thumbnails */}
          <div className="space-y-1.5">
            <div className="text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
              Quick Samples
            </div>
            <div className="grid grid-cols-4 gap-1.5">
              {SAMPLE_IMAGES.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  title={`${sample.title} (${sample.tag})`}
                  onClick={() => void loadSample(sample)}
                  className="group overflow-hidden rounded-lg border border-[#E5E2D9] bg-white transition hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                >
                  <img
                    src={sample.url}
                    alt={sample.title}
                    className="h-12 w-full object-cover transition group-hover:scale-105"
                  />
                  <div className="truncate px-1 py-0.5 text-[9px] font-medium text-[#57564F] dark:text-[#A3A199]">
                    {sample.title.split(" ")[0]}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* Sampling Parameters Card */}
          <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#57564F] dark:text-[#B5B3AB]">
                  Temperature
                </span>
                <span className="font-mono text-[#141413] dark:text-[#F4F3EE]">
                  {temperature.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full accent-[#D97757]"
              />
              <div className="grid grid-cols-3 gap-1">
                {TEMP_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => setTemperature(p.temp)}
                    className={`rounded-lg border px-1.5 py-1 text-[10px] font-medium transition ${
                      Math.abs(temperature - p.temp) < 0.01
                        ? "border-[#D97757] bg-[#D97757]/12 text-[#C66545] dark:text-[#E89174]"
                        : "border-[#E5E2D9] text-[#6B6A64] hover:border-[#D97757]/40 dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                    }`}
                  >
                    {p.label} ({p.temp.toFixed(1)})
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#57564F] dark:text-[#B5B3AB]">
                  Max Tokens
                </span>
                <span className="font-mono text-[#141413] dark:text-[#F4F3EE]">
                  {maxTokens.toLocaleString()}
                </span>
              </div>
              <input
                type="range"
                min={1024}
                max={16384}
                step={1024}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full accent-[#D97757]"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Top-P ({topP.toFixed(2)})
                </span>
                <input
                  type="range"
                  min={0.1}
                  max={1.0}
                  step={0.05}
                  value={topP}
                  onChange={(e) => setTopP(Number(e.target.value))}
                  className="w-full accent-[#D97757]"
                />
              </label>
              <label className="space-y-1">
                <span className="block text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Seed (optional)
                </span>
                <input
                  type="number"
                  placeholder="Random"
                  value={seed}
                  onChange={(e) => setSeed(e.target.value)}
                  className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-1 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                />
              </label>
            </div>

            <label className="flex cursor-pointer items-center gap-2 text-xs text-[#57564F] dark:text-[#B5B3AB]">
              <input
                type="checkbox"
                checked={stopOnSvgClose}
                onChange={(e) => setStopOnSvgClose(e.target.checked)}
                className="accent-[#D97757]"
              />
              <span>Early stop on &lt;/svg&gt;</span>
            </label>
          </div>

          {error && (
            <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-300">
              {error}
            </div>
          )}

          {/* Primary Trace / Stop Button */}
          {streaming ? (
            <button
              type="button"
              onClick={handleStop}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-red-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-red-500"
            >
              <Square className="h-4 w-4 fill-current" />
              Stop ({tokensGenerated}t · {tokensPerSec.toFixed(1)} tok/s)
            </button>
          ) : (
            <button
              type="button"
              disabled={!sourceDataUrl}
              onClick={() => void handleTrace()}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#C66545] disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Shapes className="h-4 w-4" />
              Trace to Vector SVG
            </button>
          )}

          {/* History List */}
          <div className="space-y-2 border-t border-[#E5E2D9] pt-3 dark:border-[#2A2A27]">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[#57564F] dark:text-[#B5B3AB]">
                History ({history.length})
              </span>
              <button
                type="button"
                onClick={() => void refreshHistory()}
                className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            </div>
            {history.length === 0 ? (
              <div className="text-[11px] text-[#8C8A82]">No traced SVGs yet.</div>
            ) : (
              <div className="space-y-1.5">
                {history.map((item) => {
                  const m = (item.metadata ?? {}) as Record<string, unknown>;
                  const met = m.metrics as SvgMetrics | undefined;
                  const tps = met?.decodeTps ?? met?.decode_tps;
                  const active = activeHistoryId === item.id;
                  return (
                    <div
                      key={item.id}
                      className={`group flex items-center justify-between gap-2 rounded-xl border px-2.5 py-2 text-xs transition ${
                        active
                          ? "border-[#D97757] bg-[#D97757]/10"
                          : "border-[#E5E2D9] bg-white hover:border-[#D97757]/40 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => void handleSelectHistory(item)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="truncate font-medium text-[#141413] dark:text-[#F4F3EE]">
                          {item.title}
                        </div>
                        <div className="mt-0.5 font-mono text-[10px] text-[#8C8A82]">
                          {formatBytes(item.sizeBytes)}
                          {typeof tps === "number" ? ` · ${tps.toFixed(1)} tok/s` : ""}
                        </div>
                      </button>
                      <button
                        type="button"
                        title="Delete trace"
                        onClick={() => void handleDeleteHistory(item.id)}
                        className="rounded p-1 text-[#8C8A82] opacity-0 transition hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Right Main Canvas Area */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        {/* Top 44px Canvas Toolbar */}
        <div className="flex h-11 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#E5E2D9] bg-white/80 px-4 text-xs dark:border-[#2A2A27] dark:bg-[#181816]/90">
          {/* View Mode Segmented Switch */}
          <div className="inline-flex rounded-lg border border-[#E5E2D9] bg-[#F5F3EC] p-0.5 dark:border-[#2E2E2B] dark:bg-[#141413]">
            {(
              [
                { id: "split", label: "Split Compare", icon: Columns2 },
                { id: "vector", label: "Vector Only", icon: Layers },
                { id: "source", label: "SVG Source", icon: Code2 },
              ] as const
            ).map((m) => {
              const Icon = m.icon;
              const active = viewMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setViewMode(m.id)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                    active
                      ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                      : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {m.label}
                </button>
              );
            })}
          </div>

          {/* Canvas Background + Zoom + Export */}
          <div className="flex items-center gap-2">
            {viewMode !== "source" && (
              <>
                <div className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-[#F5F3EC] p-0.5 dark:border-[#2E2E2B] dark:bg-[#141413]">
                  {(["checker", "light", "dark"] as const).map((bg) => (
                    <button
                      key={bg}
                      type="button"
                      title={`Canvas background: ${bg}`}
                      onClick={() => setCanvasBg(bg)}
                      className={`rounded px-2 py-0.5 text-[10px] font-medium capitalize transition ${
                        canvasBg === bg
                          ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                          : "text-[#6B6A64] dark:text-[#9E9C94]"
                      }`}
                    >
                      {bg}
                    </button>
                  ))}
                </div>

                <div className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-1.5 py-0.5 font-mono text-[11px] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <button
                    type="button"
                    onClick={() => setZoom((z) => Math.max(25, z - 25))}
                    className="rounded p-0.5 hover:bg-black/5 dark:hover:bg-white/10"
                  >
                    <ZoomOut className="h-3.5 w-3.5" />
                  </button>
                  <span className="w-10 text-center">{zoom}%</span>
                  <button
                    type="button"
                    onClick={() => setZoom((z) => Math.min(300, z + 25))}
                    className="rounded p-0.5 hover:bg-black/5 dark:hover:bg-white/10"
                  >
                    <ZoomIn className="h-3.5 w-3.5" />
                  </button>
                </div>
              </>
            )}

            <button
              type="button"
              disabled={!displaySvg}
              onClick={() => void handleCopySvg()}
              className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1 text-[11px] font-medium transition hover:bg-[#F5F3EC] disabled:opacity-40 dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:hover:bg-[#262624]"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-emerald-500" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              {copied ? "Copied" : "Copy SVG"}
            </button>

            <button
              type="button"
              disabled={!displaySvg}
              onClick={handleExportSvg}
              className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-[#C66545] disabled:opacity-40"
            >
              <Download className="h-3.5 w-3.5" />
              Export .svg
            </button>
          </div>
        </div>

        {/* Center Stage */}
        <div className="relative flex min-h-0 flex-1 flex-col overflow-auto">
          {viewMode === "source" ? (
            <pre className="h-full min-h-0 w-full flex-1 overflow-auto bg-[#161614] p-5 font-mono text-xs leading-relaxed text-[#E7E5DF]">
              {rawText || finalSvg || "<!-- SVG source will stream live here -->"}
            </pre>
          ) : !sourceDataUrl && !displaySvg ? (
            /* Empty State with 4 Visual Sample Cards */
            <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-[#D97757]/15 text-[#D97757]">
                <ImageIcon className="h-6 w-6" />
              </div>
              <h2 className="font-serif-editorial text-2xl font-normal text-[#141413] dark:text-[#F4F3EE]">
                Turn Any Image into Clean, Editable SVG
              </h2>
              <p className="mt-1.5 max-w-lg text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                Drop an image, paste from clipboard (⌘V), or pick a built-in sample below to
                watch vector paths draw live with interactive Split Compare.
              </p>
              <div className="mt-6 grid w-full max-w-3xl grid-cols-2 gap-3 sm:grid-cols-4">
                {SAMPLE_IMAGES.map((sample) => (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => void loadSample(sample)}
                    className="group overflow-hidden rounded-2xl border border-[#E5E2D9] bg-white text-left shadow-xs transition hover:border-[#D97757] hover:shadow-md dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                  >
                    <div className="aspect-square w-full overflow-hidden bg-[#F5F3EC] dark:bg-[#141413]">
                      <img
                        src={sample.url}
                        alt={sample.title}
                        className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                      />
                    </div>
                    <div className="p-2.5">
                      <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        {sample.title}
                      </div>
                      <div className="text-[10px] text-[#8C8A82]">{sample.tag}</div>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-3 p-6">
              <div
                className={`relative overflow-hidden rounded-2xl border border-[#E5E2D9] shadow-lg dark:border-[#2E2E2B] ${canvasBgClass}`}
                style={{
                  width: `${Math.round(520 * (zoom / 100))}px`,
                  height: `${Math.round(520 * (zoom / 100))}px`,
                  maxWidth: "100%",
                }}
              >
                {viewMode === "split" && sourceDataUrl ? (
                  <>
                    {/* Base: Original Raster */}
                    <img
                      src={sourceDataUrl}
                      alt="Original"
                      className="h-full w-full object-contain select-none"
                    />
                    <span className="pointer-events-none absolute top-3 left-3 rounded-full bg-black/65 px-2.5 py-0.5 text-[10px] font-medium text-white backdrop-blur-xs">
                      Original
                    </span>

                    {/* Overlay: Clipped Live Vector SVG */}
                    {svgDataUri && (
                      <div
                        className={`absolute inset-0 ${canvasBgClass}`}
                        style={{ clipPath: `inset(0 0 0 ${splitPos}%)` }}
                      >
                        <img
                          src={svgDataUri}
                          alt="Vector SVG"
                          className="h-full w-full object-contain select-none"
                        />
                      </div>
                    )}

                    <span className="pointer-events-none absolute top-3 right-3 rounded-full bg-[#D97757] px-2.5 py-0.5 text-[10px] font-semibold text-white shadow-xs">
                      {streaming ? "Drawing Vector…" : "Vector SVG"}
                    </span>

                    {/* Terracotta vertical split divider */}
                    <div
                      className="pointer-events-none absolute inset-y-0 w-0.5 bg-[#D97757] shadow-[0_0_8px_rgba(217,119,87,0.8)]"
                      style={{ left: `${splitPos}%` }}
                    />
                  </>
                ) : svgDataUri ? (
                  <img
                    src={svgDataUri}
                    alt="Vector SVG"
                    className="h-full w-full object-contain select-none"
                  />
                ) : sourceDataUrl ? (
                  <img
                    src={sourceDataUrl}
                    alt="Original"
                    className="h-full w-full object-contain opacity-65 select-none"
                  />
                ) : null}
              </div>

              {/* Interactive Split Compare Slider */}
              {viewMode === "split" && sourceDataUrl && (
                <div className="flex w-full max-w-md items-center gap-3 rounded-full border border-[#E5E2D9] bg-white px-4 py-1.5 text-[11px] shadow-xs dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">Original</span>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={splitPos}
                    onChange={(e) => setSplitPos(Number(e.target.value))}
                    className="flex-1 accent-[#D97757]"
                  />
                  <span className="font-medium text-[#D97757]">Vector ({splitPos}%)</span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Bottom 40px Live Telemetry & Tag Breakdown Footer */}
        <footer className="flex min-h-10 shrink-0 flex-wrap items-center justify-between gap-2 border-t border-[#E5E2D9] bg-white/85 px-4 py-1.5 text-[11px] dark:border-[#2A2A27] dark:bg-[#181816]/95">
          <div className="flex items-center gap-2.5 text-[#57564F] dark:text-[#B5B3AB]">
            {streaming ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[#D97757]" />
            ) : (
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
            )}
            <span className="font-medium">{phaseLabel}</span>
            {(finalToks > 0 || finalTps > 0) && (
              <span className="font-mono text-[#8C8A82]">
                · {finalToks} tok · {finalTps.toFixed(1)} tok/s
                {totalSecs ? ` · total ${totalSecs}s` : ""}
              </span>
            )}
          </div>

          {computedStats && (
            <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
              <span className="rounded-md bg-[#F2EFE7] px-2 py-0.5 text-[#141413] dark:bg-[#262624] dark:text-[#F4F3EE]">
                {(computedStats.svgBytes / 1024).toFixed(1)} KB · {computedStats.elementCount} els
              </span>
              {computedStats.tagCounts.map(([tag, count]) => (
                <span
                  key={tag}
                  className="rounded-md border border-[#E5E2D9] px-1.5 py-0.5 text-[#6B6A64] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                >
                  &lt;{tag}&gt;×{count}
                </span>
              ))}
            </div>
          )}
        </footer>
      </div>
    </div>
  );
}
