import { Check, Code2, Copy, Download, ImageUp, Loader2, Shapes, Sparkles, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { cancelRuntimeJob, type JobRecord } from "../runtimeApi";

interface HistoryItem {
  id: string;
  capability: string;
  modelId: string;
  mimeType: string;
  sizeBytes: number;
  title: string;
  createdAtUnixS: number;
}

interface SvgPageProps {
  onModelActivity: () => void;
}

export function SvgPage({ onModelActivity }: SvgPageProps) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [maxTokens, setMaxTokens] = useState<number>(8192);
  const [temperature, setTemperature] = useState<number>(0);
  const [unloadAfter, setUnloadAfter] = useState<boolean>(false);

  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [artifactId, setArtifactId] = useState<string | null>(null);
  const [svgCode, setSvgCode] = useState<string>("");
  const [showCode, setShowCode] = useState<boolean>(false);
  const [copied, setCopied] = useState<boolean>(false);
  const [history, setHistory] = useState<HistoryItem[]>([]);

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetch("/v1/history?capability=svg&limit=8");
      if (res.ok) {
        const data = (await res.json()) as { items?: HistoryItem[] };
        setHistory(data.items ?? []);
      }
    } catch {
      // Ignore transient errors.
    }
  }, []);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!artifactId) {
      setSvgCode("");
      return;
    }
    let cancelled = false;
    void fetch(`/v1/artifacts/${artifactId}`)
      .then((res) => (res.ok ? res.text() : ""))
      .then((text) => {
        if (!cancelled) setSvgCode(text);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [artifactId]);

  useEffect(() => {
    if (!activeJob || ["completed", "failed", "cancelled"].includes(activeJob.state)) {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const res = await fetch(`/v1/jobs/${activeJob.id}`);
        if (!res.ok) return;
        const job = (await res.json()) as JobRecord;
        setActiveJob(job);
        if (job.state === "completed") {
          setArtifactId(job.artifactId ?? null);
          onModelActivity();
          void loadHistory();
        } else if (job.state === "failed") {
          setError(job.error ?? "SVG vectorization failed");
          onModelActivity();
        } else if (job.state === "cancelled") {
          onModelActivity();
        }
      } catch {
        // Ignore transient poll errors.
      }
    }, 500);
    return () => window.clearInterval(timer);
  }, [activeJob, loadHistory, onModelActivity]);

  const busy =
    activeJob !== null && !["completed", "failed", "cancelled"].includes(activeJob.state);

  const handleVectorize = async () => {
    if (!file || busy) return;
    setError(null);
    setArtifactId(null);
    try {
      const form = new FormData();
      form.append("image", file);
      form.append("maxTokens", String(maxTokens));
      form.append("temperature", String(temperature));
      const headers: Record<string, string> = {};
      if (unloadAfter) {
        headers["X-Tensa-Keep-Alive"] = "0";
      }
      const res = await fetch("/v1/svg/vectorize", {
        method: "POST",
        headers,
        body: form,
      });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || `HTTP ${res.status}`);
      }
      const job = (await res.json()) as JobRecord;
      setActiveJob(job);
      onModelActivity();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCopy = async () => {
    if (!svgCode) return;
    await navigator.clipboard.writeText(svgCode);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto p-6">
      <div className="mx-auto w-full max-w-4xl space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
            <Shapes className="h-5 w-5 text-emerald-400" />
            SVG Studio (Unlimited-SVG)
          </h1>
          <p className="text-xs text-zinc-400">
            Native Metal 3/4 NAX DeepEncoder (SAM + CLIP) + 12-layer 64-expert Sparse MoE raster
            image-to-SVG vectorization.
          </p>
        </div>

        <div className="grid gap-4 rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
          <label className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-zinc-700 bg-zinc-950/70 p-6 text-center transition hover:border-emerald-500/70">
            {previewUrl ? (
              <img
                src={previewUrl}
                alt="Source raster preview"
                className="max-h-52 rounded-lg object-contain bg-white/95 p-2"
              />
            ) : (
              <>
                <ImageUp className="h-7 w-7 text-zinc-500" />
                <div className="text-sm font-medium text-zinc-200">
                  Choose a raster image (PNG, JPEG, WebP)
                </div>
                <div className="text-xs text-zinc-500">
                  Logos, icons, illustrations, diagrams up to 32 MiB
                </div>
              </>
            )}
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
          </label>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Max SVG Tokens
              </label>
              <select
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              >
                <option value={2048}>2,048 (Simple icon)</option>
                <option value={4096}>4,096 (Balanced vector)</option>
                <option value={8192}>8,192 (Detailed illustration)</option>
                <option value={16384}>16,384 (Complex artwork)</option>
              </select>
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Sampling Temperature ({temperature.toFixed(1)})
              </label>
              <input
                type="range"
                min={0}
                max={1}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="mt-2 w-full accent-emerald-500"
              />
            </div>
          </div>

          <label className="flex items-center gap-2 text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={unloadAfter}
              onChange={(e) => setUnloadAfter(e.target.checked)}
              className="rounded border-zinc-700 accent-emerald-500"
            />
            Unload GPU immediately after vectorization
          </label>

          {activeJob && busy && (
            <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-3">
              <div className="flex items-center justify-between text-xs text-zinc-300">
                <span>
                  {activeJob.state}: {activeJob.stage}
                </span>
                <div className="flex items-center gap-2">
                  <span className="font-mono">{Math.round(activeJob.progress * 100)}%</span>
                  <button
                    type="button"
                    onClick={() => void cancelRuntimeJob(activeJob.id)}
                    className="inline-flex items-center gap-1 rounded border border-zinc-700 px-1.5 py-0.5 text-[11px] text-zinc-300 hover:bg-zinc-800"
                  >
                    <X className="h-3 w-3" />
                    Cancel
                  </button>
                </div>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full bg-emerald-500 transition-all"
                  style={{ width: `${Math.round(activeJob.progress * 100)}%` }}
                />
              </div>
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-red-900/70 bg-red-950/40 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          <div className="flex justify-end pt-1">
            <button
              type="button"
              disabled={busy || !file}
              onClick={() => void handleVectorize()}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-emerald-500 disabled:opacity-50"
            >
              {busy ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Vectorizing…
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Vectorize to SVG
                </>
              )}
            </button>
          </div>
        </div>

        {artifactId && (
          <div className="space-y-3 rounded-xl border border-emerald-900/50 bg-emerald-950/20 p-4">
            <div className="flex items-center justify-center rounded-lg bg-white p-4">
              <img
                src={`/v1/artifacts/${artifactId}`}
                alt="Vectorized SVG output"
                className="max-h-96 max-w-full object-contain"
              />
            </div>
            <div className="flex flex-wrap items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowCode((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
              >
                <Code2 className="h-3.5 w-3.5" />
                {showCode ? "Hide SVG XML" : "Inspect SVG XML"}
              </button>
              <button
                type="button"
                onClick={() => void handleCopy()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
              >
                {copied ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy XML
                  </>
                )}
              </button>
              <a
                href={`/v1/artifacts/${artifactId}`}
                download={`tensa-svg-${artifactId.slice(0, 8)}.svg`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
              >
                <Download className="h-3.5 w-3.5" />
                Download SVG
              </a>
            </div>
            {showCode && svgCode && (
              <pre className="max-h-72 overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs text-zinc-300">
                {svgCode}
              </pre>
            )}
          </div>
        )}

        {history.length > 0 && (
          <div className="space-y-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Recent Vectorized SVGs
            </h2>
            <div className="grid gap-3 sm:grid-cols-3">
              {history.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setArtifactId(item.id)}
                  className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/40 text-left transition hover:border-emerald-600/60"
                >
                  <div className="flex h-32 items-center justify-center bg-white p-3">
                    <img
                      src={`/v1/artifacts/${item.id}`}
                      alt={item.title}
                      className="max-h-full max-w-full object-contain"
                    />
                  </div>
                  <div className="px-3 py-2 text-xs">
                    <div className="truncate font-medium text-zinc-200">
                      {item.title || item.id}
                    </div>
                    <div className="text-zinc-500">
                      {(item.sizeBytes / 1024).toFixed(1)} KiB
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
