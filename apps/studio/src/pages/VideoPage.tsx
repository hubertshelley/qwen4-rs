import { Download, Film, Loader2, Sparkles } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { type JobRecord } from "../runtimeApi";

interface HistoryItem {
  id: string;
  capability: string;
  modelId: string;
  mimeType: string;
  sizeBytes: number;
  title: string;
  createdAtUnixS: number;
}

interface VideoPageProps {
  onModelActivity: () => void;
}

export function VideoPage({ onModelActivity }: VideoPageProps) {
  const [prompt, setPrompt] = useState(
    "A cinematic drone shot gliding over misty pine mountains at golden sunrise, soft volumetric light rays, natural ambient wind.",
  );
  const [quality, setQuality] = useState<"draft" | "balanced" | "cinema">("balanced");
  const [numFrames, setNumFrames] = useState<number>(49);
  const [seed, setSeed] = useState<number>(10);
  const [enableAudio, setEnableAudio] = useState<boolean>(true);
  const [unloadAfter, setUnloadAfter] = useState<boolean>(false);

  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [artifactId, setArtifactId] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetch("/v1/history?capability=video&limit=8");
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
          setError(job.error ?? "Video generation failed");
          onModelActivity();
        }
      } catch {
        // Ignore transient poll errors.
      }
    }, 600);
    return () => window.clearInterval(timer);
  }, [activeJob, loadHistory, onModelActivity]);

  const busy =
    activeJob !== null && !["completed", "failed", "cancelled"].includes(activeJob.state);

  const handleGenerate = async () => {
    if (!prompt.trim() || busy) return;
    setError(null);
    setArtifactId(null);
    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (unloadAfter) {
        headers["X-Tensa-Keep-Alive"] = "0";
      }
      const res = await fetch("/v1/videos/generations", {
        method: "POST",
        headers,
        body: JSON.stringify({
          prompt: prompt.trim(),
          quality,
          numFrames,
          frameRate: 24.0,
          seed,
          enableAudio,
        }),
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

  return (
    <div className="flex h-full flex-col overflow-y-auto p-6">
      <div className="mx-auto w-full max-w-4xl space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
            <Film className="h-5 w-5 text-emerald-400" />
            Video Studio (LTX-2.5)
          </h1>
          <p className="text-xs text-zinc-400">
            Native Metal 3/4 NAX 22B INT8-ConvRot joint audio-video generation with two-stage x2
            spatial upscaling and synchronized 48 kHz stereo audio.
          </p>
        </div>

        <div className="grid gap-4 rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">
              Video Scene Prompt
            </label>
            <textarea
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 p-3 text-sm text-zinc-100 outline-none focus:border-emerald-500"
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Quality Preset
              </label>
              <select
                value={quality}
                onChange={(e) => setQuality(e.target.value as "draft" | "balanced" | "cinema")}
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              >
                <option value="draft">Draft (384×256 · 1-stage fast)</option>
                <option value="balanced">Balanced (768×512 · 2-stage HD)</option>
                <option value="cinema">Cinema (1536×1024 · Full 2-stage)</option>
              </select>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Frame Count (24 fps)
              </label>
              <select
                value={numFrames}
                onChange={(e) => setNumFrames(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              >
                <option value={25}>25 frames (~1.0s)</option>
                <option value={49}>49 frames (~2.0s)</option>
                <option value={97}>97 frames (~4.0s)</option>
                <option value={121}>121 frames (~5.0s)</option>
              </select>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">Seed</label>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 0)}
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-6 text-xs text-zinc-300">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={enableAudio}
                onChange={(e) => setEnableAudio(e.target.checked)}
                className="rounded border-zinc-700 accent-emerald-500"
              />
              Generate synchronized stereo audio
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={unloadAfter}
                onChange={(e) => setUnloadAfter(e.target.checked)}
                className="rounded border-zinc-700 accent-emerald-500"
              />
              Unload GPU immediately after generation
            </label>
          </div>

          {activeJob && busy && (
            <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-3">
              <div className="flex items-center justify-between text-xs text-zinc-300">
                <span>
                  {activeJob.state}: {activeJob.stage}
                </span>
                <span className="font-mono">{Math.round(activeJob.progress * 100)}%</span>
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
              disabled={busy || !prompt.trim()}
              onClick={() => void handleGenerate()}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-emerald-500 disabled:opacity-50"
            >
              {busy ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Generating…
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Generate Video
                </>
              )}
            </button>
          </div>
        </div>

        {artifactId && (
          <div className="space-y-3 rounded-xl border border-emerald-900/50 bg-emerald-950/20 p-4">
            <video
              controls
              src={`/v1/artifacts/${artifactId}`}
              className="w-full rounded-lg bg-black"
            />
            <div className="flex justify-end">
              <a
                href={`/v1/artifacts/${artifactId}`}
                download={`tensa-video-${artifactId.slice(0, 8)}.mp4`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
              >
                <Download className="h-3.5 w-3.5" />
                Download MP4
              </a>
            </div>
          </div>
        )}

        {history.length > 0 && (
          <div className="space-y-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Recent Generated Videos
            </h2>
            <div className="grid gap-3 sm:grid-cols-2">
              {history.map((item) => (
                <div
                  key={item.id}
                  className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/40"
                >
                  <video
                    controls
                    preload="metadata"
                    src={`/v1/artifacts/${item.id}`}
                    className="aspect-video w-full bg-black"
                  />
                  <div className="px-3 py-2 text-xs">
                    <div className="truncate font-medium text-zinc-200">
                      {item.title || item.id}
                    </div>
                    <div className="text-zinc-500">
                      {item.modelId} · {(item.sizeBytes / (1024 * 1024)).toFixed(2)} MiB
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
