import { Download, Loader2, Music, Play, Sparkles, XCircle } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { type JobRecord } from "../runtimeApi";

interface MusicPreset {
  id: string;
  label: string;
  labelZh: string;
  category: string;
  caption: string;
  defaultBpm: number;
  defaultDurationSecs: number;
  instrumental: boolean;
}

interface HistoryItem {
  id: string;
  capability: string;
  modelId: string;
  mimeType: string;
  sizeBytes: number;
  title: string;
  createdAtUnixS: number;
}

interface MusicPageProps {
  onModelActivity: () => void;
}

export function MusicPage({ onModelActivity }: MusicPageProps) {
  const [presets, setPresets] = useState<MusicPreset[]>([]);
  const [selectedPreset, setSelectedPreset] = useState<string>("");
  const [prompt, setPrompt] = useState(
    "Warm lo-fi synthwave instrumental with mellow electric piano, crisp vinyl drums, and airy pads.",
  );
  const [lyrics, setLyrics] = useState("");
  const [durationSecs, setDurationSecs] = useState<number>(30);
  const [bpm, setBpm] = useState<number>(110);
  const [seed, setSeed] = useState<string>("");
  const [unloadAfter, setUnloadAfter] = useState<boolean>(false);

  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [artifactId, setArtifactId] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);

  const loadPresetsAndHistory = useCallback(async () => {
    try {
      const [pRes, hRes] = await Promise.all([
        fetch("/v1/music/presets"),
        fetch("/v1/history?capability=music&limit=12"),
      ]);
      if (pRes.ok) {
        const data = (await pRes.json()) as { presets?: MusicPreset[] };
        setPresets(data.presets ?? []);
      }
      if (hRes.ok) {
        const hData = (await hRes.json()) as { items?: HistoryItem[] };
        setHistory(hData.items ?? []);
      }
    } catch {
      // Ignore transient errors while daemon starts.
    }
  }, []);

  useEffect(() => {
    void loadPresetsAndHistory();
  }, [loadPresetsAndHistory]);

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
          void loadPresetsAndHistory();
        } else if (job.state === "failed") {
          setError(job.error ?? "Music generation failed");
          onModelActivity();
        }
      } catch {
        // Ignore transient poll errors.
      }
    }, 500);
    return () => window.clearInterval(timer);
  }, [activeJob, loadPresetsAndHistory, onModelActivity]);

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
      const parsedSeed = seed.trim() ? Number(seed.trim()) : undefined;
      const res = await fetch("/v1/music/generations", {
        method: "POST",
        headers,
        body: JSON.stringify({
          prompt: prompt.trim(),
          preset: selectedPreset || undefined,
          lyrics: lyrics.trim() || undefined,
          durationSecs,
          bpm,
          seed: Number.isFinite(parsedSeed) ? parsedSeed : undefined,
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

  const handleCancel = async () => {
    if (!activeJob) return;
    await fetch(`/v1/jobs/${activeJob.id}/cancel`, { method: "POST" });
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto p-6">
      <div className="mx-auto w-full max-w-4xl space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
            <Music className="h-5 w-5 text-emerald-400" />
            Music Studio (ACE-Music-V1-Flash)
          </h1>
          <p className="text-xs text-zinc-400">
            Native Metal 3/4 NAX music generation with 48 kHz 24-bit stereo mastering (-16 LUFS),
            async job tracking, and on-demand GPU loading.
          </p>
        </div>

        <div className="grid gap-4 rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
          {presets.length > 0 && (
            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Style Preset
              </label>
              <select
                value={selectedPreset}
                onChange={(e) => {
                  const id = e.target.value;
                  setSelectedPreset(id);
                  const found = presets.find((p) => p.id === id);
                  if (found) {
                    setPrompt(found.caption);
                    setBpm(found.defaultBpm);
                    setDurationSecs(found.defaultDurationSecs);
                  }
                }}
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              >
                <option value="">Custom prompt</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label} ({p.defaultBpm} BPM · {p.defaultDurationSecs}s)
                  </option>
                ))}
              </select>
            </div>
          )}

          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">
              Musical Prompt / Style Caption
            </label>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 p-3 text-sm text-zinc-100 outline-none focus:border-emerald-500"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">
              Lyrics (Optional — leave empty for instrumental)
            </label>
            <textarea
              rows={3}
              value={lyrics}
              onChange={(e) => setLyrics(e.target.value)}
              placeholder="[Verse] ..."
              className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 p-3 text-sm text-zinc-100 outline-none focus:border-emerald-500"
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <div className="mb-1 flex justify-between text-xs text-zinc-400">
                <span>Duration</span>
                <span className="font-mono text-zinc-200">{durationSecs}s</span>
              </div>
              <input
                type="range"
                min={10}
                max={180}
                step={5}
                value={durationSecs}
                onChange={(e) => setDurationSecs(Number(e.target.value))}
                className="w-full accent-emerald-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs text-zinc-400">
                <span>Tempo</span>
                <span className="font-mono text-zinc-200">{bpm} BPM</span>
              </div>
              <input
                type="range"
                min={50}
                max={200}
                step={2}
                value={bpm}
                onChange={(e) => setBpm(Number(e.target.value))}
                className="w-full accent-emerald-500"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-zinc-400">Seed (Optional)</label>
              <input
                type="text"
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                placeholder="Random"
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-1.5 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              />
            </div>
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

          <div className="flex items-center justify-between pt-1">
            <label className="flex items-center gap-2 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={unloadAfter}
                onChange={(e) => setUnloadAfter(e.target.checked)}
                className="rounded border-zinc-700 accent-emerald-500"
              />
              Unload GPU immediately after generation
            </label>
            <div className="flex items-center gap-2">
              {busy && (
                <button
                  type="button"
                  onClick={() => void handleCancel()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 px-3 py-2 text-xs text-zinc-300 hover:bg-zinc-800"
                >
                  <XCircle className="h-3.5 w-3.5" />
                  Cancel
                </button>
              )}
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
                    Generate Music
                  </>
                )}
              </button>
            </div>
          </div>
        </div>

        {artifactId && (
          <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-emerald-900/50 bg-emerald-950/20 p-4">
            <audio controls src={`/v1/artifacts/${artifactId}`} className="min-w-[260px] flex-1" />
            <a
              href={`/v1/artifacts/${artifactId}`}
              download={`tensa-music-${artifactId.slice(0, 8)}.wav`}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
            >
              <Download className="h-3.5 w-3.5" />
              Download 24-bit WAV
            </a>
          </div>
        )}

        {history.length > 0 && (
          <div className="space-y-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Recent Generated Tracks
            </h2>
            <div className="divide-y divide-zinc-800/80 rounded-xl border border-zinc-800 bg-zinc-900/40">
              {history.map((item) => (
                <div
                  key={item.id}
                  className="flex items-center justify-between gap-3 px-4 py-2.5 text-xs"
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium text-zinc-200">
                      {item.title || item.id}
                    </div>
                    <div className="text-zinc-500">
                      {item.modelId} · {(item.sizeBytes / (1024 * 1024)).toFixed(2)} MiB
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <audio
                      controls
                      preload="none"
                      src={`/v1/artifacts/${item.id}`}
                      className="h-8 w-52"
                    />
                    <a
                      href={`/v1/artifacts/${item.id}`}
                      download={`${item.id}.wav`}
                      className="rounded-md border border-zinc-700 p-1.5 text-zinc-400 hover:text-zinc-100"
                    >
                      <Play className="h-3 w-3" />
                    </a>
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
