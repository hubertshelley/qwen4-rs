import { Download, Loader2, Play, Sparkles, Upload, Volume2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

interface VoicePreset {
  id: string;
  label: string;
  labelZh: string;
  category: string;
  categoryZh: string;
  instruct: string;
  sampleText: string;
  sampleTextZh: string;
}

interface SavedVoice {
  name: string;
  description?: string;
  instruct?: string;
  hasRefAudio?: boolean;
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

interface SpeechPageProps {
  onModelActivity: () => void;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export function SpeechPage({ onModelActivity }: SpeechPageProps) {
  const [text, setText] = useState(
    "Hello from Tensa Studio! VoxCPM2 loads on demand and reclaims GPU memory automatically when idle.",
  );
  const [presets, setPresets] = useState<VoicePreset[]>([]);
  const [savedVoices, setSavedVoices] = useState<SavedVoice[]>([]);
  const [voice, setVoice] = useState<string>("");
  const [instruct, setInstruct] = useState<string>("");
  const [speed, setSpeed] = useState<number>(1.0);
  const [pitch, setPitch] = useState<number>(0.0);
  const [unloadAfter, setUnloadAfter] = useState<boolean>(false);
  const [refFileName, setRefFileName] = useState<string | null>(null);
  const [refAudioBase64, setRefAudioBase64] = useState<string | null>(null);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [metaInfo, setMetaInfo] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);

  const loadVoicesAndHistory = useCallback(async () => {
    try {
      const [vRes, hRes] = await Promise.all([
        fetch("/v1/audio/voices"),
        fetch("/v1/history?capability=tts&limit=12"),
      ]);
      if (vRes.ok) {
        const data = (await vRes.json()) as {
          presets?: VoicePreset[];
          voices?: SavedVoice[];
        };
        setPresets(data.presets ?? []);
        setSavedVoices(data.voices ?? []);
      }
      if (hRes.ok) {
        const hData = (await hRes.json()) as { items?: HistoryItem[] };
        setHistory(hData.items ?? []);
      }
    } catch {
      // Ignore transient fetch errors while daemon boots.
    }
  }, []);

  useEffect(() => {
    void loadVoicesAndHistory();
  }, [loadVoicesAndHistory]);

  useEffect(() => {
    return () => {
      if (audioUrl) {
        URL.revokeObjectURL(audioUrl);
      }
    };
  }, [audioUrl]);

  const handleRefFile = async (file: File | null) => {
    if (!file) {
      setRefFileName(null);
      setRefAudioBase64(null);
      return;
    }
    const buf = await file.arrayBuffer();
    setRefAudioBase64(arrayBufferToBase64(buf));
    setRefFileName(file.name);
  };

  const handleSynthesize = async () => {
    if (!text.trim() || busy) return;
    setBusy(true);
    setError(null);
    const t0 = performance.now();
    try {
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
      };
      if (unloadAfter) {
        headers["X-Tensa-Keep-Alive"] = "0";
      }
      const res = await fetch("/v1/audio/speech", {
        method: "POST",
        headers,
        body: JSON.stringify({
          input: text,
          voice: voice || undefined,
          instruct: instruct.trim() || undefined,
          speed,
          pitchSemitones: pitch,
          responseFormat: "wav",
          refAudioBase64: refAudioBase64 ?? undefined,
          saveArtifact: true,
        }),
      });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || `HTTP ${res.status}`);
      }
      const durationMs = res.headers.get("x-tensa-duration-ms");
      const artifactId = res.headers.get("x-tensa-artifact-id");
      const blob = await res.blob();
      const nextUrl = URL.createObjectURL(blob);
      setAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return nextUrl;
      });
      const elapsedS = ((performance.now() - t0) / 1000).toFixed(2);
      const parts = [`${(blob.size / 1024).toFixed(1)} KiB`, `wall ${elapsedS}s`];
      if (durationMs) parts.push(`${(Number(durationMs) / 1000).toFixed(2)}s audio`);
      if (artifactId) parts.push(`artifact ${artifactId.slice(0, 8)}`);
      setMetaInfo(parts.join(" · "));
      onModelActivity();
      void loadVoicesAndHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto p-6">
      <div className="mx-auto w-full max-w-4xl space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
              <Volume2 className="h-5 w-5 text-emerald-400" />
              Speech Studio (VoxCPM2)
            </h1>
            <p className="text-xs text-zinc-400">
              48 kHz native Metal TTS with voice presets, style instructions, and zero-shot WAV
              cloning. Loads on demand and unloads automatically.
            </p>
          </div>
        </div>

        <div className="grid gap-4 rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">
              Text to Synthesize
            </label>
            <textarea
              rows={4}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Enter English, Chinese, or mixed-language text..."
              className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 p-3 text-sm text-zinc-100 outline-none focus:border-emerald-500"
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Voice Preset / Saved Voice
              </label>
              <select
                value={voice}
                onChange={(e) => {
                  const id = e.target.value;
                  setVoice(id);
                  const preset = presets.find((p) => p.id === id);
                  if (preset) {
                    setInstruct(preset.instruct);
                  }
                }}
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              >
                <option value="">Default neutral voice</option>
                {savedVoices.length > 0 && (
                  <optgroup label="Saved Cloned Voices">
                    {savedVoices.map((v) => (
                      <option key={v.name} value={v.name}>
                        {v.name} {v.description ? `— ${v.description}` : ""}
                      </option>
                    ))}
                  </optgroup>
                )}
                {presets.length > 0 && (
                  <optgroup label="Built-in Presets">
                    {presets.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label} ({p.category})
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Reference WAV (Optional Zero-Shot Clone)
              </label>
              <div className="flex items-center gap-2">
                <label className="flex flex-1 cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-300 hover:border-emerald-500">
                  <Upload className="h-3.5 w-3.5" />
                  <span className="truncate">{refFileName ?? "Choose reference .wav"}</span>
                  <input
                    type="file"
                    accept="audio/wav,.wav"
                    className="hidden"
                    onChange={(e) => void handleRefFile(e.target.files?.[0] ?? null)}
                  />
                </label>
                {refFileName && (
                  <button
                    type="button"
                    onClick={() => void handleRefFile(null)}
                    className="rounded-lg border border-zinc-700 px-2.5 py-2 text-xs text-zinc-400 hover:text-zinc-100"
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">
              Style / Voice Design Instruction (Optional)
            </label>
            <input
              type="text"
              value={instruct}
              onChange={(e) => setInstruct(e.target.value)}
              placeholder="e.g. Warm calm podcast host, clear articulation"
              className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <div className="mb-1 flex justify-between text-xs text-zinc-400">
                <span>Speed</span>
                <span className="font-mono text-zinc-200">{speed.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={2.0}
                step={0.05}
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                className="w-full accent-emerald-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs text-zinc-400">
                <span>Pitch</span>
                <span className="font-mono text-zinc-200">
                  {pitch > 0 ? `+${pitch.toFixed(1)}` : pitch.toFixed(1)} st
                </span>
              </div>
              <input
                type="range"
                min={-6}
                max={6}
                step={0.5}
                value={pitch}
                onChange={(e) => setPitch(Number(e.target.value))}
                className="w-full accent-emerald-500"
              />
            </div>

            <label className="flex items-center gap-2 self-end pb-1 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={unloadAfter}
                onChange={(e) => setUnloadAfter(e.target.checked)}
                className="rounded border-zinc-700 accent-emerald-500"
              />
              Unload GPU immediately after synthesis
            </label>
          </div>

          {error && (
            <div className="rounded-lg border border-red-900/70 bg-red-950/40 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          <div className="flex items-center justify-between pt-1">
            <span className="text-xs text-zinc-500">{metaInfo ?? "Ready"}</span>
            <button
              type="button"
              disabled={busy || !text.trim()}
              onClick={() => void handleSynthesize()}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-emerald-500 disabled:opacity-50"
            >
              {busy ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Synthesizing…
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Synthesize Speech
                </>
              )}
            </button>
          </div>
        </div>

        {audioUrl && (
          <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-emerald-900/50 bg-emerald-950/20 p-4">
            <audio controls src={audioUrl} className="min-w-[260px] flex-1" />
            <a
              href={audioUrl}
              download="tensa-speech.wav"
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
            >
              <Download className="h-3.5 w-3.5" />
              Download WAV
            </a>
          </div>
        )}

        {history.length > 0 && (
          <div className="space-y-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Recent Generated Audio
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
                      {item.modelId} · {(item.sizeBytes / 1024).toFixed(1)} KiB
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
                      title="Download"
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
