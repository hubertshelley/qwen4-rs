import { Download, FileAudio, Loader2, Mic, Upload } from "lucide-react";
import { useEffect, useState } from "react";

type AsrMode = "standard" | "dual" | "align";

interface WordTimestamp {
  word: string;
  start_ms?: number;
  end_ms?: number;
  startMs?: number;
  endMs?: number;
}

interface FillerSpan {
  text: string;
  start_ms?: number;
  end_ms?: number;
  startMs?: number;
  endMs?: number;
}

interface TranscribePageProps {
  onModelActivity: () => void;
}

export function TranscribePage({ onModelActivity }: TranscribePageProps) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [mode, setMode] = useState<AsrMode>("standard");
  const [language, setLanguage] = useState("auto");
  const [format, setFormat] = useState("verbose_json");
  const [verbatim, setVerbatim] = useState(false);
  const [alignText, setAlignText] = useState("");
  const [unloadAfter, setUnloadAfter] = useState(false);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resultText, setResultText] = useState<string>("");
  const [cleanText, setCleanText] = useState<string>("");
  const [verbatimText, setVerbatimText] = useState<string>("");
  const [fillers, setFillers] = useState<FillerSpan[]>([]);
  const [words, setWords] = useState<WordTimestamp[]>([]);
  const [rawOutput, setRawOutput] = useState<string>("");
  const [statsLine, setStatsLine] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleSelectFile = (next: File | null) => {
    setFile(next);
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return next ? URL.createObjectURL(next) : null;
    });
  };

  const handleRun = async () => {
    if (!file || busy) return;
    if (mode === "align" && !alignText.trim()) {
      setError("Reference transcript is required for forced alignment.");
      return;
    }
    setBusy(true);
    setError(null);
    setResultText("");
    setCleanText("");
    setVerbatimText("");
    setFillers([]);
    setWords([]);
    setRawOutput("");
    const t0 = performance.now();

    try {
      const form = new FormData();
      form.append("file", file);
      if (language !== "auto") {
        form.append("language", language);
      }

      let endpoint = "/v1/audio/transcriptions";
      if (mode === "dual") {
        endpoint = "/v1/audio/transcribe/dual";
        form.append("timestamps", "true");
      } else if (mode === "align") {
        endpoint = "/v1/audio/align";
        form.append("text", alignText);
      } else {
        form.append("response_format", format);
        if (verbatim) form.append("mode", "verbatim");
        form.append("timestamps", "true");
      }

      const headers: Record<string, string> = {};
      if (unloadAfter) {
        headers["X-Tensa-Keep-Alive"] = "0";
      }

      const res = await fetch(endpoint, { method: "POST", headers, body: form });
      const bodyText = await res.text();
      if (!res.ok) {
        throw new Error(bodyText || `HTTP ${res.status}`);
      }

      const elapsedS = ((performance.now() - t0) / 1000).toFixed(2);
      if (mode === "standard" && (format === "text" || format === "srt" || format === "vtt")) {
        setResultText(bodyText);
        setRawOutput(bodyText);
        setStatsLine(`Completed in ${elapsedS}s (${format.toUpperCase()})`);
      } else {
        const parsed = JSON.parse(bodyText) as Record<string, unknown>;
        setRawOutput(JSON.stringify(parsed, null, 2));
        if (mode === "dual") {
          setCleanText(String(parsed.clean ?? parsed.clean_text ?? parsed.cleanText ?? ""));
          setVerbatimText(
            String(parsed.verbatim ?? parsed.verbatim_text ?? parsed.verbatimText ?? ""),
          );
          const f = (parsed.fillers ?? parsed.filler_spans ?? []) as FillerSpan[];
          setFillers(Array.isArray(f) ? f : []);
          const w = (parsed.words ?? []) as WordTimestamp[];
          setWords(Array.isArray(w) ? w : []);
        } else {
          setResultText(String(parsed.text ?? ""));
          const w = (parsed.words ?? []) as WordTimestamp[];
          setWords(Array.isArray(w) ? w : []);
        }
        const dur = typeof parsed.duration === "number" ? ` · ${parsed.duration.toFixed(2)}s audio` : "";
        setStatsLine(`Completed in ${elapsedS}s${dur}`);
      }
      onModelActivity();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const downloadOutput = () => {
    if (!rawOutput) return;
    const ext =
      mode === "standard" && (format === "srt" || format === "vtt" || format === "txt")
        ? format
        : "json";
    const blob = new Blob([rawOutput], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `transcript.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto p-6">
      <div className="mx-auto w-full max-w-4xl space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
            <Mic className="h-5 w-5 text-emerald-400" />
            Transcribe Studio (Cohere Transcribe 2)
          </h1>
          <p className="text-xs text-zinc-400">
            Native Metal FastConformer ASR with OpenAI transcription, single-encode dual filler
            diff, and 10 ms word-level forced alignment.
          </p>
        </div>

        <div className="grid gap-4 rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
          <div className="flex flex-wrap gap-2">
            {(
              [
                ["standard", "Standard Transcribe"],
                ["dual", "Dual Filler Diff"],
                ["align", "10 ms Forced Alignment"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setMode(id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  mode === id
                    ? "bg-emerald-600 text-white"
                    : "border border-zinc-700 bg-zinc-950 text-zinc-300 hover:bg-zinc-800"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <label className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-zinc-700 bg-zinc-950/80 p-6 text-center transition hover:border-emerald-500">
            {file ? (
              <FileAudio className="h-6 w-6 text-emerald-400" />
            ) : (
              <Upload className="h-6 w-6 text-zinc-400" />
            )}
            <div className="text-sm font-medium text-zinc-200">
              {file ? `${file.name} (${(file.size / 1024).toFixed(1)} KiB)` : "Select audio file"}
            </div>
            <div className="text-xs text-zinc-500">
              WAV, MP3, FLAC, M4A/AAC, OGG (up to 128 MiB)
            </div>
            <input
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => handleSelectFile(e.target.files?.[0] ?? null)}
            />
          </label>

          {previewUrl && <audio controls src={previewUrl} className="w-full" />}

          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">Language</label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              >
                <option value="auto">Auto detect</option>
                <option value="en">English (en)</option>
                <option value="zh">Chinese (zh)</option>
                <option value="ja">Japanese (ja)</option>
                <option value="ko">Korean (ko)</option>
                <option value="de">German (de)</option>
                <option value="fr">French (fr)</option>
                <option value="es">Spanish (es)</option>
              </select>
            </div>

            {mode === "standard" && (
              <div>
                <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                  Response Format
                </label>
                <select
                  value={format}
                  onChange={(e) => setFormat(e.target.value)}
                  className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none focus:border-emerald-500"
                >
                  <option value="verbose_json">Verbose JSON (with timestamps)</option>
                  <option value="json">JSON</option>
                  <option value="text">Plain Text</option>
                  <option value="srt">SRT Subtitles</option>
                  <option value="vtt">WebVTT Subtitles</option>
                </select>
              </div>
            )}

            <div className="flex flex-col justify-end gap-2 pb-1 text-xs text-zinc-300">
              {mode === "standard" && (
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={verbatim}
                    onChange={(e) => setVerbatim(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  Verbatim mode (keep fillers)
                </label>
              )}
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={unloadAfter}
                  onChange={(e) => setUnloadAfter(e.target.checked)}
                  className="accent-emerald-500"
                />
                Unload GPU immediately after run
              </label>
            </div>
          </div>

          {mode === "align" && (
            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Reference Script for Alignment
              </label>
              <textarea
                rows={3}
                value={alignText}
                onChange={(e) => setAlignText(e.target.value)}
                placeholder="Paste the exact spoken transcript to align to 10 ms word timestamps..."
                className="w-full rounded-lg border border-zinc-700/80 bg-zinc-950 p-3 text-sm text-zinc-100 outline-none focus:border-emerald-500"
              />
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-red-900/70 bg-red-950/40 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          <div className="flex items-center justify-between pt-1">
            <span className="text-xs text-zinc-500">{statsLine ?? "Select audio to begin"}</span>
            <div className="flex items-center gap-2">
              {rawOutput && (
                <button
                  type="button"
                  onClick={downloadOutput}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export
                </button>
              )}
              <button
                type="button"
                disabled={!file || busy}
                onClick={() => void handleRun()}
                className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-emerald-500 disabled:opacity-50"
              >
                {busy ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Processing…
                  </>
                ) : (
                  <>
                    <Mic className="h-4 w-4" />
                    Run ASR
                  </>
                )}
              </button>
            </div>
          </div>
        </div>

        {(resultText || cleanText || verbatimText) && (
          <div className="space-y-4 rounded-xl border border-zinc-800 bg-zinc-900/40 p-5">
            {mode === "dual" ? (
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <h3 className="mb-1 text-xs font-semibold uppercase text-emerald-400">
                    Clean Transcript
                  </h3>
                  <p className="whitespace-pre-wrap rounded-lg bg-zinc-950 p-3 text-sm text-zinc-100">
                    {cleanText}
                  </p>
                </div>
                <div>
                  <h3 className="mb-1 text-xs font-semibold uppercase text-amber-400">
                    Verbatim Transcript
                  </h3>
                  <p className="whitespace-pre-wrap rounded-lg bg-zinc-950 p-3 text-sm text-zinc-200">
                    {verbatimText}
                  </p>
                </div>
              </div>
            ) : (
              <div>
                <h3 className="mb-1 text-xs font-semibold uppercase text-zinc-400">Transcript</h3>
                <pre className="whitespace-pre-wrap rounded-lg bg-zinc-950 p-3 font-sans text-sm text-zinc-100">
                  {resultText}
                </pre>
              </div>
            )}

            {fillers.length > 0 && (
              <div>
                <h3 className="mb-1.5 text-xs font-semibold uppercase text-amber-400">
                  Detected Fillers ({fillers.length})
                </h3>
                <div className="flex flex-wrap gap-1.5">
                  {fillers.map((f, idx) => {
                    const start = f.start_ms ?? f.startMs ?? 0;
                    const end = f.end_ms ?? f.endMs ?? 0;
                    return (
                      <span
                        key={`${f.text}-${idx}`}
                        className="rounded-full border border-amber-800/60 bg-amber-950/50 px-2.5 py-0.5 text-xs text-amber-200"
                      >
                        {f.text} ({(start / 1000).toFixed(2)}s–{(end / 1000).toFixed(2)}s)
                      </span>
                    );
                  })}
                </div>
              </div>
            )}

            {words.length > 0 && (
              <div>
                <h3 className="mb-1.5 text-xs font-semibold uppercase text-zinc-400">
                  Word Timestamps ({words.length})
                </h3>
                <div className="flex max-h-48 flex-wrap gap-1.5 overflow-y-auto rounded-lg bg-zinc-950 p-3">
                  {words.map((w, idx) => {
                    const start = w.start_ms ?? w.startMs ?? 0;
                    return (
                      <span
                        key={`${w.word}-${idx}`}
                        className="rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-xs text-zinc-200"
                        title={`${start} ms`}
                      >
                        {w.word}
                        <span className="ml-1 font-mono text-[10px] text-zinc-500">
                          {(start / 1000).toFixed(2)}s
                        </span>
                      </span>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
