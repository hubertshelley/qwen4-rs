import {
  ChevronDown,
  Download,
  Loader2,
  Radio,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  Upload,
  VolumeX,
  Wand2,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { WaveformPlayer } from "../../components/studio/WaveformPlayer";
import {
  base64ToUint8Array,
  createStreamingPcmPlayer,
  decodeAudioFileToWav,
  type StreamingPcmPlayer,
} from "../../lib/audioUtils";
import {
  deleteArtifact,
  fetchHistory,
  formatBytes,
  formatTimeAgo,
  type HistoryEntry,
  utf8ByteLength,
} from "../../runtimeApi";

export interface IndexTtsVoiceDto {
  id: string;
  durationSecs?: number;
  sizeBytes?: number;
}

const LANGUAGES = [
  { code: "zh", label: "普通话 (zh)" },
  { code: "en", label: "English (en)" },
  { code: "zh/en", label: "中英混合 (zh/en)" },
  { code: "yue", label: "粤语 (yue)" },
  { code: "ja", label: "日本語 (ja)" },
  { code: "es", label: "Español (es)" },
  { code: "ar", label: "العربية (ar)" },
];

const EMO_LABELS = [
  "Happy / 高兴",
  "Angry / 愤怒",
  "Sad / 悲伤",
  "Afraid / 恐惧",
  "Disgusted / 反感",
  "Melancholic / 低落",
  "Surprised / 惊讶",
  "Calm / 平静",
];

const DIRECTOR_SNIPPETS = [
  { label: "+ [[emo=平静:0.5]]", insert: "[[emo=平静:0.5]]" },
  { label: "+ [[emo=低落:0.45,平静:0.25]]", insert: "[[emo=低落:0.45,平静:0.25]]" },
  { label: "+ [[emo=高兴:0.6]]", insert: "[[emo=高兴:0.6]]" },
  { label: "+ [[temp=0.72]]", insert: "[[temp=0.72]]" },
  { label: "+ [[speed=0.9]]", insert: "[[speed=0.9]]" },
  { label: "+ [[pause=600]]", insert: "[[pause=600]]" },
  { label: "+ [[reset]]", insert: "[[reset]]" },
  { label: "+ <字|pin4>", insert: "<荇|xing4>" },
];

const MAX_BYTES = 16384;

interface IndexTtsWorkbenchProps {
  modelId?: string;
  voices: IndexTtsVoiceDto[];
  onRefreshVoices: () => Promise<void>;
  onModelActivity: () => void;
}

export function IndexTtsWorkbench({
  modelId,
  voices,
  onRefreshVoices,
  onModelActivity,
}: IndexTtsWorkbenchProps) {
  const [text, setText] = useState(
    "[[emo=平静:0.45]][[speed=0.95]]夜色渐深，窗外的雨声细密而温柔。\n\n[[emo=高兴:0.55]][[pause=600]]欢迎使用 IndexTTS-2.5 情感与导演脚本语音工作台。",
  );
  const [originalBeforeAnnotate, setOriginalBeforeAnnotate] = useState<string | null>(null);
  const [deepseekKey, setDeepseekKey] = useState("");
  const [annotating, setAnnotating] = useState(false);

  const [voiceId, setVoiceId] = useState("");
  const [refAudioB64, setRefAudioB64] = useState<string | null>(null);
  const [refAudioName, setRefAudioName] = useState("");
  const [emoAudioB64, setEmoAudioB64] = useState<string | null>(null);
  const [emoAudioName, setEmoAudioName] = useState("");

  const [language, setLanguage] = useState("zh");
  const [speed, setSpeed] = useState(1.0);
  const [paragraphPauseMs, setParagraphPauseMs] = useState(600);
  const [hifi48k, setHifi48k] = useState(false);
  const [continuity, setContinuity] = useState(false);

  const [emoVector, setEmoVector] = useState<number[]>([0, 0, 0, 0, 0, 0, 0, 0]);
  const [emoAlpha, setEmoAlpha] = useState(1.0);
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(3);
  const [seedInput, setSeedInput] = useState("");
  const [greedy, setGreedy] = useState(false);

  const [streamAudition, setStreamAudition] = useState(true);
  const [busy, setBusy] = useState(false);
  const [auditionActive, setAuditionActive] = useState(false);
  const [progressStatus, setProgressStatus] = useState("");
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [summaryMeta, setSummaryMeta] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const refInputRef = useRef<HTMLInputElement | null>(null);
  const emoInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const playerRef = useRef<StreamingPcmPlayer | null>(null);

  useEffect(() => {
    if (!voiceId && voices.length > 0) {
      setVoiceId(voices[0].id);
    }
  }, [voices, voiceId]);

  const refreshHistory = useCallback(async () => {
    const items = await fetchHistory("tts", 30);
    setHistory(
      items.filter((i) => {
        const eng = (i.metadata as Record<string, unknown> | undefined)?.engine;
        return eng === "indextts" || i.modelId.toLowerCase().includes("indextts");
      }),
    );
  }, []);

  useEffect(() => {
    void refreshHistory();
    return () => {
      abortRef.current?.abort();
      playerRef.current?.dispose();
    };
  }, [refreshHistory]);

  const insertSnippet = (snippet: string) => {
    const el = textareaRef.current;
    if (!el) {
      setText((prev) => `${prev}${snippet}`);
      return;
    }
    const start = el.selectionStart ?? text.length;
    const end = el.selectionEnd ?? text.length;
    const next = `${text.slice(0, start)}${snippet}${text.slice(end)}`;
    setText(next);
    requestAnimationFrame(() => {
      el.focus();
      el.setSelectionRange(start + snippet.length, start + snippet.length);
    });
  };

  const handleAnnotate = async () => {
    if (!text.trim() || text.includes("[[") || annotating) return;
    setAnnotating(true);
    setError(null);
    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (deepseekKey.trim()) {
        headers["x-deepseek-api-key"] = deepseekKey.trim();
      }
      const resp = await fetch("/v1/audio/annotate", {
        method: "POST",
        headers,
        body: JSON.stringify({
          input: text.trim(),
          poetry: text.includes("\n\n"),
        }),
      });
      const body = (await resp.json().catch(() => ({}))) as {
        script?: string;
        error?: string;
      };
      if (!resp.ok || !body.script) {
        throw new Error(
          body.error ??
            `Annotation failed (${resp.status}). Set DEEPSEEK_API_KEY on server or enter key below.`,
        );
      }
      setOriginalBeforeAnnotate(text);
      setText(body.script);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAnnotating(false);
    }
  };

  const handleRestoreOriginal = () => {
    if (originalBeforeAnnotate !== null) {
      setText(originalBeforeAnnotate);
      setOriginalBeforeAnnotate(null);
    }
  };

  const handleUploadWav = async (file: File, target: "ref" | "emo") => {
    try {
      const decoded = await decodeAudioFileToWav(file);
      if (target === "ref") {
        setRefAudioB64(decoded.base64);
        setRefAudioName(`${file.name} (${decoded.durationSecs.toFixed(1)}s)`);
      } else {
        setEmoAudioB64(decoded.base64);
        setEmoAudioName(`${file.name} (${decoded.durationSecs.toFixed(1)}s)`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed decoding audio file");
    }
  };

  const handleStopAuditionOnly = () => {
    playerRef.current?.stopPlayback();
    setAuditionActive(false);
  };

  const handleStopGeneration = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    playerRef.current?.stopPlayback();
    setAuditionActive(false);
    setBusy(false);
    setProgressStatus("Cancelled");
  };

  const handleGenerate = async () => {
    if (!text.trim() || busy) return;
    if (utf8ByteLength(text) > MAX_BYTES) {
      setError(`Text exceeds ${MAX_BYTES.toLocaleString()} UTF-8 byte limit.`);
      return;
    }
    setError(null);
    setBusy(true);
    setSummaryMeta(null);

    const hasNonZeroEmo = emoVector.some((v) => v > 0.001);
    const parsedSeed = seedInput.trim() ? Number(seedInput.trim()) : undefined;
    const payload = {
      model: modelId ?? "indextts-2.5",
      input: text.trim(),
      voice: refAudioB64 ? undefined : voiceId || undefined,
      refAudioBase64: refAudioB64 || undefined,
      emoAudioBase64: emoAudioB64 || undefined,
      emoVector: hasNonZeroEmo ? emoVector : undefined,
      emoAlpha,
      language,
      speed,
      paragraphPauseMs,
      sampleRate: hifi48k ? 48000 : 22050,
      continuity,
      temperature,
      topK,
      greedy,
      seed:
        parsedSeed !== undefined && Number.isFinite(parsedSeed)
          ? Math.max(0, Math.floor(parsedSeed))
          : undefined,
      saveArtifact: true,
    };

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      if (streamAudition) {
        setProgressStatus("Connecting to IndexTTS stream…");
        const resp = await fetch("/v1/audio/indextts/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: controller.signal,
          body: JSON.stringify(payload),
        });
        if (!resp.ok || !resp.body) {
          const body = (await resp.json().catch(() => ({}))) as { error?: string };
          throw new Error(body.error ?? `HTTP ${resp.status}`);
        }
        onModelActivity();

        playerRef.current?.dispose();
        const player = createStreamingPcmPlayer(hifi48k ? 48000 : 22050, true);
        playerRef.current = player;
        setAuditionActive(true);

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let firstElapsed: number | null = null;

        const handleLine = (line: string) => {
          const trimmed = line.trim();
          if (!trimmed) return;
          try {
            const evt = JSON.parse(trimmed) as {
              event?: string;
              pcmBase64?: string;
              sampleRate?: number;
              utteranceIndex?: number;
              totalUtterances?: number;
              elapsedSecs?: number;
              durationMs?: number;
              elapsedMs?: number;
              url?: string;
              error?: string;
            };
            if (evt.event === "chunk" && evt.pcmBase64) {
              if (firstElapsed === null && typeof evt.elapsedSecs === "number") {
                firstElapsed = evt.elapsedSecs;
              }
              const bytes = base64ToUint8Array(evt.pcmBase64);
              player.pushPcm16(bytes, evt.sampleRate);
              setProgressStatus(
                `Synthesizing segment ${evt.utteranceIndex ?? "?"} / ${evt.totalUtterances ?? "?"} · auditioning live…`,
              );
            } else if (evt.event === "done") {
              const wavBlob = player.finishToWav();
              if (audioUrl && audioUrl.startsWith("blob:")) URL.revokeObjectURL(audioUrl);
              setAudioUrl(evt.url ?? URL.createObjectURL(wavBlob));
              const durS = ((evt.durationMs ?? 0) / 1000).toFixed(2);
              const totalS = ((evt.elapsedMs ?? 0) / 1000).toFixed(2);
              const ttfaStr = firstElapsed !== null ? ` · first segment ${firstElapsed.toFixed(2)}s` : "";
              setSummaryMeta(
                `${voiceId || "ref-wav"} · ${language} · ${speed.toFixed(1)}× · ${evt.sampleRate ?? 22050} Hz · audio ${durS}s · total ${totalS}s${ttfaStr}`,
              );
              setProgressStatus("Completed");
              void refreshHistory();
              onModelActivity();
            } else if (evt.event === "error") {
              throw new Error(evt.error ?? "Stream error");
            }
          } catch (e) {
            if (e instanceof Error && e.message !== "Unexpected end of JSON input") {
              setError(e.message);
            }
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";
          for (const l of lines) handleLine(l);
        }
        if (buffer.trim()) handleLine(buffer);
      } else {
        setProgressStatus("Synthesizing WAV…");
        const resp = await fetch("/v1/audio/speech", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: controller.signal,
          body: JSON.stringify(payload),
        });
        if (!resp.ok) {
          const body = (await resp.json().catch(() => ({}))) as { error?: string };
          throw new Error(body.error ?? `HTTP ${resp.status}`);
        }
        const blob = await resp.blob();
        if (audioUrl && audioUrl.startsWith("blob:")) URL.revokeObjectURL(audioUrl);
        setAudioUrl(URL.createObjectURL(blob));
        const durMs = Number(resp.headers.get("x-tensa-duration-ms") || "0");
        const elMs = Number(resp.headers.get("x-tensa-elapsed-ms") || "0");
        const sr = resp.headers.get("x-audio-sample-rate") || "22050";
        setSummaryMeta(
          `${voiceId || "ref-wav"} · ${language} · ${speed.toFixed(1)}× · ${sr} Hz · audio ${(durMs / 1000).toFixed(2)}s · total ${(elMs / 1000).toFixed(2)}s`,
        );
        setProgressStatus("Completed");
        void refreshHistory();
        onModelActivity();
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError(err instanceof Error ? err.message : String(err));
        setProgressStatus("Failed");
      }
    } finally {
      abortRef.current = null;
      setBusy(false);
    }
  };

  const byteLen = utf8ByteLength(text);
  const byteOverflow = byteLen > MAX_BYTES;
  const selectedVoiceMeta = voices.find((v) => v.id === voiceId);

  return (
    <div className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden lg:grid-cols-[minmax(0,1fr)_360px]">
      {/* Left Main Script Composer & Waveform Output */}
      <section className="flex min-h-0 flex-col space-y-4 overflow-y-auto p-5">
        {/* Script Editor Card */}
        <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-serif-editorial text-base font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Expressive Director Script
              </h2>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Separate paragraphs with blank lines; embed inline <code>[[emo=...]]</code> /{" "}
                <code>[[speed=...]]</code> / <code>[[pause=...]]</code> controls
              </p>
            </div>
            <span
              className={`font-mono text-[11px] ${
                byteOverflow ? "font-semibold text-red-500" : "text-[#8C8A82]"
              }`}
            >
              {byteLen.toLocaleString()} / {MAX_BYTES.toLocaleString()} B
            </span>
          </div>

          {/* Inline Tag Quick-Insert Bar */}
          <div className="flex flex-wrap gap-1">
            {DIRECTOR_SNIPPETS.map((s) => (
              <button
                key={s.label}
                type="button"
                onClick={() => insertSnippet(s.insert)}
                className="rounded-md border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-0.5 font-mono text-[10px] text-[#57564F] transition hover:border-[#D97757] hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#B5B3AB]"
              >
                {s.label}
              </button>
            ))}
          </div>

          <textarea
            ref={textareaRef}
            rows={8}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste prose, poetry, or dialogue here…"
            className="w-full rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3.5 font-serif-editorial text-sm leading-relaxed outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
          />

          {/* AI DeepSeek Annotation Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#ECE9DF] pt-2.5 text-xs dark:border-[#2A2A27]">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={annotating || !text.trim() || text.includes("[[")}
                onClick={() => void handleAnnotate()}
                title={
                  text.includes("[[")
                    ? "Remove existing [[...]] controls before re-annotating"
                    : "Automatically insert text-preserving [[emo=...]] / [[speed=...]] / [[pause=...]] pacing via DeepSeek"
                }
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#D97757]/50 bg-[#D97757]/10 px-3 py-1.5 font-medium text-[#C66545] transition hover:bg-[#D97757]/20 disabled:cursor-not-allowed disabled:opacity-45 dark:text-[#E89174]"
              >
                {annotating ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Wand2 className="h-3.5 w-3.5" />
                )}
                AI Reading Annotation · DeepSeek
              </button>
              {originalBeforeAnnotate !== null && (
                <button
                  type="button"
                  onClick={handleRestoreOriginal}
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1.5 text-[#57564F] hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:text-[#B5B3AB]"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Restore Original
                </button>
              )}
            </div>
            <input
              type="password"
              value={deepseekKey}
              onChange={(e) => setDeepseekKey(e.target.value)}
              placeholder="Optional DeepSeek API Key (or env)"
              className="w-56 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1 text-[11px] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
            />
          </div>

          {/* Collapsible Director Control Reference */}
          <details className="rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] px-3 py-2 text-[11px] text-[#57564F] dark:border-[#2A2A27] dark:bg-[#141413] dark:text-[#A3A199]">
            <summary className="flex cursor-pointer list-none items-center justify-between font-medium">
              <span>Inline Control Syntax Cheatsheet</span>
              <ChevronDown className="h-3.5 w-3.5" />
            </summary>
            <div className="mt-2 grid grid-cols-1 gap-1.5 border-t border-[#E5E2D9] pt-2 font-mono text-[10px] sm:grid-cols-2 dark:border-[#2A2A27]">
              <div>
                <code>[[emo=低落:0.45,平静:0.25]]</code> — 8-class emotion blend
              </div>
              <div>
                <code>[[temp=0.72]]</code> — vocal inflection temperature
              </div>
              <div>
                <code>[[speed=0.9]]</code> — speaking rate scale
              </div>
              <div>
                <code>[[pause=600]]</code> — pause before utterance (ms)
              </div>
              <div>
                <code>[[voice=tyr]]</code> — switch .itts_voice mid-script
              </div>
              <div>
                <code>[[lang=zh]]</code> — switch language mid-script
              </div>
              <div>
                <code>[[reset]]</code> — reset overrides to defaults
              </div>
              <div>
                <code>&lt;荇|xing4&gt;</code> — explicit pinyin pronunciation
              </div>
            </div>
          </details>
        </div>

        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2 text-xs text-red-600 dark:text-red-300">
            {error}
          </div>
        )}

        {/* Action & Live Audition Strip */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#E5E2D9] bg-white px-4 py-3 text-xs dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex cursor-pointer items-center gap-1.5 font-medium text-[#141413] dark:text-[#F4F3EE]">
              <input
                type="checkbox"
                checked={streamAudition}
                onChange={(e) => setStreamAudition(e.target.checked)}
                className="accent-[#D97757]"
              />
              Stream &amp; Audition Live
            </label>
            {progressStatus && (
              <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#A3A199]">
                {progressStatus}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            {auditionActive && (
              <button
                type="button"
                onClick={handleStopAuditionOnly}
                className="inline-flex items-center gap-1 rounded-xl border border-[#E5E2D9] px-3 py-2 font-medium hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
              >
                <VolumeX className="h-3.5 w-3.5" />
                Mute Preview
              </button>
            )}
            {busy && (
              <button
                type="button"
                onClick={handleStopGeneration}
                className="inline-flex items-center gap-1 rounded-xl bg-red-600 px-3 py-2 font-semibold text-white hover:bg-red-500"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop
              </button>
            )}
            <button
              type="button"
              disabled={busy || !text.trim() || byteOverflow}
              onClick={() => void handleGenerate()}
              className="inline-flex items-center gap-2 rounded-xl bg-[#D97757] px-4 py-2 font-semibold text-white shadow-xs transition hover:bg-[#C66545] disabled:opacity-45"
            >
              {busy ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : streamAudition ? (
                <Radio className="h-4 w-4" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {busy ? "Synthesizing…" : "Synthesize Speech"}
            </button>
          </div>
        </div>

        {/* Waveform Result Card */}
        <div className="space-y-2.5 rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Generated Audio
            </span>
            {summaryMeta && (
              <span className="font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                {summaryMeta}
              </span>
            )}
          </div>
          <WaveformPlayer
            compact
            src={audioUrl}
            height={76}
            extraControls={
              audioUrl ? (
                <a
                  href={audioUrl}
                  download="indextts-speech.wav"
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-xs font-medium hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download WAV
                </a>
              ) : null
            }
          />
        </div>

        {/* IndexTTS History */}
        <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div className="mb-2.5 flex items-center justify-between">
            <span className="text-xs font-semibold">Recent IndexTTS Clips ({history.length})</span>
            <button
              type="button"
              onClick={() => void refreshHistory()}
              className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
          {history.length === 0 ? (
            <p className="text-xs text-[#8C8A82]">No IndexTTS clips yet.</p>
          ) : (
            <div className="space-y-2">
              {history.slice(0, 12).map((item) => (
                <div
                  key={item.id}
                  className="group flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] px-3 py-2 text-xs dark:border-[#2A2A27] dark:bg-[#141413]"
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium">{item.title}</div>
                    <div className="font-mono text-[10px] text-[#8C8A82]">
                      {formatBytes(item.sizeBytes)} · {formatTimeAgo(item.createdAtUnixS)}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <audio controls src={item.url} className="h-8 w-44" />
                    <button
                      type="button"
                      onClick={() => void deleteArtifact(item.id).then(() => refreshHistory())}
                      className="rounded p-1 text-[#8C8A82] opacity-0 transition hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* Right Voice, Prosody & 8-Class Emotion Controls */}
      <aside className="space-y-4 overflow-y-auto border-t border-[#E5E2D9] bg-[#F5F3EC]/70 p-4 lg:border-t-0 lg:border-l dark:border-[#2A2A27] dark:bg-[#181816]">
        {/* 01 Voice */}
        <div className="space-y-2 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold">01 · Speaker Voice</span>
            <button
              type="button"
              onClick={() => void onRefreshVoices()}
              className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
              title="Refresh .itts_voice list"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
          {voices.length > 0 ? (
            <>
              <select
                value={voiceId}
                onChange={(e) => setVoiceId(e.target.value)}
                className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              >
                {voices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.id}
                    {v.durationSecs ? ` (${v.durationSecs.toFixed(1)}s)` : ""}
                  </option>
                ))}
              </select>
              {selectedVoiceMeta?.durationSecs && (
                <div className="font-mono text-[10px] text-[#8C8A82]">
                  Ref audio {selectedVoiceMeta.durationSecs.toFixed(1)}s · registered .itts_voice
                </div>
              )}
            </>
          ) : (
            <div className="rounded-lg bg-[#FAF9F5] p-2 text-[11px] text-[#6B6A64] dark:bg-[#141413] dark:text-[#9E9C94]">
              No `.itts_voice` profiles found. Upload a reference WAV below for zero-shot synthesis.
            </div>
          )}

          {/* Optional Zero-Shot Reference WAV Override */}
          <div className="pt-1">
            <input
              ref={refInputRef}
              type="file"
              accept="audio/*,.wav,.mp3,.m4a"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUploadWav(f, "ref");
              }}
            />
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => refInputRef.current?.click()}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1 text-[11px] hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              >
                <Upload className="h-3 w-3" />
                {refAudioName ? "Replace Ref WAV" : "Zero-shot Ref WAV"}
              </button>
              {refAudioName && (
                <button
                  type="button"
                  onClick={() => {
                    setRefAudioB64(null);
                    setRefAudioName("");
                  }}
                  className="text-[10px] text-red-500 hover:underline"
                >
                  Clear
                </button>
              )}
            </div>
            {refAudioName && (
              <div className="mt-1 truncate font-mono text-[10px] text-emerald-600 dark:text-emerald-400">
                Using: {refAudioName}
              </div>
            )}
          </div>
        </div>

        {/* 02 Language & Pacing */}
        <div className="space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div className="text-xs font-semibold">02 · Language &amp; Pacing</div>

          <label className="block space-y-1">
            <span className="text-[11px] text-[#6B6A64]">Language (7 supported)</span>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
            >
              {LANGUAGES.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.label}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between text-[11px]">
              <span className="text-[#6B6A64]">Default Speed</span>
              <span className="font-mono font-semibold">{speed.toFixed(1)}×</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={2.0}
              step={0.1}
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="w-full accent-[#D97757]"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between text-[11px]">
              <span className="text-[#6B6A64]">Paragraph Pause</span>
              <span className="font-mono font-semibold">
                {paragraphPauseMs} ms ({(paragraphPauseMs / 1000).toFixed(1)}s)
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={2000}
              step={100}
              value={paragraphPauseMs}
              onChange={(e) => setParagraphPauseMs(Number(e.target.value))}
              className="w-full accent-[#D97757]"
            />
          </label>

          <div className="flex flex-wrap gap-3 pt-1 text-[11px] text-[#57564F] dark:text-[#B5B3AB]">
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={hifi48k}
                onChange={(e) => setHifi48k(e.target.checked)}
                className="accent-[#D97757]"
              />
              48 kHz Hi-Fi
            </label>
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={continuity}
                onChange={(e) => setContinuity(e.target.checked)}
                className="accent-[#D97757]"
              />
              Cross-segment continuity
            </label>
          </div>
        </div>

        {/* 03 8-Class Emotion Mixer & Emotion Reference Audio */}
        <div className="space-y-2.5 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold">03 · 8-Class Emotion Mixer</span>
            <button
              type="button"
              onClick={() => {
                setEmoVector([0, 0, 0, 0, 0, 0, 0, 0]);
                setEmoAlpha(1.0);
              }}
              className="text-[10px] text-[#D97757] hover:underline"
            >
              Reset
            </button>
          </div>

          <div className="space-y-1.5">
            {EMO_LABELS.map((label, idx) => (
              <div key={label} className="space-y-0.5">
                <div className="flex justify-between text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                  <span>{label}</span>
                  <span className="font-mono">{emoVector[idx].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={emoVector[idx]}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    setEmoVector((prev) => prev.map((v, i) => (i === idx ? val : v)));
                  }}
                  className="h-1.5 w-full accent-[#D97757]"
                />
              </div>
            ))}
          </div>

          <label className="block space-y-1 border-t border-[#ECE9DF] pt-2 dark:border-[#2A2A27]">
            <div className="flex justify-between text-[11px]">
              <span className="text-[#6B6A64]">Emotion Alpha</span>
              <span className="font-mono font-semibold">{emoAlpha.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={2.0}
              step={0.05}
              value={emoAlpha}
              onChange={(e) => setEmoAlpha(Number(e.target.value))}
              className="w-full accent-[#D97757]"
            />
          </label>

          <div className="pt-1">
            <input
              ref={emoInputRef}
              type="file"
              accept="audio/*,.wav,.mp3,.m4a"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUploadWav(f, "emo");
              }}
            />
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => emoInputRef.current?.click()}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1 text-[11px] hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              >
                <Upload className="h-3 w-3" />
                {emoAudioName ? "Replace Emo Ref" : "Emotion Ref Audio"}
              </button>
              {emoAudioName && (
                <button
                  type="button"
                  onClick={() => {
                    setEmoAudioB64(null);
                    setEmoAudioName("");
                  }}
                  className="text-[10px] text-red-500 hover:underline"
                >
                  Clear
                </button>
              )}
            </div>
            {emoAudioName && (
              <div className="mt-1 truncate font-mono text-[10px] text-emerald-600 dark:text-emerald-400">
                Emo Ref: {emoAudioName}
              </div>
            )}
          </div>
        </div>

        {/* 04 Advanced Sampling */}
        <details className="rounded-2xl border border-[#E5E2D9] bg-white p-3 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <summary className="flex cursor-pointer list-none items-center justify-between text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
            <span>04 · Advanced Sampling</span>
            <ChevronDown className="h-3.5 w-3.5" />
          </summary>
          <div className="mt-3 space-y-2.5 border-t border-[#ECE9DF] pt-2.5 text-xs dark:border-[#2A2A27]">
            <label className="block space-y-1">
              <div className="flex justify-between text-[11px] text-[#6B6A64]">
                <span>Temperature</span>
                <span className="font-mono">{temperature.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={2.0}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full accent-[#D97757]"
              />
            </label>
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="block text-[11px] text-[#6B6A64]">Top-K</span>
                <input
                  type="number"
                  min={0}
                  max={8194}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value) || 3)}
                  className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-[#2E2E2B] dark:bg-[#141413]"
                />
              </label>
              <label className="space-y-1">
                <span className="block text-[11px] text-[#6B6A64]">Seed</span>
                <input
                  type="number"
                  placeholder="Random"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-[#2E2E2B] dark:bg-[#141413]"
                />
              </label>
            </div>
            <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-[#57564F] dark:text-[#B5B3AB]">
              <input
                type="checkbox"
                checked={greedy}
                onChange={(e) => setGreedy(e.target.checked)}
                className="accent-[#D97757]"
              />
              Deterministic greedy decoding
            </label>
          </div>
        </details>
      </aside>
    </div>
  );
}
