import {
  Dices,
  Download,
  Film,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  cancelRuntimeJob,
  deleteArtifact,
  fetchArtifactMeta,
  fetchHistory,
  formatTimeAgo,
  isTerminalJobState,
  type HistoryEntry,
  type JobRecord,
  type ModelSnapshot,
  type RuntimeStatus,
  subscribeJobEvents,
} from "../runtimeApi";

interface VideoPageProps {
  status: RuntimeStatus | null;
  models: ModelSnapshot[];
  onModelActivity: () => void;
}

type QualityId = "draft" | "balanced" | "cinema";

interface VideoPromptPreset {
  label: string;
  prompt: string;
}

const PROMPT_PRESETS: VideoPromptPreset[] = [
  {
    label: "Neon Rain Alley",
    prompt:
      "Slow dolly shot through a rain-slicked Tokyo alley at night, warm paper lanterns and cyan neon reflections rippling on wet asphalt, gentle steady rainfall and distant city murmur.",
  },
  {
    label: "Macro Espresso",
    prompt:
      "Cinematic macro close-up of rich golden espresso pouring into a warmed ceramic cup, thick tiger-striped crema swirling in slow motion, soft morning window light, crisp pouring sound.",
  },
  {
    label: "Stormy Lighthouse",
    prompt:
      "Dramatic aerial push-in toward a solitary stone lighthouse perched on jagged coastal cliffs as towering ocean waves crash in mist, rotating warm beacon beam cutting through twilight fog, roaring surf.",
  },
  {
    label: "Morning Bamboo",
    prompt:
      "Serene tracking shot gliding through a sunlit Kyoto bamboo forest at dawn, golden shafts of light filtering through swaying green stalks, rustling leaves and gentle wooden wind chimes.",
  },
  {
    label: "Orbital Sunrise",
    prompt:
      "Cinematic wide shot from low Earth orbit looking over the curved horizon as a brilliant blue-gold sunrise illuminates thin cloud bands and glowing city lights below, subtle deep ambient hum.",
  },
];

const RESOLUTION_OPTIONS = [
  { value: "256x384", label: "256×384 (Fast HD)", h: 256, w: 384 },
  { value: "512x768", label: "512×768 (Cinema)", h: 512, w: 768 },
  { value: "768x512", label: "768×512 (Portrait)", h: 768, w: 512 },
  { value: "512x512", label: "512×512 (Square)", h: 512, w: 512 },
];

const FRAME_OPTIONS = [
  { frames: 17, label: "17 (0.7s)" },
  { frames: 25, label: "25 (1.0s)" },
  { frames: 49, label: "49 (2.0s)" },
  { frames: 97, label: "97 (4.0s)" },
  { frames: 121, label: "121 (5.0s)" },
];

const CTX_OPTIONS = [256, 512, 1024];

interface VideoMeta {
  prompt?: string;
  width?: number;
  height?: number;
  numFrames?: number;
  frameRate?: number;
  seed?: number;
  twoStage?: boolean;
  fastStage2?: boolean;
  textContextLen?: number;
  enableAudio?: boolean;
  generationSecs?: number;
  deviceName?: string;
  metal4Nax?: boolean;
}

function parseVideoMeta(raw?: Record<string, unknown>): VideoMeta {
  if (!raw) return {};
  return {
    prompt: typeof raw.prompt === "string" ? raw.prompt : undefined,
    width: typeof raw.width === "number" ? raw.width : undefined,
    height: typeof raw.height === "number" ? raw.height : undefined,
    numFrames: typeof raw.numFrames === "number" ? raw.numFrames : undefined,
    frameRate: typeof raw.frameRate === "number" ? raw.frameRate : undefined,
    seed: typeof raw.seed === "number" ? raw.seed : undefined,
    twoStage: typeof raw.twoStage === "boolean" ? raw.twoStage : undefined,
    fastStage2: typeof raw.fastStage2 === "boolean" ? raw.fastStage2 : undefined,
    textContextLen: typeof raw.textContextLen === "number" ? raw.textContextLen : undefined,
    enableAudio: typeof raw.enableAudio === "boolean" ? raw.enableAudio : undefined,
    generationSecs: typeof raw.generationSecs === "number" ? raw.generationSecs : undefined,
    deviceName: typeof raw.deviceName === "string" ? raw.deviceName : undefined,
    metal4Nax: typeof raw.metal4Nax === "boolean" ? raw.metal4Nax : undefined,
  };
}

function resolveStagePhase(stageKey: string): 0 | 1 | 2 | 3 {
  const s = stageKey.toLowerCase();
  if (s.includes("done") || s === "completed") return 3;
  if (s.includes("stage_c") || s.includes("decode") || s.includes("mux") || s.includes("vae")) {
    return 2;
  }
  if (s.includes("stage_b") || s.includes("dit") || s.includes("upscale")) return 1;
  return 0;
}

export function VideoPage({ status, models, onModelActivity }: VideoPageProps) {
  const [prompt, setPrompt] = useState(PROMPT_PRESETS[0].prompt);
  const [quality, setQuality] = useState<QualityId>("balanced");
  const [stage1Height, setStage1Height] = useState(256);
  const [stage1Width, setStage1Width] = useState(384);
  const [numFrames, setNumFrames] = useState(49);
  const [frameRate] = useState(24);
  const [seed, setSeed] = useState(10);
  const [textContextLen, setTextContextLen] = useState(256);
  const [twoStage, setTwoStage] = useState(true);
  const [fastStage2, setFastStage2] = useState(true);
  const [enableAudio, setEnableAudio] = useState(true);

  const [job, setJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [selectedEntry, setSelectedEntry] = useState<HistoryEntry | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  const videoModels = useMemo(
    () => models.filter((m) => m.descriptor.capabilities.includes("video")),
    [models],
  );

  const refreshHistory = useCallback(async () => {
    const items = await fetchHistory("video", 40);
    setHistory(items);
    setSelectedEntry((cur) => {
      if (!cur) return items[0] ?? null;
      return items.find((i) => i.id === cur.id) ?? items[0] ?? null;
    });
  }, []);

  useEffect(() => {
    void refreshHistory();
    return () => {
      unsubRef.current?.();
    };
  }, [refreshHistory]);

  const applyQualityPreset = (preset: QualityId) => {
    setQuality(preset);
    if (preset === "draft") {
      setStage1Height(256);
      setStage1Width(384);
      setTwoStage(false);
      setFastStage2(true);
      setTextContextLen(256);
    } else if (preset === "balanced") {
      setStage1Height(256);
      setStage1Width(384);
      setTwoStage(true);
      setFastStage2(true);
      setTextContextLen(256);
    } else {
      setStage1Height(512);
      setStage1Width(768);
      setTwoStage(true);
      setFastStage2(false);
      setTextContextLen(1024);
    }
  };

  const finalWidth = twoStage ? stage1Width * 2 : stage1Width;
  const finalHeight = twoStage ? stage1Height * 2 : stage1Height;
  const durationSecs = (numFrames / frameRate).toFixed(1);

  const isRunning =
    job !== null &&
    (job.state === "queued" || job.state === "loading_model" || job.state === "running");

  const handleGenerate = useCallback(async () => {
    const trimmed = prompt.trim();
    if (!trimmed || isRunning) return;
    setError(null);
    unsubRef.current?.();
    try {
      const resp = await fetch("/v1/videos/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: trimmed,
          quality,
          stage1Width,
          stage1Height,
          numFrames,
          frameRate,
          seed,
          twoStage,
          fastStage2,
          textContextLen,
          enableAudio,
        }),
      });
      if (!resp.ok) {
        const body = (await resp.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error ?? `HTTP ${resp.status}`);
      }
      const created = (await resp.json()) as JobRecord;
      setJob(created);
      onModelActivity();

      unsubRef.current = subscribeJobEvents(
        created.id,
        (updated) => {
          setJob(updated);
          if (isTerminalJobState(updated.state)) {
            onModelActivity();
            if (updated.state === "completed" && updated.artifactId) {
              void fetchArtifactMeta(updated.artifactId).then((entry) => {
                if (entry) setSelectedEntry(entry);
                void refreshHistory();
              });
            } else if (updated.state === "failed") {
              setError(updated.error ?? "Video generation failed");
            }
          }
        },
        (errMsg) => setError(errMsg),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [
    prompt,
    isRunning,
    quality,
    stage1Width,
    stage1Height,
    numFrames,
    frameRate,
    seed,
    twoStage,
    fastStage2,
    textContextLen,
    enableAudio,
    onModelActivity,
    refreshHistory,
  ]);

  const handleCancel = async () => {
    if (!job) return;
    await cancelRuntimeJob(job.id);
    unsubRef.current?.();
    onModelActivity();
  };

  const handleDeleteEntry = async (id: string) => {
    try {
      await deleteArtifact(id);
      await refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleReuseSeed = (entry: HistoryEntry) => {
    const meta = parseVideoMeta(entry.metadata);
    if (meta.prompt) setPrompt(meta.prompt);
    else if (entry.title) setPrompt(entry.title);
    if (typeof meta.seed === "number") setSeed(meta.seed);
    if (typeof meta.numFrames === "number") setNumFrames(meta.numFrames);
    if (typeof meta.enableAudio === "boolean") setEnableAudio(meta.enableAudio);
    if (typeof meta.twoStage === "boolean") setTwoStage(meta.twoStage);
    if (typeof meta.fastStage2 === "boolean") setFastStage2(meta.fastStage2);
    if (typeof meta.textContextLen === "number") setTextContextLen(meta.textContextLen);
  };

  const jobMeta = (job?.metadata ?? {}) as Record<string, unknown>;
  const stageKey = typeof jobMeta.stageKey === "string" ? jobMeta.stageKey : job?.stage ?? "";
  const activePhase = resolveStagePhase(stageKey);
  const progressPct = Math.round((job?.progress ?? 0) * 100);
  const progressMessage =
    typeof jobMeta.message === "string" ? jobMeta.message : job?.stage ?? "Starting…";
  const elapsedSecs =
    typeof jobMeta.elapsedSecs === "number" ? jobMeta.elapsedSecs.toFixed(1) : null;
  const gpuMib =
    typeof jobMeta.gpuAllocatedMib === "number"
      ? (jobMeta.gpuAllocatedMib / 1024).toFixed(2)
      : null;

  const selectedMeta = parseVideoMeta(selectedEntry?.metadata);

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-hidden bg-[#FAF9F5] dark:bg-[#141413]">
      {/* Full-width 3-column Cinema Workbench: Controls | Cinema Stage | Gallery */}
      <div className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden lg:grid-cols-[360px_minmax(0,1fr)_310px]">
        {/* Left Column: Generation Controls */}
        <aside className="flex min-h-0 flex-col overflow-y-auto border-b border-[#E5E2D9] bg-[#F5F3EC]/70 p-4 lg:border-r lg:border-b-0 dark:border-[#2A2A27] dark:bg-[#181816]">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h1 className="font-serif-editorial text-lg font-semibold tracking-tight text-[#141413] dark:text-[#F4F3EE]">
                LTX-2.5 Video Studio
              </h1>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Joint 22B DiT video + synchronized 48 kHz stereo audio
              </p>
            </div>
            <span className="rounded-full border border-[#D97757]/35 bg-[#D97757]/10 px-2 py-0.5 font-mono text-[10px] font-medium text-[#C66545] dark:text-[#E89174]">
              {videoModels[0]?.descriptor.id ?? "ltx-2.5"}
            </span>
          </div>

          {/* Prompt + Presets */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label className="text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
                Prompt
              </label>
              <span className="font-mono text-[10px] text-[#8C8A82]">⌘+Enter to generate</span>
            </div>
            <textarea
              rows={5}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  void handleGenerate();
                }
              }}
              placeholder="Describe camera motion, lighting, subject, and ambient sound..."
              className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-2.5 text-xs leading-relaxed text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
            />
            <div className="flex flex-wrap gap-1.5">
              {PROMPT_PRESETS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => setPrompt(p.prompt)}
                  className="rounded-full border border-[#E5E2D9] bg-white px-2.5 py-1 text-[11px] text-[#57564F] transition hover:border-[#D97757]/60 hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#20201E] dark:text-[#B5B3AB] dark:hover:border-[#D97757]/60 dark:hover:text-[#F4F3EE]"
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          {/* 3-Tier Quality Presets */}
          <div className="mt-4 space-y-1.5">
            <label className="text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
              Quality / Speed Preset
            </label>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  { id: "draft", title: "Draft", sub: "384×256 · 1-Stage" },
                  { id: "balanced", title: "Balanced", sub: "768×512 · 2-Step" },
                  { id: "cinema", title: "Cinema", sub: "1536×1024 · Full" },
                ] as const
              ).map((q) => {
                const active = quality === q.id;
                return (
                  <button
                    key={q.id}
                    type="button"
                    onClick={() => applyQualityPreset(q.id)}
                    className={`rounded-xl border px-2 py-2 text-left transition ${
                      active
                        ? "border-[#D97757] bg-[#D97757]/12 text-[#141413] dark:bg-[#D97757]/20 dark:text-[#F4F3EE]"
                        : "border-[#E5E2D9] bg-white text-[#57564F] hover:border-[#D97757]/40 dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#B5B3AB]"
                    }`}
                  >
                    <div className="text-xs font-semibold">{q.title}</div>
                    <div className="mt-0.5 text-[10px] opacity-75">{q.sub}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Expert Parameters Grid */}
          <div className="mt-4 grid grid-cols-2 gap-2.5">
            <label className="space-y-1">
              <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                Stage-1 Resolution
              </span>
              <select
                value={`${stage1Height}x${stage1Width}`}
                onChange={(e) => {
                  const found = RESOLUTION_OPTIONS.find((r) => r.value === e.target.value);
                  if (found) {
                    setStage1Height(found.h);
                    setStage1Width(found.w);
                  }
                }}
                className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              >
                {RESOLUTION_OPTIONS.map((r) => (
                  <option key={r.value} value={r.value}>
                    {r.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1">
              <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                Frames @ 24 fps
              </span>
              <select
                value={numFrames}
                onChange={(e) => setNumFrames(Number(e.target.value))}
                className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              >
                {FRAME_OPTIONS.map((f) => (
                  <option key={f.frames} value={f.frames}>
                    {f.label}
                  </option>
                ))}
              </select>
            </label>

            <div className="space-y-1">
              <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                Seed
              </span>
              <div className="flex gap-1">
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
                  className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                />
                <button
                  type="button"
                  title="Randomize seed"
                  onClick={() => setSeed(Math.floor(Math.random() * 1_000_000))}
                  className="inline-flex items-center justify-center rounded-lg border border-[#E5E2D9] bg-white px-2 text-[#57564F] transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#B5B3AB]"
                >
                  <Dices className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <label className="space-y-1">
              <span className="block text-[11px] font-medium text-[#57564F] dark:text-[#B5B3AB]">
                Text Context
              </span>
              <select
                value={textContextLen}
                onChange={(e) => setTextContextLen(Number(e.target.value))}
                className="w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              >
                {CTX_OPTIONS.map((c) => (
                  <option key={c} value={c}>
                    {c} tokens
                  </option>
                ))}
              </select>
            </label>
          </div>

          {/* Live Final Output Summary Pill */}
          <div className="mt-3 flex items-center justify-between rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 text-[11px] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
            <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">Final Output</span>
            <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
              {finalWidth}×{finalHeight} · {numFrames}f ({durationSecs}s) ·{" "}
              {twoStage ? (fastStage2 ? "2-step S2" : "3-step S2") : "1-stage"} · ctx{" "}
              {textContextLen}
            </span>
          </div>

          {/* 3 Toggle Cards */}
          <div className="mt-3 space-y-2">
            <label className="flex cursor-pointer items-start justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div>
                <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                  Two-Stage ×2 Spatial Upscale
                </div>
                <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Upscale Stage-1 latents ×2 and refine high-frequency detail
                </div>
              </div>
              <input
                type="checkbox"
                checked={twoStage}
                onChange={(e) => setTwoStage(e.target.checked)}
                className="mt-0.5 accent-[#D97757]"
              />
            </label>

            <label
              className={`flex items-start justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 dark:border-[#2E2E2B] dark:bg-[#1C1C1A] ${
                twoStage ? "cursor-pointer" : "opacity-50"
              }`}
            >
              <div>
                <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                  Fast 2-Step Stage-2 Refinement
                </div>
                <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Distilled 2-step sigma schedule (~33% faster Stage-2)
                </div>
              </div>
              <input
                type="checkbox"
                disabled={!twoStage}
                checked={fastStage2}
                onChange={(e) => setFastStage2(e.target.checked)}
                className="mt-0.5 accent-[#D97757]"
              />
            </label>

            <label className="flex cursor-pointer items-start justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white px-3 py-2 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div>
                <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                  Synchronized 48 kHz Stereo Audio
                </div>
                <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Joint audio-video DiT generation muxed directly into MP4
                </div>
              </div>
              <input
                type="checkbox"
                checked={enableAudio}
                onChange={(e) => setEnableAudio(e.target.checked)}
                className="mt-0.5 accent-[#D97757]"
              />
            </label>
          </div>

          {error && (
            <div className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-300">
              {error}
            </div>
          )}

          {/* Action Button */}
          <div className="mt-4 flex gap-2">
            <button
              type="button"
              disabled={isRunning || !prompt.trim()}
              onClick={() => void handleGenerate()}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#C66545] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isRunning ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {isRunning ? "Generating…" : "Generate Video"}
            </button>
            {isRunning && (
              <button
                type="button"
                onClick={() => void handleCancel()}
                className="inline-flex items-center gap-1 rounded-xl border border-red-500/40 bg-red-500/10 px-3 py-2.5 text-xs font-semibold text-red-600 transition hover:bg-red-500/20 dark:text-red-300"
              >
                <XCircle className="h-4 w-4" />
                Cancel
              </button>
            )}
          </div>
        </aside>

        {/* Center Column: Cinema Stage */}
        <section className="relative flex min-h-[380px] min-w-0 flex-col bg-[#0B0D12] text-zinc-100">
          <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden p-4">
            {selectedEntry ? (
              <video
                key={selectedEntry.id}
                src={selectedEntry.url}
                controls
                autoPlay
                loop
                playsInline
                className="max-h-full max-w-full rounded-xl bg-black shadow-2xl"
              />
            ) : (
              <div className="flex flex-col items-center justify-center text-center text-zinc-500">
                <Film className="mb-3 h-12 w-12 opacity-30" />
                <div className="font-serif-editorial text-lg text-zinc-300">
                  LTX-2.5 Cinema Stage
                </div>
                <p className="mt-1 max-w-md text-xs text-zinc-500">
                  Choose a scene preset or describe your shot on the left, then press{" "}
                  <span className="font-mono text-zinc-300">⌘+Enter</span> to render native
                  joint audio-video MP4 on {status?.deviceName ?? "local GPU"}.
                </p>
              </div>
            )}

            {/* Frosted 3-Stage Pipeline Progress Overlay */}
            {isRunning && (
              <div className="absolute inset-x-6 bottom-6 mx-auto max-w-2xl rounded-2xl border border-white/15 bg-zinc-950/85 p-4 shadow-2xl backdrop-blur-md">
                <div className="mb-3 grid grid-cols-3 gap-2 text-[11px]">
                  {[
                    { idx: 0, label: "Stage A · Gemma 4 12B" },
                    { idx: 1, label: "Stage B · 22B DiT" },
                    { idx: 2, label: "Stage C · VAE & MP4" },
                  ].map((st) => {
                    const done = activePhase > st.idx;
                    const active = activePhase === st.idx;
                    return (
                      <div
                        key={st.label}
                        className={`rounded-lg border px-2.5 py-1.5 text-center font-medium transition ${
                          done
                            ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                            : active
                              ? "border-[#D97757]/60 bg-[#D97757]/20 text-[#F4B49E]"
                              : "border-white/10 bg-white/5 text-zinc-500"
                        }`}
                      >
                        {st.label}
                      </div>
                    );
                  })}
                </div>

                <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
                  <div
                    className="shimmer-bar h-full rounded-full transition-all duration-300"
                    style={{ width: `${Math.max(4, progressPct)}%` }}
                  />
                </div>

                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="truncate text-zinc-200">{progressMessage}</span>
                  <span className="font-mono text-[11px] text-zinc-400">
                    {progressPct}%
                    {elapsedSecs ? ` · ${elapsedSecs}s` : ""}
                    {gpuMib ? ` · GPU ${gpuMib} GiB` : ""}
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Bottom Video Meta Bar */}
          {selectedEntry && (
            <div className="shrink-0 border-t border-white/10 bg-zinc-950/95 px-4 py-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 flex-1 space-y-1.5">
                  <p className="line-clamp-2 text-xs leading-relaxed text-zinc-200">
                    {selectedMeta.prompt ?? selectedEntry.title}
                  </p>
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-zinc-400">
                    {selectedMeta.width && selectedMeta.height && (
                      <span className="rounded bg-white/8 px-2 py-0.5 text-zinc-200">
                        {selectedMeta.width}×{selectedMeta.height}
                      </span>
                    )}
                    {selectedMeta.numFrames && (
                      <span className="rounded bg-white/8 px-2 py-0.5">
                        {selectedMeta.numFrames}f @ {selectedMeta.frameRate ?? 24}fps
                      </span>
                    )}
                    {selectedMeta.seed !== undefined && (
                      <span className="rounded bg-white/8 px-2 py-0.5">
                        seed {selectedMeta.seed}
                      </span>
                    )}
                    {selectedMeta.generationSecs !== undefined && (
                      <span className="rounded bg-white/8 px-2 py-0.5">
                        {selectedMeta.generationSecs.toFixed(1)}s
                      </span>
                    )}
                    <span className="inline-flex items-center gap-1 rounded bg-white/8 px-2 py-0.5">
                      {selectedMeta.enableAudio !== false ? (
                        <>
                          <Volume2 className="h-3 w-3 text-emerald-400" />
                          48kHz Stereo
                        </>
                      ) : (
                        <>
                          <VolumeX className="h-3 w-3 text-zinc-500" />
                          Silent
                        </>
                      )}
                    </span>
                    {selectedMeta.metal4Nax && (
                      <span className="rounded bg-[#D97757]/20 px-2 py-0.5 text-[#F4B49E]">
                        Metal 4 NAX
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleReuseSeed(selectedEntry)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-white/10"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Reuse Seed
                  </button>
                  <a
                    href={selectedEntry.url}
                    download={`ltx-${selectedEntry.id.slice(0, 8)}.mp4`}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#C66545]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download MP4
                  </a>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Right Column: Gallery History */}
        <aside className="flex min-h-0 flex-col overflow-hidden border-t border-[#E5E2D9] bg-[#F5F3EC]/70 lg:border-t-0 lg:border-l dark:border-[#2A2A27] dark:bg-[#181816]">
          <div className="flex items-center justify-between border-b border-[#E5E2D9] px-3.5 py-2.5 dark:border-[#2A2A27]">
            <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Gallery ({history.length})
            </span>
            <button
              type="button"
              onClick={() => void refreshHistory()}
              className="rounded-lg p-1 text-[#6B6A64] transition hover:bg-black/5 dark:hover:bg-white/10"
              title="Refresh gallery"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex-1 space-y-2 overflow-y-auto p-3">
            {history.length === 0 ? (
              <div className="rounded-xl border border-dashed border-[#DFDCD2] p-5 text-center text-xs text-[#8C8A82] dark:border-[#2E2E2B]">
                Generated videos will appear here.
              </div>
            ) : (
              history.map((item) => {
                const meta = parseVideoMeta(item.metadata);
                const active = selectedEntry?.id === item.id;
                return (
                  <div
                    key={item.id}
                    className={`group rounded-xl border p-2.5 transition ${
                      active
                        ? "border-[#D97757] bg-[#D97757]/10 dark:bg-[#D97757]/15"
                        : "border-[#E5E2D9] bg-white hover:border-[#D97757]/40 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => setSelectedEntry(item)}
                        className="flex min-w-0 flex-1 flex-col text-left"
                      >
                        <div className="flex items-center gap-1.5 font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                          <Play className="h-2.5 w-2.5 text-[#D97757]" />
                          <span>
                            {meta.width && meta.height
                              ? `${meta.width}×${meta.height}`
                              : "MP4"}
                          </span>
                          {meta.numFrames && <span>· {meta.numFrames}f</span>}
                          {meta.generationSecs && (
                            <span>· {meta.generationSecs.toFixed(1)}s</span>
                          )}
                        </div>
                        <p className="mt-1 line-clamp-2 text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                          {meta.prompt ?? item.title}
                        </p>
                        <div className="mt-1.5 flex items-center gap-2 font-mono text-[10px] text-[#8C8A82]">
                          {meta.seed !== undefined && <span>seed {meta.seed}</span>}
                          <span>{meta.enableAudio !== false ? "AV" : "Video"}</span>
                          <span>{formatTimeAgo(item.createdAtUnixS)}</span>
                        </div>
                      </button>

                      <button
                        type="button"
                        title="Delete video"
                        onClick={() => void handleDeleteEntry(item.id)}
                        className="rounded p-1 text-[#8C8A82] opacity-0 transition hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
