import {
  AudioLines,
  Cpu,
  Film,
  MessageSquare,
  Mic,
  Music,
  Power,
  Shapes,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { App as ChatPage } from "./App";
import { MusicPage } from "./pages/MusicPage";
import { RuntimePage } from "./pages/RuntimePage";
import { SpeechPage } from "./pages/SpeechPage";
import { TranscribePage } from "./pages/TranscribePage";
import { VideoPage } from "./pages/VideoPage";
import {
  fetchJobs,
  fetchRuntimeModels,
  fetchRuntimeStatus,
  formatBytes,
  type JobRecord,
  type ModelSnapshot,
  type RuntimeStatus,
  unloadRuntimeModel,
} from "./runtimeApi";

type StudioTab = "chat" | "tts" | "asr" | "music" | "video" | "svg" | "runtime";

interface NavItem {
  id: StudioTab;
  label: string;
  icon: typeof MessageSquare;
  phase?: string;
}

const NAV_ITEMS: NavItem[] = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "tts", label: "Speech", icon: AudioLines },
  { id: "asr", label: "Transcribe", icon: Mic },
  { id: "music", label: "Music", icon: Music },
  { id: "video", label: "Video", icon: Film },
  { id: "svg", label: "SVG", icon: Shapes, phase: "P4" },
  { id: "runtime", label: "Runtime", icon: Cpu },
];

export function StudioShell() {
  const [tab, setTab] = useState<StudioTab>("chat");
  const [status, setStatus] = useState<RuntimeStatus | null>(null);
  const [models, setModels] = useState<ModelSnapshot[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);

  const refresh = useCallback(async () => {
    const [st, ms, js] = await Promise.all([
      fetchRuntimeStatus(),
      fetchRuntimeModels(),
      fetchJobs(),
    ]);
    setStatus(st);
    setModels(ms);
    setJobs(js);
  }, []);

  useEffect(() => {
    void refresh();
    let es: EventSource | null = null;
    try {
      es = new EventSource("/v1/runtime/events");
      es.addEventListener("snapshot", () => {
        void refresh();
      });
      es.addEventListener("runtime", () => {
        void refresh();
      });
    } catch {
      // Runtime SSE unavailable when served by legacy standalone server.
    }
    return () => {
      es?.close();
    };
  }, [refresh]);

  const loadedModels = models.filter((m) => m.state === "ready");
  const activeItem = NAV_ITEMS.find((item) => item.id === tab);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-zinc-950 text-zinc-100">
      {/* Shared capability rail */}
      <aside className="flex w-16 flex-col items-center border-r border-zinc-800/80 bg-zinc-950 py-3 gap-1.5 shrink-0">
        <div
          className="mb-2 flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-600/20 border border-emerald-500/40 text-xs font-bold text-emerald-300"
          title="Tensa Studio"
        >
          T
        </div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              title={item.phase ? `${item.label} (${item.phase})` : item.label}
              className={`flex h-11 w-11 flex-col items-center justify-center rounded-xl transition ${
                active
                  ? "bg-zinc-800 text-zinc-50"
                  : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
              }`}
            >
              <Icon className="h-4 w-4" />
              <span className="mt-0.5 text-[9px] leading-none">{item.label}</span>
            </button>
          );
        })}
      </aside>

      {/* Main viewport + live runtime resource header */}
      <div className="flex min-w-0 flex-1 flex-col">
        {status && (
          <header className="flex h-10 shrink-0 items-center justify-between border-b border-zinc-800/80 bg-zinc-950/95 px-4 text-xs">
            <div className="flex items-center gap-3 text-zinc-300">
              <span className="font-medium text-zinc-100">{status.deviceName}</span>
              <span className="text-zinc-400">
                {formatBytes(status.deviceAllocatedBytes)} /{" "}
                {formatBytes(status.memoryBudgetBytes)}
              </span>
            </div>
            <div className="flex items-center gap-2 overflow-x-auto">
              {loadedModels.length === 0 ? (
                <span className="text-zinc-500">No models resident</span>
              ) : (
                loadedModels.map((m) => (
                  <span
                    key={m.descriptor.id}
                    className="inline-flex items-center gap-1.5 rounded-full border border-emerald-800/60 bg-emerald-950/60 px-2.5 py-0.5 text-[11px] text-emerald-200"
                  >
                    <span>{m.descriptor.id}</span>
                    <button
                      type="button"
                      title={`Unload ${m.descriptor.id}`}
                      onClick={() => {
                        void unloadRuntimeModel(m.descriptor.id, false).then(refresh);
                      }}
                      className="text-emerald-300 hover:text-white"
                    >
                      <Power className="h-3 w-3" />
                    </button>
                  </span>
                ))
              )}
            </div>
          </header>
        )}

        <main className="min-h-0 flex-1">
          {tab === "chat" ? (
            <ChatPage />
          ) : tab === "tts" ? (
            <SpeechPage onModelActivity={() => void refresh()} />
          ) : tab === "asr" ? (
            <TranscribePage onModelActivity={() => void refresh()} />
          ) : tab === "music" ? (
            <MusicPage onModelActivity={() => void refresh()} />
          ) : tab === "video" ? (
            <VideoPage onModelActivity={() => void refresh()} />
          ) : tab === "runtime" ? (
            <RuntimePage status={status} models={models} jobs={jobs} onRefresh={() => void refresh()} />
          ) : (
            <div className="flex h-full items-center justify-center p-8 text-center">
              <div className="max-w-md space-y-2 rounded-xl border border-zinc-800 bg-zinc-900/50 p-6">
                <h2 className="text-base font-semibold text-zinc-100">
                  {activeItem?.label} Studio
                </h2>
                <p className="text-sm text-zinc-400">
                  This capability page is wired into the unified Tensa Studio shell and will mount
                  its models as soon as Phase {activeItem?.phase} migrates the corresponding engine
                  into `models/` (see `clade:RFC-109`).
                </p>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
