import {
  ArrowUp,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  GitFork,
  MessageSquare,
  Moon,
  PanelLeft,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Sun,
  Trash2,
  Wrench,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchHealth,
  fetchModels,
  fetchStateCount,
  forkState,
  streamInference,
} from "./api";
import { MarkdownView } from "./components/MarkdownView";
import { SettingsDrawer } from "./components/SettingsDrawer";
import {
  DEFAULT_SETTINGS,
  type ApiMode,
  type ChatItem,
  type ChatSettings,
  type Conversation,
  type EngineHealth,
  type ModelAliasInfo,
} from "./types";

const STORAGE_KEY_CONVS = "qwen4_rs_conversations_v1";
const STORAGE_KEY_SETTINGS = "qwen4_rs_settings_v1";
const STORAGE_KEY_THEME = "qwen4_rs_theme_v1";

const STARTER_PROMPTS = [
  {
    label: "Rust Code",
    prompt:
      "Write a lock-free SPSC ring buffer in safe Rust with clear doc comments and a unit test.",
  },
  {
    label: "Deep Reasoning",
    prompt:
      "A snail climbs 3m up a 10m well each day and slides down 2m each night. On which day does it reach the top? Explain step by step.",
  },
  {
    label: "Performance Design",
    prompt:
      "Compare DeltaNet linear attention vs sparse QSA attention for 128K context inference on Apple Silicon unified memory.",
  },
  {
    label: "Quick Summary",
    prompt:
      "Summarize the key differences between OpenAI Chat Completions API and the newer Responses API in a concise Markdown table.",
  },
];

function makeId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function createEmptyConversation(
  model: string,
  apiMode: ApiMode,
): Conversation {
  return {
    id: makeId("conv"),
    title: "New chat",
    model,
    apiMode,
    messages: [],
    updatedAt: Date.now(),
  };
}

function ThinkingBlock({
  reasoning,
  isStreaming,
  durationMs,
}: {
  reasoning: string;
  isStreaming: boolean;
  durationMs?: number;
}) {
  const [expanded, setExpanded] = useState(isStreaming);
  useEffect(() => {
    if (isStreaming) setExpanded(true);
  }, [isStreaming]);

  const secs =
    durationMs !== undefined ? `${(durationMs / 1000).toFixed(1)}s` : undefined;

  return (
    <div className="mb-3 rounded-xl border border-black/10 bg-black/[0.025] dark:border-white/10 dark:bg-white/[0.03]">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-neutral-500 transition hover:text-neutral-800 dark:text-neutral-400 dark:hover:text-neutral-200"
      >
        <Brain className="h-3.5 w-3.5 shrink-0" />
        <span>
          {isStreaming
            ? "Thinking..."
            : secs
              ? `Thought for ${secs}`
              : "Reasoning trace"}
        </span>
        {expanded ? (
          <ChevronDown className="ml-auto h-3.5 w-3.5" />
        ) : (
          <ChevronRight className="ml-auto h-3.5 w-3.5" />
        )}
      </button>
      {expanded && (
        <div className="max-h-72 overflow-y-auto border-t border-black/5 px-3.5 py-2.5 whitespace-pre-wrap text-xs leading-relaxed text-neutral-600 dark:border-white/5 dark:text-neutral-400">
          {reasoning}
        </div>
      )}
    </div>
  );
}

export function App() {
  const [dark, setDark] = useState<boolean>(() => {
    const saved = localStorage.getItem(STORAGE_KEY_THEME);
    return saved ? saved === "dark" : true;
  });
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [health, setHealth] = useState<EngineHealth | null>(null);
  const [models, setModels] = useState<ModelAliasInfo[]>([
    { id: "qwen4-instant", description: "Low-latency non-thinking alias" },
    { id: "qwen4-reasoner", description: "High-effort reasoning alias" },
    { id: "qwen4-35b-a3b", description: "Balanced Qwen4-35B-A3B alias" },
  ]);
  const [stateCount, setStateCount] = useState(0);

  const [settings, setSettings] = useState<ChatSettings>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_SETTINGS);
      if (raw) {
        return { ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as Partial<ChatSettings>), apiKey: "" };
      }
    } catch {
      // ignore
    }
    return DEFAULT_SETTINGS;
  });

  const [conversations, setConversations] = useState<Conversation[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_CONVS);
      if (raw) {
        const parsed = JSON.parse(raw) as Conversation[];
        if (Array.isArray(parsed) && parsed.length > 0) {
          // Ephemeral GPU state IDs do not survive server restarts; clear on hydration.
          return parsed.map((c) => ({
            ...c,
            activeStateId: undefined,
            stateEncodedMessageCount: undefined,
          }));
        }
      }
    } catch {
      // ignore
    }
    return [createEmptyConversation("qwen4-instant", "chat")];
  });
  const [activeId, setActiveId] = useState<string>(
    () => conversations[0]?.id ?? "",
  );
  const [input, setInput] = useState("");
  const [streamingMsgId, setStreamingMsgId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeConv =
    conversations.find((c) => c.id === activeId) ?? conversations[0];

  // Cancel any in-flight GPU generation when unmounting
  useEffect(() => () => abortRef.current?.abort(), []);

  // Apply dark class to <html>
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem(STORAGE_KEY_THEME, dark ? "dark" : "light");
    } catch {
      // ignore restricted storage
    }
  }, [dark]);

  // Persist conversations & non-secret settings (excluding ephemeral GPU state handles)
  useEffect(() => {
    try {
      const serializable = conversations.slice(0, 40).map((c) => ({
        ...c,
        activeStateId: undefined,
        stateEncodedMessageCount: undefined,
      }));
      localStorage.setItem(STORAGE_KEY_CONVS, JSON.stringify(serializable));
    } catch {
      // quota exceeded or restricted storage
    }
  }, [conversations]);

  useEffect(() => {
    try {
      const { apiKey: _secret, ...persistable } = settings;
      void _secret;
      localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(persistable));
    } catch {
      // ignore restricted storage
    }
  }, [settings]);

  // Poll /health, /v1/models, /v1/state
  const refreshServerInfo = useCallback(async () => {
    const h = await fetchHealth();
    setHealth(h);
    try {
      const list = await fetchModels(settings.apiKey);
      if (list.length > 0) setModels(list);
    } catch {
      // keep fallback list if auth key not yet entered
    }
    setStateCount(await fetchStateCount(settings.apiKey));
  }, [settings.apiKey]);

  useEffect(() => {
    void refreshServerInfo();
    const timer = setInterval(() => void refreshServerInfo(), 10000);
    return () => clearInterval(timer);
  }, [refreshServerInfo]);

  // Keep view pinned to bottom while streaming if user hasn't scrolled away
  const lastMsg = activeConv?.messages[activeConv.messages.length - 1];
  const streamTick = lastMsg
    ? lastMsg.content.length + (lastMsg.reasoning?.length ?? 0)
    : 0;
  useEffect(() => {
    const scroller = scrollContainerRef.current;
    if (!scroller) return;
    const distFromBottom =
      scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
    if (distFromBottom < 180) {
      bottomRef.current?.scrollIntoView({
        behavior: streamingMsgId ? "auto" : "smooth",
      });
    }
  }, [activeConv?.messages.length, streamingMsgId, streamTick]);

  // Auto-size textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [input]);

  const mutateConv = useCallback(
    (convId: string, updater: (c: Conversation) => Conversation) => {
      setConversations((prev) =>
        prev.map((c) => (c.id === convId ? updater(c) : c)),
      );
    },
    [],
  );

  const handleNewChat = () => {
    if (streamingMsgId) return;
    const conv = createEmptyConversation(
      activeConv?.model ?? "qwen4-instant",
      activeConv?.apiMode ?? "chat",
    );
    setConversations((prev) => [conv, ...prev]);
    setActiveId(conv.id);
    setInput("");
    textareaRef.current?.focus();
  };

  const handleDeleteConv = (id: string) => {
    const currentActiveId = activeConv?.id;
    if (streamingMsgId && id === currentActiveId) {
      abortRef.current?.abort();
    }
    setConversations((prev) => {
      const remaining = prev.filter((c) => c.id !== id);
      if (remaining.length === 0) {
        const fresh = createEmptyConversation("qwen4-instant", "chat");
        setActiveId(fresh.id);
        return [fresh];
      }
      if (id === currentActiveId) {
        setActiveId(remaining[0].id);
      }
      return remaining;
    });
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const runCompletion = async (
    conv: Conversation,
    historyWithUser: ChatItem[],
  ) => {
    const assistantId = makeId("msg");
    const placeholder: ChatItem = {
      id: assistantId,
      role: "assistant",
      content: "",
      reasoning: "",
      createdAt: Date.now(),
    };

    const nextTitle =
      conv.messages.length === 0
        ? (historyWithUser[0]?.content.slice(0, 42) || "New chat")
        : conv.title;

    mutateConv(conv.id, (c) => ({
      ...c,
      title: nextTitle,
      messages: [...historyWithUser, placeholder],
      updatedAt: Date.now(),
    }));

    const controller = new AbortController();
    abortRef.current = controller;
    setStreamingMsgId(assistantId);

    try {
      await streamInference({
        apiMode: conv.apiMode,
        model: conv.model,
        history: historyWithUser,
        settings,
        baseStateId: conv.activeStateId,
        stateEncodedMessageCount: conv.stateEncodedMessageCount,
        signal: controller.signal,
        callbacks: {
          onContentDelta: (chunk) => {
            mutateConv(conv.id, (c) => ({
              ...c,
              messages: c.messages.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + chunk } : m,
              ),
            }));
          },
          onReasoningDelta: (chunk) => {
            mutateConv(conv.id, (c) => ({
              ...c,
              messages: c.messages.map((m) =>
                m.id === assistantId
                  ? { ...m, reasoning: (m.reasoning ?? "") + chunk }
                  : m,
              ),
            }));
          },
          onToolCall: (tc) => {
            mutateConv(conv.id, (c) => ({
              ...c,
              messages: c.messages.map((m) =>
                m.id === assistantId
                  ? { ...m, toolCalls: [...(m.toolCalls ?? []), tc] }
                  : m,
              ),
            }));
          },
          onDone: (stats) => {
            mutateConv(conv.id, (c) => {
              const updatedMsgs = c.messages.map((m) =>
                m.id === assistantId ? { ...m, stats } : m,
              );
              const newHandle =
                conv.apiMode === "responses"
                  ? (stats.stateId ?? stats.responseId)
                  : stats.stateId;
              return {
                ...c,
                messages: updatedMsgs,
                activeStateId: newHandle ?? c.activeStateId,
                stateEncodedMessageCount: newHandle
                  ? updatedMsgs.length
                  : c.stateEncodedMessageCount,
                updatedAt: Date.now(),
              };
            });
          },
        },
      });
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        // Remove empty pre-token placeholder so follow-up turns stay clean
        mutateConv(conv.id, (c) => ({
          ...c,
          messages: c.messages.filter(
            (m) =>
              m.id !== assistantId ||
              m.content.length > 0 ||
              (m.reasoning?.length ?? 0) > 0,
          ),
        }));
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        const staleState = msg.includes("not found") && Boolean(conv.activeStateId);
        mutateConv(conv.id, (c) => ({
          ...c,
          activeStateId: staleState ? undefined : c.activeStateId,
          stateEncodedMessageCount: staleState
            ? undefined
            : c.stateEncodedMessageCount,
          messages: c.messages.map((m) =>
            m.id === assistantId ? { ...m, error: msg } : m,
          ),
        }));
      }
    } finally {
      abortRef.current = null;
      setStreamingMsgId(null);
      void fetchStateCount(settings.apiKey).then(setStateCount);
    }
  };

  const handleSend = async (overrideText?: string) => {
    const text = (overrideText ?? input).trim();
    if (!text || !activeConv || streamingMsgId) return;
    setInput("");
    const userMsg: ChatItem = {
      id: makeId("usr"),
      role: "user",
      content: text,
      createdAt: Date.now(),
    };
    const nextHistory = [...activeConv.messages, userMsg];
    await runCompletion(activeConv, nextHistory);
  };

  const handleRegenerate = async () => {
    if (!activeConv || streamingMsgId || activeConv.messages.length === 0) {
      return;
    }
    const msgs = [...activeConv.messages];
    if (msgs[msgs.length - 1]?.role === "assistant") {
      msgs.pop();
    }
    if (msgs.length === 0) return;
    // Clear state handle on regenerate so we cleanly re-evaluate from history
    const resetConv: Conversation = {
      ...activeConv,
      activeStateId: undefined,
      stateEncodedMessageCount: undefined,
    };
    mutateConv(activeConv.id, () => resetConv);
    await runCompletion(resetConv, msgs);
  };

  const handleForkBranch = async (msgIndex: number, stateId: string) => {
    if (!activeConv || streamingMsgId) return;
    try {
      const forkedId = await forkState(stateId, settings.apiKey);
      const sliced = activeConv.messages.slice(0, msgIndex + 1);
      const branched: Conversation = {
        id: makeId("conv"),
        title: `Fork: ${activeConv.title.slice(0, 32)}`,
        model: activeConv.model,
        apiMode: activeConv.apiMode,
        messages: sliced,
        activeStateId: forkedId,
        stateEncodedMessageCount: sliced.length,
        updatedAt: Date.now(),
      };
      setConversations((prev) => [branched, ...prev]);
      setActiveId(branched.id);
      void fetchStateCount(settings.apiKey).then(setStateCount);
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    }
  };

  const copyMessage = (id: string, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const isGenerating = streamingMsgId !== null;
  const online = health?.status === "ok";

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-white text-neutral-900 dark:bg-[#212121] dark:text-[#ececec]">
      {/* Left Sidebar */}
      {sidebarOpen && (
        <aside className="flex h-full w-64 shrink-0 flex-col border-r border-black/10 bg-[#f9f9f9] dark:border-white/10 dark:bg-[#171717]">
          <div className="flex items-center justify-between px-3 py-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              title="Hide sidebar"
              className="rounded-lg p-2 text-neutral-500 transition hover:bg-black/5 hover:text-neutral-900 dark:hover:bg-white/10 dark:hover:text-white"
            >
              <PanelLeft className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={handleNewChat}
              disabled={isGenerating}
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition hover:bg-black/5 disabled:opacity-40 dark:hover:bg-white/10"
            >
              <Plus className="h-4 w-4" />
              <span>New chat</span>
            </button>
          </div>

          <div className="flex-1 space-y-0.5 overflow-y-auto px-2 py-1">
            {conversations.map((c) => {
              const selected = c.id === activeConv?.id;
              return (
                <div
                  key={c.id}
                  onClick={() => !isGenerating && setActiveId(c.id)}
                  className={`group flex cursor-pointer items-center gap-2 rounded-lg px-2.5 py-2 text-xs transition ${
                    selected
                      ? "bg-black/10 font-medium dark:bg-white/10"
                      : "text-neutral-600 hover:bg-black/5 dark:text-neutral-300 dark:hover:bg-white/5"
                  }`}
                >
                  <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-60" />
                  <span className="flex-1 truncate">{c.title}</span>
                  {c.activeStateId && (
                    <GitFork
                      className="h-3 w-3 shrink-0 text-emerald-500"
                      aria-label="Pinned hybrid GPU state"
                    />
                  )}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDeleteConv(c.id);
                    }}
                    title="Delete chat"
                    className="rounded p-0.5 opacity-0 transition hover:bg-black/10 group-hover:opacity-100 dark:hover:bg-white/15"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
          </div>

          {/* Engine Hardware & Health Footer */}
          <div className="border-t border-black/10 p-3 text-[11px] dark:border-white/10">
            <div className="flex items-center gap-2 font-medium">
              <span
                className={`h-2 w-2 rounded-full ${
                  online ? "bg-emerald-500" : "bg-red-500"
                }`}
              />
              <span className="truncate">
                {online
                  ? (health?.engine?.chipBrand ?? "qwen4-rs")
                  : "Server offline"}
              </span>
            </div>
            {online && health?.engine && (
              <div className="mt-1.5 flex flex-wrap gap-1 text-[10px] text-neutral-500 dark:text-neutral-400">
                <span className="rounded bg-black/5 px-1.5 py-0.5 dark:bg-white/10">
                  {health.engine.naxVerified ? "NAX" : "Metal"}
                </span>
                {health.engine.mtpAvailable && (
                  <span className="rounded bg-black/5 px-1.5 py-0.5 dark:bg-white/10">
                    MTP K={health.engine.mtpDraftDepth}
                  </span>
                )}
                <span className="rounded bg-black/5 px-1.5 py-0.5 dark:bg-white/10">
                  {stateCount} states
                </span>
              </div>
            )}
          </div>
        </aside>
      )}

      {/* Center Chat Workspace */}
      <main className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="flex h-13 shrink-0 items-center justify-between border-b border-black/5 px-3 dark:border-white/5">
          <div className="flex items-center gap-2">
            {!sidebarOpen && (
              <>
                <button
                  type="button"
                  onClick={() => setSidebarOpen(true)}
                  title="Show sidebar"
                  className="rounded-lg p-2 text-neutral-500 transition hover:bg-black/5 dark:hover:bg-white/10"
                >
                  <PanelLeft className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={handleNewChat}
                  disabled={isGenerating}
                  title="New chat"
                  className="rounded-lg p-2 text-neutral-500 transition hover:bg-black/5 disabled:opacity-40 dark:hover:bg-white/10"
                >
                  <Plus className="h-4 w-4" />
                </button>
              </>
            )}

            {/* Model Alias Selector */}
            <div className="relative">
              <select
                value={activeConv?.model ?? "qwen4-instant"}
                disabled={isGenerating}
                onChange={(e) =>
                  activeConv &&
                  mutateConv(activeConv.id, (c) => ({
                    ...c,
                    model: e.target.value,
                  }))
                }
                className="cursor-pointer appearance-none rounded-xl bg-transparent py-1.5 pr-8 pl-2.5 text-sm font-semibold outline-none transition hover:bg-black/5 dark:hover:bg-white/10"
              >
                {models.map((m) => (
                  <option
                    key={m.id}
                    value={m.id}
                    className="bg-white text-neutral-900 dark:bg-[#212121] dark:text-white"
                  >
                    {m.id}
                  </option>
                ))}
              </select>
              <ChevronDown className="pointer-events-none absolute top-1/2 right-2 h-3.5 w-3.5 -translate-y-1/2 opacity-60" />
            </div>

            {/* API Endpoint Switcher */}
            <div className="hidden items-center rounded-lg bg-black/5 p-0.5 text-[11px] sm:flex dark:bg-white/5">
              {(["chat", "responses"] as ApiMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  disabled={isGenerating}
                  onClick={() =>
                    activeConv &&
                    mutateConv(activeConv.id, (c) => ({
                      ...c,
                      apiMode: mode,
                      activeStateId: undefined,
                      stateEncodedMessageCount: undefined,
                    }))
                  }
                  className={`rounded-md px-2 py-1 font-medium transition ${
                    activeConv?.apiMode === mode
                      ? "bg-white text-neutral-900 shadow-xs dark:bg-[#2f2f2f] dark:text-white"
                      : "text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-white"
                  }`}
                >
                  {mode === "chat" ? "/chat/completions" : "/responses"}
                </button>
              ))}
            </div>

            {activeConv?.activeStateId && (
              <button
                type="button"
                disabled={isGenerating}
                title="Click to unpin GPU state and send full conversation history"
                onClick={() =>
                  mutateConv(activeConv.id, (c) => ({
                    ...c,
                    activeStateId: undefined,
                    stateEncodedMessageCount: undefined,
                  }))
                }
                className="hidden items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-600 transition hover:bg-emerald-500/25 md:inline-flex dark:text-emerald-400"
              >
                <GitFork className="h-3 w-3" />
                <span>State pinned ×</span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              title="Toggle light/dark theme"
              className="rounded-lg p-2 text-neutral-500 transition hover:bg-black/5 hover:text-neutral-900 dark:hover:bg-white/10 dark:hover:text-white"
            >
              {dark ? (
                <Sun className="h-4 w-4" />
              ) : (
                <Moon className="h-4 w-4" />
              )}
            </button>
            <button
              type="button"
              onClick={() => setSettingsOpen((o) => !o)}
              title="Parameters & JSON Schema"
              className={`rounded-lg p-2 transition ${
                settingsOpen
                  ? "bg-black/10 text-neutral-900 dark:bg-white/15 dark:text-white"
                  : "text-neutral-500 hover:bg-black/5 hover:text-neutral-900 dark:hover:bg-white/10 dark:hover:text-white"
              }`}
            >
              <SlidersHorizontal className="h-4 w-4" />
            </button>
          </div>
        </header>

        {/* Message List or Empty Welcome */}
        <div ref={scrollContainerRef} className="flex-1 overflow-y-auto">
          {!activeConv || activeConv.messages.length === 0 ? (
            <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center px-6 text-center">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-black/5 dark:bg-white/10">
                <Sparkles className="h-6 w-6" />
              </div>
              <h1 className="text-2xl font-semibold tracking-tight">
                What can I help with?
              </h1>
              <p className="mt-1.5 text-sm text-neutral-500 dark:text-neutral-400">
                Local Qwen4-35B-A3B running on Apple Silicon Metal 4 NAX
              </p>

              <div className="mt-8 grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() => void handleSend(item.prompt)}
                    className="rounded-2xl border border-black/10 p-3.5 text-left transition hover:bg-black/[0.03] dark:border-white/10 dark:hover:bg-white/[0.04]"
                  >
                    <div className="text-xs font-semibold">{item.label}</div>
                    <div className="mt-1 line-clamp-2 text-xs text-neutral-500 dark:text-neutral-400">
                      {item.prompt}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6 px-4 py-6">
              {activeConv.messages.map((msg, idx) => {
                const isThisStreaming = msg.id === streamingMsgId;
                const isLast = idx === activeConv.messages.length - 1;

                if (msg.role === "user") {
                  return (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[82%] rounded-3xl bg-[#f4f4f4] px-4 py-2.5 text-[15px] leading-relaxed whitespace-pre-wrap dark:bg-[#2f2f2f]">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                return (
                  <div key={msg.id} className="group flex gap-3.5">
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-black/10 bg-white dark:border-white/15 dark:bg-[#2a2a2a]">
                      <Cpu className="h-3.5 w-3.5" />
                    </div>
                    <div className="min-w-0 flex-1">
                      {msg.reasoning && (
                        <ThinkingBlock
                          reasoning={msg.reasoning}
                          isStreaming={isThisStreaming && !msg.content}
                          durationMs={msg.stats?.thinkingDurationMs}
                        />
                      )}

                      {msg.error ? (
                        <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2.5 text-sm text-red-500 dark:text-red-400">
                          {msg.error}
                        </div>
                      ) : (
                        <>
                          {msg.content ? (
                            <MarkdownView content={msg.content} />
                          ) : isThisStreaming && !msg.reasoning ? (
                            <span className="inline-block h-4 w-2 animate-pulse rounded-xs bg-neutral-400" />
                          ) : null}
                        </>
                      )}

                      {msg.toolCalls && msg.toolCalls.length > 0 && (
                        <div className="mt-2.5 space-y-2">
                          {msg.toolCalls.map((tc) => (
                            <div
                              key={tc.id}
                              className="rounded-xl border border-black/10 bg-black/[0.03] p-3 text-xs dark:border-white/10 dark:bg-white/[0.04]"
                            >
                              <div className="mb-1 flex items-center gap-1.5 font-mono font-semibold">
                                <Wrench className="h-3.5 w-3.5" />
                                <span>{tc.name}</span>
                              </div>
                              <pre className="overflow-x-auto font-mono text-[11px] opacity-85">
                                {tc.arguments}
                              </pre>
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Telemetry + Action Row */}
                      {!isThisStreaming && (
                        <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px] text-neutral-500 dark:text-neutral-400">
                          <button
                            type="button"
                            onClick={() => copyMessage(msg.id, msg.content)}
                            title="Copy response"
                            className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-black/5 hover:text-neutral-900 dark:hover:bg-white/10 dark:hover:text-white"
                          >
                            {copiedId === msg.id ? (
                              <Check className="h-3.5 w-3.5 text-emerald-500" />
                            ) : (
                              <Copy className="h-3.5 w-3.5" />
                            )}
                          </button>
                          {isLast && (
                            <button
                              type="button"
                              onClick={() => void handleRegenerate()}
                              title="Regenerate"
                              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-black/5 hover:text-neutral-900 dark:hover:bg-white/10 dark:hover:text-white"
                            >
                              <RefreshCw className="h-3.5 w-3.5" />
                            </button>
                          )}
                          {msg.stats?.stateId && (
                            <button
                              type="button"
                              onClick={() =>
                                void handleForkBranch(idx, msg.stats!.stateId!)
                              }
                              title="Zero-prefill fork into a new branch"
                              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-black/5 hover:text-emerald-500 dark:hover:bg-white/10"
                            >
                              <GitFork className="h-3.5 w-3.5" />
                              <span>Fork</span>
                            </button>
                          )}
                          {msg.stats && (
                            <span className="ml-1 font-mono text-[11px] opacity-80">
                              {Math.round(msg.stats.ttftMs)}ms TTFT ·{" "}
                              {msg.stats.tokPerSec.toFixed(1)} tok/s ·{" "}
                              {msg.stats.promptTokens} in
                              {msg.stats.cachedTokens > 0
                                ? ` (${Math.round(
                                    (msg.stats.cachedTokens /
                                      Math.max(msg.stats.promptTokens, 1)) *
                                      100,
                                  )}% cached)`
                                : ""}{" "}
                              / {msg.stats.completionTokens} out
                            </span>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        {/* Bottom OpenAI-Style Composer Pill */}
        <div className="shrink-0 px-4 pt-2 pb-4">
          <div className="mx-auto max-w-3xl">
            <div className="rounded-3xl border border-black/15 bg-[#f4f4f4] px-4 py-2.5 shadow-xs transition focus-within:border-black/30 dark:border-white/15 dark:bg-[#2f2f2f] dark:focus-within:border-white/30">
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey &&
                    !e.nativeEvent.isComposing
                  ) {
                    e.preventDefault();
                    void handleSend();
                  }
                }}
                placeholder="Message Qwen4..."
                className="max-h-52 w-full resize-none bg-transparent py-1 text-[15px] leading-relaxed outline-none placeholder:text-neutral-500 dark:placeholder:text-neutral-400"
              />
              <div className="mt-1.5 flex items-center justify-between">
                <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-neutral-500 dark:text-neutral-400">
                  {settings.jsonSchemaEnabled && (
                    <span className="rounded-full bg-amber-500/15 px-2 py-0.5 font-medium text-amber-600 dark:text-amber-400">
                      JSON Schema active
                    </span>
                  )}
                  {settings.reasoningEffort !== "auto" && (
                    <span className="rounded-full bg-black/5 px-2 py-0.5 dark:bg-white/10">
                      effort: {settings.reasoningEffort}
                    </span>
                  )}
                </div>

                {isGenerating ? (
                  <button
                    type="button"
                    onClick={handleStop}
                    title="Stop generation (cancels GPU immediately)"
                    className="flex h-8 w-8 items-center justify-center rounded-full bg-neutral-900 text-white transition hover:opacity-85 dark:bg-white dark:text-neutral-900"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void handleSend()}
                    disabled={!input.trim()}
                    title="Send message"
                    className="flex h-8 w-8 items-center justify-center rounded-full bg-neutral-900 text-white transition hover:opacity-85 disabled:opacity-25 dark:bg-white dark:text-neutral-900"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                )}
              </div>
            </div>
            <p className="mt-2 text-center text-[11px] text-neutral-400 dark:text-neutral-500">
              Running 100% locally via qwen4-rs · Press Enter to send,
              Shift+Enter for new line
            </p>
          </div>
        </div>
      </main>

      {/* Right Settings Drawer */}
      <SettingsDrawer
        open={settingsOpen}
        settings={settings}
        onChange={setSettings}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
}
