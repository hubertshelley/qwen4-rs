import {
  ArrowUp,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  GitFork,
  MessageSquare,
  Moon,
  PanelLeft,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Square,
  Sun,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import { memo, useCallback, useEffect, useRef, useState } from "react";
import {
  deleteConversationFromDb,
  fetchConversationsFromDb,
  fetchHealth,
  fetchModels,
  fetchStateCount,
  fetchStudioSettingsFromDb,
  forkState,
  saveConversationToDb,
  saveStudioSettingsToDb,
  streamInference,
} from "./api";
import { copyTextToClipboard } from "./clipboard";
import { MarkdownView } from "./components/MarkdownView";
import { SettingsDrawer } from "./components/SettingsDrawer";
import {
  DEFAULT_SETTINGS,
  type ApiMode,
  type ChatItem,
  type ChatSettings,
  type Conversation,
  type EngineHealth,
  type MessageStats,
  type ModelAliasInfo,
} from "./types";

const STORAGE_KEY_CONVS = "qwen4_rs_conversations_v1";
const STORAGE_KEY_SETTINGS = "qwen4_rs_settings_v1";
const STORAGE_KEY_THEME = "qwen4_rs_theme_v1";

const STARTER_PROMPTS = [
  {
    label: "Write safe Rust",
    prompt:
      "Write a lock-free SPSC ring buffer in safe Rust with clear doc comments and a unit test.",
  },
  {
    label: "Step-by-step reasoning",
    prompt:
      "A snail climbs 3m up a 10m well each day and slides down 2m each night. On which day does it reach the top? Explain clearly.",
  },
  {
    label: "Architecture analysis",
    prompt:
      "Compare DeltaNet linear attention vs sparse QSA attention for 128K context inference on Apple Silicon unified memory.",
  },
  {
    label: "Protocol comparison",
    prompt:
      "Compare Anthropic Messages API, OpenAI Chat Completions, and OpenAI Responses API in a concise Markdown table.",
  },
];

function makeId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function timeGreeting(): string {
  const hour = new Date().getHours();
  if (hour < 12) return "Good morning";
  if (hour < 18) return "Good afternoon";
  return "Good evening";
}

function createEmptyConversation(
  model: string,
  apiMode: ApiMode,
): Conversation {
  return {
    id: makeId("conv"),
    title: "New conversation",
    model,
    apiMode,
    messages: [],
    updatedAt: Date.now(),
  };
}

/** Anthropic-inspired warm terracotta geometric starburst emblem. */
function WarmSparkMark({ className = "h-6 w-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <path
        d="M12 2.2v6.1m0 7.4v6.1M2.2 12h6.1m7.4 0h6.1M5.07 5.07l4.31 4.31m5.24 5.24 4.31 4.31M18.93 5.07l-4.31 4.31m-5.24 5.24-4.31 4.31"
        stroke="#D97757"
        strokeWidth="2.1"
        strokeLinecap="round"
      />
      <circle cx="12" cy="12" r="2.1" fill="#D97757" />
    </svg>
  );
}

const ThinkingBlock = memo(function ThinkingBlock({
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
    <div className="mb-3.5 overflow-hidden rounded-xl border border-[#E5E2D9] bg-[#F3F1E8]/80 dark:border-[#3A3935] dark:bg-[#2E2D2A]">
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full items-center gap-2 px-3.5 py-2 text-left text-xs font-medium text-[#6B685E] transition hover:text-[#141413] dark:text-[#A6A39A] dark:hover:text-[#F4F3EE]"
      >
        <span
          className={`h-2 w-2 shrink-0 rounded-full ${
            isStreaming ? "animate-pulse bg-[#D97757]" : "bg-[#B6B1A4] dark:bg-[#6E6B63]"
          }`}
        />
        <span>
          {isStreaming
            ? "Thinking..."
            : secs
              ? `Thought for ${secs}`
              : "Thinking process"}
        </span>
        {expanded ? (
          <ChevronDown className="ml-auto h-3.5 w-3.5" />
        ) : (
          <ChevronRight className="ml-auto h-3.5 w-3.5" />
        )}
      </button>
      {expanded && (
        <div className="max-h-72 overflow-y-auto border-t border-[#E5E2D9] px-4 py-3 whitespace-pre-wrap text-xs leading-relaxed text-[#57544C] dark:border-[#3A3935] dark:text-[#B5B2A8]">
          {reasoning}
        </div>
      )}
    </div>
  );
});

export function App() {
  // Default to Anthropic's warm cream light mode unless user toggled dark.
  const [dark, setDark] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY_THEME);
      return saved ? saved === "dark" : false;
    } catch {
      return false;
    }
  });
  const [sidebarOpen, setSidebarOpen] = useState(
    () => typeof window === "undefined" || window.innerWidth >= 1024,
  );
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const [health, setHealth] = useState<EngineHealth | null>(null);
  const [models, setModels] = useState<ModelAliasInfo[]>([
    { id: "qwen4-instant", description: "Fast non-thinking alias" },
    { id: "qwen4-reasoner", description: "Extended thinking alias" },
    { id: "qwen4-35b-a3b", description: "Balanced Qwen4-35B-A3B alias" },
  ]);
  const [stateCount, setStateCount] = useState(0);
  const [sqliteEnabled, setSqliteEnabled] = useState(false);
  const dbHydratedRef = useRef(false);

  const [settings, setSettings] = useState<ChatSettings>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_SETTINGS);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<ChatSettings>;
        return {
          ...DEFAULT_SETTINGS,
          ...parsed,
          // Smoothly upgrade legacy default 2048 so HTML/code outputs don't get truncated.
          maxTokens:
            parsed.maxTokens === 2048 || parsed.maxTokens === undefined
              ? DEFAULT_SETTINGS.maxTokens
              : parsed.maxTokens,
          apiKey: "",
        };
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
    return [createEmptyConversation("qwen4-instant", "anthropic")];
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

  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem(STORAGE_KEY_THEME, dark ? "dark" : "light");
    } catch {
      // ignore restricted storage
    }
  }, [dark]);

  useEffect(() => {
    try {
      const serializable = conversations.slice(0, 40).map((c) => ({
        ...c,
        activeStateId: undefined,
        stateEncodedMessageCount: undefined,
      }));
      localStorage.setItem(STORAGE_KEY_CONVS, JSON.stringify(serializable));
    } catch {
      // ignore
    }
  }, [conversations]);

  useEffect(() => {
    try {
      const { apiKey: _secret, ...persistable } = settings;
      void _secret;
      localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(persistable));
    } catch {
      // ignore
    }
    if (dbHydratedRef.current) {
      const timer = setTimeout(() => {
        void saveStudioSettingsToDb(settings, settings.apiKey);
      }, 300);
      return () => clearTimeout(timer);
    }
  }, [settings]);

  // Hydrate conversations & studio settings from server-side SQLite so history survives
  // random-port restarts and browser switches.
  useEffect(() => {
    let cancelled = false;
    const hydrate = async () => {
      const [dbConvs, dbSettings] = await Promise.all([
        fetchConversationsFromDb(settings.apiKey),
        fetchStudioSettingsFromDb(settings.apiKey),
      ]);
      if (cancelled) return;
      if (dbSettings) {
        setSettings((prev) => ({
          ...prev,
          ...dbSettings,
          apiKey: prev.apiKey,
        }));
      }
      if (dbConvs?.persistent) {
        setSqliteEnabled(true);
        if (dbConvs.conversations.length > 0) {
          const loaded = dbConvs.conversations.map((c) => ({
            ...c,
            activeStateId: undefined,
            stateEncodedMessageCount: undefined,
          }));
          setConversations(loaded);
          setActiveId(loaded[0].id);
        } else {
          // One-time migration of any existing localStorage chats into SQLite.
          setConversations((current) => {
            for (const c of current) {
              if (c.messages.length > 0) {
                void saveConversationToDb(c, settings.apiKey);
              }
            }
            return current;
          });
        }
      }
      dbHydratedRef.current = true;
    };
    void hydrate();
    return () => {
      cancelled = true;
    };
    // Re-hydrate when API key is updated (e.g. auth-protected servers).
  }, [settings.apiKey]);

  // Persist the active conversation to SQLite once streaming settles.
  useEffect(() => {
    if (!dbHydratedRef.current || !sqliteEnabled || streamingMsgId !== null) {
      return;
    }
    const conv = conversations.find((c) => c.id === activeId);
    if (!conv || conv.messages.length === 0) return;
    const timer = setTimeout(() => {
      void saveConversationToDb(conv, settings.apiKey);
    }, 250);
    return () => clearTimeout(timer);
  }, [conversations, activeId, streamingMsgId, sqliteEnabled, settings.apiKey]);

  const refreshServerInfo = useCallback(async () => {
    const h = await fetchHealth();
    setHealth((prev) =>
      JSON.stringify(prev) === JSON.stringify(h) ? prev : h,
    );
    try {
      const list = await fetchModels(settings.apiKey);
      if (list.length > 0) {
        setModels((prev) =>
          JSON.stringify(prev) === JSON.stringify(list) ? prev : list,
        );
      }
    } catch {
      // keep fallback list
    }
    const nextCount = await fetchStateCount(settings.apiKey);
    setStateCount((prev) => (prev === nextCount ? prev : nextCount));
  }, [settings.apiKey]);

  useEffect(() => {
    void refreshServerInfo();
    const timer = setInterval(() => void refreshServerInfo(), 10000);
    return () => clearInterval(timer);
  }, [refreshServerInfo]);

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
      activeConv?.apiMode ?? "anthropic",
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
    if (sqliteEnabled) {
      void deleteConversationFromDb(id, settings.apiKey);
    }
    const remaining = conversations.filter((c) => c.id !== id);
    if (remaining.length === 0) {
      const fresh = createEmptyConversation("qwen4-instant", "anthropic");
      setConversations([fresh]);
      setActiveId(fresh.id);
      return;
    }
    setConversations(remaining);
    if (id === currentActiveId) {
      setActiveId(remaining[0].id);
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const runCompletion = async (
    conv: Conversation,
    historyWithUser: ChatItem[],
    continueExisting?: {
      assistantId: string;
      initialContent: string;
      initialReasoning: string;
      initialCompletionTokens: number;
    },
  ) => {
    const assistantId = continueExisting?.assistantId ?? makeId("msg");
    if (!continueExisting) {
      const placeholder: ChatItem = {
        id: assistantId,
        role: "assistant",
        content: "",
        reasoning: "",
        createdAt: Date.now(),
      };

      const nextTitle =
        conv.messages.length === 0
          ? historyWithUser[0]?.content.slice(0, 42) || "New conversation"
          : conv.title;

      mutateConv(conv.id, (c) => ({
        ...c,
        title: nextTitle,
        messages: [...historyWithUser, placeholder],
        updatedAt: Date.now(),
      }));
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setStreamingMsgId(assistantId);

    // Automatically stitch up to 3 continuation segments (4 x maxTokens, e.g. 32,768 tokens)
    // via native Assistant Message Prefill whenever a turn hits `max_tokens`/`length`, so large
    // interactive HTML/React artifacts finish cleanly inside a single message & Preview card.
    const MAX_AUTO_CONTINUES = 3;
    let accContent = continueExisting?.initialContent ?? "";
    let accReasoning = continueExisting?.initialReasoning ?? "";
    let totalCompletionTokens = continueExisting?.initialCompletionTokens ?? 0;
    let firstSegmentTtftMs: number | null = null;
    let firstPromptTokens = 0;
    let firstCachedTokens = 0;
    let totalThinkingMs = 0;
    const totalStartMs = performance.now();

    const isTruncatedReason = (reason?: string) =>
      reason === "length" || reason === "max_tokens" || reason === "incomplete";

    try {
      for (let seg = 0; seg <= MAX_AUTO_CONTINUES; seg++) {
        const isPrefillContinuation = seg > 0 || Boolean(continueExisting);
        const segHistory: ChatItem[] = isPrefillContinuation
          ? [
              ...historyWithUser,
              {
                id: assistantId,
                role: "assistant",
                content: accContent,
                reasoning: accReasoning,
                createdAt: Date.now(),
              },
            ]
          : historyWithUser;

        let segNewChars = 0;
        let segStats: MessageStats | null = null;

        await streamInference({
          apiMode: conv.apiMode,
          model: conv.model,
          history: segHistory,
          settings,
          // Assistant prefill sends full history to leverage PrefixCache seamlessly.
          baseStateId: isPrefillContinuation ? undefined : conv.activeStateId,
          stateEncodedMessageCount: isPrefillContinuation
            ? undefined
            : conv.stateEncodedMessageCount,
          signal: controller.signal,
          callbacks: {
            onContentDelta: (chunk) => {
              accContent += chunk;
              segNewChars += chunk.length;
              mutateConv(conv.id, (c) => ({
                ...c,
                messages: c.messages.map((m) =>
                  m.id === assistantId ? { ...m, content: accContent } : m,
                ),
              }));
            },
            onReasoningDelta: (chunk) => {
              accReasoning += chunk;
              segNewChars += chunk.length;
              mutateConv(conv.id, (c) => ({
                ...c,
                messages: c.messages.map((m) =>
                  m.id === assistantId ? { ...m, reasoning: accReasoning } : m,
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
              segStats = stats;
            },
          },
        });

        const doneStats = segStats as MessageStats | null;
        if (doneStats) {
          if (firstSegmentTtftMs === null) {
            firstSegmentTtftMs = doneStats.ttftMs;
            firstPromptTokens = doneStats.promptTokens;
            firstCachedTokens = doneStats.cachedTokens;
          }
          totalCompletionTokens += doneStats.completionTokens;
          if (doneStats.thinkingDurationMs) {
            totalThinkingMs += doneStats.thinkingDurationMs;
          }
          const elapsedSecs = Math.max(
            (performance.now() - totalStartMs - (firstSegmentTtftMs ?? 0)) / 1000,
            1e-4,
          );
          const mergedStats: MessageStats = {
            ...doneStats,
            ttftMs: firstSegmentTtftMs ?? doneStats.ttftMs,
            promptTokens: firstPromptTokens || doneStats.promptTokens,
            cachedTokens: firstCachedTokens,
            completionTokens: totalCompletionTokens,
            tokPerSec:
              seg === 0 && !continueExisting
                ? doneStats.tokPerSec
                : totalCompletionTokens / elapsedSecs,
            thinkingDurationMs:
              totalThinkingMs > 0 ? totalThinkingMs : undefined,
          };

          mutateConv(conv.id, (c) => {
            const updatedMsgs = c.messages.map((m) =>
              m.id === assistantId ? { ...m, stats: mergedStats } : m,
            );
            const newHandle =
              conv.apiMode === "responses"
                ? (doneStats.stateId ?? doneStats.responseId)
                : doneStats.stateId;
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

          const shouldContinue =
            !controller.signal.aborted &&
            seg < MAX_AUTO_CONTINUES &&
            segNewChars > 0 &&
            !settings.jsonSchemaEnabled &&
            isTruncatedReason(doneStats.finishReason);
          if (!shouldContinue) {
            break;
          }
        } else {
          break;
        }
      }
    } catch (err) {
      if ((err as Error).name === "AbortError") {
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
        const staleState =
          msg.includes("not found") && Boolean(conv.activeStateId);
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

  const handleContinueInPlace = async (msg: ChatItem) => {
    if (!activeConv || streamingMsgId) return;
    const idx = activeConv.messages.findIndex((m) => m.id === msg.id);
    if (idx < 0) return;
    const historyBeforeAssistant = activeConv.messages.slice(0, idx);
    await runCompletion(activeConv, historyBeforeAssistant, {
      assistantId: msg.id,
      initialContent: msg.content,
      initialReasoning: msg.reasoning ?? "",
      initialCompletionTokens: msg.stats?.completionTokens ?? 0,
    });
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
        title: `Branch: ${activeConv.title.slice(0, 30)}`,
        model: activeConv.model,
        apiMode: activeConv.apiMode,
        messages: sliced,
        activeStateId: forkedId,
        stateEncodedMessageCount: sliced.length,
        updatedAt: Date.now(),
      };
      setConversations((prev) => [branched, ...prev]);
      setActiveId(branched.id);
      setBannerError(null);
      if (sqliteEnabled) {
        void saveConversationToDb(branched, settings.apiKey);
      }
      void fetchStateCount(settings.apiKey).then(setStateCount);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const copyMessage = (id: string, text: string) => {
    void copyTextToClipboard(text).then((ok) => {
      if (!ok) return;
      setCopiedId(id);
      setTimeout(
        () => setCopiedId((cur) => (cur === id ? null : cur)),
        1500,
      );
    });
  };

  const isGenerating = streamingMsgId !== null;
  const online = health?.status === "ok";

  const protocolLabel = (mode: ApiMode) => {
    if (mode === "anthropic") return "Anthropic";
    if (mode === "chat") return "OpenAI Chat";
    return "Responses";
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#FAF9F5] text-[#141413] dark:bg-[#262624] dark:text-[#F4F3EE]">
      {/* Left Warm Sand Sidebar (Claude.ai style; overlay on narrow viewports) */}
      {sidebarOpen && (
        <>
          <div
            className="fixed inset-0 z-20 bg-black/25 lg:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-hidden="true"
          />
          <aside className="fixed inset-y-0 left-0 z-30 flex h-full w-64 max-w-[82vw] shrink-0 flex-col border-r border-[#E5E2D9] bg-[#F0EEE6] shadow-xl lg:static lg:z-auto lg:shadow-none dark:border-[#3A3935] dark:bg-[#1F1E1C]">
            <div className="flex items-center justify-between px-3.5 py-3">
              <div className="flex items-center gap-2">
                <WarmSparkMark className="h-5 w-5" />
                <span className="font-serif-editorial text-[17px] font-semibold tracking-tight">
                  Qwen4
                </span>
              </div>
              <button
                type="button"
                onClick={() => setSidebarOpen(false)}
                title="Hide sidebar"
                aria-label="Hide sidebar"
                className="rounded-lg p-1.5 text-[#6B685E] transition hover:bg-black/5 hover:text-[#141413] dark:text-[#A6A39A] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
              >
                <PanelLeft className="h-4 w-4" />
              </button>
            </div>

          <div className="px-3 pb-2.5">
            <button
              type="button"
              onClick={handleNewChat}
              disabled={isGenerating}
              className="flex w-full items-center gap-2 rounded-xl border border-[#DFDCD2] bg-[#FAF9F5] px-3 py-2 text-xs font-medium text-[#141413] shadow-2xs transition hover:border-[#D97757]/60 hover:bg-white disabled:opacity-40 dark:border-[#3D3C38] dark:bg-[#2A2926] dark:text-[#F4F3EE] dark:hover:border-[#D97757]/60"
            >
              <Plus className="h-3.5 w-3.5 text-[#D97757]" />
              <span>New chat</span>
            </button>
          </div>

          <div className="px-3.5 pt-1 pb-1 text-[10px] font-medium tracking-wider text-[#8C887D] uppercase dark:text-[#7E7B72]">
            Recents
          </div>

          <div className="flex-1 space-y-0.5 overflow-y-auto px-2 py-1">
            {conversations.map((c) => {
              const selected = c.id === activeConv?.id;
              return (
                <div
                  key={c.id}
                  className={`group flex items-center gap-1 rounded-xl px-1.5 py-1 text-xs transition ${
                    selected
                      ? "bg-[#E4E1D6] font-medium text-[#141413] dark:bg-[#32312D] dark:text-[#F4F3EE]"
                      : "text-[#57544C] hover:bg-[#E7E4DA]/70 dark:text-[#B5B2A8] dark:hover:bg-[#2A2926]"
                  }`}
                >
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => {
                      setActiveId(c.id);
                      if (window.innerWidth < 1024) setSidebarOpen(false);
                    }}
                    className="flex min-w-0 flex-1 items-center gap-2 rounded-lg px-1 py-1 text-left outline-none focus-visible:ring-2 focus-visible:ring-[#D97757]/60 disabled:opacity-60"
                  >
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-55" />
                    <span className="flex-1 truncate">{c.title}</span>
                    {c.activeStateId && (
                      <GitFork
                        className="h-3 w-3 shrink-0 text-[#D97757]"
                        aria-label="Pinned hybrid GPU state"
                      />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteConv(c.id)}
                    title="Delete conversation"
                    aria-label={`Delete conversation ${c.title}`}
                    className="rounded p-1 opacity-0 transition hover:bg-black/10 group-hover:opacity-100 focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-[#D97757]/60 dark:hover:bg-white/15"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
          </div>

          {/* Hardware & Local Engine Status Card */}
          <div className="border-t border-[#E5E2D9] p-3 text-[11px] dark:border-[#3A3935]">
            <div className="flex items-center gap-2 font-medium">
              <span
                className={`h-2 w-2 rounded-full ${
                  online ? "bg-emerald-600 dark:bg-emerald-400" : "bg-red-500"
                }`}
              />
              <span className="truncate">
                {online
                  ? (health?.engine?.chipBrand ?? "qwen4-rs")
                  : "Server offline"}
              </span>
            </div>
            {online && health?.engine && (
              <div className="mt-1.5 flex flex-wrap gap-1 text-[10px] text-[#6B685E] dark:text-[#A6A39A]">
                <span className="rounded-md bg-[#E4E1D6] px-1.5 py-0.5 dark:bg-[#2E2D2A]">
                  {health.engine.naxVerified ? "Metal 4 NAX" : "Metal"}
                </span>
                {health.engine.mtpAvailable && (
                  <span className="rounded-md bg-[#E4E1D6] px-1.5 py-0.5 dark:bg-[#2E2D2A]">
                    MTP K={health.engine.mtpDraftDepth}
                  </span>
                )}
                <span className="rounded-md bg-[#E4E1D6] px-1.5 py-0.5 dark:bg-[#2E2D2A]">
                  {stateCount} states
                </span>
                {sqliteEnabled && (
                  <span
                    title="Conversations persisted to local SQLite database"
                    className="rounded-md bg-[#D97757]/15 px-1.5 py-0.5 font-medium text-[#C66647] dark:text-[#E3886A]"
                  >
                    SQLite
                  </span>
                )}
              </div>
            )}
          </div>
          </aside>
        </>
      )}

      {/* Main Warm Editorial Workspace */}
      <main className="flex min-w-0 flex-1 flex-col">
        {/* Minimal Top Header */}
        <header className="flex h-13 shrink-0 items-center justify-between px-4">
          <div className="flex items-center gap-2">
            {!sidebarOpen && (
              <>
                <button
                  type="button"
                  onClick={() => setSidebarOpen(true)}
                  title="Show sidebar"
                  aria-label="Show sidebar"
                  className="rounded-lg p-2 text-[#6B685E] transition hover:bg-black/5 dark:text-[#A6A39A] dark:hover:bg-white/10"
                >
                  <PanelLeft className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={handleNewChat}
                  disabled={isGenerating}
                  title="New chat"
                  aria-label="New chat"
                  className="rounded-lg p-2 text-[#D97757] transition hover:bg-[#D97757]/10 disabled:opacity-40"
                >
                  <Plus className="h-4 w-4" />
                </button>
              </>
            )}

            <span className="font-serif-editorial max-w-[260px] truncate text-sm text-[#57544C] dark:text-[#B5B2A8]">
              {activeConv && activeConv.messages.length > 0
                ? activeConv.title
                : ""}
            </span>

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
                className="inline-flex items-center gap-1 rounded-full border border-[#D97757]/35 bg-[#D97757]/10 px-2.5 py-0.5 text-[11px] font-medium text-[#C66647] transition hover:bg-[#D97757]/20 dark:text-[#E3886A]"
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
              aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
              className="rounded-lg p-2 text-[#6B685E] transition hover:bg-black/5 hover:text-[#141413] dark:text-[#A6A39A] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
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
              aria-label="Toggle parameters drawer"
              aria-expanded={settingsOpen}
              className={`rounded-lg p-2 transition ${
                settingsOpen
                  ? "bg-[#E4E1D6] text-[#141413] dark:bg-[#3A3935] dark:text-[#F4F3EE]"
                  : "text-[#6B685E] hover:bg-black/5 hover:text-[#141413] dark:text-[#A6A39A] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
              }`}
            >
              <SlidersHorizontal className="h-4 w-4" />
            </button>
          </div>
        </header>

        {bannerError && (
          <div
            role="alert"
            className="mx-auto mb-2 flex w-full max-w-3xl items-center justify-between gap-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2 text-xs text-red-700 dark:text-red-300"
          >
            <span>{bannerError}</span>
            <button
              type="button"
              onClick={() => setBannerError(null)}
              aria-label="Dismiss error"
              className="rounded p-0.5 hover:bg-red-500/15"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Scrollable Message Canvas or Anthropic Welcome Screen */}
        <div ref={scrollContainerRef} className="flex-1 overflow-y-auto">
          {!activeConv || activeConv.messages.length === 0 ? (
            <div className="mx-auto flex min-h-full max-w-2xl flex-col items-center justify-center px-6 py-8 text-center">
              <div className="mb-4 flex items-center justify-center">
                <WarmSparkMark className="h-10 w-10" />
              </div>
              <h1 className="font-serif-editorial text-3xl font-normal tracking-tight text-[#141413] sm:text-4xl dark:text-[#F4F3EE]">
                {timeGreeting()}
              </h1>
              <p className="mt-2 text-sm text-[#6B685E] dark:text-[#A6A39A]">
                Qwen4-35B-A3B running locally on Apple Silicon Metal 4 NAX
              </p>

              <div className="mt-8 grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() => void handleSend(item.prompt)}
                    className="rounded-2xl border border-[#E5E2D9] bg-white/75 p-3.5 text-left transition hover:border-[#D97757]/50 hover:bg-white dark:border-[#3A3935] dark:bg-[#2F2E2B]/70 dark:hover:border-[#D97757]/50 dark:hover:bg-[#34332F]"
                  >
                    <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      {item.label}
                    </div>
                    <div className="mt-1 line-clamp-2 text-xs text-[#6B685E] dark:text-[#A6A39A]">
                      {item.prompt}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-7 px-5 py-6">
              {activeConv.messages.map((msg, idx) => {
                const isThisStreaming = msg.id === streamingMsgId;
                const isLast = idx === activeConv.messages.length - 1;

                if (msg.role === "user") {
                  return (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl bg-[#EDEBE2] px-4 py-2.5 text-[15px] leading-relaxed whitespace-pre-wrap text-[#141413] dark:bg-[#353430] dark:text-[#F4F3EE]">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                return (
                  <div key={msg.id} className="group flex gap-3.5">
                    <div className="mt-1 flex h-6 w-6 shrink-0 items-center justify-center">
                      <WarmSparkMark
                        className={`h-5 w-5 ${isThisStreaming ? "animate-spin" : ""}`}
                      />
                    </div>
                    <div className="min-w-0 flex-1">
                      {msg.reasoning && (
                        <ThinkingBlock
                          reasoning={msg.reasoning}
                          isStreaming={isThisStreaming && !msg.content}
                          durationMs={msg.stats?.thinkingDurationMs}
                        />
                      )}

                      {msg.content ? (
                        <MarkdownView
                          content={msg.content}
                          apiKey={settings.apiKey}
                          isStreaming={isThisStreaming}
                        />
                      ) : isThisStreaming && !msg.reasoning && !msg.error ? (
                        <span className="inline-block h-4 w-2 animate-pulse rounded-xs bg-[#D97757]" />
                      ) : null}

                      {msg.error && (
                        <div className="mt-2 rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2.5 text-sm text-red-600 dark:text-red-400">
                          {msg.error}
                        </div>
                      )}

                      {!isThisStreaming &&
                        isLast &&
                        (msg.stats?.finishReason === "length" ||
                          msg.stats?.finishReason === "max_tokens" ||
                          msg.stats?.finishReason === "incomplete") && (
                          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-900 dark:text-amber-200">
                            <span>
                              Reached Max Tokens ({settings.maxTokens}). You can
                              continue generating or raise Max Tokens in
                              Parameters.
                            </span>
                            <button
                              type="button"
                              disabled={isGenerating}
                              onClick={() => void handleContinueInPlace(msg)}
                              className="rounded-lg bg-[#D97757] px-2.5 py-1 font-medium text-white transition hover:bg-[#C66647] disabled:opacity-40"
                            >
                              Continue generating
                            </button>
                          </div>
                        )}

                      {msg.toolCalls && msg.toolCalls.length > 0 && (
                        <div className="mt-3 space-y-2">
                          {msg.toolCalls.map((tc) => (
                            <div
                              key={tc.id}
                              className="rounded-xl border border-[#E5E2D9] bg-[#F3F1E8] p-3 text-xs dark:border-[#3A3935] dark:bg-[#2E2D2A]"
                            >
                              <div className="mb-1 flex items-center gap-1.5 font-mono font-semibold text-[#C66647] dark:text-[#E3886A]">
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

                      {/* Subtle Action & Telemetry Strip */}
                      {!isThisStreaming && (
                        <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[11px] text-[#7A766B] dark:text-[#9A968C]">
                          <button
                            type="button"
                            onClick={() => copyMessage(msg.id, msg.content)}
                            title="Copy response"
                            className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-black/5 hover:text-[#141413] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
                          >
                            {copiedId === msg.id ? (
                              <Check className="h-3.5 w-3.5 text-[#D97757]" />
                            ) : (
                              <Copy className="h-3.5 w-3.5" />
                            )}
                          </button>
                          {isLast && (
                            <button
                              type="button"
                              onClick={() => void handleRegenerate()}
                              title="Retry"
                              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-black/5 hover:text-[#141413] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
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
                              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-[#D97757]/15 hover:text-[#C66647] dark:hover:text-[#E3886A]"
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

        {/* Floating Claude.ai-Style Composer Card */}
        <div className="shrink-0 px-4 pt-2 pb-4">
          <div className="mx-auto max-w-3xl">
            <div className="rounded-2xl border border-[#DFDCD2] bg-white px-4 pt-3 pb-2.5 shadow-sm transition focus-within:border-[#D97757]/70 dark:border-[#3D3C38] dark:bg-[#30302E] dark:focus-within:border-[#D97757]/70">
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
                placeholder="How can I help you today?"
                className="max-h-52 w-full resize-none bg-transparent text-[15px] leading-relaxed outline-none placeholder:text-[#8C887D] dark:placeholder:text-[#8E8B82]"
              />
              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  {/* Model Alias Selector inside Composer (Claude.ai style) */}
                  <div className="relative">
                    <select
                      aria-label="Select model alias"
                      value={activeConv?.model ?? "qwen4-instant"}
                      disabled={isGenerating}
                      onChange={(e) =>
                        activeConv &&
                        mutateConv(activeConv.id, (c) => ({
                          ...c,
                          model: e.target.value,
                        }))
                      }
                      className="cursor-pointer appearance-none rounded-lg border border-transparent py-1 pr-6 pl-2 text-xs font-medium text-[#57544C] outline-none transition hover:bg-[#F0EEE6] dark:text-[#C4C1B8] dark:hover:bg-[#3A3935]"
                    >
                      {models.map((m) => (
                        <option
                          key={m.id}
                          value={m.id}
                          className="bg-[#FAF9F5] text-[#141413] dark:bg-[#262624] dark:text-[#F4F3EE]"
                        >
                          {m.id}
                        </option>
                      ))}
                    </select>
                    <ChevronDown className="pointer-events-none absolute top-1/2 right-1.5 h-3 w-3 -translate-y-1/2 opacity-60" />
                  </div>

                  {/* Protocol Switcher (Anthropic / OpenAI Chat / Responses) */}
                  <div className="flex items-center rounded-lg bg-[#F0EEE6] p-0.5 text-[11px] dark:bg-[#252422]">
                    {(["anthropic", "chat", "responses"] as ApiMode[]).map(
                      (mode) => (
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
                          className={`rounded-md px-2 py-0.5 font-medium transition ${
                            activeConv?.apiMode === mode
                              ? "bg-white text-[#141413] shadow-2xs dark:bg-[#3A3935] dark:text-[#F4F3EE]"
                              : "text-[#6B685E] hover:text-[#141413] dark:text-[#9A968C] dark:hover:text-[#F4F3EE]"
                          }`}
                        >
                          {protocolLabel(mode)}
                        </button>
                      ),
                    )}
                  </div>

                  {settings.jsonSchemaEnabled && (
                    <span className="rounded-full bg-[#D97757]/15 px-2 py-0.5 text-[11px] font-medium text-[#C66647] dark:text-[#E3886A]">
                      JSON Schema
                    </span>
                  )}
                  {settings.reasoningEffort !== "auto" && (
                    <span className="rounded-full bg-[#F0EEE6] px-2 py-0.5 text-[11px] text-[#6B685E] dark:bg-[#3A3935] dark:text-[#A6A39A]">
                      {settings.reasoningEffort}
                    </span>
                  )}
                </div>

                {/* Anthropic Terracotta Send / Stop Button */}
                {isGenerating ? (
                  <button
                    type="button"
                    onClick={handleStop}
                    title="Stop generation (cancels GPU immediately)"
                    aria-label="Stop generation"
                    className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#D97757] text-white transition hover:bg-[#C66647]"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void handleSend()}
                    disabled={!input.trim()}
                    title="Send message"
                    aria-label="Send message"
                    className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#D97757] text-white transition hover:bg-[#C66647] disabled:bg-[#D97757]/35"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                )}
              </div>
            </div>
            <p className="mt-2 text-center text-[11px] text-[#8C887D] dark:text-[#7E7B72]">
              Qwen4 runs 100% locally via qwen4-rs · Enter to send, Shift+Enter
              for new line
            </p>
          </div>
        </div>
      </main>

      {/* Right Settings Drawer */}
      <SettingsDrawer
        open={settingsOpen}
        apiMode={activeConv?.apiMode ?? "anthropic"}
        settings={settings}
        onChange={setSettings}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
}
