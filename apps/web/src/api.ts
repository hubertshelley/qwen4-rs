import type {
  ApiMode,
  ChatItem,
  ChatSettings,
  EngineHealth,
  MessageStats,
  ModelAliasInfo,
  ToolCallItem,
} from "./types";

function authHeaders(apiKey: string): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (apiKey.trim()) {
    headers["Authorization"] = `Bearer ${apiKey.trim()}`;
  }
  return headers;
}

export async function fetchHealth(): Promise<EngineHealth | null> {
  try {
    const res = await fetch("/health");
    if (!res.ok) return null;
    return (await res.json()) as EngineHealth;
  } catch {
    return null;
  }
}

export async function fetchModels(apiKey: string): Promise<ModelAliasInfo[]> {
  const res = await fetch("/v1/models", { headers: authHeaders(apiKey) });
  if (!res.ok) {
    throw new Error(`GET /v1/models failed (${res.status})`);
  }
  const body = (await res.json()) as { data?: ModelAliasInfo[] };
  return body.data ?? [];
}

export async function fetchStateCount(apiKey: string): Promise<number> {
  try {
    const res = await fetch("/v1/state", { headers: authHeaders(apiKey) });
    if (!res.ok) return 0;
    const body = (await res.json()) as { states?: unknown[] };
    return body.states?.length ?? 0;
  } catch {
    return 0;
  }
}

export async function forkState(
  stateId: string,
  apiKey: string,
): Promise<string> {
  const res = await fetch("/v1/state/fork", {
    method: "POST",
    headers: authHeaders(apiKey),
    body: JSON.stringify({ state_id: stateId, count: 1 }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Fork failed (${res.status}): ${text}`);
  }
  const body = (await res.json()) as { forkedStateIds?: string[]; forked_state_ids?: string[] };
  const ids = body.forkedStateIds ?? body.forked_state_ids ?? [];
  if (!ids[0]) {
    throw new Error("Fork response did not include a forked state ID");
  }
  return ids[0];
}

export interface StreamCallbacks {
  onContentDelta: (text: string) => void;
  onReasoningDelta: (text: string) => void;
  onToolCall: (tc: ToolCallItem) => void;
  onDone: (stats: MessageStats) => void;
}

export async function streamInference(args: {
  apiMode: ApiMode;
  model: string;
  history: ChatItem[];
  settings: ChatSettings;
  baseStateId?: string;
  stateEncodedMessageCount?: number;
  signal: AbortSignal;
  callbacks: StreamCallbacks;
}): Promise<void> {
  const {
    apiMode,
    model,
    history,
    settings,
    baseStateId,
    stateEncodedMessageCount,
    signal,
    callbacks,
  } = args;

  let parsedSchema: unknown | undefined;
  if (settings.jsonSchemaEnabled) {
    try {
      parsedSchema = JSON.parse(settings.jsonSchemaText);
    } catch (e) {
      throw new Error(
        `Invalid JSON Schema: ${e instanceof Error ? e.message : String(e)}`,
      );
    }
  }

  const isContinuation = Boolean(baseStateId);
  const rawSlice = isContinuation
    ? history.slice(stateEncodedMessageCount ?? Math.max(0, history.length - 1))
    : history;
  const effectiveMessages = rawSlice.filter(
    (m) => !m.error && (m.role === "user" || m.content.length > 0 || (m.toolCalls?.length ?? 0) > 0),
  );

  const tStart = performance.now();
  let tFirstToken: number | null = null;
  let tThinkingStart: number | null = null;
  let tThinkingEnd: number | null = null;

  const markFirst = () => {
    if (tFirstToken === null) {
      tFirstToken = performance.now();
    }
  };

  if (apiMode === "chat") {
    const messages: Array<Record<string, unknown>> = [];
    if (!isContinuation && settings.systemPrompt.trim()) {
      messages.push({ role: "system", content: settings.systemPrompt.trim() });
    }
    for (const m of effectiveMessages) {
      const entry: Record<string, unknown> = {
        role: m.role,
        content: m.content,
      };
      if (m.role === "assistant" && m.reasoning) {
        entry.reasoning_content = m.reasoning;
      }
      messages.push(entry);
    }

    const payload: Record<string, unknown> = {
      model,
      messages,
      temperature: settings.temperature,
      top_p: settings.topP,
      max_tokens: settings.maxTokens,
      presence_penalty: settings.presencePenalty,
      frequency_penalty: settings.frequencyPenalty,
      stream: true,
      stream_options: { include_usage: true },
      save_state: settings.saveState,
    };
    if (settings.reasoningEffort !== "auto") {
      payload.reasoning_effort = settings.reasoningEffort;
    }
    if (parsedSchema) {
      payload.response_format = {
        type: "json_schema",
        json_schema: { name: "custom_output", schema: parsedSchema },
      };
    }
    if (baseStateId) {
      payload.state_id = baseStateId;
    }

    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: authHeaders(settings.apiKey),
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      throw new Error(await extractErrorMessage(res));
    }

    let promptTokens = 0;
    let cachedTokens = 0;
    let completionTokens = 0;
    let finishReason: string | undefined;
    let savedStateId: string | undefined;

    await consumeSse(res, (_evName, data) => {
      if (data === "[DONE]") return;
      const chunk = JSON.parse(data) as {
        error?: { message?: string };
        choices?: Array<{
          delta?: {
            content?: string;
            reasoning_content?: string;
            tool_calls?: Array<{
              id?: string;
              function?: { name?: string; arguments?: string };
            }>;
          };
          finish_reason?: string | null;
        }>;
        usage?: {
          prompt_tokens?: number;
          completion_tokens?: number;
          prompt_tokens_details?: { cached_tokens?: number };
        };
        state_id?: string;
      };

      if (chunk.error?.message) {
        throw new Error(chunk.error.message);
      }
      if (chunk.state_id) {
        savedStateId = chunk.state_id;
      }
      if (chunk.usage) {
        promptTokens = chunk.usage.prompt_tokens ?? promptTokens;
        completionTokens = chunk.usage.completion_tokens ?? completionTokens;
        cachedTokens =
          chunk.usage.prompt_tokens_details?.cached_tokens ?? cachedTokens;
      }
      const choice = chunk.choices?.[0];
      if (!choice) return;
      if (choice.finish_reason) {
        finishReason = choice.finish_reason;
      }
      const delta = choice.delta;
      if (!delta) return;
      if (delta.reasoning_content) {
        markFirst();
        if (tThinkingStart === null) tThinkingStart = performance.now();
        callbacks.onReasoningDelta(delta.reasoning_content);
      }
      if (delta.content) {
        markFirst();
        if (tThinkingStart !== null && tThinkingEnd === null) {
          tThinkingEnd = performance.now();
        }
        callbacks.onContentDelta(delta.content);
      }
      if (delta.tool_calls) {
        markFirst();
        for (const tc of delta.tool_calls) {
          if (tc.function?.name) {
            callbacks.onToolCall({
              id: tc.id ?? `call_${Date.now()}`,
              name: tc.function.name,
              arguments: tc.function.arguments ?? "{}",
            });
          }
        }
      }
    });

    const tEnd = performance.now();
    const ttftMs = (tFirstToken ?? tEnd) - tStart;
    const decodeSecs = Math.max((tEnd - (tFirstToken ?? tStart)) / 1000, 1e-4);
    const tokPerSec =
      completionTokens > 1
        ? (completionTokens - 1) / decodeSecs
        : completionTokens / Math.max((tEnd - tStart) / 1000, 1e-4);

    callbacks.onDone({
      ttftMs,
      tokPerSec,
      promptTokens,
      cachedTokens,
      completionTokens,
      thinkingDurationMs:
        tThinkingStart !== null
          ? (tThinkingEnd ?? tEnd) - tThinkingStart
          : undefined,
      finishReason,
      stateId: savedStateId,
    });
    return;
  }

  // OpenAI Responses API (`/v1/responses`)
  const inputItems = effectiveMessages.map((m) => ({
    type: "message",
    role: m.role,
    content: m.content,
  }));
  const payload: Record<string, unknown> = {
    model,
    input: inputItems,
    temperature: settings.temperature,
    top_p: settings.topP,
    max_output_tokens: settings.maxTokens,
    presence_penalty: settings.presencePenalty,
    frequency_penalty: settings.frequencyPenalty,
    stream: true,
    store: true,
  };
  if (!isContinuation && settings.systemPrompt.trim()) {
    payload.instructions = settings.systemPrompt.trim();
  }
  if (settings.reasoningEffort !== "auto") {
    payload.reasoning = { effort: settings.reasoningEffort };
  }
  if (parsedSchema) {
    payload.text = {
      format: {
        type: "json_schema",
        name: "custom_output",
        schema: parsedSchema,
      },
    };
  }
  if (baseStateId) {
    payload.previous_response_id = baseStateId;
  }

  const res = await fetch("/v1/responses", {
    method: "POST",
    headers: authHeaders(settings.apiKey),
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }

  let promptTokens = 0;
  let cachedTokens = 0;
  let completionTokens = 0;
  let finishReason: string | undefined;
  let responseId: string | undefined;
  let savedStateId: string | undefined;

  await consumeSse(res, (evName, data) => {
    if (data === "[DONE]") return;
    const body = JSON.parse(data) as Record<string, unknown>;
    const type = (body.type as string) || evName;

    if (type === "response.reasoning_text.delta") {
      markFirst();
      if (tThinkingStart === null) tThinkingStart = performance.now();
      if (typeof body.delta === "string") {
        callbacks.onReasoningDelta(body.delta);
      }
    } else if (type === "response.output_text.delta") {
      markFirst();
      if (tThinkingStart !== null && tThinkingEnd === null) {
        tThinkingEnd = performance.now();
      }
      if (typeof body.delta === "string") {
        callbacks.onContentDelta(body.delta);
      }
    } else if (type === "response.output_item.done") {
      const item = body.item as
        | { type?: string; call_id?: string; name?: string; arguments?: string }
        | undefined;
      if (item?.type === "function_call" && item.name) {
        callbacks.onToolCall({
          id: item.call_id ?? `fc_${Date.now()}`,
          name: item.name,
          arguments: item.arguments ?? "{}",
        });
      }
    } else if (type === "response.completed" || type === "response.incomplete") {
      const r = body.response as
        | {
            id?: string;
            status?: string;
            state_id?: string;
            usage?: {
              input_tokens?: number;
              output_tokens?: number;
              input_tokens_details?: { cached_tokens?: number };
            };
          }
        | undefined;
      responseId = r?.id;
      savedStateId = r?.state_id;
      finishReason = r?.status;
      promptTokens = r?.usage?.input_tokens ?? promptTokens;
      completionTokens = r?.usage?.output_tokens ?? completionTokens;
      cachedTokens = r?.usage?.input_tokens_details?.cached_tokens ?? cachedTokens;
    } else if (type === "response.failed") {
      const r = body.response as
        | { error?: { message?: string } }
        | undefined;
      throw new Error(r?.error?.message ?? "Response failed");
    }
  });

  const tEnd = performance.now();
  const ttftMs = (tFirstToken ?? tEnd) - tStart;
  const decodeSecs = Math.max((tEnd - (tFirstToken ?? tStart)) / 1000, 1e-4);
  const tokPerSec =
    completionTokens > 1
      ? (completionTokens - 1) / decodeSecs
      : completionTokens / Math.max((tEnd - tStart) / 1000, 1e-4);

  callbacks.onDone({
    ttftMs,
    tokPerSec,
    promptTokens,
    cachedTokens,
    completionTokens,
    thinkingDurationMs:
      tThinkingStart !== null
        ? (tThinkingEnd ?? tEnd) - tThinkingStart
        : undefined,
    finishReason,
    stateId: savedStateId,
    responseId,
  });
}

async function extractErrorMessage(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { error?: { message?: string } };
    if (body.error?.message) {
      return `${res.status}: ${body.error.message}`;
    }
  } catch {
    // fall through
  }
  return `HTTP ${res.status} ${res.statusText}`;
}

async function consumeSse(
  res: Response,
  onEvent: (eventName: string, data: string) => void,
): Promise<void> {
  const reader = res.body?.getReader();
  if (!reader) return;

  const decoder = new TextDecoder();
  let buffer = "";
  let currentEvent = "message";
  let dataLines: string[] = [];

  const flushEvent = () => {
    if (dataLines.length > 0) {
      const payload = dataLines.join("\n");
      const ev = currentEvent;
      dataLines = [];
      currentEvent = "message";
      if (payload) {
        onEvent(ev, payload);
      }
    } else {
      currentEvent = "message";
    }
  };

  const processLine = (rawLine: string) => {
    const line = rawLine.replace(/\r$/, "");
    if (line === "") {
      flushEvent();
      return;
    }
    if (line.startsWith(":")) {
      return;
    }
    if (line.startsWith("event:")) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const value = line.slice(5);
      dataLines.push(value.startsWith(" ") ? value.slice(1) : value);
    }
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let nlIdx: number;
      while ((nlIdx = buffer.indexOf("\n")) !== -1) {
        processLine(buffer.slice(0, nlIdx));
        buffer = buffer.slice(nlIdx + 1);
      }
    }
    // Flush any remaining multi-byte UTF-8 tail and final event lacking a trailing newline.
    buffer += decoder.decode();
    if (buffer.length > 0) {
      for (const line of buffer.split("\n")) {
        processLine(line);
      }
    }
    flushEvent();
  } finally {
    reader.releaseLock();
  }
}
