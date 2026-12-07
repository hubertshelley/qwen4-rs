import { RotateCcw, X } from "lucide-react";
import {
  DEFAULT_JSON_SCHEMA,
  DEFAULT_SETTINGS,
  type ApiMode,
  type ChatSettings,
  type ReasoningEffortChoice,
} from "../types";

const SCHEMA_PRESETS: Record<string, string> = {
  Summary: DEFAULT_JSON_SCHEMA,
  CityInfo: JSON.stringify(
    {
      type: "object",
      properties: {
        city: { type: "string" },
        country: { type: "string" },
        population_millions: { type: "number" },
        landmark: { type: "string" },
      },
      required: ["city", "country", "population_millions", "landmark"],
      additionalProperties: false,
    },
    null,
    2,
  ),
};

export function SettingsDrawer({
  open,
  apiMode,
  settings,
  onChange,
  onClose,
}: {
  open: boolean;
  apiMode: ApiMode;
  settings: ChatSettings;
  onChange: (next: ChatSettings) => void;
  onClose: () => void;
}) {
  if (!open) return null;

  const update = <K extends keyof ChatSettings>(
    key: K,
    val: ChatSettings[K],
  ) => {
    onChange({ ...settings, [key]: val });
  };

  let schemaValid = true;
  if (settings.jsonSchemaEnabled) {
    try {
      JSON.parse(settings.jsonSchemaText);
    } catch {
      schemaValid = false;
    }
  }

  return (
    <>
      <div
        className="fixed inset-0 z-20 bg-black/25 lg:hidden"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside className="fixed inset-y-0 right-0 z-30 flex h-full w-80 max-w-[90vw] shrink-0 flex-col border-l border-[#E5E2D9] bg-[#F0EEE6] text-sm shadow-xl lg:static lg:z-auto lg:shadow-none dark:border-[#3A3935] dark:bg-[#1F1E1C]">
        <div className="flex items-center justify-between border-b border-[#E5E2D9] px-4 py-3 dark:border-[#3A3935]">
          <span className="font-serif-editorial text-base font-medium">
            Parameters
          </span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              title="Reset to defaults"
              aria-label="Reset parameters to defaults"
              onClick={() =>
                onChange({ ...DEFAULT_SETTINGS, apiKey: settings.apiKey })
              }
              className="rounded-lg p-1.5 text-[#6B685E] transition hover:bg-black/5 hover:text-[#141413] dark:text-[#A6A39A] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
            <button
              type="button"
              title="Close parameters"
              aria-label="Close parameters"
              onClick={onClose}
              className="rounded-lg p-1.5 text-[#6B685E] transition hover:bg-black/5 hover:text-[#141413] dark:text-[#A6A39A] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-4">
        {/* System prompt */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-[#6B685E] dark:text-[#A6A39A]">
            System Prompt
          </label>
          <textarea
            rows={3}
            value={settings.systemPrompt}
            onChange={(e) => update("systemPrompt", e.target.value)}
            placeholder="Set tone, persona, or constraints..."
            className="w-full resize-none rounded-xl border border-[#DFDCD2] bg-[#FAF9F5] px-3 py-2 text-xs outline-none focus:border-[#D97757] dark:border-[#3D3C38] dark:bg-[#2A2926] dark:focus:border-[#D97757]"
          />
        </div>

        {/* Reasoning effort */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-[#6B685E] dark:text-[#A6A39A]">
            Thinking / Reasoning Effort
          </label>
          <div className="grid grid-cols-5 gap-1 rounded-xl border border-[#DFDCD2] bg-[#E7E4DA]/70 p-1 dark:border-[#3D3C38] dark:bg-[#2A2926]">
            {(
              ["auto", "off", "low", "high", "xhigh"] as ReasoningEffortChoice[]
            ).map((eff) => (
              <button
                key={eff}
                type="button"
                onClick={() => update("reasoningEffort", eff)}
                className={`rounded-lg py-1 text-xs font-medium transition ${
                  settings.reasoningEffort === eff
                    ? "bg-[#FAF9F5] text-[#141413] shadow-xs dark:bg-[#3B3A36] dark:text-[#F4F3EE]"
                    : "text-[#6B685E] hover:text-[#141413] dark:text-[#A6A39A] dark:hover:text-[#F4F3EE]"
                }`}
              >
                {eff}
              </button>
            ))}
          </div>
        </div>

        {/* Temperature */}
        <div>
          <div className="mb-1 flex justify-between text-xs">
            <label
              htmlFor="qwen4-param-temperature"
              className="text-[#6B685E] dark:text-[#A6A39A]"
            >
              Temperature
            </label>
            <span className="font-mono">{settings.temperature.toFixed(2)}</span>
          </div>
          <input
            id="qwen4-param-temperature"
            type="range"
            min={0}
            max={2}
            step={0.05}
            value={settings.temperature}
            onChange={(e) => update("temperature", Number(e.target.value))}
            className="w-full accent-[#D97757]"
          />
        </div>

        {/* Top-P */}
        <div>
          <div className="mb-1 flex justify-between text-xs">
            <label
              htmlFor="qwen4-param-top-p"
              className="text-[#6B685E] dark:text-[#A6A39A]"
            >
              Top-P
            </label>
            <span className="font-mono">{settings.topP.toFixed(2)}</span>
          </div>
          <input
            id="qwen4-param-top-p"
            type="range"
            min={0.05}
            max={1}
            step={0.05}
            value={settings.topP}
            onChange={(e) => update("topP", Number(e.target.value))}
            className="w-full accent-[#D97757]"
          />
        </div>

        {/* Max Tokens */}
        <div>
          <div className="mb-1 flex justify-between text-xs">
            <label
              htmlFor="qwen4-param-max-tokens"
              className="text-[#6B685E] dark:text-[#A6A39A]"
            >
              Max Tokens
            </label>
            <span className="font-mono">
              {settings.maxTokens >= 1024 && settings.maxTokens % 1024 === 0
                ? `${settings.maxTokens / 1024}K (${settings.maxTokens})`
                : settings.maxTokens}
            </span>
          </div>
          <input
            id="qwen4-param-max-tokens"
            type="range"
            min={512}
            max={131072}
            step={512}
            value={settings.maxTokens}
            onChange={(e) => update("maxTokens", Number(e.target.value))}
            className="w-full accent-[#D97757]"
          />
          <div className="mt-1.5 grid grid-cols-4 gap-1">
            {[
              { label: "8K", value: 8192 },
              { label: "32K", value: 32768 },
              { label: "64K", value: 65536 },
              { label: "128K", value: 131072 },
            ].map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() => update("maxTokens", preset.value)}
                className={`rounded-lg py-0.5 text-[11px] font-medium transition ${
                  settings.maxTokens === preset.value
                    ? "bg-[#D97757] text-white"
                    : "border border-[#DFDCD2] bg-[#FAF9F5] text-[#6B685E] hover:border-[#D97757]/60 hover:text-[#141413] dark:border-[#3D3C38] dark:bg-[#2A2926] dark:text-[#A6A39A] dark:hover:text-[#F4F3EE]"
                }`}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        {/* Penalties (OpenAI Chat / Responses only) */}
        <div
          className={`grid grid-cols-2 gap-3 ${apiMode === "anthropic" ? "opacity-55" : ""}`}
        >
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <label
                htmlFor="qwen4-param-presence"
                className="text-[#6B685E] dark:text-[#A6A39A]"
              >
                Presence{apiMode === "anthropic" ? " (OpenAI)" : ""}
              </label>
              <span className="font-mono">
                {settings.presencePenalty.toFixed(1)}
              </span>
            </div>
            <input
              id="qwen4-param-presence"
              type="range"
              min={-2}
              max={2}
              step={0.1}
              disabled={apiMode === "anthropic"}
              value={settings.presencePenalty}
              onChange={(e) =>
                update("presencePenalty", Number(e.target.value))
              }
              className="w-full accent-[#D97757]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <label
                htmlFor="qwen4-param-frequency"
                className="text-[#6B685E] dark:text-[#A6A39A]"
              >
                Frequency{apiMode === "anthropic" ? " (OpenAI)" : ""}
              </label>
              <span className="font-mono">
                {settings.frequencyPenalty.toFixed(1)}
              </span>
            </div>
            <input
              id="qwen4-param-frequency"
              type="range"
              min={-2}
              max={2}
              step={0.1}
              disabled={apiMode === "anthropic"}
              value={settings.frequencyPenalty}
              onChange={(e) =>
                update("frequencyPenalty", Number(e.target.value))
              }
              className="w-full accent-[#D97757]"
            />
          </div>
        </div>

        {/* Save State Toggle */}
        <label className="flex cursor-pointer items-center justify-between rounded-xl border border-[#DFDCD2] bg-[#FAF9F5] px-3 py-2.5 dark:border-[#3D3C38] dark:bg-[#2A2926]">
          <div>
            <div className="text-xs font-medium">Persist GPU State</div>
            <div className="text-[11px] text-[#6B685E] dark:text-[#A6A39A]">
              Enables zero-prefill Fork Branch per reply
            </div>
          </div>
          <input
            type="checkbox"
            checked={settings.saveState}
            onChange={(e) => update("saveState", e.target.checked)}
            className="h-4 w-4 accent-[#D97757]"
          />
        </label>

        {/* JSON Schema Structured Output */}
        <div className="rounded-xl border border-[#DFDCD2] bg-[#FAF9F5] p-3 dark:border-[#3D3C38] dark:bg-[#2A2926]">
          <label className="flex cursor-pointer items-center justify-between">
            <div>
              <div className="text-xs font-medium">
                JSON Schema (llguidance)
              </div>
              <div className="text-[11px] text-[#6B685E] dark:text-[#A6A39A]">
                Constrained Lightning MTP decoding
              </div>
            </div>
            <input
              type="checkbox"
              checked={settings.jsonSchemaEnabled}
              onChange={(e) => update("jsonSchemaEnabled", e.target.checked)}
              className="h-4 w-4 accent-[#D97757]"
            />
          </label>
          {settings.jsonSchemaEnabled && (
            <div className="mt-2.5 space-y-2">
              <div className="flex gap-1.5">
                {Object.entries(SCHEMA_PRESETS).map(([label, schema]) => (
                  <button
                    key={label}
                    type="button"
                    onClick={() => update("jsonSchemaText", schema)}
                    className="rounded-md bg-[#E7E4DA] px-2 py-0.5 text-[11px] font-medium transition hover:bg-[#DDD9CD] dark:bg-[#3A3935] dark:hover:bg-[#474641]"
                  >
                    {label}
                  </button>
                ))}
              </div>
              <textarea
                rows={7}
                value={settings.jsonSchemaText}
                onChange={(e) => update("jsonSchemaText", e.target.value)}
                spellCheck={false}
                className={`w-full rounded-lg border bg-white p-2 font-mono text-[11px] outline-none dark:bg-[#1F1E1C] ${
                  schemaValid
                    ? "border-[#DFDCD2] dark:border-[#3D3C38]"
                    : "border-red-500"
                }`}
              />
              {!schemaValid && (
                <p className="text-[11px] text-red-500">
                  Invalid JSON syntax in schema
                </p>
              )}
            </div>
          )}
        </div>

        {/* Optional Bearer API Key */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-[#6B685E] dark:text-[#A6A39A]">
            API Key (optional, session only)
          </label>
          <input
            type="password"
            value={settings.apiKey}
            onChange={(e) => update("apiKey", e.target.value)}
            placeholder="Bearer / x-api-key if configured"
            className="w-full rounded-xl border border-[#DFDCD2] bg-[#FAF9F5] px-3 py-2 text-xs outline-none focus:border-[#D97757] dark:border-[#3D3C38] dark:bg-[#2A2926] dark:focus:border-[#D97757]"
          />
        </div>
      </div>
      </aside>
    </>
  );
}
