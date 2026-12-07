import { RotateCcw, X } from "lucide-react";
import {
  DEFAULT_JSON_SCHEMA,
  DEFAULT_SETTINGS,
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
  settings,
  onChange,
  onClose,
}: {
  open: boolean;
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
    <aside className="flex h-full w-80 shrink-0 flex-col border-l border-black/10 bg-[#f9f9f9] text-sm dark:border-white/10 dark:bg-[#171717]">
      <div className="flex items-center justify-between border-b border-black/10 px-4 py-3 dark:border-white/10">
        <span className="font-semibold">Parameters</span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            title="Reset to defaults"
            onClick={() =>
              onChange({ ...DEFAULT_SETTINGS, apiKey: settings.apiKey })
            }
            className="rounded-lg p-1.5 text-neutral-500 transition hover:bg-black/5 hover:text-neutral-900 dark:hover:bg-white/10 dark:hover:text-white"
          >
            <RotateCcw className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-neutral-500 transition hover:bg-black/5 hover:text-neutral-900 dark:hover:bg-white/10 dark:hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-4">
        {/* System prompt */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-neutral-500 dark:text-neutral-400">
            System Prompt / Instructions
          </label>
          <textarea
            rows={3}
            value={settings.systemPrompt}
            onChange={(e) => update("systemPrompt", e.target.value)}
            placeholder="Optional system instruction..."
            className="w-full resize-none rounded-xl border border-black/10 bg-white px-3 py-2 text-xs outline-none focus:border-neutral-400 dark:border-white/10 dark:bg-[#212121] dark:focus:border-white/30"
          />
        </div>

        {/* Reasoning effort */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-neutral-500 dark:text-neutral-400">
            Reasoning Effort
          </label>
          <div className="grid grid-cols-5 gap-1 rounded-xl bg-black/5 p-1 dark:bg-white/5">
            {(
              ["auto", "off", "low", "high", "xhigh"] as ReasoningEffortChoice[]
            ).map((eff) => (
              <button
                key={eff}
                type="button"
                onClick={() => update("reasoningEffort", eff)}
                className={`rounded-lg py-1 text-xs font-medium transition ${
                  settings.reasoningEffort === eff
                    ? "bg-white text-neutral-900 shadow-xs dark:bg-[#2f2f2f] dark:text-white"
                    : "text-neutral-500 hover:text-neutral-800 dark:text-neutral-400 dark:hover:text-white"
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
            <span className="text-neutral-500 dark:text-neutral-400">
              Temperature
            </span>
            <span className="font-mono">{settings.temperature.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={2}
            step={0.05}
            value={settings.temperature}
            onChange={(e) => update("temperature", Number(e.target.value))}
            className="w-full accent-neutral-900 dark:accent-white"
          />
        </div>

        {/* Top-P */}
        <div>
          <div className="mb-1 flex justify-between text-xs">
            <span className="text-neutral-500 dark:text-neutral-400">Top-P</span>
            <span className="font-mono">{settings.topP.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.05}
            max={1}
            step={0.05}
            value={settings.topP}
            onChange={(e) => update("topP", Number(e.target.value))}
            className="w-full accent-neutral-900 dark:accent-white"
          />
        </div>

        {/* Max Tokens */}
        <div>
          <div className="mb-1 flex justify-between text-xs">
            <span className="text-neutral-500 dark:text-neutral-400">
              Max Tokens
            </span>
            <span className="font-mono">{settings.maxTokens}</span>
          </div>
          <input
            type="range"
            min={64}
            max={16384}
            step={64}
            value={settings.maxTokens}
            onChange={(e) => update("maxTokens", Number(e.target.value))}
            className="w-full accent-neutral-900 dark:accent-white"
          />
        </div>

        {/* Penalties */}
        <div className="grid grid-cols-2 gap-3">
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-neutral-500 dark:text-neutral-400">
                Presence
              </span>
              <span className="font-mono">
                {settings.presencePenalty.toFixed(1)}
              </span>
            </div>
            <input
              type="range"
              min={-2}
              max={2}
              step={0.1}
              value={settings.presencePenalty}
              onChange={(e) =>
                update("presencePenalty", Number(e.target.value))
              }
              className="w-full accent-neutral-900 dark:accent-white"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-neutral-500 dark:text-neutral-400">
                Frequency
              </span>
              <span className="font-mono">
                {settings.frequencyPenalty.toFixed(1)}
              </span>
            </div>
            <input
              type="range"
              min={-2}
              max={2}
              step={0.1}
              value={settings.frequencyPenalty}
              onChange={(e) =>
                update("frequencyPenalty", Number(e.target.value))
              }
              className="w-full accent-neutral-900 dark:accent-white"
            />
          </div>
        </div>

        {/* Save State Toggle (for /v1/state/fork branching) */}
        <label className="flex cursor-pointer items-center justify-between rounded-xl border border-black/10 px-3 py-2.5 dark:border-white/10">
          <div>
            <div className="text-xs font-medium">Persist GPU State</div>
            <div className="text-[11px] text-neutral-500 dark:text-neutral-400">
              Enables zero-prefill Fork Branch per reply
            </div>
          </div>
          <input
            type="checkbox"
            checked={settings.saveState}
            onChange={(e) => update("saveState", e.target.checked)}
            className="h-4 w-4 accent-neutral-900 dark:accent-white"
          />
        </label>

        {/* JSON Schema Structured Output */}
        <div className="rounded-xl border border-black/10 p-3 dark:border-white/10">
          <label className="flex cursor-pointer items-center justify-between">
            <div>
              <div className="text-xs font-medium">
                JSON Schema (llguidance)
              </div>
              <div className="text-[11px] text-neutral-500 dark:text-neutral-400">
                Constrained Lightning MTP decoding
              </div>
            </div>
            <input
              type="checkbox"
              checked={settings.jsonSchemaEnabled}
              onChange={(e) => update("jsonSchemaEnabled", e.target.checked)}
              className="h-4 w-4 accent-neutral-900 dark:accent-white"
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
                    className="rounded-md bg-black/5 px-2 py-0.5 text-[11px] font-medium hover:bg-black/10 dark:bg-white/10 dark:hover:bg-white/15"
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
                className={`w-full rounded-lg border bg-white p-2 font-mono text-[11px] outline-none dark:bg-[#212121] ${
                  schemaValid
                    ? "border-black/10 dark:border-white/10"
                    : "border-red-500"
                }`}
              />
              {!schemaValid && (
                <p className="text-[11px] text-red-400">
                  Invalid JSON syntax in schema
                </p>
              )}
            </div>
          )}
        </div>

        {/* Optional Bearer API Key */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-neutral-500 dark:text-neutral-400">
            API Key (optional, session only)
          </label>
          <input
            type="password"
            value={settings.apiKey}
            onChange={(e) => update("apiKey", e.target.value)}
            placeholder="Bearer token if server sets --api-key"
            className="w-full rounded-xl border border-black/10 bg-white px-3 py-2 text-xs outline-none focus:border-neutral-400 dark:border-white/10 dark:bg-[#212121] dark:focus:border-white/30"
          />
        </div>
      </div>
    </aside>
  );
}
