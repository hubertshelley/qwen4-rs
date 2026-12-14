import { Download, Film, Loader2, Plus, Sparkles, Trash2, Wand2 } from "lucide-react";
import { useState } from "react";

type ContentCategory = "bedtimeStory" | "pictureBook" | "nurseryRhyme";
type KenBurnsMotion = "zoomIn" | "zoomOut" | "panLeft" | "panRight" | "static";
type SceneRenderMode = "kenBurns" | "ltxI2vLoop" | "ltxI2v" | "ltxT2v";

interface SceneSpec {
  sceneId: string;
  title: string;
  visualPrompt: string;
  durationSecs: number;
  motion: KenBurnsMotion;
  renderMode: SceneRenderMode;
  narration?: string;
  dialogues: { speaker: string; text: string; emotion?: string; pauseAfterMs: number }[];
}

interface EpisodeStoryboard {
  title: string;
  category: ContentCategory;
  language: string;
  targetAge: string;
  musicPrompt: string;
  lyrics?: string;
  bpm?: number;
  characters: { name: string; ttsEngine: "voxCpm" | "indexTts"; voiceInstruct?: string }[];
  scenes: SceneSpec[];
}

const PRESETS: Record<ContentCategory, EpisodeStoryboard> = {
  bedtimeStory: {
    title: "Little Bear's Starry Night",
    category: "bedtimeStory",
    language: "en",
    targetAge: "2-5",
    musicPrompt: "gentle music box lullaby, warm soft piano, calm 64 bpm",
    bpm: 64,
    characters: [
      {
        name: "Narrator",
        ttsEngine: "voxCpm",
        voiceInstruct: "warm gentle bedtime storyteller, slow soothing pace",
      },
    ],
    scenes: [
      {
        sceneId: "scene_01",
        title: "Silver Moonrise",
        visualPrompt: "watercolor children's picture book, cozy cabin window with glowing silver moon",
        durationSecs: 4,
        motion: "zoomIn",
        renderMode: "ltxI2vLoop",
        narration: "Goodnight little bear. The silver moon is smiling over the quiet pines.",
        dialogues: [],
      },
      {
        sceneId: "scene_02",
        title: "Counting Fireflies",
        visualPrompt: "warm storybook illustration, sleepy baby bear watching golden fireflies drift slowly",
        durationSecs: 4,
        motion: "panRight",
        renderMode: "kenBurns",
        narration: "One, two, three sleepy stars twinkle softly in the dark blue sky.",
        dialogues: [],
      },
      {
        sceneId: "scene_03",
        title: "Sweet Dreams",
        visualPrompt: "soft pastel watercolor, little bear curled under a patchwork quilt asleep",
        durationSecs: 4,
        motion: "static",
        renderMode: "ltxI2vLoop",
        narration: "Close your eyes, little bear. Sweet dreams until the morning sun.",
        dialogues: [],
      },
    ],
  },
  pictureBook: {
    title: "Pip the Fox Finds a Rainbow",
    category: "pictureBook",
    language: "en",
    targetAge: "3-6",
    musicPrompt: "playful acoustic ukulele, light glockenspiel, cheerful storybook 98 bpm",
    bpm: 98,
    characters: [
      { name: "Narrator", ttsEngine: "voxCpm", voiceInstruct: "bright cheerful storybook narrator" },
      { name: "Pip", ttsEngine: "indexTts", voiceInstruct: "curious playful young fox" },
    ],
    scenes: [
      {
        sceneId: "scene_01",
        title: "After the Rain",
        visualPrompt: "2D gouache picture book, cheerful orange fox cub stepping out after spring rain",
        durationSecs: 4,
        motion: "zoomOut",
        renderMode: "kenBurns",
        narration: "After the gentle rain stopped, Pip the little fox peeked outside.",
        dialogues: [],
      },
      {
        sceneId: "scene_02",
        title: "Seven Bright Colors",
        visualPrompt: "2D picture book illustration, fox cub pointing happily at a bright rainbow over green hills",
        durationSecs: 4,
        motion: "panLeft",
        renderMode: "ltxI2v",
        narration: "Look up in the sky! Red, orange, yellow, green, and blue!",
        dialogues: [],
      },
    ],
  },
  nurseryRhyme: {
    title: "Twinkle Little Forest Star",
    category: "nurseryRhyme",
    language: "en",
    targetAge: "1-4",
    musicPrompt: "cheerful kids nursery rhyme, xylophone, ukulele, playful female vocal, 112 bpm",
    lyrics: "[verse]\nTwinkle twinkle forest star\nShining brightly where you are\n[chorus]\nClap your hands and count to three\nDance beneath the willow tree",
    bpm: 112,
    characters: [{ name: "Singer", ttsEngine: "voxCpm" }],
    scenes: [
      {
        sceneId: "scene_01",
        title: "Twinkle Verse",
        visualPrompt: "colorful flat 2D children's animation, smiling cartoon star dancing above woodland animals",
        durationSecs: 4,
        motion: "zoomIn",
        renderMode: "ltxI2vLoop",
        narration: "Twinkle twinkle forest star, shining brightly where you are!",
        dialogues: [],
      },
      {
        sceneId: "scene_02",
        title: "Clap Chorus",
        visualPrompt: "2D vector kids cartoon, bunny and bear clapping hands happily under a willow tree",
        durationSecs: 4,
        motion: "panRight",
        renderMode: "ltxI2vLoop",
        narration: "Clap your hands and count to three, dance beneath the willow tree!",
        dialogues: [],
      },
    ],
  },
};

export interface KidsPageProps {
  onModelActivity?: () => void;
}

export function KidsPage({ onModelActivity }: KidsPageProps) {
  const [storyboard, setStoryboard] = useState<EpisodeStoryboard>(PRESETS.bedtimeStory);
  const [topic, setTopic] = useState("A sleepy little bear counting stars before bed");
  const [offlineMode, setOfflineMode] = useState(true);
  const [burnSubtitles, setBurnSubtitles] = useState(true);
  const [generatingScript, setGeneratingScript] = useState(false);
  const [rendering, setRendering] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [artifactUrl, setArtifactUrl] = useState<string | null>(null);

  const loadPreset = (cat: ContentCategory) => {
    setStoryboard(structuredClone(PRESETS[cat]));
    setError(null);
  };

  const handleGenerateStoryboard = async () => {
    setGeneratingScript(true);
    setError(null);
    try {
      const schemaResp = await fetch("/v1/kids/schema");
      if (!schemaResp.ok) throw new Error("Failed to load storyboard JSON schema");
      const schema = await schemaResp.json();
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "qwen4-35b-a3b",
          temperature: 0.7,
          messages: [
            {
              role: "system",
              content:
                "You are an award-winning preschool children's animation writer. Output a warm, gentle, 100% original storyboard for ages 2-6.",
            },
            {
              role: "user",
              content: `Create a ${storyboard.category} storyboard in '${storyboard.language}' for ages ${storyboard.targetAge} about: '${topic}' with 4 scenes.`,
            },
          ],
          response_format: {
            type: "json_schema",
            json_schema: { name: "episode_storyboard", strict: true, schema },
          },
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data?.error?.message ?? `HTTP ${resp.status}`);
      const content = data?.choices?.[0]?.message?.content;
      if (typeof content !== "string") throw new Error("Missing storyboard JSON from model");
      const parsed = JSON.parse(content) as EpisodeStoryboard;
      setStoryboard(parsed);
      onModelActivity?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setGeneratingScript(false);
    }
  };

  const handleRender = async () => {
    setRendering(true);
    setError(null);
    setArtifactUrl(null);
    setProgress("Submitting kids render job...");
    try {
      const resp = await fetch("/v1/kids/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          storyboard,
          width: 1280,
          height: 720,
          fps: 24,
          burnSubtitles,
          offline: offlineMode,
          serverUrl: window.location.origin,
        }),
      });
      const job = await resp.json();
      if (!resp.ok) throw new Error(job?.error?.message ?? `HTTP ${resp.status}`);
      const jobId = job.id as string;

      for (;;) {
        await new Promise((r) => setTimeout(r, 600));
        const poll = await fetch(`/v1/jobs/${jobId}`);
        const status = await poll.json();
        setProgress(status.message || status.state || "Rendering...");
        if (status.state === "completed" || status.state === "succeeded") {
          const artId = status.artifactId ?? status.artifact_id;
          if (!artId) throw new Error("Render completed without artifact ID");
          setArtifactUrl(`/v1/artifacts/${artId}`);
          setProgress("Episode rendered!");
          onModelActivity?.();
          break;
        }
        if (status.state === "failed" || status.state === "cancelled") {
          throw new Error(status.error || "Render job failed");
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setProgress(null);
    } finally {
      setRendering(false);
    }
  };

  const updateScene = (idx: number, patch: Partial<SceneSpec>) => {
    setStoryboard((prev) => ({
      ...prev,
      scenes: prev.scenes.map((s, i) => (i === idx ? { ...s, ...patch } : s)),
    }));
  };

  const addScene = () => {
    setStoryboard((prev) => ({
      ...prev,
      scenes: [
        ...prev.scenes,
        {
          sceneId: `scene_${String(prev.scenes.length + 1).padStart(2, "0")}`,
          title: `Scene ${prev.scenes.length + 1}`,
          visualPrompt: "warm watercolor picture book scene",
          durationSecs: 4,
          motion: "zoomIn",
          renderMode: "kenBurns",
          narration: "",
          dialogues: [],
        },
      ],
    }));
  };

  const removeScene = (idx: number) => {
    setStoryboard((prev) =>
      prev.scenes.length <= 1
        ? prev
        : { ...prev, scenes: prev.scenes.filter((_, i) => i !== idx) },
    );
  };

  return (
    <div className="h-full overflow-y-auto px-6 py-6">
      <div className="mx-auto max-w-6xl space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-black/10 pb-4 dark:border-white/10">
          <div>
            <h1 className="flex items-center gap-2 text-xl font-semibold tracking-tight">
              <Sparkles className="h-5 w-5 text-[#d97757]" />
              Kids Content Studio
            </h1>
            <p className="text-sm text-neutral-500 dark:text-neutral-400">
              Pure-Rust animated kids content pipeline: Qwen4 Storyboard → VoxCPM / IndexTTS →
              ACE-Music → Cohere ASR Alignment → LTX-2.5 I2V / 2.5D Ken Burns.
            </p>
          </div>
          <div className="flex items-center gap-2">
            {(
              [
                ["bedtimeStory", "Bedtime Story"],
                ["pictureBook", "2D Picture Book"],
                ["nurseryRhyme", "Nursery Rhyme"],
              ] as const
            ).map(([cat, label]) => (
              <button
                key={cat}
                type="button"
                onClick={() => loadPreset(cat)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  storyboard.category === cat
                    ? "bg-[#d97757] text-white"
                    : "border border-black/10 hover:bg-black/5 dark:border-white/10 dark:hover:bg-white/5"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* AI Storyboard Generator Bar */}
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-black/10 bg-black/[0.02] p-4 dark:border-white/10 dark:bg-white/[0.02]">
          <input
            type="text"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="Describe an original kids episode topic..."
            className="min-w-[260px] flex-1 rounded-lg border border-black/10 bg-transparent px-3 py-2 text-sm focus:border-[#d97757] focus:outline-none dark:border-white/10"
          />
          <button
            type="button"
            disabled={generatingScript || !topic.trim()}
            onClick={() => void handleGenerateStoryboard()}
            className="inline-flex items-center gap-2 rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50 dark:bg-white dark:text-neutral-900"
          >
            {generatingScript ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Wand2 className="h-4 w-4" />
            )}
            Generate via Qwen4
          </button>
        </div>

        {error && (
          <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-600 dark:text-red-400">
            {error}
          </div>
        )}

        <div className="grid gap-6 lg:grid-cols-3">
          {/* Episode Settings + Render Controls */}
          <div className="space-y-4 rounded-xl border border-black/10 p-4 dark:border-white/10">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-neutral-500">
              Episode Settings
            </h2>
            <label className="block space-y-1 text-xs">
              <span className="text-neutral-500">Title</span>
              <input
                type="text"
                value={storyboard.title}
                onChange={(e) => setStoryboard({ ...storyboard, title: e.target.value })}
                className="w-full rounded-lg border border-black/10 bg-transparent px-3 py-1.5 text-sm dark:border-white/10"
              />
            </label>
            <div className="grid grid-cols-3 gap-2">
              <label className="block space-y-1 text-xs">
                <span className="text-neutral-500">Language</span>
                <input
                  type="text"
                  value={storyboard.language}
                  onChange={(e) => setStoryboard({ ...storyboard, language: e.target.value })}
                  className="w-full rounded-lg border border-black/10 bg-transparent px-2.5 py-1.5 text-sm dark:border-white/10"
                />
              </label>
              <label className="block space-y-1 text-xs">
                <span className="text-neutral-500">Target Age</span>
                <input
                  type="text"
                  value={storyboard.targetAge}
                  onChange={(e) => setStoryboard({ ...storyboard, targetAge: e.target.value })}
                  className="w-full rounded-lg border border-black/10 bg-transparent px-2.5 py-1.5 text-sm dark:border-white/10"
                />
              </label>
              <label className="block space-y-1 text-xs">
                <span className="text-neutral-500">BPM</span>
                <input
                  type="number"
                  min={40}
                  max={200}
                  value={storyboard.bpm ?? 64}
                  onChange={(e) =>
                    setStoryboard({ ...storyboard, bpm: Number(e.target.value) || 64 })
                  }
                  className="w-full rounded-lg border border-black/10 bg-transparent px-2.5 py-1.5 text-sm dark:border-white/10"
                />
              </label>
            </div>
            <label className="block space-y-1 text-xs">
              <span className="text-neutral-500">ACE-Music Style Prompt</span>
              <textarea
                rows={2}
                value={storyboard.musicPrompt}
                onChange={(e) => setStoryboard({ ...storyboard, musicPrompt: e.target.value })}
                className="w-full rounded-lg border border-black/10 bg-transparent px-3 py-1.5 text-sm dark:border-white/10"
              />
            </label>

            <div className="space-y-2 border-t border-black/10 pt-3 text-xs dark:border-white/10">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={offlineMode}
                  onChange={(e) => setOfflineMode(e.target.checked)}
                />
                <span>Fast Offline Preview (Ken Burns + Subtitles, zero GPU wait)</span>
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={burnSubtitles}
                  onChange={(e) => setBurnSubtitles(e.target.checked)}
                />
                <span>Burn Karaoke / Storybook Subtitles</span>
              </label>
            </div>

            <button
              type="button"
              disabled={rendering}
              onClick={() => void handleRender()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#d97757] px-4 py-2.5 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
            >
              {rendering ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Film className="h-4 w-4" />
              )}
              {rendering ? "Rendering MP4..." : "Render Episode MP4"}
            </button>

            {progress && (
              <p className="text-xs text-neutral-500 dark:text-neutral-400">{progress}</p>
            )}

            {artifactUrl && (
              <div className="space-y-2 pt-2">
                <video
                  src={artifactUrl}
                  controls
                  className="w-full rounded-lg border border-black/10 bg-black dark:border-white/10"
                />
                <a
                  href={artifactUrl}
                  download={`${storyboard.title.toLowerCase().replace(/\s+/g, "_")}.mp4`}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-[#d97757] hover:underline"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Rendered MP4
                </a>
              </div>
            )}
          </div>

          {/* Visual Storyboard Scene Cards */}
          <div className="space-y-4 lg:col-span-2">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-neutral-500">
                Scenes ({storyboard.scenes.length})
              </h2>
              <button
                type="button"
                onClick={addScene}
                className="inline-flex items-center gap-1.5 rounded-lg border border-black/10 px-3 py-1.5 text-xs font-medium hover:bg-black/5 dark:border-white/10 dark:hover:bg-white/5"
              >
                <Plus className="h-3.5 w-3.5" />
                Add Scene
              </button>
            </div>

            {storyboard.scenes.map((scene, idx) => (
              <div
                key={scene.sceneId}
                className="space-y-3 rounded-xl border border-black/10 p-4 dark:border-white/10"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-[#d97757]/15 px-2 py-0.5 font-mono text-xs font-medium text-[#d97757]">
                      #{idx + 1}
                    </span>
                    <input
                      type="text"
                      value={scene.title}
                      onChange={(e) => updateScene(idx, { title: e.target.value })}
                      className="rounded border border-transparent bg-transparent px-1 py-0.5 text-sm font-medium focus:border-black/15 focus:outline-none dark:focus:border-white/15"
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <select
                      value={scene.renderMode}
                      onChange={(e) =>
                        updateScene(idx, { renderMode: e.target.value as SceneRenderMode })
                      }
                      className="rounded border border-black/10 bg-transparent px-2 py-1 text-xs dark:border-white/10"
                    >
                      <option value="kenBurns">2.5D Ken Burns</option>
                      <option value="ltxI2vLoop">LTX I2V Loop</option>
                      <option value="ltxI2v">LTX I2V</option>
                      <option value="ltxT2v">LTX T2V</option>
                    </select>
                    <select
                      value={scene.motion}
                      onChange={(e) =>
                        updateScene(idx, { motion: e.target.value as KenBurnsMotion })
                      }
                      className="rounded border border-black/10 bg-transparent px-2 py-1 text-xs dark:border-white/10"
                    >
                      <option value="zoomIn">Zoom In</option>
                      <option value="zoomOut">Zoom Out</option>
                      <option value="panLeft">Pan Left</option>
                      <option value="panRight">Pan Right</option>
                      <option value="static">Static</option>
                    </select>
                    <input
                      type="number"
                      min={1}
                      max={60}
                      step={0.5}
                      value={scene.durationSecs}
                      onChange={(e) =>
                        updateScene(idx, { durationSecs: Math.max(1, Number(e.target.value) || 4) })
                      }
                      className="w-16 rounded border border-black/10 bg-transparent px-2 py-1 text-xs dark:border-white/10"
                    />
                    <span className="text-xs text-neutral-400">s</span>
                    <button
                      type="button"
                      onClick={() => removeScene(idx)}
                      className="rounded p-1 text-neutral-400 hover:text-red-500"
                      title="Remove scene"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                <label className="block space-y-1 text-xs">
                  <span className="text-neutral-500">Visual Prompt</span>
                  <textarea
                    rows={2}
                    value={scene.visualPrompt}
                    onChange={(e) => updateScene(idx, { visualPrompt: e.target.value })}
                    className="w-full rounded-lg border border-black/10 bg-transparent px-3 py-1.5 text-sm dark:border-white/10"
                  />
                </label>
                <label className="block space-y-1 text-xs">
                  <span className="text-neutral-500">Narration / Subtitle</span>
                  <textarea
                    rows={2}
                    value={scene.narration ?? ""}
                    onChange={(e) => updateScene(idx, { narration: e.target.value })}
                    className="w-full rounded-lg border border-black/10 bg-transparent px-3 py-1.5 text-sm dark:border-white/10"
                  />
                </label>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
