// The Rust root on the real macOS host (`nsh test --target macos`), with a
// `tensa serve` (or a stand-in) on 127.0.0.1:8420 (or `TENSA_SERVER_URL`):
// screenshots of the shell with a streamed reply, the settings, the Runtime
// page, the Speech page with a generated clip, the Transcribe, Music, Video,
// SVG pages, in light and dark. Not run by `make studio-native-test`:
// it needs the `nsh` CLI and the server.
import { expect, open, test } from "nsh/test";

test("the pages on macOS", async () => {
  const app = await open(".", { width: 1180, height: 760, network: "live" });
  await app.waitFor("STUDIO");
  // The welcome screen the web Studio shows before a chat starts.
  await app.press("role:button[New chat]");
  await app.waitFor("role:button[Write safe Rust]");
  await app.screenshot("target/chat-welcome-light.png");
  await app.type("text:How can I help you today?", "Explain Rust's borrow checker in three bullets.");
  await app.press("role:button[Send]");
  // The reply is whole once Send stands in Stop's place again (the stand-in
  // answers at once, so Stop itself may be gone before a sample sees it).
  await app.waitFor("role:button[Send]", { timeout: 60_000 });
  // The reply is whole once its stats line is there (TTFT · tok/s · tokens).
  await app.waitUntil(() => app.texts().some((t) => t.includes("tok/s") && t.includes("TTFT")));
  await app.screenshot("target/chat-light.png");
  // A JavaScript block runs in the hidden web view, as the web's browser worker does.
  await app.type("text:How can I help you today?", "show js");
  await app.press("role:button[Send]");
  // The reply is whole once Send stands in Stop's place again (the stand-in
  // answers at once, so Stop itself may be gone before a sample sees it).
  await app.waitFor("role:button[Send]", { timeout: 60_000 });
  // The reply is whole once its stats line is there (TTFT · tok/s · tokens).
  await app.waitUntil(() => app.texts().some((t) => t.includes("tok/s") && t.includes("TTFT")));
  await app.press("role:button[Run] >> nth=1");
  await app.waitUntil(() => app.texts().some((t) => t.includes("JavaScriptCore")));
  await app.waitUntil(() => app.texts().includes("HI"));
  await app.screenshot("target/chat-run-light.png");
  // A TypeScript block is stripped in-process, then runs the same way.
  await app.type("text:How can I help you today?", "show ts");
  await app.press("role:button[Send]");
  // The reply is whole once Send stands in Stop's place again (the stand-in
  // answers at once, so Stop itself may be gone before a sample sees it).
  await app.waitFor("role:button[Send]", { timeout: 60_000 });
  // The reply is whole once its stats line is there (TTFT · tok/s · tokens).
  await app.waitUntil(() => app.texts().some((t) => t.includes("tok/s") && t.includes("TTFT")));
  await app.press("role:button[Run] >> nth=2");
  await app.waitUntil(() => app.texts().some((t) => t.includes("JavaScriptCore (TS)")));
  await app.waitUntil(() => app.texts().includes("3"));
  await app.screenshot("target/chat-run-ts-light.png");
  // A React block opens in Preview on the offline React, its console captured.
  await app.type("text:How can I help you today?", "show jsx");
  await app.press("role:button[Send]");
  // The reply is whole once Send stands in Stop's place again (the stand-in
  // answers at once, so Stop itself may be gone before a sample sees it).
  await app.waitFor("role:button[Send]", { timeout: 60_000 });
  await app.waitUntil(() => app.texts().some((t) => t.includes("Console (1)")), { timeout: 20_000 });
  await app.press("role:button[Toggle the console]");
  await app.waitUntil(() => app.texts().includes("hello from jsx"));
  await app.screenshot("target/chat-run-jsx-light.png");
  // The web's expanded artifact view, with its reload and close.
  await app.press("role:button[Expand artifact view]");
  await app.waitFor("text:REACT ARTIFACT", { timeout: 10_000 });
  await app.waitFor("role:button[Close expanded view]", { timeout: 10_000 });
  await app.screenshot("target/chat-artifact-expanded-light.png");
  await app.press("role:button[Close expanded view]");
  await app.waitUntil(() => !app.texts().some((t) => t.includes("REACT ARTIFACT")), { timeout: 10_000 });
  // The web's Reload preview: the console is cleared and the page loads again,
  // writing its line anew (the panel only comes back once the page writes).
  await app.press("role:button[Reload preview]");
  await app.waitUntil(() => app.texts().some((t) => t.includes("Console (1)")), { timeout: 20_000 });
  await app.waitUntil(() => app.texts().includes("hello from jsx"), { timeout: 20_000 });
  // An HTML block cut off before its closing tags gets the web's warning, and its View Code.
  await app.type("text:How can I help you today?", "show truncated html");
  await app.press("role:button[Send]");
  // The reply is whole once Send stands in Stop's place again (the stand-in
  // answers at once, so Stop itself may be gone before a sample sees it).
  await app.waitFor("role:button[Send]", { timeout: 60_000 });
  const cutOff = "HTML appears incomplete (truncated before closing tags). Increase Max Tokens or click Continue below.";
  await app.waitFor(`text:${cutOff}`, { timeout: 20_000 });
  await app.screenshot("target/chat-html-truncated-light.png");
  await app.press("role:button[View Code]");
  await app.waitFor(`text:${cutOff}`, { state: "gone" });
  await app.press("label:Settings");
  await app.waitFor("label:Max tokens");
  await app.screenshot("target/settings-light.png");
  await app.press("role:button[Close parameters]");
  await app.waitFor("role:button[Close parameters]", { state: "gone" });
  await app.press("role:button[Runtime]");
  await app.waitFor("Unload All Idle");
  await app.screenshot("target/runtime-light.png");
  // The Decide page: the questions as the web's defaults, and the answers.
  await app.press("role:button[Decide]");
  await app.waitFor("text:Strands Decider v2");
  await app.screenshot("target/decide-light.png");
  await app.press("role:button[Run Questions]");
  await app.waitUntil(() => app.texts().some((t) => t.includes("billing · conf 91.0%")), { timeout: 20_000 });
  await app.screenshot("target/decide-answer-light.png");
  await app.press("role:button[Speech]");
  await app.waitFor("text:Speech Studio");
  await app.clear("label:Paste prose, poetry, or dialogue here…");
  await app.type(
    "label:Paste prose, poetry, or dialogue here…",
    "Welcome to Tensa Studio. Every model runs on this machine.",
  );
  await app.press("role:button[Generate & Save WAV]");
  await app.waitFor("text:Welcome to Tensa Studio. Every model runs on this machine.", { timeout: 60_000 });
  // The clip plays: the Output card's button says Pause (the web's player).
  await app.waitUntil(() => app.texts().includes("Pause"), { timeout: 20_000 });
  await app.screenshot("target/speech-light.png");
  // IndexTTS brings the director script's inline controls and cheatsheet.
  await app.press("role:button[IndexTTS-2.5]");
  await app.waitFor("text:Inline Control Syntax Cheatsheet");
  // The web's Speaker Voice card: its voice list or the word that there is
  // none, and the zero-shot reference; said here when there is no voice.
  await app.waitFor("text:01 · Speaker Voice");
  await app.waitFor("role:button[Zero-shot Ref WAV]");
  // The first registered voice is chosen by itself, as the web's list does.
  await app.waitUntil(() => app.texts().includes("warm-narrator"));
  await app.screenshot("target/speech-indextts-voice-light.png");
  // Further down: the action strip, the emotions and the sampling.
  await app.scroll("text:Expressive Director Script", 1100);
  await app.scroll("text:03 · 8-Class Emotion Mixer", 1100);
  await app.wait(500);
  await app.screenshot("target/speech-indextts-below-light.png");
  await app.press("role:button[Inline Control Syntax Cheatsheet]");
  await app.waitFor("text:— 8-class emotion blend");
  await app.screenshot("target/speech-indextts-light.png");
  // The LoRA recording studio with the web's teleprompter booth.
  await app.press("role:button[LoRA Recording Studio]");
  await app.waitFor("text:Datasets", { timeout: 10_000 });
  await app.waitFor("label:my-voice", { timeout: 10_000 });
  await app.press("label:my-voice");
  await app.waitFor("role:button[Record Clip (Space)]", { timeout: 10_000 });
  await app.screenshot("target/speech-lora-booth-light.png");
  // A take saved with Auto-advance on moves the booth to the next clip without a take.
  await app.press("role:button[Auto-advance]");
  await app.press("role:button[Record Clip (Space)]");
  await app.waitFor("role:button[Stop & Inspect (Space)]", { timeout: 15_000 });
  await app.wait(2500);
  await app.press("role:button[Stop & Inspect (Space)]");
  await app.waitFor("text:3 / 3", { timeout: 30_000 });
  await app.screenshot("target/speech-lora-advanced-light.png");
  await app.press("role:button[Realtime]");
  await app.waitFor("text:Realtime Voice (Full-Duplex)");
  await app.screenshot("target/realtime-light.png");
  await app.press("role:button[ASR]");
  await app.waitFor("role:button[Record]");
  await app.screenshot("target/asr-light.png");
  // The dual read with filler spans: the waveform tinted, the pill of how many and how much.
  await app.press("role:button[Record]");
  await app.waitFor("role:button[Stop recording]", { timeout: 15_000 });
  await app.wait(2500);
  await app.press("role:button[Stop recording]");
  await app.waitFor("role:button[Run Dual CutDesk Diff]", { timeout: 20_000 });
  await app.press("role:button[Run Dual CutDesk Diff]");
  await app.waitFor("text:3 filler spans · 1.13s trimmable", { timeout: 30_000 });
  await app.waitFor("text:Verbatim vs Clean Interactive Diff (click any word to seek)");
  await app.screenshot("target/asr-dual-filler-light.png");
  await app.press("role:button[Music]");
  await app.waitFor("text:ACE-Music Studio");
  await app.clear("label:Genre, instruments, mood, tempo feel, production aesthetic…");
  await app.type(
    "label:Genre, instruments, mood, tempo feel, production aesthetic…",
    "Rainy lofi to study to, soft piano and mellow drums.",
  );
  // ⌘+Enter composes, as the hint says (the button's press is covered by the flows).
  await app.keyboard.press("mod+enter");
  await app.waitFor("role:button[Save to Library]", { timeout: 60_000 });
  await app.screenshot("target/music-light.png");
  await app.press("role:button[Video]");
  await app.waitFor("text:LTX-2.5 Video Studio");
  // The page opens with the first scene preset in the box, as the web Studio does.
  await app.press("role:button[Generate Video]");
  await app.waitFor("label:Save the clip as a file", { timeout: 60_000 });
  await app.wait(600);
  await app.screenshot("target/video-light.png");
  await app.press("role:button[SVG]");
  await app.waitFor("text:Unlimited-SVG");
  await app.screenshot("target/svg-light.png");
  await app.setColorScheme("dark");
  await app.wait(500);
  await app.screenshot("target/svg-dark.png");
  await app.press("role:button[Video]");
  await app.waitFor("text:LTX-2.5 Video Studio");
  await app.screenshot("target/video-dark.png");
  await app.press("role:button[Music]");
  await app.waitFor("text:ACE-Music Studio");
  await app.screenshot("target/music-dark.png");
  await app.press("role:button[ASR]");
  await app.waitFor("role:button[Record]");
  await app.screenshot("target/asr-dark.png");
  await app.press("role:button[Speech]");
  await app.waitFor("text:Speech Studio");
  await app.screenshot("target/speech-dark.png");
  await app.press("role:button[Realtime]");
  await app.waitFor("text:Realtime Voice (Full-Duplex)");
  await app.screenshot("target/realtime-dark.png");
  await app.press("role:button[Runtime]");
  await app.waitFor("Unload All Idle");
  await app.screenshot("target/runtime-dark.png");
  await app.press("role:button[Decide]");
  await app.waitFor("text:Strands Decider v2");
  await app.screenshot("target/decide-dark.png");
  await app.press("role:button[Chat]");
  await app.waitFor("text:How can I help you today?");
  await app.screenshot("target/chat-dark.png");
  expect(app.texts()).toContain("STUDIO");
}, 240_000);
