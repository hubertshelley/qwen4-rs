// A live check against a real `tensa serve` (`TENSA_SERVER_URL`) on the real
// macOS host: the Realtime page's three cards must describe the real models.
// It does not start a call, which would open the microphone.
//
//   TENSA_SERVER_URL=http://127.0.0.1:8420 nsh test --target macos Live.test.tsx
import { expect, open, test } from "nsh/test";

test("the Realtime page on macOS against the real server", async () => {
  const app = await open(".", { width: 1180, height: 760, network: "live" });
  await app.waitFor("STUDIO", { timeout: 20_000 });
  await app.press("role:button[Realtime]");
  await app.waitFor("text:Realtime Voice (Full-Duplex)");
  await app.waitFor("text:fish-realtime1-mini-atd", { timeout: 20_000 });
  await app.waitFor("text:fish-realtime1-mini-thinker");
  await app.waitFor("text:voxcpm2-8bit");
  const texts = app.texts();
  // The models may be resident from an earlier call, or not: each card shows
  // one of the states the server reports.
  const states = ["ready", "unloaded", "loading", "unloading"];
  expect(texts.filter((t) => states.includes(t)).length).toBe(3);
  expect(texts).toContain("Turn Detection (ATD)");
  expect(texts).toContain("Speech Brain (Thinker)");
  expect(texts).toContain("Streaming Voice (Talker)");
  expect(texts.some((t) => t.includes("Start a call to see live ATD turn events"))).toBe(true);
  expect(texts).toContain("DISCONNECTED");
  await app.screenshot("target/realtime-live.png");
}, 120_000);

// The pages against the same real server, as the web Studio is compared with
// (`target/live-*-light.png`): nothing here loads a model.
test("the pages on macOS against the real server", async () => {
  const app = await open(".", { width: 1180, height: 760, network: "live" });
  await app.waitFor("STUDIO", { timeout: 20_000 });
  await app.setColorScheme("light");
  await app.wait(2000);
  await app.screenshot("target/live-chat-light.png");
  await app.press("role:button[Realtime]");
  await app.waitFor("text:Realtime Voice (Full-Duplex)");
  await app.wait(1500);
  await app.screenshot("target/live-realtime-light.png");
  await app.press("role:button[Decide]");
  await app.waitFor("text:Strands Decider v2");
  await app.wait(800);
  await app.screenshot("target/live-decide-light.png");
  // The real decider: the web's default questions over the default state.
  await app.press("role:button[Run Questions]");
  await app.waitUntil(() => app.texts().some((t) => t.includes("billing · conf")), { timeout: 120_000 });
  await app.wait(500);
  await app.screenshot("target/live-decide-answer-light.png");
  // The same state again: the server reuses the cached prefix, and the web's
  // "KV hit" pill says so.
  await app.press("role:button[Run Questions]");
  await app.waitUntil(() => app.texts().some((t) => t.includes("KV hit")), { timeout: 120_000 });
  await app.screenshot("target/live-decide-kv-hit-light.png");
  await app.press("role:button[Speech]");
  await app.waitFor("text:Speech Studio");
  await app.wait(1500);
  await app.screenshot("target/live-speech-light.png");
  await app.press("role:button[ASR]");
  await app.waitFor("role:button[Record]");
  await app.screenshot("target/live-asr-light.png");
  // The real dual read: a few seconds of the microphone, then the Verbatim
  // vs Clean interactive diff the server's diff makes.
  await app.press("role:button[Record]");
  await app.waitFor("role:button[Stop recording]", { timeout: 15_000 });
  await app.wait(3500);
  await app.press("role:button[Stop recording]");
  await app.waitFor("role:button[Run Dual CutDesk Diff]", { timeout: 20_000 });
  await app.press("role:button[Run Dual CutDesk Diff]");
  await app.waitUntil(() => app.texts().some((t) => t.includes("Verbatim vs Clean Interactive Diff")), { timeout: 180_000 });
  await app.wait(800);
  await app.screenshot("target/live-asr-dual-light.png");
  await app.press("role:button[Music]");
  await app.waitFor("text:ACE-Music Studio");
  await app.wait(1500);
  await app.screenshot("target/live-music-light.png");
  await app.press("role:button[Video]");
  await app.waitFor("text:LTX-2.5 Video Studio");
  await app.wait(1500);
  await app.screenshot("target/live-video-light.png");
  await app.press("role:button[SVG]");
  await app.waitFor("text:Unlimited-SVG");
  await app.wait(1500);
  await app.screenshot("target/live-svg-light.png");
  await app.press("role:button[Runtime]");
  await app.waitFor("Unload All Idle");
  await app.wait(1500);
  await app.screenshot("target/live-runtime-light.png");
}, 180_000);
