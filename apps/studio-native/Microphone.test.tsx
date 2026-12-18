// The microphone on a machine that has one (`nsh test --target macos`):
// Record, a moment of listening, Stop, and the recording is named and handed
// to the transcriber. Not run by `make studio-native-test`. macOS asks for the
// microphone's permission the first time the development host records.
import { expect, open, test } from "nsh/test";

test("records from the microphone and hands the clip to the transcriber", async () => {
  const app = await open(".", { width: 1180, height: 760, network: "live" });
  await app.waitFor("STUDIO");
  await app.press("role:button[ASR]");
  await app.waitFor("role:button[Record]");
  await app.press("role:button[Record]");
  await app.waitFor("role:button[Stop recording]", { timeout: 15_000 });
  await app.wait(1200);
  // The meter counts while the microphone listens.
  expect(app.texts().some((t) => /^[1-9]\d*\.\d s$/.test(t))).toBe(true);
  await app.press("role:button[Stop recording]");
  await app.waitUntil(() => app.texts().some((t) => t.startsWith("tensa-studio-recording-")), { timeout: 20_000 });
  // The clip is there to transcribe again, and the first pass ran by itself.
  await app.waitFor("role:button[Transcribe]", { timeout: 15_000 });
}, 120_000);
