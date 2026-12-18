// The Speech page against a real `tensa serve` (`TENSA_SERVER_URL`) on the
// real macOS host: a clip made as the web's Speak Now (the stream plays as
// it arrives), one made as Generate & Save WAV, and the file player playing
// it. The stream is opened from a task, through the tokio runtime: only the
// real host shows a stream opened from outside it.
//
//   TENSA_SERVER_URL=http://127.0.0.1:8420 nsh test --target macos Speech.test.tsx
import { open, test } from "nsh/test";

test("speech streams, saves and plays on macOS against the real server", async () => {
  const app = await open(".", { width: 1180, height: 760, network: "live" });
  await app.waitFor("STUDIO");
  await app.press("role:button[Speech]");
  await app.waitFor("text:Speech Studio");
  await app.clear("label:Paste prose, poetry, or dialogue here…");
  await app.type("label:Paste prose, poetry, or dialogue here…", "Hello there. This is a short test of the voice.");
  await app.press("role:button[Speak Now (Live Stream)]");
  await app.waitFor("role:button[Generate & Save WAV]", { timeout: 180_000 });
  await app.waitUntil(() => app.texts().includes("Play"), { timeout: 60_000 });
  await app.wait(1500);
  await app.screenshot("target/speech-stream-live.png");
  await app.press("role:button[Generate & Save WAV]");
  await app.wait(1500);
  await app.waitFor("role:button[Stop]", { state: "gone", timeout: 180_000 });
  await app.wait(1500);
  await app.press("role:button[Play]");
  await app.wait(2500);
  await app.screenshot("target/speech-wav-live.png");
  await app.waitUntil(() => app.texts().some((t) => /^00:0\d\.\d\d \/ 00:0\d\.\d\d$/.test(t)), { timeout: 15_000 });
}, 420_000);
