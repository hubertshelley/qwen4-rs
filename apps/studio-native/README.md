# Native Tensa Studio (`tensa-studio`)

A native desktop client for a running `tensa serve`, written in Rust on
[NSH](https://nsh.dev) 0.10 and talking to the same HTTP/SSE API as the web
Studio in `apps/studio`. It is its own Cargo workspace (excluded from the
tensa one): nothing here is built by `make build`, `make lint` or `make test`,
and the `tensa` binary gains no dependency from it.

## Run

```sh
tensa serve                       # in another terminal, on 127.0.0.1:8420
tensa studio                      # opens tensa-studio, found beside `tensa` or on PATH
make studio-native-run            # or from the source tree: cd apps/studio-native && cargo run
```

`tensa studio` (in `apps/cli`) only finds and starts the client: it passes
`--server <url>` (the CLI's `--url`) and `--api-key` when given. A missing
client names the build command; `--bin` or `TENSA_STUDIO_BIN` points at one
elsewhere.

| Option | Default | |
|---|---|---|
| `--server <url>` | `http://127.0.0.1:8420` | The server's base URL (`TENSA_SERVER_URL`). |
| `--api-key <key>` | none | Sent as `Authorization: Bearer` (`TENSA_API_KEY`). |
| `--width` / `--height` | `1280` / `820` | The window's size. |

`make studio-native-build` builds the release binary `target/release/tensa-studio`.

## Check and test

```sh
make studio-native-check          # rustfmt (nightly) and clippy with pedantic lints
make studio-native-test           # cargo nextest run, then the doc tests
```

The tests run the real engine headless (`nsh-testing`): the network is a stub
and the streams are scripts, so no server is needed. The `nsh` CLI (0.9) is
only needed for the macOS tests and `nsh package`.

Two tests want a microphone, so they do not run by default: `cargo nextest run
--test microphone --run-ignored only` records a second on the default input and
checks the clip, and `nsh test --target macos Microphone.test.tsx` presses
Record and Stop on the Transcribe page against a running server
(`TENSA_SERVER_URL`). macOS asks for the microphone's permission the first
time.

## Package

```sh
nsh package --target macos        # -> .nsh/out/Tensa Studio.app
```

`nsh.json`'s `macos.infoPlist` carries what the packaged app asks the system
for: the microphone's usage description and the App Transport Security
exceptions that let it reach the server over plain HTTP. `cargo run` gets the
same keys from `Info.macos.plist`, embedded through the linker by `build.rs`;
it has no bundle identifier on purpose, as a bare executable with one makes
NSH start `UNUserNotificationCenter`, which aborts outside an app bundle.

## Layout

```text
src/lib.rs            the root component and the UI set
src/main.rs           the executable: the desktop backend of this OS
src/shell.rs          the rail of tabs, the telemetry bar, the selected page
src/store/            the state and what changes it: server config, runtime,
                      chat, users, settings, and one module per page (realtime,
                      speech, asr, music, video, svg), with the root task
                      runner and the job follower in store/media.rs
src/api/              the server's API: JSON shapes (dto), request/response
                      calls (client), streams (sse, sse_reqwest), the three
                      chat protocols, and one module per capability (speech,
                      media)
src/audio/            the player (NSH's AudioPlayer) and the microphone (cpal)
src/pages/            one file per tab (chat, realtime, speech, asr, music,
                      video, svg, runtime)
src/ui/               the app's components over nsh-base's look-less ones:
                      controls, form fields, parts, playback, icons
tests/flows.rs        the user's flows, headless
build.rs              links Info.macos.plist into the macOS executable
Info.macos.plist      the microphone's use and the ATS exceptions for `cargo run`
App.test.tsx          the macOS screenshots (needs `nsh` and a server)
```

## Status

Phases 0–3 of `specs/native-studio-impl-plan.md`:

- **Shell**: the rail of tabs, the telemetry bar (device, memory, models,
  jobs, stream state) and the user menu; light and dark.
- **Chat**: conversations kept on the server (new, rename, delete), starter
  prompts, retry of the last reply, several users, the settings (the
  penalties and a JSON schema too), a model alias and a protocol per conversation
  (Anthropic messages, OpenAI chat completions or OpenAI responses), replies
  streamed as Markdown with a thinking block, automatic continuation, copy
  and fork; a reply's code blocks can be copied, downloaded and run — Python,
  Bash, Rust and Node in the server's sandbox (`POST /v1/sandbox/run`),
  JavaScript and TypeScript in a hidden web view's worker (the types stripped
  in-process by oxc), JavaScript also on the server's Node by the web's
  Execution runtime choice — with what they wrote under the reply, a Stop
  while it runs and a Clear output; an HTML, SVG, CSS or React (JSX/TSX)
  artifact opens in Preview, Split or Code — a web view of the page the web
  Studio builds, a React block compiled by oxc onto the web's offline mini
  React, the SVG engine for drawings — with the page's console under it, a
  Reload preview, the web's Expanded artifact view (Preview, Split or Code in
  a dialog of its own), its warning over an HTML block cut off before its
  closing tags, and a download of the markup.
- **Decide**: Strands Decider v2, the web Studio's page — the shared state
  (text, JSON or images), the questions drafted by kind (a choice, a yes/no,
  a score) with their instructions and options, and the decider's answers
  with every option's share (`POST /v1/decide`).
- **Realtime**: a full-duplex voice call with the Fish Realtime1-Mini agent
  over `WS /v1/realtime`: the microphone (`cpal`, resampled to the wire's
  24 kHz) goes up as PCM16, the reply's audio goes to the speaker, a
  barge-in or the Interrupt button cuts it; the events on a timeline; and
  the one-shot speech-in reasoning test of a WAV over `POST /v1/realtime/chat`.
- **Speech**: VoxCPM or IndexTTS; the voice chosen from the server's presets,
  cloned voices or IndexTTS voices; the tone presets, pitch, CFG, steps and
  the rest of the advanced knobs; a reference clip; the clip played by NSH's
  `AudioPlayer` as the server streams it, saved as a WAV, and the history.
  The engines and the IndexTTS workbench are the web's; so is the LoRA
  recording studio: datasets and clips, and the teleprompter booth at the
  list's right — the chosen clip with its delivery's tip, Record Clip /
  Stop & Inspect (Space), the saved take's quality and metrics with Clear
  Take, ← Prev / Next unrecorded / Replay (R), and Auto-replay /
  Auto-advance.
- **Transcribe**: an audio file picked or the microphone recorded here
  (`cpal`, a WAV written by hand); the audio read as said and as written, one
  way (verbatim or clean), or a reference script placed on the words; the
  words' times and cost; the Verbatim vs Clean interactive diff (the removed
  fillers struck through in red, the normalized words green, each pressed to
  play from where it was said, the word playing in the brand's colour); the
  CutDesk filler spans, each a press to play from where it was said, tinted
  over the waveform with how many and how much they trim; copy; TXT, SRT,
  VTT and JSON exports; the server's history to load back or delete.
- **Music**: presets, lyrics, length, tempo, seed, mode; the job followed
  through `/v1/jobs/{id}/events`; the song played, saved to the library and
  deleted from it.
- **Video**: quality presets, frames, rate, seed, two stages, sound and
  first/last frames (image-to-video) picked as files; the MP4 played by the
  `video` element and saved.
- **SVG**: an image traced to markup as the model streams it, drawn by the
  SVG engine, copied or saved.
- **Runtime**: load, unload, the jobs and the server's info.

- **CI**: a `studio-native` job in `.github/workflows/build.yml` checks the
  format, runs clippy with the pedantic lints and the tests on a macOS
  runner, without touching the tensa workspace.
- **Packaging**: `nsh package --target macos` builds `.nsh/out/Tensa
  Studio.app`; the keys the app needs (microphone, HTTP to the server) are in
  `nsh.json`.

The one thing left is the upstream pull request.
