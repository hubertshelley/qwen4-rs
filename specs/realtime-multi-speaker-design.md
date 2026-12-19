# Realtime Multi-Speaker (Third-Party Speech) Detection — Design

## Context

`fish-realtime` streams caller audio through Fish Audio Realtime1-Mini ATD, which emits one
8-way turn token every 320 ms. The token vocabulary already contains an explicit non-user
class, `<|background_third_party|>` ("bounded third-party or non-user sound" per the
`fishaudio/realtime1-mini-atd` model card), alongside `<|background_user_silent|>`,
`<|background_user_speak|>` and the five user turn events.

Before this change `DuplexSession::on_atd_token` discarded every background token
(`BgSilent | BgSpeak | BgThirdParty | EvBackchannel => {}`), so third-party speech was
silently absorbed: no event reached WebSocket clients and Studio could not show it.

## Goal

Surface ATD's third-party classification end-to-end on `WS /v1/realtime` so a voice-chat
client (e.g. the Tiangong realtime voice plugin) can tell when someone other than the
primary caller is speaking:

- `input_audio_buffer.third_party_speech_started` — emitted when the decoded ATD token enters
  `<|background_third_party|>`; carries `audio_start_ms` and, when available, the ATD
  posterior `confidence` for the third-party class on the detecting chunk.
- `input_audio_buffer.third_party_speech_stopped` — emitted when the decoded token leaves the
  class; carries `audio_end_ms`.

Semantics preserved:

- Third-party speech never opens a caller turn, never starts generation and never barges in
  on the assistant (matching the model card's "treat as non-user audio").
- Consecutive third-party chunks emit `started` once; a new segment after leaving the class
  emits `started` again.
- `DuplexSession::on_atd_token` stays the token-only entry point (confidence is omitted on
  the wire); `DuplexSession::on_atd_chunk(&ChunkResult)` is the full-result entry point used
  by the server so the confidence is populated.

Example frames:

```json
{"type":"input_audio_buffer.third_party_speech_started","audio_start_ms":1920,"confidence":0.93}
{"type":"input_audio_buffer.third_party_speech_stopped","audio_end_ms":3200}
```

## Changes

| Area | File | Change |
| --- | --- | --- |
| Protocol | `models/fish-realtime/crates/duplex/src/protocol.rs` | Two new `ServerEvent` variants + serde wire names; serialization test. |
| Session FSM | `models/fish-realtime/crates/duplex/src/session.rs` | `third_party_speaking` state, `is_third_party_speaking()`, `on_atd_chunk`, `on_atd_result`; unit tests. |
| Server | `crates/server/src/realtime.rs` | Call `duplex.on_atd_chunk(&step_res)` so the events are emitted on `WS /v1/realtime`. |
| Studio | `apps/studio/src/pages/RealtimePage.tsx` | Timeline entries + "THIRD PARTY SPEAKING" badge for the new events. |

`WS /v1/atd/session` needs no change: its `ChunkResult` already serializes raw/aggregated/
decoded tokens, `logits` and 8-way `probs` — clients can compute their own third-party signal.

## Non-goals

- No speaker diarization / speaker ID (no speaker embeddings; ATD only flags non-user audio).
- No speaker-labelled transcripts; Thinker consumes the primary caller audio turn only.
- No new session knobs: the events are always emitted and are additive/backward compatible for
  clients that ignore unknown event types.

## Verification

- `cargo test -p fish-duplex` — wire-name test + third-party started/stopped and no-barge-in
  tests.
- `cargo clippy -p fish-duplex --all-targets -- -D warnings`
- `cargo check -p tensa-server` and `cargo clippy -p tensa-server --all-targets -- -D warnings`
- `pnpm run build` in `apps/studio` (`tsc -b && vite build`).
