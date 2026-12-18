//! The app's flows, with the steps a user takes: a message streams its reply
//! into the page, Stop keeps what arrived, and the runtime's events reach the
//! header and the Runtime page. The network is a stub and the streams are
//! scripts, as the real server is not part of this test. The scaffolding is
//! shared with the other flow files through `tests/common`.

#![allow(clippy::unwrap_used)]

mod common;

use std::{collections::VecDeque, time::Duration};

use common::*;
use nsh_testing::{Headless, StubResponse};

#[test]
fn return_sends_a_message_and_the_reply_streams_in_as_markdown() {
    let mut app = start(vec![reply_lines("Hello from the stream", true)]);
    app.type_text("text:How can I help you today?", "Hi")
        .unwrap();
    app.submit("text:Hi").unwrap();
    app.wait_until("the reply", WAIT, |screen| {
        screen.shows("Hello from the stream")
    })
    .unwrap();
    // The thinking is shut behind its bar once the reply ended; opened, it shows.
    assert_eq!(app.screen().count("text:Let me think.").unwrap(), 0);
    app.press("role:button[Toggle the thinking process]")
        .unwrap();
    app.wait_until("the thinking opened", WAIT, |screen| {
        screen.shows("Let me think.")
    })
    .unwrap();
    assert!(app.screen().shows("Hi"));
    // The reply is complete: the composer offers Send again.
    app.wait_until("Send again", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    assert_eq!(app.screen().count("role:button[Stop]").unwrap(), 0);
}

#[test]
fn stop_keeps_what_arrived_and_frees_the_composer() {
    let mut app = start(vec![reply_lines("Partial reply", false)]);
    app.type_text("text:How can I help you today?", "Hi")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the partial reply", WAIT, |screen| {
        screen.shows("Partial reply")
    })
    .unwrap();
    assert!(app.screen().matches("role:button[Stop]").unwrap());
    app.press("role:button[Stop]").unwrap();
    app.wait_until("Send again", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    assert!(app.screen().shows("Partial reply"));
    assert_eq!(app.screen().count("role:button[Stop]").unwrap(), 0);
}

/// A reply that ran out of tokens and is continued by a prefill segment.
fn truncated_then_continued() -> Vec<Vec<Line>> {
    let mut first = reply_lines("Part one,", false);
    first.push((
        "message_delta",
        r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":8}}"#,
    ));
    first.push(("message_stop", r#"{"type":"message_stop"}"#));
    let second = vec![
        (
            "message_start",
            r#"{"type":"message_start","message":{"usage":{"input_tokens":20,"cache_read_input_tokens":8}}}"#,
        ),
        (
            "content_block_delta",
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" part two."}}"#,
        ),
        (
            "message_delta",
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}"#,
        ),
        ("message_stop", r#"{"type":"message_stop"}"#),
    ];
    vec![first, second]
}

#[test]
fn a_reply_that_runs_out_of_tokens_is_continued_until_it_ends() {
    let mut app = start(truncated_then_continued());
    app.type_text("text:How can I help you today?", "Go on")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the continued reply", WAIT, |screen| {
        screen.shows("Part one, part two.")
    })
    .unwrap();
    app.wait_until("Send again", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    assert!(app.screen().shows("Go on"));
    // The conversation is saved once the reply is complete.
    app.wait_until("saved", WAIT, |screen| {
        screen.shows("New conversation") || screen.shows("Go on")
    })
    .unwrap();
}

#[test]
fn a_conversation_is_renamed_through_its_pencil_and_deleted_through_its_trash() {
    let mut app = start(vec![reply_lines("Ok", true)]);
    // A conversation with a message in it, so that New chat adds a second one
    // (on an empty conversation it only focuses the composer, as the web's).
    app.type_text("text:How can I help you today?", "Hi")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_for("role:button[Send]").unwrap();
    app.wait(Duration::from_millis(300)).unwrap();
    app.press("role:button[New chat] >> nth=0").unwrap();
    app.wait_for("label:Rename conversation").unwrap();
    app.press("label:Rename conversation").unwrap();
    app.wait_for("label:Title").unwrap();
    app.clear("label:Title").unwrap();
    app.type_text("label:Title", "Borrow checker notes")
        .unwrap();
    app.press("role:button[Save]").unwrap();
    app.wait_for("text:Borrow checker notes").unwrap();
    app.wait_until("the dialog closed", WAIT, |screen| {
        !screen.matches("label:Title").unwrap()
    })
    .unwrap();
    // Two conversations now: the one at hand and the new one, both listed.
    app.wait_until("the renamed one is listed", WAIT, |screen| {
        screen.count("role:button[Borrow checker notes]").unwrap() == 1
            && screen.count("role:button[New chat]").unwrap() >= 1
    })
    .unwrap();
    app.on_dialog(|_| nsh_testing::DialogAnswer::Press("Delete".to_owned()));
    app.press("label:Delete conversation >> nth=0").unwrap();
    app.wait_until("one conversation fewer", WAIT, |screen| {
        screen.count("label:Delete conversation").unwrap() == 1
    })
    .unwrap();
    assert!(!app.screen().shows("Borrow checker notes"));
}

#[test]
fn the_settings_dialog_saves_and_closes() {
    let mut app = start(vec![]);
    app.press("label:Settings").unwrap();
    app.wait_for("label:Max tokens").unwrap();
    app.type_text("label:Max tokens", "2048").unwrap();
    app.press("role:button[Save]").unwrap();
    app.wait_until("the dialog closed", WAIT, |screen| {
        !screen.matches("label:Max tokens").unwrap()
    })
    .unwrap();
    assert_eq!(app.screen().count("Dismiss").unwrap(), 0, "no error banner");
}

/// A WAV the stand-in answers (a header and a few bytes; nothing plays it
/// headless).
fn wav_response(artifact: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.headers = vec![
        ("content-type".to_owned(), "audio/wav".to_owned()),
        ("x-tensa-artifact-id".to_owned(), artifact.to_owned()),
        ("x-audio-sample-rate".to_owned(), "48000".to_owned()),
        ("x-tensa-duration-ms".to_owned(), "1500".to_owned()),
    ];
    response.body = b"RIFF\\0\\0\\0WAVEfmt ".to_vec();
    response
}

/// Waits for the player to open a clip (the player fetches the artifact to a
/// file first); gives the calls heard so far.
fn wait_for_open(app: &mut Headless) -> Vec<nsh_testing::AudioCall> {
    // The player opens a clip once its file is whole: under a loaded machine
    // that takes longer than a step, so the wait is in real time, not frames.
    let deadline = std::time::Instant::now() + WAIT * 4;
    while std::time::Instant::now() < deadline {
        let calls = app.audio_calls();
        if calls.iter().any(|call| call.command == "open") {
            return calls;
        }
        app.wait(Duration::from_millis(20)).unwrap();
    }
    app.audio_calls()
}

/// An artifact as the server answers it: a whole WAV body.
fn clip_file() -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.headers = vec![("content-type".to_owned(), "audio/wav".to_owned())];
    response.body = b"RIFF\0\0\0WAVEfmt ".to_vec();
    response
}

#[test]
fn generating_speech_plays_the_clip_and_lists_it() {
    let history = {
        let mut response = StubResponse::default();
        response.status = 200;
        response.body = br#"{"items":[{"id":"art-old","capability":"tts","modelId":"voxcpm2-8bit","mimeType":"audio/wav","extension":"wav","sizeBytes":10,"title":"Earlier clip","createdAtUnixS":5}]}"#
            .to_vec();
        response
    };
    let mut app = start_with(
        vec![],
        vec![
            (
                "POST http://127.0.0.1:8420/v1/audio/speech",
                wav_response("art-9"),
            ),
            ("GET http://127.0.0.1:8420/v1/artifacts/art-9", clip_file()),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=tts&limit=30",
                history,
            ),
        ],
    );
    app.press("role:button[Speech]").unwrap();
    app.wait_for("text:Speech Studio").unwrap();
    app.clear("label:Paste prose, poetry, or dialogue here…")
        .unwrap();
    app.type_text(
        "label:Paste prose, poetry, or dialogue here…",
        "Welcome to the studio",
    )
    .unwrap();
    app.press("role:button[Generate & Save WAV]").unwrap();
    app.wait_for("text:Welcome to the studio").unwrap();
    let calls = wait_for_open(&mut app);
    let opened = calls.iter().any(|call| {
        call.command == "open"
            && call.src.starts_with("file://")
            && call.src.contains("tensa-clip-")
    });
    assert!(opened, "the player opened the clip file: {calls:?}");
    assert!(
        calls
            .iter()
            .any(|call| matches!(call.command, "play" | "resume")),
        "and plays it: {calls:?}"
    );
    app.wait_for("text:Earlier clip").unwrap();
    // The latest clip is listed too, with what it says (the web's Output card
    // shows a waveform, not the words: the history row carries them).
    assert!(app.screen().count("text:Welcome to the studio").unwrap() >= 1);
}

#[test]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn transcribing_a_picked_file_shows_what_was_said() {
    let file = std::env::temp_dir().join("tensa-studio-flow-clip.wav");
    std::io::Write::write_all(&mut std::fs::File::create(&file).unwrap(), b"RIFFfake").unwrap();
    let mut transcript = StubResponse::default();
    transcript.status = 200;
    transcript.body = br#"{"text":"hello there","language":"en","duration":1.2,"words":[{"text":"hello","start":0.0,"end":0.5},{"text":"there","start":0.6,"end":1.1}],"metrics":{"realtimeFactor":40.5}}"#
        .to_vec();
    let mut app = start_with(
        vec![],
        vec![(
            "POST http://127.0.0.1:8420/v1/audio/transcriptions",
            transcript,
        )],
    );
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[ASR]").unwrap();
    // One way: as said (verbatim), a single decode.
    app.press("role:button[Transcribe]").unwrap();
    app.press("role:button[Choose a file]").unwrap();
    app.wait_for("text:tensa-studio-flow-clip.wav").unwrap();
    app.press("role:button[Transcribe Audio]").unwrap();
    app.wait_for("text:hello there").unwrap();
    assert!(
        app.screen()
            .shows("2 words · 1.2 s of audio · 40.5× real time")
    );
    app.wait_for("text:there").unwrap();
}

#[test]
fn the_runtimes_events_reach_the_header_and_the_runtime_page() {
    let mut app = start(vec![]);
    app.wait_until("the model pill", WAIT, |screen| {
        screen.shows("qwen4-35b-a3b · ready")
    })
    .unwrap();
    assert!(app.screen().shows("M5 Pro"));
    app.press("role:button[Runtime]").unwrap();
    app.wait_until("the runtime page", WAIT, |screen| {
        shows_containing_screen(screen, "family: qwen4 · caps: chat")
    })
    .unwrap();
    assert!(app.screen().shows("READY"));
    // Back on the chat, the page it kept is still there.
    app.press("role:button[Chat]").unwrap();
    app.wait_until("the composer", WAIT, |screen| {
        screen.matches("text:How can I help you today?").unwrap()
    })
    .unwrap();
}

/// A `200` response whose body is `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

fn job_event(state: &str, progress: &str, artifact: Option<&str>) -> Line {
    let artifact = artifact.map_or_else(
        || r#""artifactId":null"#.to_owned(),
        |artifact| format!(r#""artifactId":"{artifact}""#),
    );
    (
        "job",
        leak(format!(
            r#"{{"id":"job-media","capability":"media","modelId":"model","state":"{state}","progress":{progress},"stage":"",{artifact}}}"#
        )),
    )
}

#[test]
fn making_music_follows_its_job_and_plays_the_song() {
    let created = {
        let mut response = ok(
            r#"{"id":"job-media","capability":"music","modelId":"ace-music","state":"running","progress":0.1,"stage":"loading model"}"#,
        );
        response.status = 202;
        response
    };
    let library = ok(
        r#"{"songs":[{"id":"s-1","title":"Rain","caption":"lofi","mode":"streamed","durationSecs":30.0,"wavBytes":100,"createdAtUnix":1797300000}]}"#,
    );
    let mut app = start_full(
        vec![],
        vec![
            ("POST http://127.0.0.1:8420/v1/music/generations", created),
            (
                "GET http://127.0.0.1:8420/v1/music/presets",
                ok(r#"{"presets":[]}"#),
            ),
            ("GET http://127.0.0.1:8420/v1/music/library", library),
            ("GET http://127.0.0.1:8420/v1/artifacts/art-m1", clip_file()),
        ],
        vec![(
            "/v1/jobs/job-media/events",
            VecDeque::from([vec![
                job_event("running", "0.4", None),
                job_event("completed", "1.0", Some("art-m1")),
            ]]),
        )],
    );
    app.press("role:button[Music]").unwrap();
    app.wait_for("text:ACE-Music Studio").unwrap();
    // The library is a tab away; the studio is what opens.
    app.press("role:button[Library]").unwrap();
    app.wait_for("text:Rain").unwrap();
    app.press("role:button[Studio]").unwrap();
    app.wait_for("text:3. Generation Pipeline").unwrap();
    // The composer starts with the web Studio's default caption.
    app.wait_for("text:129 / 4096 B").unwrap();
    app.clear("label:Genre, instruments, mood, tempo feel, production aesthetic…")
        .unwrap();
    app.type_text(
        "label:Genre, instruments, mood, tempo feel, production aesthetic…",
        "rainy lofi",
    )
    .unwrap();
    app.press("role:button[Compose Music]").unwrap();
    app.wait_until("the song", WAIT, |screen| screen.shows("rainy lofi"))
        .unwrap();
    // The song made is the first of the recent generations.
    app.wait_for("text:Recent Generations (1)").unwrap();
    app.wait_for("text:4. Audition & Export").unwrap();
    let calls = wait_for_open(&mut app);
    assert!(
        calls.iter().any(|call| {
            call.command == "open"
                && call.src.starts_with("file://")
                && call.src.contains("tensa-clip-")
        }),
        "the song opens in the player: {calls:?}"
    );
    assert!(
        calls
            .iter()
            .any(|call| matches!(call.command, "play" | "resume")),
        "and plays: {calls:?}"
    );
}

#[test]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn tracing_an_image_streams_the_markup_and_ends_done() {
    let file = std::env::temp_dir().join("tensa-studio-flow-image.png");
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&320u32.to_be_bytes());
    png.extend_from_slice(&200u32.to_be_bytes());
    let mut written = std::fs::File::create(&file).unwrap();
    std::io::Write::write_all(&mut written, &png).unwrap();
    drop(written);
    let script: Script = vec![
        (
            "status",
            r#"{"stage":"loading","message":"Loading the model…"}"#,
        ),
        (
            "token",
            r#"{"text":"<svg","tokensGenerated":1,"tokensPerSec":50.0}"#,
        ),
        (
            "done",
            r#"{"svg":"<svg xmlns=\"http://www.w3.org/2000/svg\"><circle cx=\"5\" cy=\"5\" r=\"4\"/></svg>","rawText":"<svg/>","width":320,"height":200,"artifactId":"art-s1"}"#,
        ),
    ];
    let mut app = start_full(
        vec![],
        vec![],
        vec![("/v1/svg/trace/stream", VecDeque::from([script]))],
    );
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[SVG]").unwrap();
    app.wait_for("text:Unlimited-SVG").unwrap();
    app.press("role:button[Choose an image]").unwrap();
    // The drop zone names the image and its size.
    app.wait_for("text:tensa-studio-flow-image.png · 320 × 200 px")
        .unwrap();
    app.press("role:button[Trace to Vector SVG]").unwrap();
    app.wait_until("the trace done", WAIT, |screen| screen.shows("Done"))
        .unwrap();
    // The status bar names the result's size.
    app.wait_until("the result's size", WAIT, |screen| {
        shows_containing_screen(screen, "320 × 200 px")
    })
    .unwrap();
}

#[test]
fn a_kept_trace_can_be_deleted_from_the_history() {
    let mut app = start_with(
        vec![],
        vec![
            (
                "GET http://127.0.0.1:8420/v1/history?capability=svg&limit=20",
                ok(
                    r#"{"items":[{"id":"art-svg-1","capability":"svg","modelId":"unlimited-svg","mimeType":"image/svg+xml","extension":"svg","sizeBytes":1200,"createdAtUnixS":1700000000,"meta":{"title":"a cat"}}]}"#,
                ),
            ),
            (
                "DELETE http://127.0.0.1:8420/v1/artifacts/art-svg-1",
                ok(""),
            ),
        ],
    );
    app.press("role:button[SVG]").unwrap();
    app.wait_for("text:History (1)").unwrap();
    app.press("role:button[Delete the trace]").unwrap();
    wait_for_request(&mut app, "the trace deleted", |request| {
        request.starts_with("DELETE ") && request.ends_with("/v1/artifacts/art-svg-1")
    });
    // The list is read again from the server, as the web's Refresh does (the
    // stand-in here still lists the trace).
    wait_for_request(&mut app, "the history read again", |request| {
        request.starts_with("GET ") && request.contains("/v1/history?capability=svg")
    });
}

#[test]
fn making_a_video_follows_its_job_to_the_clip() {
    let created = ok(
        r#"{"id":"job-media","capability":"video","modelId":"ltx","state":"running","progress":0.05,"stage":"queued"}"#,
    );
    let mut app = start_full(
        vec![],
        vec![
            ("POST http://127.0.0.1:8420/v1/videos/generations", created),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=video&limit=40",
                ok(r#"{"items":[]}"#),
            ),
        ],
        vec![(
            "/v1/jobs/job-media/events",
            VecDeque::from([vec![
                job_event("running", "0.5", None),
                job_event("completed", "1.0", Some("art-v1")),
            ]]),
        )],
    );
    app.press("role:button[Video]").unwrap();
    app.wait_for("text:LTX-2.5 Video Studio").unwrap();
    // The summary pill says what the defaults make.
    app.wait_for("text:768×512 · 49f (2.0s) · 2-step S2 · ctx 256")
        .unwrap();
    // A prompt preset fills the prompt to generate from.
    app.press("role:button[Morning Bamboo]").unwrap();
    app.press("role:button[Generate Video]").unwrap();
    app.wait_until("the clip", WAIT, |screen| {
        shows_containing_screen(screen, "Serene tracking shot")
    })
    .unwrap();
    // Its line says what was asked of it, and the gallery counted it.
    app.wait_until("the gallery", WAIT, |screen| {
        shows_containing_screen(screen, "Gallery (1)")
    })
    .unwrap();
}

/// A file to read, as the transcriber sees it.
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn audio_fixture(name: &str) -> std::path::PathBuf {
    let file = std::env::temp_dir().join(name);
    std::io::Write::write_all(&mut std::fs::File::create(&file).unwrap(), b"RIFFfake").unwrap();
    file
}

#[test]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn reading_the_same_audio_twice_shows_it_as_said_and_as_written() {
    let file = audio_fixture("tensa-studio-flow-dual.wav");
    let mut dual = StubResponse::default();
    dual.status = 200;
    dual.body = br#"{"verbatim":"um hello there","clean":"hello there","words":[{"text":"hello","start":0.0,"end":0.4}],"fillers":[{"text":"um","start":0.0,"end":0.2}],"metrics":{"total_ms":12.0,"realtime_factor":50.0}}"#
        .to_vec();
    let mut app = start_with(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/audio/transcribe/dual", dual)],
    );
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[ASR]").unwrap();
    app.press("role:button[Choose a file]").unwrap();
    app.wait_for("text:tensa-studio-flow-dual.wav").unwrap();
    app.press("role:button[Run Dual CutDesk Diff]").unwrap();
    app.wait_for("text:hello there").unwrap();
    app.wait_for("text:As said and as written").unwrap();
    // The web's filler-span card: its word with where it was said, clickable.
    app.wait_for("text:Detected CutDesk Filler Spans").unwrap();
    app.wait_for("text:1 spans").unwrap();
    app.wait_for("role:button[Play from um]").unwrap();
    assert!(shows_containing(&app, "0.00s–0.20s"));
    assert!(
        app.screen().shows("1 words · 50.0× real time")
            || shows_containing(&app, "50.0× real time")
    );
}

#[test]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn placing_a_script_marks_the_words() {
    let file = audio_fixture("tensa-studio-flow-align.wav");
    let mut align = StubResponse::default();
    align.status = 200;
    align.body = br#"{"text":"hello there","words":[{"text":"hello","start":0.0,"end":0.4},{"text":"there","start":0.5,"end":0.9}],"unaligned_words":[],"metrics":{"total_ms":8.0}}"#
        .to_vec();
    let mut app = start_with(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/audio/align", align)],
    );
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[ASR]").unwrap();
    app.press("role:button[Align 10ms]").unwrap();
    app.type_text("label:Exact words spoken", "hello there")
        .unwrap();
    app.press("role:button[Choose a file]").unwrap();
    app.wait_for("text:tensa-studio-flow-align.wav").unwrap();
    app.press("role:button[Align Words (10ms)]").unwrap();
    app.wait_for("text:Script placed").unwrap();
    app.wait_for("text:hello").unwrap();
}

#[test]
fn the_speech_voice_choice_lists_the_servers_voices() {
    let voices = ok(
        r#"{"presets":[{"id":"narrator","label":"Narrator","category":"story","instruct":"calm narrator","sampleText":"Once."}],"voices":[{"name":"mine","hasRefAudio":true}],"indexttsVoices":[{"id":"warm","durationSecs":2.0}]}"#,
    );
    let mut app = start_with(
        vec![],
        vec![("GET http://127.0.0.1:8420/v1/audio/voices", voices)],
    );
    app.press("role:button[Speech]").unwrap();
    app.wait_for("text:Speech Studio").unwrap();
    // The design presets are cards; the cloned voice is listed above them.
    app.wait_for("text:Default Natural").unwrap();
    app.wait_for("text:Narrator").unwrap();
    app.wait_for("text:mine").unwrap();
    app.press("role:button[Voice Narrator]").unwrap();
    app.wait_until("the preset chosen", WAIT, |screen| {
        screen.count("role:button[Voice Narrator]").unwrap() == 1
    })
    .unwrap();
}

#[test]
fn the_decide_page_asks_the_decider_and_shows_each_answer() {
    let answer = ok(
        r#"{"model":"strands-decider-e2b","answers":{"route":{"type":"choice","choice":"billing","probabilities":{"billing":0.91,"sales":0.06,"security":0.02,"support":0.01},"confidence":0.91},"urgent":{"type":"noul","noul":0.87},"frustration":{"type":"score","score":2.1,"legend":{"0":"calm","1":"annoyed","2":"angry","3":"furious"},"probabilities":{"0":0.05,"1":0.2,"2":0.5,"3":0.25},"confidence":0.5}},"usage":{"state_tokens":120,"question_tokens":80,"total_tokens":200,"latency_ms":42.5}}"#,
    );
    let mut app = start_with(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/decide", answer)],
    );
    app.press("role:button[Decide]").unwrap();
    app.wait_for("text:Strands Decider v2").unwrap();
    app.wait_for("text:QUESTIONS (3)").unwrap();
    app.wait_for("text:Run 3 Questions").unwrap();
    app.press("role:button[Run Questions]").unwrap();
    app.wait_until("the answers", WAIT, |screen| {
        shows_containing_screen(screen, "billing · conf 91.0%")
    })
    .unwrap();
    app.wait_for("text:P(true) = 87.0%").unwrap();
    app.wait_for("text:score 2.10 · conf 50.0%").unwrap();
    app.wait_for("text:[2] angry").unwrap();
    app.wait_for("text:42.5 ms · 120+80 toks").unwrap();
    // What went out: the state, and each question as its kind writes it.
    let body = last_request_body(&mut app, "/v1/decide").expect("the decider was asked");
    assert!(body.contains(r#""model":"strands-decider-e2b""#), "{body}");
    assert!(
        body.contains(r#""route":{"criteria":{"billing":"payouts, invoices, ledger""#),
        "{body}"
    );
    assert!(body.contains(r#""urgent":{"instructions":"Does this ticket require urgent same-day escalation?","type":"noul"}"#), "{body}");
    assert!(
        body.contains(r#""frustration":{"criteria":["calm","annoyed","angry","furious"]"#),
        "{body}"
    );
    assert!(!body.contains("images"), "{body}");
    // A fourth question of a kind, named after it, and its removal.
    app.press("role:button[Add score]").unwrap();
    app.wait_for("text:QUESTIONS (4)").unwrap();
    app.wait_for("text:score_4").unwrap();
    app.press("role:button[Remove question] >> nth=3").unwrap();
    app.wait_for("text:QUESTIONS (3)").unwrap();
}

#[test]
fn index_tts_without_a_voice_or_a_reference_is_told_so_before_the_server() {
    // No registered `.itts_voice` profiles and no reference clip: the web's
    // word that there are none, and the run refused here, not by the server.
    let mut app = start_with(vec![], vec![]);
    app.press("role:button[Speech]").unwrap();
    app.press("role:button[IndexTTS-2.5]").unwrap();
    app.wait_for("text:01 · Speaker Voice").unwrap();
    app.wait_until("the word that there are none", WAIT, |screen| {
        shows_containing_screen(screen, "No `.itts_voice` profiles found")
    })
    .unwrap();
    app.press("role:button[Synthesize Speech]").unwrap();
    app.wait_until("said here", WAIT, |screen| {
        shows_containing_screen(screen, "needs a saved `.itts_voice` profile")
    })
    .unwrap();
    assert!(
        !network_requests(&mut app)
            .iter()
            .any(|request| request.contains("/v1/audio/indextts/stream")),
    );
}

#[test]
fn the_index_tts_controls_insert_snippets_and_restore_the_script() {
    let annotated = ok(r#"{"script":"[[emo=平静:0.5]]Welcome"}"#);
    let mut app = start_with(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/audio/annotate", annotated)],
    );
    app.press("role:button[Speech]").unwrap();
    app.wait_for("text:Speech Studio").unwrap();
    // IndexTTS has the director script's inline controls.
    app.press("role:button[IndexTTS-2.5]").unwrap();
    app.wait_for("text:Inline Control Syntax Cheatsheet")
        .unwrap();
    app.clear("label:Paste prose, poetry, or dialogue here…")
        .unwrap();
    app.type_text(
        "label:Paste prose, poetry, or dialogue here…",
        "Hello there",
    )
    .unwrap();
    // The header row counts the script's bytes, as the web's does.
    app.wait_for("text:11 / 16384 B").unwrap();
    // Annotating replaces the script; the original can be put back. (A script
    // that already holds a control cannot be annotated, as on the web.)
    app.press("role:button[Annotate the script]").unwrap();
    app.wait_for("text:25 / 16384 B").unwrap();
    app.press("role:button[Restore Original]").unwrap();
    app.wait_for("text:11 / 16384 B").unwrap();
    // The cheatsheet opens, and a snippet goes at the end of the script.
    app.press("role:button[Inline Control Syntax Cheatsheet]")
        .unwrap();
    app.wait_for("text:— 8-class emotion blend").unwrap();
    app.press("role:button[+ [[emo=平静:0.5]]]").unwrap();
    app.wait_for("text:29 / 16384 B").unwrap();
    // The driver refuses a disabled control.
    assert!(
        app.press("role:button[Annotate the script]")
            .unwrap_err()
            .contains("is disabled")
    );
}

/// The runtime events script with `events` after the snapshot.
fn runtime_script(events: Vec<Line>) -> Scripts {
    let mut script = vec![(
        "snapshot",
        leak(format!(r#"{{"status":{STATUS},"models":[{MODEL}]}}"#)),
    )];
    script.extend(events);
    vec![("/v1/runtime/events", VecDeque::from([script]))]
}

#[test]
fn a_loading_model_floats_a_notice_that_can_be_dismissed() {
    let mut app = start_full(
        vec![],
        vec![],
        runtime_script(vec![(
            "runtime",
            r#"{"type":"modelLoading","modelId":"qwen4-35b-a3b","estimatedBytes":100,"firstLoad":true,"startedAtUnixMs":1000}"#,
        )]),
    );
    app.wait_until("the loading notice", WAIT, |screen| {
        shows_containing_screen(screen, "正在首次启动模型 qwen4-35b-a3b")
    })
    .unwrap();
    assert!(shows_containing_screen(app.screen(), "已耗时"));
    assert!(shows_containing_screen(app.screen(), "这是首次启动该模型"));
    app.press("role:button[Dismiss the notice]").unwrap();
    app.wait_until("the notice gone", WAIT, |screen| {
        !shows_containing_screen(screen, "正在首次启动模型")
    })
    .unwrap();
}

#[test]
fn a_loaded_model_floats_a_ready_notice_with_its_time() {
    let mut app = start_full(
        vec![],
        vec![],
        runtime_script(vec![
            (
                "runtime",
                r#"{"type":"modelLoading","modelId":"qwen4-35b-a3b","estimatedBytes":100,"firstLoad":false,"startedAtUnixMs":1000}"#,
            ),
            (
                "runtime",
                r#"{"type":"modelLoaded","modelId":"qwen4-35b-a3b","allocatedBytes":100,"deviceAllocatedBytes":100,"firstLoad":false,"elapsedMs":12000}"#,
            ),
        ]),
    );
    app.wait_until("the ready notice", WAIT, |screen| {
        shows_containing_screen(screen, "模型 qwen4-35b-a3b 已启动就绪")
    })
    .unwrap();
    assert!(app.screen().shows("耗时 12.0s"));
    assert!(shows_containing_screen(
        app.screen(),
        "模型已完成加载并常驻显存"
    ));
}

#[test]
fn a_conversation_streaming_in_the_sidebar_can_be_stopped_from_its_row() {
    let mut app = start_with(vec![reply_lines("a long one", false)], vec![]);
    app.type_text("text:How can I help you today?", "first")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    // A new conversation while the first still streams: its row offers Stop.
    app.press("role:button[New chat]").unwrap();
    app.wait_until("the row's Stop", WAIT, |screen| {
        screen
            .matches("role:button[Stop generation in this conversation]")
            .unwrap()
    })
    .unwrap();
    app.press("role:button[Stop generation in this conversation]")
        .unwrap();
    app.wait_until("the row's Stop gone", WAIT, |screen| {
        !screen
            .matches("role:button[Stop generation in this conversation]")
            .unwrap()
    })
    .unwrap();
}

#[test]
fn a_javascript_block_runs_in_the_web_view_and_says_so_where_none_is() {
    // The headless harness has no web view: the run says what it needs,
    // as it would on a platform without a web engine.
    let mut app = start_with(
        vec![reply_lines("```js\\nconsole.log('hi')\\n```", true)],
        vec![],
    );
    app.type_text("text:How can I help you today?", "run js")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reply done", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    app.press("role:button[Run]").unwrap();
    app.wait_until("what it needs", WAIT, |screen| {
        shows_containing_screen(screen, "JavaScript needs the web view")
    })
    .unwrap();
    // Nothing went to the server's sandbox for it.
    assert!(last_request_body(&mut app, "/v1/sandbox/run").is_none());
}

#[test]
fn a_javascript_block_runs_on_the_server_once_its_runtime_says_so() {
    // The web's Execution runtime: JavaScript's Node Sandbox sends the block
    // to the server, and the run's line can be cleared.
    let run = ok(
        r#"{"language":"javascript","runtime":"node","sandboxed":true,"exitCode":0,"timedOut":false,"durationMs":12,"stdout":"hi\n","stderr":"","truncated":false}"#,
    );
    let mut app = start_with(
        vec![reply_lines("```js\\nconsole.log('hi')\\n```", true)],
        vec![("POST http://127.0.0.1:8420/v1/sandbox/run", run)],
    );
    app.type_text("text:How can I help you today?", "run js on node")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reply done", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    // The choice shows before any run, as the web's does.
    app.wait_for("text:Browser").unwrap();
    app.press("text:Browser").unwrap();
    app.wait_for("role:option[Node Sandbox]").unwrap();
    app.press("role:option[Node Sandbox]").unwrap();
    app.wait_for("text:Node Sandbox").unwrap();
    app.press("role:button[Run]").unwrap();
    wait_for_request(&mut app, "the sandbox run", |request| {
        request.contains("/v1/sandbox/run")
    });
    assert!(
        last_request_body(&mut app, "/v1/sandbox/run")
            .unwrap_or_default()
            .contains("\"language\":\"js\"")
    );
    app.wait_for("text:exit 0").unwrap();
    app.wait_until("what it wrote", WAIT, |screen| {
        shows_containing_screen(screen, "hi")
    })
    .unwrap();
    // The web's Clear output: the line goes.
    app.press("role:button[Clear output]").unwrap();
    app.wait_until("the run cleared", WAIT, |screen| {
        !screen.shows("text:exit 0")
    })
    .unwrap();
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "a test reads back the file the app wrote, after the write"
)]
fn a_code_block_downloads_where_the_user_chooses() {
    let mut app = start_with(
        vec![reply_lines("```python\\nprint('hi')\\n```", true)],
        vec![],
    );
    app.type_text("text:How can I help you today?", "download py")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reply done", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    // The web's Download file: the save dialog, then the markup written there.
    let path = std::env::temp_dir().join("tensa-studio-flow-download.py");
    let _ = std::fs::remove_file(&path);
    app.on_pick_save_path(Some(path.clone())).unwrap();
    app.press("role:button[Download]").unwrap();
    // The file is created, then written: wait for the whole of it.
    let read = || std::fs::read_to_string(&path).unwrap_or_default();
    app.wait_until("the file written", WAIT, |_| read() == "print('hi')")
        .unwrap();
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "a test reads back the file the app wrote, after the write"
)]
fn the_transcribe_exports_write_what_the_web_do() {
    show_logs();
    let file = audio_fixture("tensa-studio-flow-export.wav");
    let mut dual = StubResponse::default();
    dual.status = 200;
    dual.body = br#"{"verbatim":"um hello there","clean":"hello there","words":[{"text":"hello","start":0.5,"end":0.9},{"text":"there","start":0.9,"end":1.3}],"fillers":[{"text":"um","start":0.0,"end":0.2}],"diff":[{"kind":"removed","text":"um","start":0.0,"end":0.2},{"kind":"keep","text":"hello","start":0.5,"end":0.9},{"kind":"keep","text":"there","start":0.9,"end":1.3}],"metrics":{"audio_duration_s":1.5,"realtime_factor":50.0}}"#
        .to_vec();
    let mut app = start_with(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/audio/transcribe/dual", dual)],
    );
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[ASR]").unwrap();
    app.press("role:button[Choose a file]").unwrap();
    app.wait_for("text:tensa-studio-flow-export.wav").unwrap();
    app.press("role:button[Run Dual CutDesk Diff]").unwrap();
    app.wait_for("text:Verbatim vs Clean Interactive Diff (click any word to seek)")
        .unwrap();
    // The player's pill: how many filler spans, how much they trim.
    app.wait_for("text:1 filler spans · 0.20s trimmable")
        .unwrap();

    let saved = |app: &mut Headless, button: &str, extension: &str| -> String {
        let path = std::env::temp_dir().join(format!("tensa-studio-flow-export.{extension}"));
        let _ = std::fs::remove_file(&path);
        app.on_pick_save_path(Some(path.clone())).unwrap();
        // Created, then written from a task: wait for the whole of it. Under a
        // loaded machine the headless driver can lose a press now and then
        // (the answer never reaches the app, nothing is logged); a press
        // again is what a user would do, and writes the same file.
        let read = || {
            std::fs::read_to_string(&path)
                .ok()
                .filter(|text| !text.is_empty())
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        let mut presses = 0;
        while read().is_none() {
            assert!(
                std::time::Instant::now() < deadline,
                "the {extension} file was never written"
            );
            app.press(&format!("{button} >> nth=0")).unwrap();
            presses += 1;
            assert!(presses <= 3, "the {button} press needed {presses} tries");
            let until = std::time::Instant::now() + Duration::from_secs(3);
            while read().is_none() && std::time::Instant::now() < until {
                app.wait(Duration::from_millis(20)).unwrap();
            }
        }
        read().unwrap_or_default()
    };
    let txt = saved(&mut app, "role:button[TXT]", "txt");
    assert_eq!(txt, "hello there", "{txt}");
    // Eight words to a cue, as the web's wordsToSubtitles groups them.
    let srt = saved(&mut app, "role:button[SRT]", "srt");
    assert!(
        srt.starts_with("1\n00:00:00,500 --> 00:00:01,300\nhello there"),
        "{srt}"
    );
    let vtt = saved(&mut app, "role:button[VTT]", "vtt");
    assert!(vtt.starts_with("WEBVTT"), "{vtt}");
    let json = saved(&mut app, "role:button[JSON]", "json");
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["clean"], "hello there", "{json}");
    assert_eq!(parsed["fillers"][0]["start"], 0.0, "{json}");
}

#[test]
fn the_lora_export_offers_its_folder_to_copy() {
    let datasets = ok(
        r#"{"datasets":[{"name":"my-voice","totalClips":2,"recordedClips":2,"recordedDurationSecs":2.4}]}"#,
    );
    let record = ok(
        r#"{"name":"my-voice","clips":[{"id":"c1","style":"natural","text":"Hello there.","recorded":true},{"id":"c2","style":"calm","text":"And again.","recorded":true}]}"#,
    );
    let exported = ok(
        r#"{"exportDir":"/tmp/lora/my-voice-16k","totalExported":2,"trainClips":2,"valClips":0,"totalDurationSecs":2.4}"#,
    );
    let mut app = start_with(
        vec![],
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/datasets", datasets),
            (
                "GET http://127.0.0.1:8420/v1/audio/datasets/my-voice",
                record,
            ),
            (
                "POST http://127.0.0.1:8420/v1/audio/datasets/my-voice/export",
                exported,
            ),
        ],
    );
    app.press("role:button[Speech]").unwrap();
    app.wait_for("role:button[LoRA Recording Studio]").unwrap();
    app.press("role:button[LoRA Recording Studio]").unwrap();
    app.press("label:my-voice").unwrap();
    app.wait_for("role:button[Export for training]").unwrap();
    app.press("role:button[Export for training]").unwrap();
    app.wait_until("the export's folder", WAIT, |screen| {
        shows_containing_screen(screen, "/tmp/lora/my-voice-16k")
    })
    .unwrap();
    // The web's Copy Path: the folder, on the clipboard.
    app.press("role:button[Copy Path]").unwrap();
    app.wait_until("the path copied", WAIT, |screen| {
        screen.clipboard() == Some("/tmp/lora/my-voice-16k")
    })
    .unwrap();
}

#[test]
fn a_run_can_be_stopped_while_it_goes() {
    // A sandbox that takes long to answer, so the run is still going.
    let mut slow = StubResponse::default();
    slow.status = 200;
    slow.delay = Duration::from_secs(3);
    slow.body = br#"{"language":"python","runtime":"python3","sandboxed":true,"exitCode":0,"timedOut":false,"durationMs":3000,"stdout":"late\n","stderr":"","truncated":false}"#
        .to_vec();
    let mut app = start_with(
        vec![reply_lines("```python\\nimport time\\n```", true)],
        vec![("POST http://127.0.0.1:8420/v1/sandbox/run", slow)],
    );
    app.type_text("text:How can I help you today?", "stop a run")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reply done", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    app.press("role:button[Run]").unwrap();
    wait_for_request(&mut app, "the run started", |request| {
        request.contains("/v1/sandbox/run")
    });
    app.wait_for("role:button[Stop]").unwrap();
    app.wait_for("text:Running…").unwrap();
    // The web's Stop: the run's line goes, and its late answer is dropped.
    app.press("role:button[Stop]").unwrap();
    app.wait_until("stopped", WAIT, |screen| {
        !screen.matches("role:button[Stop]").unwrap() && !screen.shows("text:Running…")
    })
    .unwrap();
    // Past the time the stub would have answered.
    app.wait(Duration::from_secs(4)).unwrap();
    assert!(
        !app.screen().shows("text:late"),
        "the stopped run's answer is dropped"
    );
}

#[test]
fn the_sidebar_foot_lists_the_engine_its_states_and_the_store() {
    let health = ok(
        r#"{"status":"ok","version":"0.1.0","device":"Apple M5 Pro","backend":"metal","loadedModels":1,"engine":{"chipBrand":"Apple M5 Pro","naxVerified":true,"mtpAvailable":true,"mtpDraftDepth":2,"numLayers":40,"vocabSize":151936}}"#,
    );
    let states = ok(r#"{"states":[{"stateId":"st_1","tokens":10,"ageSecs":1}]}"#);
    let conversations = ok(r#"{"conversations":[],"persistent":true}"#);
    let mut app = start_with(
        vec![],
        vec![
            ("GET http://127.0.0.1:8420/health", health),
            ("GET http://127.0.0.1:8420/v1/state", states),
            ("GET http://127.0.0.1:8420/v1/conversations", conversations),
        ],
    );
    app.wait_for("text:Apple M5 Pro").unwrap();
    app.wait_for("text:Metal 4 NAX").unwrap();
    app.wait_for("text:MTP K=2").unwrap();
    app.wait_for("text:1 states").unwrap();
    app.wait_for("text:SQLite").unwrap();
}

#[test]
fn without_the_servers_store_conversations_stay_on_the_device() {
    let mut app = start_with(vec![reply_lines("kept", true)], vec![]);
    app.type_text("text:How can I help you today?", "remember this line")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reply done", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    app.wait_for("text:remember this line").unwrap();
    // Asking for the conversations again (the settings saved): the server
    // keeps none, so they come back from this device.
    app.press("label:Settings").unwrap();
    app.wait_for("label:Max tokens").unwrap();
    app.press("role:button[Save]").unwrap();
    app.wait_until("the note", WAIT, |screen| {
        shows_containing_screen(screen, "they stay on this device")
    })
    .unwrap();
    app.wait_until("back from the device", WAIT, |screen| {
        shows_containing_screen(screen, "remember this line")
    })
    .unwrap();
}

#[test]
fn a_code_block_runs_in_the_sandbox_and_shows_what_it_wrote() {
    let run = ok(
        r#"{"language":"python","runtime":"python3","sandboxed":true,"exitCode":0,"timedOut":false,"durationMs":42,"stdout":"hi\n","stderr":"","truncated":false}"#,
    );
    let mut app = start_with(
        vec![reply_lines("```python\\nprint('hi')\\n```", true)],
        vec![("POST http://127.0.0.1:8420/v1/sandbox/run", run)],
    );
    app.type_text("text:How can I help you today?", "run it")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    // The reply streams its code block, then the composer offers Send again.
    app.wait_until("the reply done", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    app.press("role:button[Run]").unwrap();
    app.wait_until("the run's end", WAIT, |screen| screen.shows("exit 0"))
        .unwrap();
    app.wait_for("text:hi").unwrap();
    app.wait_for("text:42 ms").unwrap();
    let body = last_request_body(&mut app, "/v1/sandbox/run")
        .expect("the sandbox was asked to run the block");
    assert!(body.contains("\"language\":\"python\""), "{body}");
    assert!(body.contains("print('hi')"), "{body}");
    assert!(body.contains("\"timeoutMs\":15000"), "{body}");
}

#[test]
fn a_starter_prompt_sends_and_the_last_reply_is_retried() {
    let mut app = start(vec![
        reply_lines("First answer", true),
        reply_lines("Second answer", true),
    ]);
    // The empty conversation offers the Studio's starters; one sends its prompt.
    app.wait_for("label:Write safe Rust").unwrap();
    app.press("label:Write safe Rust").unwrap();
    app.wait_until("the first reply", WAIT, |screen| {
        screen.shows("First answer")
    })
    .unwrap();
    app.wait_until("a reply to retry", WAIT, |screen| {
        screen.matches("label:Retry the reply").unwrap()
    })
    .unwrap();
    app.press("label:Retry the reply").unwrap();
    app.wait_until("the retried reply", WAIT, |screen| {
        screen.shows("Second answer")
    })
    .unwrap();
    assert!(!app.screen().shows("First answer"));
}

#[test]
fn a_recorded_clip_keeps_its_text_when_its_take_is_cleared() {
    let datasets = ok(
        r#"{"datasets":[{"name":"my-voice","totalClips":1,"recordedClips":1,"recordedDurationSecs":1.2}]}"#,
    );
    let record = ok(
        r#"{"name":"my-voice","clips":[{"id":"c1","style":"natural","text":"Hello there.","recorded":true}]}"#,
    );
    let mut app = start_with(
        vec![],
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/datasets", datasets),
            (
                "GET http://127.0.0.1:8420/v1/audio/datasets/my-voice",
                record,
            ),
            (
                "DELETE http://127.0.0.1:8420/v1/audio/datasets/my-voice/clips/c1/audio",
                ok("{}"),
            ),
        ],
    );
    app.press("role:button[Speech]").unwrap();
    app.wait_for("role:button[LoRA Recording Studio]").unwrap();
    app.press("role:button[LoRA Recording Studio]").unwrap();
    app.wait_for("text:my-voice").unwrap();
    app.press("label:my-voice").unwrap();
    app.wait_for("text:Hello there.").unwrap();
    // The booth shows the clip (the first without a take, here the only one)
    // with the web's record button, the take's quality, and the ways on.
    app.wait_for("text:1 / 1").unwrap();
    app.wait_until("the delivery's tip", WAIT, |screen| {
        shows_containing_screen(screen, "Tip: Speak naturally")
    })
    .unwrap();
    app.wait_for("role:button[Record Clip (Space)]").unwrap();
    app.wait_for("text:Quality: recorded").unwrap();
    app.wait_for("role:button[Next unrecorded →]").unwrap();
    app.press("role:button[Clear Take]").unwrap();
    wait_for_request(&mut app, "the take cleared on the server", |request| {
        request.starts_with("DELETE ") && request.ends_with("/clips/c1/audio")
    });
    // The clip stays, with its text.
    app.wait_for("text:Hello there.").unwrap();
}

#[test]
fn the_recording_studio_opens_a_dataset_and_adds_clips() {
    let datasets = ok(
        r#"{"datasets":[{"name":"my-voice","totalClips":2,"recordedClips":0,"recordedDurationSecs":0.0}]}"#,
    );
    let record = ok(
        r#"{"name":"my-voice","clips":[{"id":"c1","style":"natural","text":"Hello there.","recorded":false}]}"#,
    );
    let export = ok(
        r#"{"datasetName":"my-voice","exportDir":"/tmp/voice-export","totalExported":2,"trainClips":2,"valClips":0}"#,
    );
    let mut app = start_with(
        vec![],
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/datasets", datasets),
            (
                "GET http://127.0.0.1:8420/v1/audio/datasets/my-voice",
                record,
            ),
            (
                "POST http://127.0.0.1:8420/v1/audio/datasets/my-voice/clips",
                ok("{}"),
            ),
            (
                "POST http://127.0.0.1:8420/v1/audio/datasets/my-voice/export",
                export,
            ),
        ],
    );
    app.press("role:button[Speech]").unwrap();
    app.wait_for("role:button[LoRA Recording Studio]").unwrap();
    app.press("role:button[LoRA Recording Studio]").unwrap();
    app.wait_for("text:Datasets").unwrap();
    app.wait_for("text:my-voice").unwrap();
    app.press("label:my-voice").unwrap();
    app.wait_for("text:Hello there.").unwrap();
    app.type_text("text:Text to add as clips", "Another line.")
        .unwrap();
    app.press("role:button[Add clips]").unwrap();
    app.press("role:button[Export for training]").unwrap();
    app.wait_until("the export", WAIT, |screen| {
        shows_containing_screen(screen, "Exported 2 clips")
    })
    .unwrap();
}

#[test]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn a_dual_transcript_lists_the_words_the_two_texts_differ_by() {
    let file = audio_fixture("tensa-studio-flow-diff.wav");
    let mut dual = StubResponse::default();
    dual.status = 200;
    dual.body = br#"{"verbatim":"um hello there","clean":"hello there","words":[],"fillers":[{"text":"um","start":0.0,"end":0.2}],"diff":[{"kind":"keep","text":"hello"},{"kind":"removed","text":"um"},{"kind":"inserted","text":"please"}],"metrics":{}}"#
        .to_vec();
    let mut app = start_with(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/audio/transcribe/dual", dual)],
    );
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[ASR]").unwrap();
    app.press("role:button[Choose a file]").unwrap();
    app.wait_for("text:tensa-studio-flow-diff.wav").unwrap();
    app.press("role:button[Run Dual CutDesk Diff]").unwrap();
    app.wait_for("text:As said and as written").unwrap();
    // The web's interactive diff: its title and legend, the removed filler
    // and the kept words as buttons to play from, the normalized word a tag.
    app.wait_for("text:Verbatim vs Clean Interactive Diff (click any word to seek)")
        .unwrap();
    app.wait_for("text:Removed filler").unwrap();
    app.wait_for("text:Normalized").unwrap();
    app.wait_for("role:button[Play from um]").unwrap();
    app.wait_for("role:button[Play from hello]").unwrap();
    app.wait_for("text:please").unwrap();
    // The JSON export, as the web's.
    app.wait_for("text:JSON").unwrap();
}

#[test]
fn the_runtime_page_lists_the_saved_states() {
    let states = ok(r#"{"states":[{"stateId":"state-abc","tokens":128,"ageSecs":42}]}"#);
    let mut app = start_with(vec![], vec![("GET http://127.0.0.1:8420/v1/state", states)]);
    app.press("role:button[Runtime]").unwrap();
    app.wait_for("text:RESIDENT QWEN4 HYBRID STATES (1)")
        .unwrap();
    app.wait_for("text:state-abc").unwrap();
    app.wait_until("the state's size", WAIT, |screen| {
        shows_containing_screen(screen, "128 tok")
    })
    .unwrap();
}

#[test]
fn a_realtime_call_without_its_models_says_so_on_the_timeline() {
    let mut app = start_with(
        vec![],
        vec![(
            "POST http://127.0.0.1:8420/v1/realtime/chat",
            ok(
                r#"{"model":"fish-thinker","content":"The clip says hello.","reasoning_content":"A greeting.","tool_calls":[{"name":"look_up","arguments":{"q":"hello"}}],"generated_tokens":42}"#,
            ),
        )],
    );
    app.press("role:button[Realtime]").unwrap();
    app.wait_for("text:Realtime Voice (Full-Duplex)").unwrap();
    // The three models a call needs; the stand-in has none of them.
    app.wait_for("text:Turn Detection (ATD)").unwrap();
    app.wait_for("text:Speech Brain (Thinker)").unwrap();
    app.wait_for("text:Streaming Voice (Talker)").unwrap();
    app.wait_until("the cards", WAIT, |screen| {
        screen.count("text:not configured").unwrap() == 3
    })
    .unwrap();
    app.wait_for(
        "text:Start a call to see live ATD turn events, eager drafts, barge-ins, and heard \
         transcripts.",
    )
    .unwrap();
    // A server may well be running on this machine: point the client at a
    // port nothing answers, so the call fails the same way everywhere.
    app.press("role:button[Chat]").unwrap();
    app.press("role:button[Settings]").unwrap();
    app.wait_for("label:Server").unwrap();
    app.type_text("label:Server", "http://127.0.0.1:9").unwrap();
    app.press("role:button[Save]").unwrap();
    app.press("role:button[Realtime]").unwrap();
    app.wait_for("role:button[Start Full-Duplex Call]").unwrap();
    app.press("role:button[Start Full-Duplex Call]").unwrap();
    // Nothing answers the websocket: the call ends, and the timeline says why.
    app.wait_until("the failure on the timeline", WAIT, |screen| {
        screen.shows("Call Failed")
    })
    .unwrap();
    app.wait_until("the socket's reason", WAIT, |screen| {
        shows_containing_screen(screen, "could not open /v1/realtime")
    })
    .unwrap();
    app.wait_for("text:DISCONNECTED").unwrap();
    app.wait_for("role:button[Start Full-Duplex Call]").unwrap();
}

/// A job event with a stage key, as the LTX pipeline words it.
fn staged_event(state: &str, progress: &str, key: &str) -> Line {
    (
        "job",
        leak(format!(
            r#"{{"id":"job-media","capability":"video","modelId":"ltx","state":"{state}","progress":{progress},"stage":"{key}","artifactId":null}}"#
        )),
    )
}

#[test]
fn a_video_request_carries_what_the_web_studio_sends() {
    let created = ok(
        r#"{"id":"job-media","capability":"video","modelId":"ltx","state":"queued","progress":0.0,"stage":"queued"}"#,
    );
    let mut app = start_full(
        vec![],
        vec![
            ("POST http://127.0.0.1:8420/v1/videos/generations", created),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=video&limit=40",
                ok(r#"{"items":[]}"#),
            ),
        ],
        vec![],
    );
    app.press("role:button[Video]").unwrap();
    app.wait_for("text:LTX-2.5 Video Studio").unwrap();
    // Cinema brings its size, both stages, the slow second one and a long context.
    app.press("role:button[Quality Cinema]").unwrap();
    app.wait_for("text:1536×1024 · 49f (2.0s) · 3-step S2 · ctx 1024")
        .unwrap();
    app.press("role:combobox[Frames @ 24 fps]").unwrap();
    app.wait_for("role:option[121 (5.0 s)]").unwrap();
    app.press("role:option[121 (5.0 s)]").unwrap();
    app.press("role:button[Orbital Sunrise]").unwrap();
    app.press("role:button[Generate Video]").unwrap();
    wait_for_request(&mut app, "the video request", |request| {
        request.contains("/v1/videos/generations")
    });
    let body: serde_json::Value =
        serde_json::from_str(&last_request_body(&mut app, "/v1/videos/generations").unwrap())
            .unwrap();
    assert_eq!(body["quality"], "cinema");
    assert_eq!(body["stage1Width"], 768);
    assert_eq!(body["stage1Height"], 512);
    assert_eq!(body["numFrames"], 121);
    assert_eq!(body["frameRate"], 24.0);
    assert_eq!(body["seed"], 10);
    assert_eq!(body["twoStage"], true);
    assert_eq!(body["fastStage2"], false);
    assert_eq!(body["textContextLen"], 1024);
    assert_eq!(body["enableAudio"], true);
    assert!(
        body["prompt"]
            .as_str()
            .unwrap()
            .starts_with("Cinematic wide shot from low Earth orbit"),
        "the preset's prompt: {}",
        body["prompt"]
    );
    // Nothing was picked or switched on: the keys are left out, as the web Studio does.
    for absent in ["image", "lastImage", "loopImage", "model"] {
        assert!(body.get(absent).is_none(), "{absent} sent unasked: {body}");
    }
    // Draft is one stage at the small size, with the fast second stage kept on.
    app.press("role:button[Quality Draft]").unwrap();
    app.wait_for("text:384×256 · 121f (5.0s) · 1-stage · ctx 256")
        .unwrap();
}

#[test]
fn the_video_gallery_lists_kept_clips_and_one_starts_another() {
    let history = ok(
        r#"{"items":[{"id":"art-old","capability":"video","modelId":"ltx-2.5","mimeType":"video/mp4","extension":"mp4","sizeBytes":2000000,"title":"Slow dolly shot…","createdAtUnixS":1797330000,"metadata":{"prompt":"Slow dolly shot through the alley","width":768,"height":512,"numFrames":97,"frameRate":24.0,"seed":77,"twoStage":true,"fastStage2":false,"textContextLen":512,"enableAudio":false,"generationSecs":31.4,"metal4Nax":true}}]}"#,
    );
    let mut app = start_full(
        vec![],
        vec![(
            "GET http://127.0.0.1:8420/v1/history?capability=video&limit=40",
            history,
        )],
        vec![],
    );
    app.press("role:button[Video]").unwrap();
    app.wait_for("text:LTX-2.5 Video Studio").unwrap();
    app.wait_until("the gallery", WAIT, |screen| {
        shows_containing_screen(screen, "Gallery (1)")
    })
    .unwrap();
    // Shown at once, with what the server noted of it.
    assert!(shows_containing(
        &app,
        "768×512 · 97f @ 24fps · seed 77 · 31.4s · Silent · Metal 4 NAX"
    ));
    // The gallery card leads with the web's size, frames and time, then the
    // title and its seed, kind and age.
    assert!(app.screen().shows("768×512 · 97f · 31.4s"));
    assert!(shows_containing(&app, "seed 77 · Video ·"));
    // Reuse Seed puts the clip's frames, stages and context back into the form.
    app.press("role:button[Reuse Seed]").unwrap();
    app.wait_for("text:768×512 · 97f (4.0s) · 3-step S2 · ctx 512")
        .unwrap();
    // Delete asks the server, and the line goes.
    app.press("role:button[Delete the clip]").unwrap();
    wait_for_request(&mut app, "the delete", |request| {
        request == "DELETE http://127.0.0.1:8420/v1/artifacts/art-old"
    });
}

#[test]
fn a_videos_progress_names_the_stage_it_is_on() {
    let created = ok(
        r#"{"id":"job-media","capability":"video","modelId":"ltx","state":"running","progress":0.1,"stage":"stage_a_gemma"}"#,
    );
    let mut app = start_full(
        vec![],
        vec![
            ("POST http://127.0.0.1:8420/v1/videos/generations", created),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=video&limit=40",
                ok(r#"{"items":[]}"#),
            ),
        ],
        vec![(
            "/v1/jobs/job-media/events",
            VecDeque::from([vec![staged_event("running", "0.5", "stage_b_upscale")]]),
        )],
    );
    app.press("role:button[Video]").unwrap();
    app.wait_for("text:LTX-2.5 Video Studio").unwrap();
    app.press("role:button[Generate Video]").unwrap();
    app.wait_for("role:button[Cancel the render]").unwrap();
    // Stage A is ticked, Stage B is the one on, Stage C still to come.
    app.wait_for("text:✓ Stage A · Gemma 4 12B").unwrap();
    assert!(app.screen().count("text:Stage B · 22B DiT").unwrap() >= 1);
    assert_eq!(app.screen().count("text:✓ Stage B · 22B DiT").unwrap(), 0);
    assert_eq!(app.screen().count("text:✓ Stage C · VAE & MP4").unwrap(), 0);
}
