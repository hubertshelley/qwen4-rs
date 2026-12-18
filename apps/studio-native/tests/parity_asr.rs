//! The Transcribe page's parity with the web Studio: the result shown
//! follows the mode, the JSON export is the server's own JSON, a script-less
//! alignment is refused with the web's words, a loaded file shows its size,
//! the history says when it is empty and refreshes, the player pauses, and
//! the recording studio asks for clips in the natural delivery by default.

#![allow(clippy::unwrap_used)]

mod common;

use std::time::Duration;

use common::*;
use nsh_testing::{Headless, StubResponse};

/// A `200` response whose body is `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// Writes a small audio fixture and gives its path.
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

/// Waits for the player to open a clip; gives the calls heard so far.
fn wait_for_open(app: &Headless) -> Vec<nsh_testing::AudioCall> {
    for _ in 0..150 {
        let calls = app.audio_calls();
        if calls.iter().any(|call| call.command == "open") {
            return calls;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    app.audio_calls()
}

/// The dual read the stand-in answers, with a field this client does not
/// read and the telemetry the web shows.
const DUAL: &str = r#"{"verbatim":"um hello there","clean":"hello there","words":[{"text":"hello","start":0.5,"end":0.9},{"text":"there","start":0.9,"end":1.3}],"fillers":[{"text":"um","start":0.0,"end":0.2}],"metrics":{"audio_duration_s":1.5,"realtime_factor":50.0,"encoder_ms":20.4,"decoder_ms":10.5,"decode_tok_s":41.2,"align_ms":5.0,"total_ms":38.9},"unmodelled":{"kept":true}}"#;

/// Opens the ASR page with the fixture picked.
fn asr_with_file(routes: Vec<(&str, StubResponse)>, name: &str) -> Headless {
    let file = audio_fixture(name);
    let mut app = start_with(vec![], routes);
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[ASR]").unwrap();
    app.press("role:button[Choose a file]").unwrap();
    app.wait_until("the file loaded", WAIT, |screen| {
        screen.texts().iter().any(|text| text.starts_with(name))
    })
    .unwrap();
    app
}

/// Waits until a text on screen contains `needle`.
fn wait_shows(app: &mut Headless, what: &str, needle: &str) {
    app.wait_until(what, WAIT, |screen| shows_containing_screen(screen, needle))
        .unwrap();
}

/// Waits until no text on screen contains `needle`.
fn wait_not_shows(app: &mut Headless, what: &str, needle: &str) {
    app.wait_until(what, WAIT, |screen| {
        !shows_containing_screen(screen, needle)
    })
    .unwrap();
}

/// Saves through `button` and gives what was written.
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test reads back the file the app wrote, after the write"
)]
fn saved(app: &mut Headless, button: &str, extension: &str) -> String {
    let path = std::env::temp_dir().join(format!("tensa-studio-parity-asr.{extension}"));
    let _ = std::fs::remove_file(&path);
    app.on_pick_save_path(Some(path.clone())).unwrap();
    app.press(&format!("{button} >> nth=0")).unwrap();
    let read = || {
        std::fs::read_to_string(&path)
            .ok()
            .filter(|text| !text.is_empty())
    };
    app.wait_until("the file written", Duration::from_secs(20), |_| {
        read().is_some()
    })
    .unwrap();
    read().unwrap_or_default()
}

#[test]
fn the_result_shown_follows_the_mode_and_the_json_export_is_the_servers() {
    let transcript = ok(
        r#"{"text":"hello there","language":"en","duration":1.5,"words":[{"text":"hello","start":0.5,"end":0.9}],"metrics":{"realtime_factor":80.0,"total_ms":12.0},"extra_field":7}"#,
    );
    let mut app = asr_with_file(
        vec![
            (
                "POST http://127.0.0.1:8420/v1/audio/transcribe/dual",
                ok(DUAL),
            ),
            (
                "POST http://127.0.0.1:8420/v1/audio/transcriptions",
                transcript,
            ),
        ],
        "tensa-studio-parity-mode.wav",
    );
    app.press("role:button[Run Dual CutDesk Diff]").unwrap();
    wait_for_request(&mut app, "the dual read", |request| {
        request.ends_with("/v1/audio/transcribe/dual")
    });
    app.wait_until("the dual card", WAIT, |screen| {
        shows_containing_screen(screen, "As said and as written")
    })
    .unwrap();
    // The web's telemetry bar, with what the server said of the cost.
    wait_shows(
        &mut app,
        "the telemetry",
        "2 words · 1.5 s of audio · 50.0× real time · enc 20ms · dec 11ms (41 tok/s) · align 5ms \
         · total 39ms",
    );
    // Switched to Transcribe: the dual card goes, though its result is had.
    app.press("role:button[Transcribe]").unwrap();
    wait_not_shows(&mut app, "the dual card gone", "As said and as written");
    app.press("role:button[Transcribe Audio]").unwrap();
    wait_shows(&mut app, "Transcript", "Transcript");
    assert_eq!(
        app.screen().count("text:As said and as written").unwrap(),
        0
    );
    assert!(!shows_containing(
        &app,
        "Verbatim vs Clean Interactive Diff"
    ));
    // Back to Dual: the dual read is shown again, not the transcript.
    app.press("role:button[Dual Diff]").unwrap();
    wait_shows(&mut app, "the dual card back", "As said and as written");
    wait_not_shows(&mut app, "the transcript gone", "Transcript");
    // To Align, with nothing placed: the empty state, no card at all.
    app.press("role:button[Align 10ms]").unwrap();
    wait_shows(&mut app, "the empty state", "Ready to Transcribe & Align");
    wait_not_shows(&mut app, "no card in Align", "As said and as written");
    // The JSON export is the server's payload of the mode's result, with
    // what this client does not read kept.
    app.press("role:button[Transcribe]").unwrap();
    let json = saved(&mut app, "role:button[JSON]", "json");
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["extra_field"], 7, "{json}");
    assert_eq!(parsed["text"], "hello there", "{json}");
    assert_eq!(parsed["language"], "en", "{json}");
    app.press("role:button[Dual Diff]").unwrap();
    let json = saved(&mut app, "role:button[JSON]", "json");
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["unmodelled"]["kept"], true, "{json}");
    assert_eq!(parsed["clean"], "hello there", "{json}");
}

#[test]
fn aligning_without_a_script_is_refused_in_the_webs_words() {
    let mut app = asr_with_file(vec![], "tensa-studio-parity-noscript.wav");
    app.press("role:button[Align 10ms]").unwrap();
    app.press("role:button[Align Words (10ms)]").unwrap();
    wait_shows(
        &mut app,
        "the web's words",
        "Please enter a reference script for 10ms forced alignment.",
    );
    // Nothing went to the server.
    assert!(
        !network_requests(&mut app)
            .iter()
            .any(|request| request.contains("/v1/audio/align"))
    );
}

#[test]
fn a_loaded_file_shows_its_size_beside_its_name() {
    let mut app = asr_with_file(vec![], "tensa-studio-parity-size.wav");
    // The fixture is 8 bytes: the web's `(size / 1024).toFixed(0)` rounds
    // it to nothing, so the smallest shown is 1 KB.
    assert!(shows_containing(&app, "1 KB"));
    // The player is offered with the file in place.
    app.wait_for("role:button[Play]").unwrap();
}

#[test]
fn the_history_says_when_it_is_empty_and_refreshes_from_the_server() {
    let empty = ok(r#"{"items":[]}"#);
    let mut app = asr_with_file(
        vec![(
            "GET http://127.0.0.1:8420/v1/history?capability=asr&limit=40",
            empty,
        )],
        "tensa-studio-parity-history.wav",
    );
    wait_shows(&mut app, "History (0)", "History (0)");
    app.press("role:button[History]").unwrap();
    wait_shows(
        &mut app,
        "No saved transcriptions yet.",
        "No saved transcriptions yet.",
    );
    app.press("role:button[Refresh]").unwrap();
    wait_for_request(&mut app, "the history read again", |request| {
        request.contains("/v1/history?capability=asr&limit=40")
    });
    // Read on open, then once more for the Refresh.
    let reads = network_requests(&mut app)
        .into_iter()
        .filter(|request| request.contains("/v1/history?capability=asr&limit=40"))
        .count();
    assert!(reads >= 2, "{reads} reads of the history");
}

#[test]
fn the_player_pauses_the_clip_instead_of_stopping_it() {
    let mut app = asr_with_file(vec![], "tensa-studio-parity-pause.wav");
    app.press("role:button[Play]").unwrap();
    wait_for_open(&app);
    app.wait_for("role:button[Pause]").unwrap();
    app.press("role:button[Pause]").unwrap();
    // A pause command to the same player; the player is not closed or
    // opened again, as a stop would have it.
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        let calls = app.audio_calls();
        let paused = calls.iter().any(|call| call.command == "pause");
        if paused || std::time::Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let calls = app.audio_calls();
    assert!(
        calls.iter().any(|call| call.command == "pause"),
        "{calls:?}"
    );
    assert_eq!(
        calls.iter().filter(|call| call.command == "open").count(),
        1
    );
    assert!(!calls.iter().any(|call| call.command == "close"));
}

#[test]
fn the_recording_studio_asks_for_clips_in_the_natural_delivery_by_default() {
    let datasets = ok(
        r#"{"datasets":[{"name":"my-voice","totalClips":1,"recordedClips":0,"recordedDurationSecs":0.0}]}"#,
    );
    let record = ok(
        r#"{"name":"my-voice","clips":[{"id":"c1","style":"natural","text":"Hello there.","recorded":false}]}"#,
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
        ],
    );
    app.press("role:button[Speech]").unwrap();
    app.wait_for("role:button[LoRA Recording Studio]").unwrap();
    app.press("role:button[LoRA Recording Studio]").unwrap();
    wait_shows(&mut app, "Datasets", "Datasets");
    wait_shows(&mut app, "my-voice", "my-voice");
    app.press("label:my-voice").unwrap();
    wait_shows(&mut app, "Hello there.", "Hello there.");
    app.type_text("text:Text to add as clips", "Another line.")
        .unwrap();
    app.press("role:button[Add clips]").unwrap();
    wait_for_request(&mut app, "the clips added", |request| {
        request.ends_with("/v1/audio/datasets/my-voice/clips") && request.starts_with("POST ")
    });
    let sent = last_request_body(&mut app, "/v1/audio/datasets/my-voice/clips").unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&sent).unwrap();
    assert_eq!(parsed["style"], "natural", "{sent}");
    assert!(
        !parsed["text"].as_str().unwrap_or_default().is_empty(),
        "{sent}"
    );
}

/// The words come as the web's chips: the word and its start in seconds,
/// each a press that plays from it.
#[test]
fn the_words_come_as_chips_with_their_start_in_seconds() {
    let mut app = asr_with_file(
        vec![(
            "POST http://127.0.0.1:8420/v1/audio/transcribe/dual",
            ok(DUAL),
        )],
        "tensa-studio-parity-chips.wav",
    );
    app.press("role:button[Run Dual CutDesk Diff]").unwrap();
    app.wait_for("text:Verbatim vs Clean Interactive Diff (click any word to seek)")
        .unwrap();
    app.wait_for("text:0.50s").unwrap();
    app.wait_for("text:0.90s").unwrap();
    app.wait_for("role:button[Play from hello]").unwrap();
    app.wait_for("role:button[Play from there]").unwrap();
}
