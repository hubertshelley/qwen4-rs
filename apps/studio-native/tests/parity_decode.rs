//! The reference clip a picked file becomes, as the web Studio's browser
//! makes it: an `m4a` (AAC, made with macOS's `afconvert`; a WAV where that
//! is absent) is decoded in the client to mono 16-bit WAV, named on the page
//! with its length, and the WAV is what the save-voice request carries.

#![allow(clippy::unwrap_used, clippy::expect_used)]
// The fixture is made and read before the engine starts, which the async
// process and file system would only be in the way of.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;

use std::{path::PathBuf, process::Command};

use base64::Engine;
use common::{WAIT, last_request_body_to, start_with, wait_for_request};
use nsh_testing::{Headless, StubResponse};
use tensa_studio_native::audio::decode::to_wav;

/// The voices the server has: no clones, so the reference is the voice.
const VOICES: &str = r#"{"presets":[{"id":"narrator","label":"Narrator","category":"story","instruct":"calm narrator","sampleText":"Once."}],"voices":[],"indexttsVoices":[]}"#;

/// A reply that says `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// Half a second of a 440 Hz tone at 48 kHz, as a mono 16-bit WAV.
#[allow(
    clippy::disallowed_methods,
    reason = "a fixture is written before the engine starts"
)]
fn tone_wav(path: &std::path::Path) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "a tone's phase and sample"
    )]
    for i in 0..24_000_i32 {
        let phase = f64::from(i) * 440.0 / 48_000.0;
        writer
            .write_sample((f64::from(i16::MAX) * (phase * std::f64::consts::TAU).sin()) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();
}

/// The fixture: half a second of tone as an AAC `.m4a` made with
/// `afconvert`, or as the WAV itself where `afconvert` is absent or fails
/// (printed, so the test's output says which was used).
#[allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "the fixture is converted before the engine starts, which the async process needs"
)]
fn clip_fixture() -> (PathBuf, &'static str) {
    let dir = std::env::temp_dir().join(format!("tensa-parity-decode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wav = dir.join("tensa-parity-tone.wav");
    tone_wav(&wav);
    #[cfg(target_os = "macos")]
    {
        let m4a = dir.join("tensa-parity-tone.m4a");
        let converted = Command::new("/usr/bin/afconvert")
            .args(["-f", "m4af", "-d", "aac"])
            .arg(&wav)
            .arg(&m4a)
            .status()
            .is_ok_and(|status| status.success());
        if converted {
            eprintln!("clip fixture: {}", m4a.display());
            return (m4a, "m4a");
        }
    }
    eprintln!(
        "clip fixture: {} (afconvert is absent or failed: the WAV itself is used)",
        wav.display()
    );
    (wav, "wav")
}

#[test]
fn picking_an_m4a_or_wav_reference_sends_the_wav_it_decodes_to() {
    let (file, kind) = clip_fixture();
    let decoded = to_wav(&std::fs::read(&file).unwrap(), Some(kind)).unwrap();
    // The clip is the tone's half second (an `m4a` keeps its encoder's
    // priming: afconvert declares no edit list to trim it by).
    assert!(
        decoded
            .duration
            .abs_diff(std::time::Duration::from_millis(500))
            <= std::time::Duration::from_millis(100),
        "{:?}",
        decoded.duration
    );
    assert_eq!(decoded.sample_rate, 48_000);
    let label = format!(
        "tensa-parity-tone.{kind} ({:.1}s)",
        decoded.duration.as_secs_f64()
    );

    let mut app: Headless = start_with(
        Vec::new(),
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/voices", ok(VOICES)),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=tts&limit=30",
                ok(r#"{"items":[]}"#),
            ),
            ("POST http://127.0.0.1:8420/v1/audio/voices", ok("{}")),
        ],
    );
    app.press("role:button[Speech]").unwrap();
    app.wait_for("text:Speech Studio").unwrap();
    app.press("role:button[Voice Cloning]").unwrap();
    app.wait_for("text:Clone a new voice").unwrap();
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[Reference clip]").unwrap();
    app.wait_for(&format!("text:{label}")).unwrap();
    app.type_text(
        "label:Display name (e.g. Tyr Podcast Voice)",
        "Decoded Clip Voice",
    )
    .unwrap();
    app.wait_until("the voice can be saved", WAIT, |screen| {
        screen.enabled("role:button[Save voice]").unwrap()
    })
    .unwrap();
    app.press("role:button[Save voice]").unwrap();
    wait_for_request(&mut app, "the voice saved", |request| {
        request.starts_with("POST ") && request.ends_with("/v1/audio/voices")
    });
    let body = last_request_body_to(&mut app, "POST", "/v1/audio/voices").unwrap();
    let request: serde_json::Value = serde_json::from_str(&body).unwrap();
    let reference = request["refAudioBase64"].as_str().unwrap();
    let wav = base64::engine::general_purpose::STANDARD
        .decode(reference)
        .unwrap();
    assert!(wav.starts_with(b"RIFF"), "not a WAV: {} bytes", wav.len());
    // The same WAV the clip decodes to: mono 16-bit at the file's rate.
    assert_eq!(wav, decoded.wav);
}
