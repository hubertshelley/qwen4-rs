//! The parity flows of the Speech page against the web Studio's `IndexTTS` and
//! `VoxCPM` workbenches: the wire contract of each request, the `done` of the
//! `IndexTTS` stream, Mute Preview, the annotation's `poetry` and guard, the
//! custom tone, and the history's filter and delete.
//!
//! The synthesis streams are read through a source the test holds: each
//! request's body is kept, and the answer's pieces are sent when the test
//! wants them.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]

mod common;

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

use common::{WAIT, shows_containing_screen};
use nsh_core::{Point, Points, element::EngineContext};
use nsh_engine::{EngineConfig, Root, Size};
use nsh_testing::{DragOptions, Headless, StubNetwork, StubResponse};
use tensa_studio_native::api::{
    Streams,
    speech::{BytePiece, ByteRx, ByteSource, ByteStreams},
    sse::{EventRx, EventSource, StreamRequest},
};

/// A reply that says `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// The voices the server has: one design preset, one registered `IndexTTS`
/// voice, no clones.
const VOICES: &str = r#"{"presets":[{"id":"narrator","label":"Narrator","category":"story","instruct":"calm narrator","sampleText":"Once."}],"voices":[],"indexttsVoices":[{"id":"warm","durationSecs":2.0}]}"#;

/// Where a held stream's pieces go.
type PieceSender = tokio::sync::mpsc::Sender<Result<BytePiece, String>>;

/// A source of synthesis streams the test holds: every request is kept, and
/// the answer's sender is kept open for the test to feed.
#[derive(Clone, Default)]
struct Held {
    requests: Arc<Mutex<Vec<StreamRequest>>>,
    held: Arc<Mutex<Vec<PieceSender>>>,
}

impl Held {
    /// The body of the `n`th request made (from 0).
    fn body(&self, n: usize) -> String {
        self.requests.lock().unwrap()[n]
            .body
            .clone()
            .unwrap_or_default()
    }

    /// Sends `piece` to the `n`th stream.
    fn send(&self, n: usize, piece: BytePiece) {
        self.held.lock().unwrap()[n].try_send(Ok(piece)).unwrap();
    }

    /// Ends every stream.
    fn end(&self) {
        self.held.lock().unwrap().clear();
    }
}

impl ByteSource for Held {
    fn open(&self, request: StreamRequest) -> ByteRx {
        self.requests.lock().unwrap().push(request);
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        self.held.lock().unwrap().push(tx);
        rx
    }
}

/// No event streams: each ends at once (the runtime's events are not what
/// these flows are about).
struct NoEvents;

impl EventSource for NoEvents {
    fn open(&self, _request: StreamRequest) -> EventRx {
        let (_tx, rx) = tokio::sync::mpsc::channel(16);
        rx
    }
}

/// Starts the app with `routes` answered and `held` serving its synthesis
/// streams; gives the app and the network to read what it asked for.
fn start(routes: Vec<(&str, StubResponse)>, held: Held) -> (Headless, Arc<StubNetwork>) {
    let mut status = StubResponse::default();
    status.status = 200;
    status.body = common::STATUS.as_bytes().to_vec();
    let mut models = StubResponse::default();
    models.status = 200;
    models.body = format!(r#"{{"models":[{}]}}"#, common::MODEL).into_bytes();
    let mut routes: Vec<(String, StubResponse)> = routes
        .into_iter()
        .map(|(route, response)| (route.to_owned(), response))
        .collect();
    routes.extend([
        (
            "GET http://127.0.0.1:8420/v1/runtime/status".to_owned(),
            status,
        ),
        (
            "GET http://127.0.0.1:8420/v1/runtime/models".to_owned(),
            models,
        ),
    ]);
    let network = Arc::new(StubNetwork::new(routes));
    let mut app = Headless::start(EngineConfig {
        viewport: Size::new(Points(1200.0), Points(800.0)),
        network: Some(Arc::clone(&network) as Arc<StubNetwork>),
        context: EngineContext::default()
            .with(Streams(Arc::new(NoEvents)))
            .with(ByteStreams(Arc::new(held))),
        ..EngineConfig::new(Root::of::<tensa_studio_native::App>())
    })
    .unwrap();
    app.wait_for("text:How can I help you today?").unwrap();
    (app, network)
}

/// `METHOD URL` for every request the app made, in order.
fn requests(app: &mut Headless, network: &Arc<StubNetwork>) -> Vec<String> {
    app.wait(Duration::from_millis(50)).unwrap();
    network
        .requests()
        .iter()
        .map(|request| format!("{} {}", request.method, request.url))
        .collect()
}

/// The body of the last `POST` to `path` (a GET to the same path may follow).
fn last_body(app: &mut Headless, network: &Arc<StubNetwork>, path: &str) -> Option<String> {
    app.wait(Duration::from_millis(50)).unwrap();
    network
        .requests()
        .iter()
        .rev()
        .find(|request| request.method == "POST" && request.url.contains(path))
        .and_then(|request| match &request.body {
            nsh_core::platform::HttpBody::Bytes(bytes) => {
                Some(String::from_utf8_lossy(bytes).into_owned())
            }
            _ => None,
        })
}

/// Waits until the app made a request `matches`, and returns them all.
fn wait_for(
    app: &mut Headless,
    network: &Arc<StubNetwork>,
    what: &str,
    matches: impl Fn(&str) -> bool,
) -> Vec<String> {
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        let all = requests(app, network);
        if all.iter().any(|request| matches(request)) {
            return all;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{what} never went out: {all:?}"
        );
    }
}

/// A WAV of one second of silence, as a picked reference clip.
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn wav_fixture(name: &str) -> PathBuf {
    let file = std::env::temp_dir().join(name);
    let recording = tensa_studio_native::audio::recorder::Recording {
        samples: vec![0.0; 16_000],
        sample_rate: 16_000,
        channels: 1,
    };
    std::io::Write::write_all(&mut std::fs::File::create(&file).unwrap(), &recording.wav())
        .unwrap();
    file
}

/// Opens the Speech page on `engine` (the `IndexTTS` switch is pressed for it).
fn open_speech(app: &mut Headless, engine: &str) {
    app.press("role:button[Speech]").unwrap();
    app.wait_for("text:Speech Studio").unwrap();
    if engine == "IndexTTS-2.5" {
        app.press("role:button[IndexTTS-2.5]").unwrap();
        app.wait_for("text:01 · Speaker Voice").unwrap();
    } else {
        app.wait_for("text:1. Choose Voice").unwrap();
    }
}

/// Replaces the script with `text`.
fn type_script(app: &mut Headless, text: &str) {
    app.clear("label:Paste prose, poetry, or dialogue here…")
        .unwrap();
    app.type_text("label:Paste prose, poetry, or dialogue here…", text)
        .unwrap();
}

#[test]
fn the_index_tts_stream_request_carries_zh_alpha_two_and_no_voice_with_a_reference() {
    let file = wav_fixture("tensa-parity-ref.wav");
    let held = Held::default();
    let (mut app, network) = start(
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/voices", ok(VOICES)),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=tts&limit=30",
                ok(r#"{"items":[]}"#),
            ),
        ],
        held.clone(),
    );
    open_speech(&mut app, "IndexTTS-2.5");
    // A registered voice is chosen by default; a reference clip replaces it.
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[Zero-shot Ref WAV]").unwrap();
    app.wait_for("text:Using: tensa-parity-ref.wav (1.0s)")
        .unwrap();
    type_script(&mut app, "Hello there");
    // The alpha slider runs to 2.0: dragged to its end.
    app.drag(
        "label:Emotion Alpha",
        Point::new(Points(600.0), Points(0.0)),
        DragOptions::default(),
    )
    .unwrap();
    app.wait_for("text:2.00").unwrap();
    app.press("role:button[Synthesize Speech]").unwrap();
    app.wait_for("text:Connecting to IndexTTS stream…").unwrap();
    app.wait_until("the stream request", WAIT, |_| {
        !held.requests.lock().unwrap().is_empty()
    })
    .unwrap();
    let body = held.body(0);
    assert!(body.contains(r#""language":"zh""#), "{body}");
    assert!(body.contains(r#""emoAlpha":2.0"#), "{body}");
    assert!(body.contains(r#""stream":true"#), "{body}");
    assert!(body.contains(r#""responseFormat":"wav""#), "{body}");
    assert!(body.contains(r#""refAudioBase64":"UklG"#), "{body}");
    // The voice is left out once a reference clip speaks in its place.
    assert!(!body.contains(r#""voice""#), "{body}");
    assert!(body.contains(r#""model":"indextts-2.5""#), "{body}");
    held.end();
    // A stream that ends without a word is no failure of the page's own.
    let _ = network;
}

#[test]
fn a_done_event_writes_the_summary_and_says_completed_and_mute_silences_the_audition() {
    let held = Held::default();
    let (mut app, network) = start(
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/voices", ok(VOICES)),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=tts&limit=30",
                ok(r#"{"items":[]}"#),
            ),
        ],
        held.clone(),
    );
    open_speech(&mut app, "IndexTTS-2.5");
    type_script(&mut app, "Hello there");
    app.press("role:button[Synthesize Speech]").unwrap();
    app.wait_until("the stream opened", WAIT, |_| {
        !held.held.lock().unwrap().is_empty()
    })
    .unwrap();
    held.send(
        0,
        BytePiece::Head {
            status: 200,
            headers: Vec::new(),
        },
    );
    let chunk = |text: &str, index: usize| {
        format!(
            r#"{{"event":"chunk","pcmBase64":"AAAAAA==","sampleRate":22050,"utteranceIndex":{index},"totalUtterances":2,"text":"{text}","elapsedSecs":0.4567}}"#
        )
    };
    held.send(
        0,
        BytePiece::Body(format!("{}\n", chunk("Hello", 1)).into_bytes()),
    );
    app.wait_for("text:Synthesizing segment 1 / 2 · auditioning live…")
        .unwrap();
    app.wait_for("role:button[Mute Preview]").unwrap();
    // Mute silences the live audition alone: the synthesis goes on.
    app.press("role:button[Mute Preview]").unwrap();
    app.wait_for_gone("role:button[Mute Preview]", WAIT)
        .unwrap();
    assert!(
        tensa_studio_native::store::speech::preview_muted(),
        "the audition is muted"
    );
    app.wait_for("role:button[Stop]").unwrap();
    held.send(
        0,
        BytePiece::Body(format!("{}\n", chunk("there", 2)).into_bytes()),
    );
    held.send(
        0,
        BytePiece::Body(
            br#"{"event":"done","url":"http://127.0.0.1:8420/v1/artifacts/a1","durationMs":1500,"elapsedMs":2875.4,"sampleRate":22050}"#
                .to_vec(),
        ),
    );
    held.end();
    app.wait_for("text:Completed").unwrap();
    app.wait_until("the summary line", WAIT, |screen| {
        shows_containing_screen(
            screen,
            "warm · zh · 1.0× · 22050 Hz · audio 1.50s · total 2.88s · first segment 0.46s",
        )
    })
    .unwrap();
    // The history is read again once the clip is done.
    let refreshes = requests(&mut app, &network)
        .iter()
        .filter(|request| request.contains("/v1/history?capability=tts"))
        .count();
    assert!(refreshes >= 2, "the history was refreshed: {refreshes}");
}

#[test]
fn annotate_sends_poetry_and_is_refused_while_the_script_holds_a_control() {
    let (mut app, network) = start(
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/voices", ok(VOICES)),
            (
                "POST http://127.0.0.1:8420/v1/audio/annotate",
                ok(r#"{"script":"[[emo=平静:0.5]]Line one. [[pause=300]] Line two."}"#),
            ),
        ],
        Held::default(),
    );
    open_speech(&mut app, "IndexTTS-2.5");
    // Verse: a blank line between the lines, told to the annotator.
    type_script(&mut app, "Line one.\n\nLine two.");
    app.press("role:button[Annotate the script]").unwrap();
    let body = last_body(&mut app, &network, "/v1/audio/annotate").expect("annotated");
    assert!(body.contains(r#""poetry":true"#), "{body}");
    // The box's words are not on screen as text; its byte count is.
    app.wait_for("text:51 / 16384 B").unwrap();
    app.wait_for("role:button[Restore Original]").unwrap();
    // A script that already holds a control is not annotated again: the
    // button is disabled, and a press on it asks nothing.
    app.wait_until(
        "the control in the script disables annotating",
        WAIT,
        |screen| !screen.enabled("role:button[Annotate the script]").unwrap(),
    )
    .unwrap();
    let _ = app.press("role:button[Annotate the script]");
    app.wait(Duration::from_millis(200)).unwrap();
    let asked = requests(&mut app, &network)
        .iter()
        .filter(|request| request.contains("/v1/audio/annotate"))
        .count();
    assert_eq!(asked, 1, "one annotation, none for the controlled script");
}

#[test]
fn the_voxcpm_request_carries_the_web_contract_and_the_custom_tone() {
    let held = Held::default();
    let mut wav = StubResponse::default();
    wav.status = 200;
    wav.headers = vec![("content-type".to_owned(), "audio/wav".to_owned())];
    wav.body = b"RIFF\0\0\0WAVEfmt ".to_vec();
    let (mut app, network) = start(
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/voices", ok(VOICES)),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=tts&limit=30",
                ok(r#"{"items":[]}"#),
            ),
            ("POST http://127.0.0.1:8420/v1/audio/speech", wav),
        ],
        held.clone(),
    );
    open_speech(&mut app, "VoxCPM2");
    // The Custom… chip shows its instruction, and the chip's text is sent.
    app.press("role:button[Custom…]").unwrap();
    app.type_text(
        "label:Custom voice-design style instruction…",
        "warm radio host",
    )
    .unwrap();
    app.wait_until("the mirror names the custom tone", WAIT, |screen| {
        shows_containing_screen(screen, "--instruct \"warm radio host\"")
    })
    .unwrap();
    // Under a preset voice, the preset's instruction is merged with the tone.
    app.press("role:button[Voice Narrator]").unwrap();
    app.wait_until("the merged instruction", WAIT, |screen| {
        shows_containing_screen(screen, "--instruct \"calm narrator, warm radio host\"")
    })
    .unwrap();
    type_script(&mut app, "Hello there");
    app.press("role:button[Speak Now (Live Stream)]").unwrap();
    app.wait_until("the stream opened", WAIT, |_| {
        !held.requests.lock().unwrap().is_empty()
    })
    .unwrap();
    let body = held.body(0);
    assert!(body.contains(r#""stream":true"#), "{body}");
    assert!(body.contains(r#""responseFormat":"wav""#), "{body}");
    assert!(body.contains(r#""streamChunkPatches":2"#), "{body}");
    assert!(body.contains(r#""chunkMaxUnits":180"#), "{body}");
    assert!(body.contains(r#""maxTokens":2000"#), "{body}");
    // The request sends the tone; the preset's own rides on the preset id.
    assert!(body.contains(r#""instruct":"warm radio host""#), "{body}");
    assert!(body.contains(r#""preset":"narrator""#), "{body}");
    held.end();
    app.wait_for_gone("role:button[Stop]", WAIT).unwrap();
    // Without the live stream, the same contract with `stream` false: that
    // one is a plain request, answered by the network.
    app.press("role:button[Generate & Save WAV]").unwrap();
    wait_for(&mut app, &network, "the saved-WAV request", |request| {
        request.starts_with("POST ") && request.ends_with("/v1/audio/speech")
    });
    let body = last_body(&mut app, &network, "/v1/audio/speech").unwrap();
    assert!(body.contains(r#""stream":false"#), "{body}");
    assert!(body.contains(r#""responseFormat":"wav""#), "{body}");
    assert!(body.contains(r#""instruct":"warm radio host""#), "{body}");
}

#[test]
fn the_history_lists_each_engines_clips_with_a_way_to_drop_one() {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(5, |since| since.as_secs());
    let history = ok(&format!(
        r#"{{"items":[{{"id":"art-i","capability":"tts","modelId":"indextts-2.5","mimeType":"audio/wav","extension":"wav","sizeBytes":10,"title":"Index clip","createdAtUnixS":{now},"metadata":{{"engine":"indextts"}}}},{{"id":"art-v","capability":"tts","modelId":"voxcpm2-8bit","mimeType":"audio/wav","extension":"wav","sizeBytes":10240,"title":"Vox clip","createdAtUnixS":{now},"metadata":{{"engine":"voxcpm2"}}}},{{"id":"art-u","capability":"tts","modelId":"voxcpm2-8bit","mimeType":"audio/wav","extension":"wav","sizeBytes":10,"title":"Untagged clip","createdAtUnixS":{now}}}]}}"#
    ));
    let (mut app, network) = start(
        vec![
            ("GET http://127.0.0.1:8420/v1/audio/voices", ok(VOICES)),
            (
                "GET http://127.0.0.1:8420/v1/history?capability=tts&limit=30",
                history,
            ),
            ("DELETE http://127.0.0.1:8420/v1/artifacts/art-v", ok("{}")),
        ],
        Held::default(),
    );
    open_speech(&mut app, "VoxCPM2");
    app.wait_for("text:Vox clip").unwrap();
    app.wait_for("text:10 KiB · just now").unwrap();
    // The IndexTTS clip is not VoxCPM's to list.
    assert_eq!(app.screen().count("text:Index clip").unwrap(), 0);
    app.press("role:button[Delete the clip] >> nth=0").unwrap();
    wait_for(&mut app, &network, "the clip deleted", |request| {
        request.starts_with("DELETE ") && request.ends_with("/v1/artifacts/art-v")
    });
    // Under IndexTTS, only its own.
    app.press("role:button[IndexTTS-2.5]").unwrap();
    app.wait_for("text:Index clip").unwrap();
    assert_eq!(app.screen().count("text:Untagged clip").unwrap(), 0);
    let _ = network;
}

#[test]
fn saving_a_voice_slugs_its_name_and_returns_to_speech() {
    let file = wav_fixture("tensa-parity-clone.wav");
    let (mut app, network) = start(
        vec![
            // Once saved, the server lists the voice (the stub answers so from the start).
            (
                "GET http://127.0.0.1:8420/v1/audio/voices",
                ok(
                    r#"{"presets":[],"voices":[{"name":"tyr-podcast-voice","description":"Tyr Podcast Voice","hasRefAudio":true}],"indexttsVoices":[]}"#,
                ),
            ),
            ("POST http://127.0.0.1:8420/v1/audio/voices", ok("{}")),
        ],
        Held::default(),
    );
    open_speech(&mut app, "VoxCPM2");
    app.press("role:button[Voice Cloning]").unwrap();
    app.wait_for("text:Clone a new voice").unwrap();
    // Nothing to save until a clip and a name: the button is disabled.
    assert!(!app.screen().enabled("role:button[Save voice]").unwrap());
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[Reference clip]").unwrap();
    app.type_text(
        "label:Display name (e.g. Tyr Podcast Voice)",
        "Tyr Podcast Voice",
    )
    .unwrap();
    app.wait_until("the voice can be saved", WAIT, |screen| {
        screen.enabled("role:button[Save voice]").unwrap()
    })
    .unwrap();
    app.press("role:button[Save voice]").unwrap();
    wait_for(&mut app, &network, "the voice saved", |request| {
        request.starts_with("POST ") && request.ends_with("/v1/audio/voices")
    });
    let body = last_body(&mut app, &network, "/v1/audio/voices").unwrap();
    assert!(body.contains(r#""name":"tyr-podcast-voice""#), "{body}");
    assert!(
        body.contains(r#""description":"Tyr Podcast Voice""#),
        "{body}"
    );
    // Saved: back on Text to Speech, with the voice chosen.
    app.wait_for("text:3. Enter Text & Synthesize").unwrap();
    app.wait_for("role:button[Voice tyr-podcast-voice]")
        .unwrap();
}
