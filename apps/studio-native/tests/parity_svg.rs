//! The SVG page's parity with the web Studio: a kept trace loads with its
//! image, name and view; the partial SVG draws while the trace streams;
//! Trace waits for an image; a sample sets the temperature; the request
//! carries the knobs clamped. The network is a stub and the trace is a
//! script, through `tests/common`.

#![allow(clippy::unwrap_used)]

mod common;

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use common::*;
use nsh_core::{element::EngineContext, file_dialog::FileRequest};
use nsh_engine::{EngineConfig, Root};
use nsh_testing::{Headless, StubNetwork, StubResponse};
use tensa_studio_native::api::{
    Streams,
    sse::{EventRx, EventSource, SseEvent, StreamRequest},
};

/// What the streams' requests carried: each stream's URL and body.
type Bodies = Arc<Mutex<Vec<(String, String)>>>;

/// The app's streams, scripted as `common` scripts them, and recording what
/// each stream's request carried: a trace goes out as a stream, past the
/// network stub.
#[derive(Clone, Default)]
struct Recording {
    scripts: Arc<Mutex<Scripts>>,
    bodies: Arc<Mutex<Vec<(String, String)>>>,
}

impl EventSource for Recording {
    fn open(&self, request: StreamRequest) -> EventRx {
        let (tx, rx) = tokio::sync::mpsc::channel(256);
        self.bodies
            .lock()
            .unwrap()
            .push((request.url.clone(), request.body.unwrap_or_default()));
        let mut scripts = self.scripts.lock().unwrap();
        if let Some((_, queue)) = scripts
            .iter_mut()
            .find(|(suffix, _)| request.url.ends_with(suffix))
            && let Some(script) = queue.pop_front()
        {
            for (event, data) in script {
                let _ = tx.try_send(Ok(SseEvent {
                    event: (!event.is_empty()).then(|| (*event).to_owned()),
                    data: (*data).to_owned(),
                    id: None,
                }));
            }
        }
        std::mem::forget(tx);
        rx
    }
}

/// `common::start_full`, with the streams' requests recorded.
fn start_recording(routes: Vec<(&str, StubResponse)>, scripts: Scripts) -> (Headless, Bodies) {
    let mut status = StubResponse::default();
    status.status = 200;
    status.body = STATUS.as_bytes().to_vec();
    let mut models = StubResponse::default();
    models.status = 200;
    models.body = format!(r#"{{"models":[{MODEL}]}}"#).into_bytes();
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
    let mut all_scripts = scripts;
    all_scripts.push(("/v1/runtime/events", VecDeque::from([runtime_events()])));
    all_scripts.push(("/v1/messages", VecDeque::new()));
    let recording = Recording {
        scripts: Arc::new(Mutex::new(all_scripts)),
        bodies: Arc::default(),
    };
    let bodies = Arc::clone(&recording.bodies);
    let mut app = Headless::start(EngineConfig {
        viewport: nsh_engine::Size::new(nsh_engine::Points(1200.0), nsh_engine::Points(800.0)),
        network: Some(Arc::new(StubNetwork::new(routes))),
        context: EngineContext::default().with(Streams(Arc::new(recording))),
        ..EngineConfig::new(Root::of::<tensa_studio_native::App>())
    })
    .unwrap();
    app.wait_for("text:How can I help you today?").unwrap();
    (app, bodies)
}

/// Whether the view segment is the chosen one (the chosen is filled).
fn view_chosen(app: &Headless, segment: &str) -> bool {
    app.screen()
        .view_style(&format!("role:button[{segment}]"))
        .unwrap()
        .is_some_and(|style| style.background_color.is_some())
}

fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

fn png_bytes() -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&320u32.to_be_bytes());
    png.extend_from_slice(&200u32.to_be_bytes());
    png
}

/// A kept trace with its image, counts and timings in its metadata, and
/// its markup served.
fn kept_trace_routes(metadata: &str) -> Vec<(&'static str, StubResponse)> {
    vec![
        (
            "GET http://127.0.0.1:8420/v1/history?capability=svg&limit=20",
            ok(&format!(
                r#"{{"items":[{{"id":"art-cat","capability":"svg","modelId":"unlimited-svg","mimeType":"image/svg+xml","extension":"svg","sizeBytes":1200,"createdAtUnixS":1700000000,"title":"a cat.svg","metadata":{metadata}}}]}}"#
            )),
        ),
        (
            "GET http://127.0.0.1:8420/v1/artifacts/art-cat",
            ok(r#"<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/><rect/></svg>"#),
        ),
    ]
}

/// The history's entry with `metadata`, as the stub answers it.
fn open_with_kept_trace(metadata: &str) -> Headless {
    let mut sample = StubResponse::default();
    sample.status = 200;
    sample.body = png_bytes();
    let mut routes = kept_trace_routes(metadata);
    routes.push((
        "GET http://127.0.0.1:8420/samples/alpine-sunset.jpg",
        sample,
    ));
    let mut app = start_full(vec![], routes, vec![]);
    app.press("role:button[SVG]").unwrap();
    app.wait_for("text:History (1)").unwrap();
    app
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "a test writes its fixture and reads its export on the spot, before and after the \
              engine"
)]
fn history_load_restores_the_source_the_name_and_the_views() {
    use base64::Engine as _;
    let data_url = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png_bytes())
    );
    let metadata = format!(
        r#"{{"sourceDataUrl":"{data_url}","stats":{{"elementCount":4,"tagCounts":{{"path":3,"rect":1}}}},"metrics":{{"totalMs":1200.5,"decodeTps":30.0,"outputTokens":42}}}}"#
    );
    let mut app = open_with_kept_trace(&metadata);
    app.press("role:button[Show the trace]").unwrap();
    app.wait_until("the trace loaded", WAIT, |screen| {
        shows_containing_screen(screen, "Loaded from history")
    })
    .unwrap();
    // The entry's image is the source, named by the title, and the split
    // view stays: there is an image to split with.
    app.wait_until("the source restored", WAIT, |screen| {
        shows_containing_screen(screen, "a cat.svg · 320 × 200 px")
    })
    .unwrap();
    assert!(view_chosen(&app, "Split Compare"));
    assert!(!view_chosen(&app, "Vector Only"));
    // The image is beside the drawing, and the row is the active one.
    assert!(shows_containing(&app, "Image"));
    let active = app
        .screen()
        .view_style("role:button[Show the trace]")
        .unwrap()
        .unwrap()
        .background_color;
    assert!(active.is_some(), "{active:?}");
    // What the server counted and timed shows.
    app.wait_until("the stats", WAIT, |screen| {
        shows_containing_screen(screen, "0.1 KB · 4 els")
            && shows_containing_screen(screen, "<path>×3")
    })
    .unwrap();
    assert!(shows_containing(&app, "42 tok · 30.0 tok/s · total 1.20s"));
    // Export goes by the loaded name, and writes the loaded markup.
    let path = std::env::temp_dir().join("tensa-studio-parity-export.svg");
    let _ = std::fs::remove_file(&path);
    app.on_pick_save_path(Some(path.clone())).unwrap();
    app.press("role:button[Export .svg]").unwrap();
    app.wait_until("the file written", WAIT, |_| {
        std::fs::read_to_string(&path).is_ok_and(|written| {
            written == "<svg xmlns=\"http://www.w3.org/2000/svg\"><path d=\"M0 0\"/><rect/></svg>"
        })
    })
    .unwrap();
    app.wait_until("the save dialog named", WAIT, |screen| {
        screen.file_requests().iter().any(|request| {
            matches!(request, FileRequest::SaveDialog(dialog) if dialog.file_name.as_deref() == Some("a cat.svg"))
        })
    })
    .unwrap();
}

#[test]
fn history_without_an_image_shows_the_vector_alone() {
    let mut app = open_with_kept_trace("{}");
    app.press("role:button[Show the trace]").unwrap();
    app.wait_until("the trace loaded", WAIT, |screen| {
        shows_containing_screen(screen, "Loaded from history")
    })
    .unwrap();
    assert!(view_chosen(&app, "Vector Only"));
    assert!(!view_chosen(&app, "Split Compare"));
    assert!(shows_containing(&app, "Drop image, click, or paste"));
    // The chips come from the markup itself.
    app.wait_until("the markup counted", WAIT, |screen| {
        shows_containing_screen(screen, "2 els")
    })
    .unwrap();
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "a test writes its fixture before the engine, which the async file system needs"
)]
fn the_partial_svg_is_drawn_while_the_trace_streams() {
    let script: Script = vec![
        (
            "status",
            r#"{"stage":"loading","message":"Loading the model…"}"#,
        ),
        (
            "token",
            r#"{"text":"<svg xmlns=\"http://www.w3.org/2000/svg\"><g><path d=\"M0 0\"","tokensGenerated":1,"tokensPerSec":50.0}"#,
        ),
        (
            "token",
            r#"{"text":"/><rect/></g></svg>","tokensGenerated":3,"tokensPerSec":50.0}"#,
        ),
    ];
    let mut app = start_full(
        vec![],
        vec![],
        vec![("/v1/svg/trace/stream", VecDeque::from([script]))],
    );
    let file = std::env::temp_dir().join("tensa-studio-parity-svg.png");
    std::fs::write(&file, png_bytes()).unwrap();
    app.on_pick_paths(vec![file]).unwrap();
    app.press("role:button[SVG]").unwrap();
    app.wait_for("text:Unlimited-SVG").unwrap();
    app.press("role:button[Choose an image]").unwrap();
    app.wait_for("text:tensa-studio-parity-svg.png · 320 × 200 px")
        .unwrap();
    app.press("role:button[Trace to Vector SVG]").unwrap();
    // Before `done`, the markup closed up is drawn as a live SVG, and the
    // Stop button counts what arrived.
    app.wait_until("the partial svg drawn", WAIT, |screen| {
        screen
            .layout_nodes()
            .iter()
            .any(|node| node.test_id.as_deref() == Some("svg-drawing"))
    })
    .unwrap();
    assert!(!app.screen().shows("Done"));
    app.wait_until("the stop counts", WAIT, |screen| {
        screen.shows("Stop (3t · 50.0 tok/s)")
    })
    .unwrap();
    // Copy works on the progressive markup.
    assert!(app.screen().enabled("role:button[Copy SVG]").unwrap());
    app.press("role:button[Copy SVG]").unwrap();
    app.wait_until("the partial markup copied", WAIT, |screen| {
        screen.clipboard()
            == Some(
                "<svg xmlns=\"http://www.w3.org/2000/svg\"><g><path d=\"M0 0\"/><rect/></g></svg>",
            )
    })
    .unwrap();
    // The vector view is honoured while streaming.
    app.press("role:button[Vector Only]").unwrap();
    assert!(app.screen().shows("Stop (3t · 50.0 tok/s)"));
    assert!(
        app.screen()
            .layout_nodes()
            .iter()
            .any(|node| node.test_id.as_deref() == Some("svg-drawing"))
    );
}

#[test]
fn trace_is_disabled_without_an_image() {
    let (mut app, _) = start_recording(
        vec![(
            "GET http://127.0.0.1:8420/v1/history?capability=svg&limit=20",
            ok(r#"{"items":[]}"#),
        )],
        vec![("/v1/svg/trace/stream", VecDeque::from([Vec::new()]))],
    );
    app.press("role:button[SVG]").unwrap();
    app.wait_for("text:Unlimited-SVG").unwrap();
    assert!(
        !app.screen()
            .enabled("role:button[Trace to Vector SVG]")
            .unwrap()
    );
    let requests = network_requests(&mut app);
    assert!(
        !requests
            .iter()
            .any(|request| request.contains("/v1/svg/trace/stream")),
        "{requests:?}"
    );
}

#[test]
fn a_sample_sets_the_temperature_and_the_request_carries_the_knobs() {
    let mut sample = StubResponse::default();
    sample.status = 200;
    sample.body = png_bytes();
    let (mut app, bodies) = start_recording(
        vec![
            (
                "GET http://127.0.0.1:8420/v1/history?capability=svg&limit=20",
                ok(r#"{"items":[]}"#),
            ),
            (
                "GET http://127.0.0.1:8420/samples/alpine-sunset.jpg",
                sample,
            ),
        ],
        vec![("/v1/svg/trace/stream", VecDeque::from([Vec::new()]))],
    );
    app.press("role:button[SVG]").unwrap();
    app.wait_for("text:Unlimited-SVG").unwrap();
    app.press("role:button[Trace the sample Alpine Sunset] >> nth=0")
        .unwrap();
    app.wait_for("text:alpine-sunset.jpg · 320 × 200 px")
        .unwrap();
    app.wait_until("the sample's temperature", WAIT, |screen| {
        shows_containing_screen(screen, "0.60")
    })
    .unwrap();
    // A negative seed goes out floored at zero, and no knob is left out.
    app.type_text("text:Random", "-5.5").unwrap();
    app.press("role:button[Trace to Vector SVG]").unwrap();
    let trace = |bodies: &Bodies| {
        bodies
            .lock()
            .unwrap()
            .iter()
            .find(|(url, _)| url.ends_with("/v1/svg/trace/stream"))
            .map(|(_, body)| body.clone())
    };
    app.wait_until("the trace went out", WAIT, |_| trace(&bodies).is_some())
        .unwrap();
    let body = trace(&bodies).unwrap();
    let sent: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(sent["filename"], "alpine-sunset.jpg");
    assert_eq!(sent["temperature"], 0.6);
    assert_eq!(sent["maxTokens"], 16_384);
    assert_eq!(sent["topP"], 0.95);
    assert_eq!(sent["seed"], 0);
    assert_eq!(sent["stopOnSvgClose"], true);
    assert!(
        sent["imageBase64"]
            .as_str()
            .unwrap()
            .starts_with("data:image/jpeg;base64,")
    );
}
