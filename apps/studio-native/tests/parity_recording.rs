//! The parity flows of the recording studio against the web Studio's: the
//! style and status filters with the quality badges, "Next →", and what
//! creating a dataset sends.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]

mod common;

use std::{sync::Arc, time::Duration};

use common::{WAIT, shows_containing_screen};
use nsh_core::element::EngineContext;
use nsh_engine::{EngineConfig, Root, Size};
use nsh_testing::{Headless, StubNetwork, StubResponse};
use tensa_studio_native::api::{
    Streams,
    sse::{EventRx, EventSource, StreamRequest},
};

/// No event streams: each ends at once (the runtime's events are not what
/// these flows are about).
struct NoEvents;

impl EventSource for NoEvents {
    fn open(&self, _request: StreamRequest) -> EventRx {
        let (_tx, rx) = tokio::sync::mpsc::channel(16);
        rx
    }
}

/// A reply that says `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

const DATASETS: &str = r#"{"datasets":[{"name":"my-voice","totalClips":4,"recordedClips":3,"recordedDurationSecs":3.0}]}"#;
const RECORD: &str = r#"{"name":"my-voice","clips":[{"id":"a","style":"natural","text":"Hello a","recorded":false},{"id":"b","style":"podcast","text":"Hello b","recorded":true,"metrics":{"quality":"good","durationSecs":1.0,"sampleRate":48000,"peakDbfs":-6.0,"rmsDbfs":-20.0}},{"id":"c","style":"calm","text":"Hello c","recorded":true,"metrics":{"quality":"clipping","durationSecs":1.0,"sampleRate":48000,"peakDbfs":-0.1,"rmsDbfs":-20.0}},{"id":"d","style":"calm","text":"Hello d","recorded":true}]}"#;

fn routes() -> Vec<(&'static str, StubResponse)> {
    vec![
        ("GET http://127.0.0.1:8420/v1/audio/datasets", ok(DATASETS)),
        (
            "GET http://127.0.0.1:8420/v1/audio/datasets/my-voice",
            ok(RECORD),
        ),
        (
            "POST http://127.0.0.1:8420/v1/audio/datasets",
            ok(r#"{"name":"my-podcast-voice"}"#),
        ),
        (
            "GET http://127.0.0.1:8420/v1/audio/datasets/my-podcast-voice",
            ok(r#"{"name":"my-podcast-voice","clips":[]}"#),
        ),
    ]
}

/// Starts the app with `routes` answered, as the shared scaffolding does, and
/// keeps the network to read what was asked (its body helper cannot tell a
/// POST from the GET that follows it to the same path).
fn start(routes: Vec<(&'static str, StubResponse)>) -> (Headless, Arc<StubNetwork>) {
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
        viewport: Size::new(nsh_engine::Points(1200.0), nsh_engine::Points(800.0)),
        network: Some(Arc::clone(&network) as Arc<dyn nsh_engine::Network>),
        context: EngineContext::default().with(Streams(Arc::new(NoEvents))),
        ..EngineConfig::new(Root::of::<tensa_studio_native::App>())
    })
    .unwrap();
    app.wait_for("text:How can I help you today?").unwrap();
    (app, network)
}

/// Waits until the app made a request `matches`.
fn wait_for(app: &mut Headless, network: &StubNetwork, what: &str, matches: impl Fn(&str) -> bool) {
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        app.wait(Duration::from_millis(50)).unwrap();
        let all: Vec<String> = network
            .requests()
            .iter()
            .map(|request| format!("{} {}", request.method, request.url))
            .collect();
        if all.iter().any(|request| matches(request)) {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{what} never went out: {all:?}"
        );
    }
}

/// The body of the last `POST` to `path`.
fn last_post_body(network: &StubNetwork, path: &str) -> Option<String> {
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

fn open_studio(app: &mut Headless) {
    app.press("role:button[Speech]").unwrap();
    app.press("role:button[LoRA Recording Studio]").unwrap();
    app.wait_for("text:Datasets").unwrap();
    app.wait_for("text:my-voice").unwrap();
    app.press("label:my-voice").unwrap();
    app.wait_for("text:Hello a").unwrap();
}

#[test]
fn the_studio_filters_clips_and_moves_on_with_next() {
    let (mut app, _network) = start(routes());
    open_studio(&mut app);
    // The badges: the take's quality, green when good, amber otherwise;
    // `recorded` when the server graded nothing, `pending` without a take.
    app.wait_for("text:pending").unwrap();
    app.wait_for("text:good").unwrap();
    app.wait_for("text:clipping").unwrap();
    assert!(app.screen().count("text:recorded").unwrap() >= 1);
    app.wait_for("text:1 / 4").unwrap();
    // The style filter: only the podcast clip.
    app.press("role:button[podcast]").unwrap();
    app.wait_for_gone("text:Hello a", WAIT).unwrap();
    app.wait_for_gone("text:Hello c", WAIT).unwrap();
    app.wait_for("text:1 / 1").unwrap();
    app.wait_until("the podcast delivery's tip", WAIT, |screen| {
        shows_containing_screen(screen, "Tip: Relaxed, clear tech-podcast delivery")
    })
    .unwrap();
    // The status filter over every style: the takes not graded good.
    app.press("role:button[all]").unwrap();
    app.wait_for("text:Hello a").unwrap();
    app.press("role:button[Needs Check]").unwrap();
    app.wait_for("text:Hello d").unwrap();
    app.wait_for_gone("text:Hello a", WAIT).unwrap();
    app.wait_for_gone("text:Hello b", WAIT).unwrap();
    app.wait_for("text:1 / 2").unwrap();
    // Next → moves the booth on through the list it shows.
    app.press("role:button[Next →]").unwrap();
    app.wait_for("text:2 / 2").unwrap();
    app.press("role:button[← Prev]").unwrap();
    app.wait_for("text:1 / 2").unwrap();
    // Unrecorded: the list holds the one clip without a take; the booth keeps
    // the clip chosen, as the web's does.
    app.press("role:button[Unrecorded]").unwrap();
    app.wait_for("text:1 / 1").unwrap();
    app.wait_for_gone("text:Hello d", WAIT).unwrap();
    // Only the list row says it: the booth keeps clip c.
    assert_eq!(
        app.screen().count("text:Hello a").unwrap(),
        1,
        "a is listed"
    );
    assert_eq!(
        app.screen().count("text:Hello c").unwrap(),
        1,
        "the booth keeps c"
    );
    assert_eq!(app.screen().count("text:Hello b").unwrap(), 0);
}

#[test]
fn creating_a_dataset_sends_the_seed_flag_and_a_slugged_name() {
    let (mut app, network) = start(routes());
    open_studio(&mut app);
    // Nothing to create until named; nothing to add until typed.
    assert!(!app.screen().enabled("role:button[Create]").unwrap());
    assert!(!app.screen().enabled("role:button[Add clips]").unwrap());
    app.type_text("label:New dataset", "My Podcast Voice")
        .unwrap();
    app.wait_until("named, so it can be created", WAIT, |screen| {
        screen.enabled("role:button[Create]").unwrap()
    })
    .unwrap();
    // The checkbox is ticked by default; unticked, nothing is seeded.
    app.press(
        "role:button[Pre-fill 70 curated bilingual prompts (Natural / Podcast / Energetic / Calm)]",
    )
    .unwrap();
    app.type_text("text:Text to add as clips", "Another line.")
        .unwrap();
    app.wait_until("typed, so clips can be added", WAIT, |screen| {
        screen.enabled("role:button[Add clips]").unwrap()
    })
    .unwrap();
    app.press("role:button[Create]").unwrap();
    wait_for(&mut app, &network, "the dataset created", |request| {
        request.starts_with("POST ") && request.ends_with("/v1/audio/datasets")
    });
    let body = last_post_body(&network, "/v1/audio/datasets").expect("created");
    assert!(body.contains(r#""name":"my-podcast-voice""#), "{body}");
    assert!(
        body.contains(r#""description":"My Podcast Voice""#),
        "{body}"
    );
    assert!(body.contains(r#""seedDefaultPrompts":false"#), "{body}");
    // The new dataset opens.
    app.wait_for("text:my-podcast-voice").unwrap();
}
