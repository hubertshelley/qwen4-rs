//! The flows' shared scaffolding: the scripted streams, the stub routes,
//! the app started headless, and the reads of what it asked for. Every
//! test file under `tests/` includes it with `mod common;`.

#![allow(dead_code)]
#![allow(clippy::unwrap_used)]

/// Shows the app's log lines in a test's output when `TENSA_TEST_LOG` is set
/// (`TENSA_TEST_LOG=warn cargo nextest run --no-capture ...`).
pub fn show_logs() {
    if std::env::var_os("TENSA_TEST_LOG").is_some() {
        let _ = env_logger::builder().is_test(true).try_init();
    }
}

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};

use nsh_core::element::EngineContext;
use nsh_engine::{EngineConfig, Root};
use nsh_testing::{Headless, StubNetwork, StubResponse};
use tensa_studio_native::api::{
    Streams,
    sse::{EventRx, EventSource, SseEvent, StreamRequest},
};

/// How long a step waits for what a task produces.
pub const WAIT: Duration = Duration::from_secs(5);

/// An event of a script: the `event:` name (empty for a data-only event) and
/// its `data:`.
pub type Line = (&'static str, &'static str);
/// What one stream says, in order.
pub type Script = Vec<Line>;
/// The scripts for a stream, in the order it is opened.
pub type ScriptQueue = VecDeque<Script>;
/// The scripts, by the suffix of the stream's URL.
pub type Scripts = Vec<(&'static str, ScriptQueue)>;

/// Opens every stream whose URL ends with a scripted suffix with the next
/// script queued for it (a reply that is continued opens the stream twice),
/// sends the script's events, and keeps the stream open: a script ends with a
/// `message_stop` when the reply is complete; otherwise it goes on.
#[derive(Clone, Default)]
pub struct Scripted {
    scripts: Arc<Mutex<Scripts>>,
}

impl Scripted {
    fn new(scripts: Scripts) -> Self {
        Self {
            scripts: Arc::new(Mutex::new(scripts)),
        }
    }
}

impl EventSource for Scripted {
    fn open(&self, request: StreamRequest) -> EventRx {
        let (tx, rx) = tokio::sync::mpsc::channel(256);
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
        // The stream stays open until the app lets go of it.
        std::mem::forget(tx);
        rx
    }
}

pub const STATUS: &str = r#"{"deviceName":"M5 Pro","backend":"metal","recommendedMaxWorkingSetBytes":100,"memoryBudgetBytes":100,"deviceAllocatedBytes":0,"trackedModelBytes":0,"loadedModels":0,"registeredModels":1}"#;
pub const MODEL: &str = r#"{"descriptor":{"id":"qwen4-35b-a3b","family":"qwen4","capabilities":["chat"],"estimatedBytes":100},"state":"unloaded","allocatedBytes":0,"activeLeases":0,"pinned":false}"#;

/// A `'static` string for a script line.
pub fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

pub fn runtime_events() -> Vec<Line> {
    vec![
        (
            "snapshot",
            leak(format!(r#"{{"status":{STATUS},"models":[{MODEL}]}}"#)),
        ),
        (
            "runtime",
            r#"{"type":"modelLoaded","modelId":"qwen4-35b-a3b","allocatedBytes":100,"deviceAllocatedBytes":100,"elapsedMs":12}"#,
        ),
    ]
}

/// A reply that thinks, says `text`, and stops when `complete` (else the
/// stream goes on, as a long generation does).
pub fn reply_lines(text: &str, complete: bool) -> Vec<Line> {
    let mut lines = vec![
        (
            "message_start",
            r#"{"type":"message_start","message":{"usage":{"input_tokens":12,"cache_read_input_tokens":0}}}"#,
        ),
        (
            "content_block_delta",
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think."}}"#,
        ),
        (
            "content_block_delta",
            leak(format!(
                r#"{{"type":"content_block_delta","index":1,"delta":{{"type":"text_delta","text":"{text}"}}}}"#
            )),
        ),
    ];
    if complete {
        lines.extend([
            (
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}"#,
            ),
            ("message_stop", r#"{"type":"message_stop"}"#),
        ]);
    }
    lines
}

pub fn start(messages: Vec<Vec<Line>>) -> Headless {
    start_with(messages, Vec::new())
}

/// `start` with more routes answered.
pub fn start_with(messages: Vec<Vec<Line>>, routes: Vec<(&str, StubResponse)>) -> Headless {
    start_full(messages, routes, Vec::new())
}

/// `start_with` with more stream scripts (a job's events, the SVG trace).
pub fn start_full(
    messages: Vec<Vec<Line>>,
    routes: Vec<(&str, StubResponse)>,
    scripts: Scripts,
) -> Headless {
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
    let network = Arc::new(StubNetwork::new(routes));
    LAST_NETWORK.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&network)));
    // A test that scripts the runtime's events replaces the default ones.
    let mut all_scripts: Vec<(&'static str, ScriptQueue)> = scripts;
    if !all_scripts
        .iter()
        .any(|(suffix, _)| *suffix == "/v1/runtime/events")
    {
        all_scripts.push(("/v1/runtime/events", VecDeque::from([runtime_events()])));
    }
    all_scripts.push(("/v1/messages", VecDeque::from(messages)));
    let scripted = Scripted::new(all_scripts);
    let mut app = Headless::start(EngineConfig {
        viewport: nsh_engine::Size::new(nsh_engine::Points(1200.0), nsh_engine::Points(800.0)),
        network: Some(network),
        context: EngineContext::default().with(Streams(Arc::new(scripted))),
        ..EngineConfig::new(Root::of::<tensa_studio_native::App>())
    })
    .unwrap();
    // The first frames mount the shell; a step waits for the app to be quiet,
    // not for its first layout.
    app.wait_for("text:How can I help you today?").unwrap();
    app
}

thread_local! {
    /// The network of the app started last, to read what it asked for.
    static LAST_NETWORK: std::cell::RefCell<Option<Arc<StubNetwork>>> =
        const { std::cell::RefCell::new(None) };
}

/// `METHOD URL` for every request the app started last made, in order.
pub fn network_requests(app: &mut Headless) -> Vec<String> {
    app.wait(Duration::from_millis(50)).unwrap();
    LAST_NETWORK.with(|slot| {
        slot.borrow().as_ref().map_or_else(Vec::new, |network| {
            network
                .requests()
                .iter()
                .map(|request| format!("{} {}", request.method, request.url))
                .collect()
        })
    })
}

/// The body of the last request the app started last made to `path`.
pub fn last_request_body(app: &mut Headless, path: &str) -> Option<String> {
    app.wait(Duration::from_millis(50)).unwrap();
    LAST_NETWORK.with(|slot| {
        slot.borrow().as_ref().and_then(|network| {
            network
                .requests()
                .iter()
                .rev()
                .find(|request| request.url.contains(path))
                .and_then(|request| match &request.body {
                    nsh_core::platform::HttpBody::Bytes(bytes) => {
                        Some(String::from_utf8_lossy(bytes).into_owned())
                    }
                    _ => None,
                })
        })
    })
}

/// The body of the last request the app started last made with `method` to
/// `path` (a read of the same path after it does not hide it).
pub fn last_request_body_to(app: &mut Headless, method: &str, path: &str) -> Option<String> {
    app.wait(Duration::from_millis(50)).unwrap();
    LAST_NETWORK.with(|slot| {
        slot.borrow().as_ref().and_then(|network| {
            network
                .requests()
                .iter()
                .rev()
                .find(|request| request.method == method && request.url.contains(path))
                .and_then(|request| match &request.body {
                    nsh_core::platform::HttpBody::Bytes(bytes) => {
                        Some(String::from_utf8_lossy(bytes).into_owned())
                    }
                    _ => None,
                })
        })
    })
}

/// Waits until the app made a request `matches`, and returns them all.
pub fn wait_for_request(
    app: &mut Headless,
    what: &str,
    matches: impl Fn(&str) -> bool,
) -> Vec<String> {
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        let requests = network_requests(app);
        if requests.iter().any(|request| matches(request)) {
            return requests;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{what} never went out: {requests:?}"
        );
    }
}

/// Whether the texts on screen contain `needle`.
pub fn shows_containing_screen(screen: &nsh_testing::Screen, needle: &str) -> bool {
    screen.texts().iter().any(|text| text.contains(needle))
}

/// Whether a text on screen contains `needle` (a text node may hold several
/// lines, as the reasoning's does).
pub fn shows_containing(app: &Headless, needle: &str) -> bool {
    app.screen()
        .texts()
        .iter()
        .any(|text| text.contains(needle))
}
