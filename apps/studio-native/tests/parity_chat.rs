//! The Chat page against the web Studio's: a draft stays with its
//! conversation, a fork branches from the reply it was pressed under and is
//! saved at once, a pinned state sends only the history after it, Stop takes
//! an empty placeholder away, the pickers wait while a reply streams, the
//! Anthropic request carries the key twice, the Studio's own models stand in
//! when the server names none, and every protocol's tool call shows as a
//! card. The scaffolding is shared through `tests/common`.

#![allow(clippy::unwrap_used)]

mod common;

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};

use common::*;
use nsh_core::element::EngineContext;
use nsh_engine::{EngineConfig, Root};
use nsh_testing::{Headless, StubNetwork, StubResponse};
use tensa_studio_native::api::{
    Streams,
    sse::{EventItem, EventRx, EventSource, SseEvent, StreamRequest},
};

const MESSAGES: &str = "/v1/messages";
const PROMPT: &str = "text:How can I help you today?";
const START: &str = r#"{"type":"message_start","message":{"usage":{"input_tokens":12,"cache_read_input_tokens":0}}}"#;

/// A `200` response whose body is `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// The routes of a server that keeps conversations: none yet, every save
/// answered, and a fork that answers one new state.
fn persistent_routes() -> Vec<(&'static str, StubResponse)> {
    vec![
        (
            "GET http://127.0.0.1:8420/v1/conversations",
            ok(r#"{"persistent":true,"conversations":[]}"#),
        ),
        ("PUT http://127.0.0.1:8420/v1/conversations/*", ok("{}")),
        (
            "POST http://127.0.0.1:8420/v1/state/fork",
            ok(r#"{"forkedStateIds":["state-branched"]}"#),
        ),
    ]
}

/// The users the server has, for the switch that leaves the chat.
fn users_route() -> (&'static str, StubResponse) {
    (
        "GET http://127.0.0.1:8420/v1/users",
        ok(
            r##"{"users":[{"id":"default","name":"Default","avatarColor":"#d97757","conversationCount":0},{"id":"u-molly","name":"Molly","avatarColor":"#2d7a56","conversationCount":0}]}"##,
        ),
    )
}

/// The open streams' senders, by URL suffix.
type Live = Arc<Mutex<Vec<(String, UnboundedSender<EventItem>)>>>;

/// An event of a script, as the stream's item.
fn item(event: &str, data: &str) -> SseEvent {
    SseEvent {
        event: (!event.is_empty()).then(|| event.to_owned()),
        data: data.to_owned(),
        id: None,
    }
}

/// Opens the streams whose URL ends with a scripted suffix with the next
/// script, as the shared one does, keeps every request it was asked for,
/// headers and all, and keeps the open streams so a test can feed them more.
#[derive(Clone, Default)]
struct Recording {
    scripts: Arc<Mutex<Scripts>>,
    requests: Arc<Mutex<Vec<StreamRequest>>>,
    /// The open streams' senders, by URL suffix.
    live: Live,
}

impl EventSource for Recording {
    fn open(&self, request: StreamRequest) -> EventRx {
        // The engine reads a bounded channel; a plain thread hands it what
        // the script and the test send on the unbounded one.
        let (tx, rx) = tokio::sync::mpsc::channel::<EventItem>(256);
        let (bridge, mut bridge_rx) = tokio::sync::mpsc::unbounded_channel::<EventItem>();
        self.requests.lock().unwrap().push(request.clone());
        let mut scripts = self.scripts.lock().unwrap();
        let matched = scripts
            .iter_mut()
            .find(|(suffix, _)| request.url.ends_with(suffix))
            .map(|(suffix, queue)| ((*suffix).to_owned(), queue.pop_front()));
        if let Some((suffix, _)) = &matched {
            self.live.lock().unwrap().push((suffix.clone(), bridge));
        }
        std::thread::spawn(move || {
            while let Some(item) = bridge_rx.blocking_recv() {
                if tx.blocking_send(item).is_err() {
                    break;
                }
            }
        });
        if let Some((_, Some(script))) = matched {
            feed_handle(&self.live, &request.url, &script);
        }
        // The stream stays open until the app lets go of it.
        rx
    }
}

/// Sends `lines` to the open streams whose URL ends with `path`.
fn feed_handle(live: &Live, path: &str, lines: &[Line]) {
    for (suffix, tx) in live.lock().unwrap().iter() {
        if suffix.ends_with(path) || path.ends_with(suffix.as_str()) {
            for (event, data) in lines {
                let _ = tx.send(Ok(item(event, data)));
            }
        }
    }
}

use tokio::sync::mpsc::UnboundedSender;

thread_local! {
    /// What the app started last asked its streams for.
    static RECORDINGS: std::cell::RefCell<Option<Recording>> = const { std::cell::RefCell::new(None) };
    /// The network of the app started last, to read what it asked for.
    static NETWORK: std::cell::RefCell<Option<Arc<StubNetwork>>> = const { std::cell::RefCell::new(None) };
}

/// `METHOD URL` for every request the app started last made, in order.
fn requests(app: &mut Headless) -> Vec<String> {
    app.wait(Duration::from_millis(50)).unwrap();
    NETWORK.with(|slot| {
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
fn last_body(app: &mut Headless, path: &str) -> Option<String> {
    app.wait(Duration::from_millis(50)).unwrap();
    NETWORK.with(|slot| {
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

/// Waits until the app made a request `matches`, and returns them all.
fn wait_for_request(app: &mut Headless, what: &str, matches: impl Fn(&str) -> bool) -> Vec<String> {
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        let made = requests(app);
        if made.iter().any(|request| matches(request)) {
            return made;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{what} never went out: {made:?}"
        );
    }
}

/// Sends `lines` to the open streams whose URL ends with `path`, as the
/// server would mid-stream.
fn feed(path: &str, lines: &[Line]) {
    RECORDINGS.with(|slot| {
        if let Some(recording) = slot.borrow().as_ref() {
            feed_handle(&recording.live, path, lines);
        }
    });
}

/// The requests the app made to `path`, in order.
fn stream_requests(path: &str) -> Vec<StreamRequest> {
    RECORDINGS.with(|slot| {
        slot.borrow().as_ref().map_or_else(Vec::new, |recording| {
            recording
                .requests
                .lock()
                .unwrap()
                .iter()
                .filter(|request| request.url.ends_with(path))
                .cloned()
                .collect()
        })
    })
}

fn body_of(request: &StreamRequest) -> serde_json::Value {
    serde_json::from_str(request.body.as_deref().unwrap()).unwrap()
}

/// The app with its message streams scripted and the stream requests
/// recorded: every protocol's stream gets the same scripts.
fn start(messages: Vec<Vec<Line>>) -> Headless {
    start_with(messages, Vec::new())
}

/// `start` with more routes answered.
fn start_with(messages: Vec<Vec<Line>>, routes: Vec<(&str, StubResponse)>) -> Headless {
    start_paths(
        vec![
            ("/v1/messages", messages.clone()),
            ("/v1/chat/completions", messages.clone()),
            ("/v1/responses", messages),
        ],
        routes,
    )
}

/// The app with each protocol's stream scripted by its own URL suffix.
fn start_paths(
    paths: Vec<(&'static str, Vec<Vec<Line>>)>,
    routes: Vec<(&str, StubResponse)>,
) -> Headless {
    start_on_clock(paths, routes, None)
}

/// `start_paths` on a manual clock, for the timers a test moves itself.
fn start_on_clock(
    paths: Vec<(&'static str, Vec<Vec<Line>>)>,
    routes: Vec<(&str, StubResponse)>,
    clock: Option<nsh_core::time::Clock>,
) -> Headless {
    let mut status = StubResponse::default();
    status.status = 200;
    status.body = STATUS.as_bytes().to_vec();
    let mut models = StubResponse::default();
    models.status = 200;
    models.body = format!(r#"{{"models":[{MODEL}]}}"#).into_bytes();
    let routes: Vec<(String, StubResponse)> = routes
        .into_iter()
        .map(|(route, response)| (route.to_owned(), response))
        .chain([
            (
                "GET http://127.0.0.1:8420/v1/runtime/status".to_owned(),
                status,
            ),
            (
                "GET http://127.0.0.1:8420/v1/runtime/models".to_owned(),
                models,
            ),
        ])
        .collect();
    let network = Arc::new(StubNetwork::new(routes));
    NETWORK.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&network)));
    let recording = Recording {
        scripts: Arc::new(Mutex::new(
            vec![(
                "/v1/runtime/events",
                // The snapshot alone: no model-load notice floats over the page.
                VecDeque::from([runtime_events()[0..1].to_vec()]),
            )]
            .into_iter()
            .chain(
                paths
                    .into_iter()
                    .map(|(suffix, scripts)| (suffix, VecDeque::from(scripts))),
            )
            .collect(),
        )),
        requests: Arc::new(Mutex::new(Vec::new())),
        live: Arc::new(Mutex::new(Vec::new())),
    };
    RECORDINGS.with(|slot| *slot.borrow_mut() = Some(recording.clone()));
    let mut app = Headless::start(EngineConfig {
        viewport: nsh_engine::Size::new(nsh_engine::Points(1200.0), nsh_engine::Points(800.0)),
        network: Some(network),
        context: EngineContext::default().with(Streams(Arc::new(recording))),
        clock: clock.unwrap_or_else(nsh_core::time::Clock::system),
        ..EngineConfig::new(Root::of::<tensa_studio_native::App>())
    })
    .unwrap();
    app.wait_for(PROMPT).unwrap();
    app
}

/// A reply that ends with `stop` and saves state `state`, saying `text`.
fn reply_saving_state(text: &str, state: &str) -> Vec<Line> {
    let mut lines = reply_lines(text, false);
    lines.extend([
        (
            "message_delta",
            leak(format!(
                r#"{{"type":"message_delta","delta":{{"stop_reason":"end_turn"}},"usage":{{"output_tokens":7}},"state_id":"{state}"}}"#
            )),
        ),
        ("message_stop", r#"{"type":"message_stop"}"#),
    ]);
    lines
}

/// A reply that ran out of tokens and is continued by a prefill segment
/// (the flows' `truncated_then_continued`), with usage on both segments.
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

fn text_delta(text: &str) -> Line {
    (
        "content_block_delta",
        leak(format!(
            r#"{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{text}"}}}}"#
        )),
    )
}

/// What the composer holds: an input holding a draft, else nothing (its
/// placeholder then names it).
fn draft(app: &Headless) -> String {
    let screen = app.screen();
    screen
        .input_text("text:/^(Draft for .*|Unsent words)$/")
        .unwrap()
        .unwrap_or_default()
        .to_owned()
}

/// Whether the composer holds exactly `text`.
fn draft_is(screen: &nsh_testing::Screen, text: &str) -> bool {
    if text.is_empty() {
        return screen.input_text(PROMPT).ok().flatten() == Some("");
    }
    screen
        .input_text(&format!("text:{text}"))
        .ok()
        .flatten()
        .is_some_and(|held| held == text)
}

/// Whether a text on screen contains `needle` (a text node may hold a
/// whole line, as the stats line does).
fn has(screen: &nsh_testing::Screen, needle: &str) -> bool {
    screen.texts().iter().any(|text| text.contains(needle))
}

/// Waits until the composer offers Send again.
fn wait_for_send(app: &mut Headless) {
    app.wait_until("Send again", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
}

#[test]
fn a_draft_stays_with_its_conversation_and_goes_with_its_message() {
    let mut app = start(vec![
        reply_lines("First reply", true),
        reply_lines("Answer for B", true),
    ]);
    // The first conversation says something, so New chat makes another.
    app.type_text(PROMPT, "First").unwrap();
    app.press("role:button[Send]").unwrap();
    wait_for_send(&mut app);
    app.type_text("text:How can I help you today?", "Draft for A")
        .unwrap();
    assert_eq!(draft(&app), "Draft for A");
    app.press("role:button[New chat] >> nth=0").unwrap();
    app.wait_until("the new conversation's empty composer", WAIT, |screen| {
        screen.matches(PROMPT).unwrap()
    })
    .unwrap();
    assert_eq!(draft(&app), "", "a new conversation starts empty");
    app.type_text(PROMPT, "Draft for B").unwrap();
    // Back in the first: its own draft, not the other's.
    app.press("role:button[First]").unwrap();
    app.wait_until("back in the first", WAIT, |screen| {
        has(screen, "First reply")
    })
    .unwrap();
    app.wait_until("the first conversation's draft", WAIT, |screen| {
        draft_is(screen, "Draft for A")
    })
    .unwrap();
    app.press("role:button[New conversation]").unwrap();
    app.wait_until("the second conversation's draft", WAIT, |screen| {
        draft_is(screen, "Draft for B")
    })
    .unwrap();
    // Sent, the draft goes with the message and the composer is empty again.
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reply", WAIT, |screen| has(screen, "Answer for B"))
        .unwrap();
    wait_for_send(&mut app);
    assert_eq!(draft(&app), "", "the draft went with the send");
    app.press("role:button[First]").unwrap();
    app.wait_until("the other draft stays", WAIT, |screen| {
        draft_is(screen, "Draft for A")
    })
    .unwrap();
}

#[test]
fn switching_users_ends_the_streams_and_clears_the_drafts() {
    let mut routes = persistent_routes();
    routes.push(users_route());
    let mut app = start_with(vec![reply_lines("Never finished", false)], routes);
    app.type_text(PROMPT, "A draft to leave behind").unwrap();
    app.press("role:button[Send]").unwrap();
    app.type_text("text:How can I help you today?", "Unsent words")
        .unwrap();
    assert_eq!(draft(&app), "Unsent words");
    app.wait_until("streaming", WAIT, |screen| {
        screen.matches("role:button[Stop]").unwrap()
    })
    .unwrap();
    app.press("role:button[Users]").unwrap();
    app.wait_for("text:Molly").unwrap();
    app.press("text:Molly").unwrap();
    // Molly's chat: no stream, an empty composer, and the server's (empty) list.
    app.wait_until("Molly's conversations", WAIT, |screen| {
        !has(screen, "Never finished") && screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    app.wait_until("an empty composer", WAIT, |screen| draft_is(screen, ""))
        .unwrap();
    assert_eq!(app.screen().count("role:button[Stop]").unwrap(), 0);
    assert!(!has(app.screen(), "Stopped"), "no placeholder is stamped");
}

#[test]
fn a_fork_branches_from_the_reply_it_was_pressed_under_and_is_saved_at_once() {
    let mut app = start_with(
        vec![
            reply_saving_state("First answer", "state-1"),
            reply_saving_state("Second answer", "state-2"),
        ],
        persistent_routes(),
    );
    app.type_text(PROMPT, "One").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the first reply", WAIT, |screen| {
        has(screen, "First answer")
    })
    .unwrap();
    wait_for_send(&mut app);
    app.type_text(PROMPT, "Two").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the second reply", WAIT, |screen| {
        has(screen, "Second answer")
    })
    .unwrap();
    app.wait_until("two forks offered", WAIT, |screen| {
        screen
            .count("label:Fork from this reply's saved state")
            .unwrap()
            == 2
    })
    .unwrap();
    // The first reply's fork: a branch of the first turn only.
    app.press("label:Fork from this reply's saved state >> nth=0")
        .unwrap();
    wait_for_request(&mut app, "the fork", |request| {
        request.contains("/v1/state/fork")
    });
    app.wait_until("the branch", WAIT, |screen| {
        screen.count("role:button[Branch: One]").unwrap() == 1
    })
    .unwrap();
    // The branch shows the first turn alone, and is listed above its source.
    assert!(has(app.screen(), "First answer"));
    assert!(!has(app.screen(), "Second answer"), "sliced to the reply");
    let texts = app.screen().texts();
    let title_row = texts
        .iter()
        .position(|text| *text == "Branch: One")
        .unwrap();
    let source_row = texts.iter().position(|text| *text == "One").unwrap();
    assert!(
        title_row < source_row,
        "the branch is listed above its source"
    );
    // Saved at once, with the forked state and the slice it encodes.
    let deadline = std::time::Instant::now() + WAIT;
    let body = loop {
        if let Some(body) = last_body(&mut app, "/v1/conversations/") {
            let json: serde_json::Value = serde_json::from_str(&body).unwrap();
            if json["title"] == "Branch: One" {
                break json;
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the branch was never saved"
        );
    };
    assert_eq!(body["activeStateId"], "state-branched");
    assert_eq!(body["stateEncodedMessageCount"], 2);
    assert_eq!(body["messages"].as_array().unwrap().len(), 2);
    let fork_body = last_body(&mut app, "/v1/state/fork").unwrap();
    assert!(fork_body.contains("state-1"), "{fork_body}");
}

#[test]
fn a_pinned_state_sends_only_the_history_after_it() {
    let mut app = start(vec![
        reply_saving_state("First answer", "state-1"),
        reply_lines("Second answer", true),
    ]);
    app.type_text(PROMPT, "One").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("pinned", WAIT, |screen| has(screen, "State pinned"))
        .unwrap();
    wait_for_send(&mut app);
    app.type_text(PROMPT, "Two").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the second reply", WAIT, |screen| {
        has(screen, "Second answer")
    })
    .unwrap();
    let second = stream_requests(MESSAGES).pop().unwrap();
    let body = body_of(&second);
    assert_eq!(body["state_id"], "state-1");
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1, "only the new turn: {messages:?}");
    assert_eq!(messages[0]["content"], "Two");
    // The first request carried the whole (one-message) history.
    let first = body_of(&stream_requests(MESSAGES)[0]);
    assert_eq!(first["messages"].as_array().unwrap().len(), 1);
    assert!(first["state_id"].is_null());
}

#[test]
fn another_protocol_drops_the_pinned_state() {
    let responses = vec![
        (
            "response.output_text.delta",
            r#"{"type":"response.output_text.delta","delta":"Second answer"}"#,
        ),
        (
            "response.completed",
            r#"{"type":"response.completed","response":{"id":"r1","status":"completed","usage":{"input_tokens":4,"output_tokens":6}}}"#,
        ),
    ];
    let mut app = start_paths(
        vec![
            (
                "/v1/messages",
                vec![reply_saving_state("First answer", "state-1")],
            ),
            ("/v1/responses", vec![responses]),
        ],
        Vec::new(),
    );
    app.type_text(PROMPT, "One").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("pinned", WAIT, |screen| has(screen, "State pinned"))
        .unwrap();
    wait_for_send(&mut app);
    app.press("role:button[Responses]").unwrap();
    app.wait_until("unpinned", WAIT, |screen| !has(screen, "State pinned"))
        .unwrap();
    app.type_text(PROMPT, "Two").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the second reply", WAIT, |screen| {
        has(screen, "Second answer")
    })
    .unwrap();
    let request = stream_requests("/v1/responses").pop().unwrap();
    let body = body_of(&request);
    assert_eq!(
        body["input"].as_array().unwrap().len(),
        3,
        "the full history"
    );
    assert!(body["previous_response_id"].is_null());
}

#[test]
fn stop_takes_an_empty_placeholder_away_and_the_turn_can_be_asked_again() {
    // A stream that starts and says nothing.
    let silent = vec![("message_start", START)];
    let mut app = start(vec![silent, reply_lines("The answer", true)]);
    app.type_text(PROMPT, "Hello?").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the caret", WAIT, |screen| {
        screen.matches("label:Waiting for the reply").unwrap()
    })
    .unwrap();
    app.press("role:button[Stop]").unwrap();
    wait_for_send(&mut app);
    assert!(!has(app.screen(), "Stopped"));
    assert_eq!(
        app.screen().count("label:Waiting for the reply").unwrap(),
        0
    );
    // The turn ends with the user's message: it can be asked again.
    app.wait_for("label:Retry the reply").unwrap();
    app.press("label:Retry the reply").unwrap();
    app.wait_until("the answer", WAIT, |screen| has(screen, "The answer"))
        .unwrap();
    wait_for_send(&mut app);
    let bodies: Vec<serde_json::Value> = stream_requests(MESSAGES).iter().map(body_of).collect();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[1]["messages"].as_array().unwrap().len(), 1);
}

#[test]
fn the_pickers_wait_while_the_conversation_generates() {
    let mut app = start(vec![reply_lines("Done", false), reply_lines("Done", true)]);
    app.type_text(PROMPT, "Hi").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("streaming", WAIT, |screen| {
        screen.matches("role:button[Stop]").unwrap()
    })
    .unwrap();
    assert!(
        !app.screen().enabled("label:Select model alias").unwrap(),
        "the model picker waits"
    );
    assert!(
        !app.screen().enabled("role:button[Responses]").unwrap(),
        "the protocol switcher waits"
    );
    app.press("role:button[Stop]").unwrap();
    wait_for_send(&mut app);
    assert!(app.screen().enabled("label:Select model alias").unwrap());
    assert!(app.screen().enabled("role:button[Responses]").unwrap());
}

#[test]
fn the_state_chip_waits_only_while_its_own_conversation_generates() {
    let mut app = start(vec![
        reply_saving_state("Pinned answer", "state-1"),
        reply_lines("Background", false),
    ]);
    app.type_text(PROMPT, "Pin me").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("pinned", WAIT, |screen| has(screen, "State pinned"))
        .unwrap();
    wait_for_send(&mut app);
    // A reply streams in another conversation; the chip here stays usable.
    app.press("role:button[New chat] >> nth=0").unwrap();
    app.wait_until("the new conversation", WAIT, |screen| {
        !has(screen, "State pinned")
    })
    .unwrap();
    app.type_text(PROMPT, "Background").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("streaming", WAIT, |screen| {
        screen.matches("role:button[Stop]").unwrap()
    })
    .unwrap();
    // Back in the pinned conversation, whose row is now the second one.
    app.press("role:button[Pin me]").unwrap();
    app.wait_until("back in the pinned conversation", WAIT, |screen| {
        has(screen, "State pinned")
    })
    .unwrap();
    assert!(
        app.screen().enabled("label:State pinned").unwrap(),
        "another conversation's stream does not pin the chip"
    );
    app.press("role:button[State pinned]").unwrap();
    app.wait_until("unpinned", WAIT, |screen| !has(screen, "State pinned"))
        .unwrap();
}

#[test]
fn an_anthropic_request_carries_the_key_under_both_names() {
    let mut app = start(vec![reply_lines("Keyed", true)]);
    app.press("label:Settings").unwrap();
    app.wait_for("label:API key (stays on this device)")
        .unwrap();
    app.type_text("label:API key (stays on this device)", "sk-test")
        .unwrap();
    app.press("role:button[Save]").unwrap();
    app.wait_until("the dialog closed", WAIT, |screen| {
        !screen.matches("label:Max tokens").unwrap()
    })
    .unwrap();
    app.type_text(PROMPT, "Hi").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reply", WAIT, |screen| has(screen, "Keyed"))
        .unwrap();
    let request = stream_requests(MESSAGES).pop().unwrap();
    let header = |name: &str| {
        request
            .headers
            .iter()
            .find(|(header, _)| header.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    };
    assert_eq!(header("x-api-key"), Some("sk-test"));
    assert_eq!(header("Authorization"), Some("Bearer sk-test"));
    assert_eq!(header("anthropic-version"), Some("2023-06-01"));
}

#[test]
fn the_studios_own_models_stand_in_when_the_server_names_none() {
    let routes = vec![("GET http://127.0.0.1:8420/v1/models", ok(r#"{"data":[]}"#))];
    let mut app = start_with(vec![], routes);
    app.press("label:Select model alias").unwrap();
    app.wait_for("text:qwen4-reasoner").unwrap();
    assert!(has(app.screen(), "qwen4-instant"));
    assert!(has(app.screen(), "qwen4-35b-a3b"));
}

#[test]
fn a_tool_call_shows_as_a_card_under_the_reply_in_each_protocol() {
    // Anthropic: the block starts, its JSON arrives in pieces, the block stops.
    let anthropic = vec![
        ("message_start", START),
        (
            "content_block_start",
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather"}}"#,
        ),
        (
            "content_block_delta",
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}"#,
        ),
        (
            "content_block_delta",
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":" \"Paris\"}"}}"#,
        ),
        (
            "content_block_stop",
            r#"{"type":"content_block_stop","index":0}"#,
        ),
        (
            "message_delta",
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}"#,
        ),
        ("message_stop", r#"{"type":"message_stop"}"#),
    ];
    let mut app = start(vec![anthropic]);
    app.type_text(PROMPT, "Weather?").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the tool card", WAIT, |screen| {
        has(screen, "get_weather") && has(screen, r#"{"city": "Paris"}"#)
    })
    .unwrap();
    wait_for_send(&mut app);
    // The card is kept with the conversation: the next request replays it.
    app.type_text(PROMPT, "And tomorrow?").unwrap();
    app.press("role:button[Send]").unwrap();
    let bodies: Vec<serde_json::Value> = stream_requests(MESSAGES).iter().map(body_of).collect();
    assert_eq!(bodies.len(), 2, "{bodies:?}");
    let replayed = &bodies[1]["messages"][1]["content"];
    assert_eq!(replayed[0]["type"], "tool_use");
    assert_eq!(replayed[0]["input"]["city"], "Paris");

    // OpenAI Chat: the call is named in one chunk, its arguments in more.
    let chat = vec![
        (
            "",
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"search","arguments":""}}]},"finish_reason":null}]}"#,
        ),
        (
            "",
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"q\":"}}]},"finish_reason":null}]}"#,
        ),
        (
            "",
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \"rust\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        ),
        ("", "[DONE]"),
    ];
    let mut app = start(vec![chat]);
    app.press("role:button[OpenAI Chat]").unwrap();
    app.type_text(PROMPT, "Search?").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the tool card", WAIT, |screen| {
        has(screen, "search") && has(screen, r#"{"q": "rust"}"#)
    })
    .unwrap();
    wait_for_send(&mut app);

    // Responses: the finished output item is the call.
    let responses = vec![
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"fc_7","name":"lookup","arguments":"{\"k\":1}"}}"#,
        ),
        (
            "response.completed",
            r#"{"type":"response.completed","response":{"id":"r1","status":"completed","usage":{"input_tokens":4,"output_tokens":6}}}"#,
        ),
    ];
    let mut app = start(vec![responses]);
    app.press("role:button[Responses]").unwrap();
    app.type_text(PROMPT, "Look up?").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the tool card", WAIT, |screen| {
        has(screen, "lookup") && has(screen, r#"{"k":1}"#)
    })
    .unwrap();
}

#[test]
fn the_stats_line_shows_the_prompt_its_cached_share_and_the_reply() {
    let mut lines = reply_lines("Priced", true);
    lines[0] = (
        "message_start",
        r#"{"type":"message_start","message":{"usage":{"input_tokens":12,"cache_read_input_tokens":3}}}"#,
    );
    let mut app = start(vec![lines]);
    app.type_text(PROMPT, "Hi").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the stats", WAIT, |screen| {
        has(screen, "12 in (25% cached) / 7 out")
    })
    .unwrap();
    assert!(has(app.screen(), "TTFT ·"));
}

#[test]
fn a_continued_reply_counts_what_both_segments_made() {
    let mut app = start(truncated_then_continued());
    app.type_text(PROMPT, "Go on").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the stats", WAIT, |screen| has(screen, "/ 12 out"))
        .unwrap();
    // The prompt is the first segment's; the second's cached share is not
    // counted twice.
    assert!(has(app.screen(), "12 in / 12 out"), "the first prompt");
}

#[test]
fn the_thinking_block_stays_open_once_the_reply_ends() {
    // The reasoning arrives first, while the reply streams; the text and the
    // end follow.
    let reasoning = vec![
        ("message_start", START),
        (
            "content_block_delta",
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think."}}"#,
        ),
    ];
    let mut app = start(vec![reasoning]);
    app.type_text(PROMPT, "Hi").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reasoning", WAIT, |screen| has(screen, "Let me think."))
        .unwrap();
    feed(
        MESSAGES,
        &[
            text_delta("Hello from the stream"),
            (
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}"#,
            ),
            ("message_stop", r#"{"type":"message_stop"}"#),
        ],
    );
    wait_for_send(&mut app);
    assert!(
        has(app.screen(), "Let me think."),
        "the reasoning stays shown until the reader closes it"
    );
    app.press("role:button[Toggle the thinking process]")
        .unwrap();
    app.wait_until("closed", WAIT, |screen| !has(screen, "Let me think."))
        .unwrap();
}

#[test]
fn a_hidden_sidebar_can_be_shown_again_from_the_header() {
    let mut app = start(vec![]);
    app.press("role:button[Toggle the sidebar]").unwrap();
    app.wait_for("role:button[Show sidebar]").unwrap();
    assert!(app.screen().matches("role:button[New chat]").unwrap());
    app.press("role:button[Show sidebar]").unwrap();
    app.wait_until("the sidebar is back", WAIT, |screen| {
        screen.matches("role:button[Toggle the sidebar]").unwrap()
            && !screen.matches("role:button[Show sidebar]").unwrap()
    })
    .unwrap();
}

#[test]
fn new_chat_on_an_empty_conversation_adds_nothing() {
    let mut app = start(vec![]);
    app.press("role:button[New chat] >> nth=0").unwrap();
    app.wait_for("role:button[New conversation]").unwrap();
    app.wait(Duration::from_millis(200)).unwrap();
    assert_eq!(
        app.screen().count("role:button[New conversation]").unwrap(),
        1,
        "the empty conversation is reused"
    );
}

#[test]
fn the_view_follows_the_reply_only_from_near_its_end() {
    let mut app = start(vec![vec![
        ("message_start", START),
        text_delta(&"word ".repeat(1500)),
    ]]);
    app.type_text(PROMPT, "Long").unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the long text", WAIT, |screen| {
        has(screen, "word word word")
    })
    .unwrap();
    // The reader scrolls up to the top: the view is left where it is.
    app.scroll("text:/word word word/", nsh_engine::Points(-5000.0))
        .unwrap();
    feed(MESSAGES, &[text_delta(&"more ".repeat(20))]);
    app.wait_until("more text", WAIT, |screen| has(screen, "more more"))
        .unwrap();
    // At the top still, with the whole reply below: scrolling down by more
    // than the new text's height is possible (at the end it would not be).
    app.scroll("text:/word word word/", nsh_engine::Points(300.0))
        .unwrap();
}

#[test]
fn the_model_list_is_read_again_every_ten_seconds() {
    let mut app = start_on_clock(
        vec![],
        Vec::new(),
        Some(nsh_core::time::Clock::manual(std::time::SystemTime::now())),
    );
    let before = requests(&mut app)
        .iter()
        .filter(|request| request.contains("/v1/models"))
        .count();
    assert!(before >= 1, "read once at start");
    app.fast_forward(Duration::from_secs(11)).unwrap();
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        let after = requests(&mut app)
            .iter()
            .filter(|request| request.contains("/v1/models"))
            .count();
        if after > before {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the models were not read again"
        );
    }
}

#[test]
fn the_penalties_wait_under_anthropic_and_the_schema_says_when_it_is_not_json() {
    let mut app = start(vec![]);
    app.press("label:Settings").unwrap();
    app.wait_for("label:Presence penalty").unwrap();
    assert!(
        !app.screen().enabled("label:Presence penalty").unwrap(),
        "Anthropic has no penalties"
    );
    assert!(
        !app.screen().enabled("label:Frequency penalty").unwrap(),
        "Anthropic has no penalties"
    );
    app.press("label:JSON Schema Structured Output").unwrap();
    app.wait_for("label:JSON schema").unwrap();
    assert!(!has(app.screen(), "Invalid JSON syntax in schema"));
    app.clear("label:JSON schema").unwrap();
    app.type_text("label:JSON schema", "{\"type\":").unwrap();
    app.wait_until("the schema is refused", WAIT, |screen| {
        has(screen, "Invalid JSON syntax in schema")
    })
    .unwrap();
    app.clear("label:JSON schema").unwrap();
    app.type_text("label:JSON schema", "{}").unwrap();
    app.wait_until("the schema is accepted", WAIT, |screen| {
        !has(screen, "Invalid JSON syntax in schema")
    })
    .unwrap();
}
