//! The Runtime page's and the Decide page's parity with the web Studio: the
//! error banner of a failed load and its going after a good action, Unload
//! held back while a lease holds the model, the TTL field sending only what
//! was typed, the actual size of a ready model, a job's error, the work dot
//! on the rail, and the deciders listed by family. The scaffolding is shared
//! through `tests/common`.

#![allow(clippy::unwrap_used)]

mod common;

use std::collections::VecDeque;

use common::*;
use nsh_testing::{Headless, StubResponse};

/// A `200` response whose body is `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// An error response of `status` whose body is `body`.
fn failing(status: u16, body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = status;
    response.body = body.as_bytes().to_vec();
    response
}

/// A model as the server lists it, in `state`, with `leases` and, when
/// `keep_alive` is some, that TTL; ready ones hold `allocated` bytes.
fn model(id: &str, state: &str, leases: u32, keep_alive: Option<u32>, allocated: u64) -> String {
    let keep_alive = keep_alive.map_or_else(String::new, |secs| format!(r#","keepAliveS":{secs}"#));
    format!(
        r#"{{"descriptor":{{"id":"{id}","family":"qwen4","capabilities":["chat"],"estimatedBytes":100}},"state":"{state}","allocatedBytes":{allocated},"activeLeases":{leases},"pinned":false{keep_alive}}}"#
    )
}

/// A decider of the decider's family, without the `decide` capability.
fn family_decider(id: &str) -> String {
    format!(
        r#"{{"descriptor":{{"id":"{id}","family":"strands-decider","capabilities":["chat"],"estimatedBytes":100}},"state":"unloaded","allocatedBytes":0,"activeLeases":0,"pinned":false}}"#
    )
}

/// `start` with the models and the jobs the server lists: the snapshot the
/// events open with is the models, and nothing else is streamed.
fn start_runtime(
    models: &[String],
    routes: Vec<(&str, StubResponse)>,
    jobs: Option<&str>,
) -> Headless {
    let listed = format!(r#"{{"models":[{}]}}"#, models.join(","));
    let snapshot = leak(format!(
        r#"{{"status":{STATUS},"models":[{}]}}"#,
        models.join(",")
    ));
    let mut all: Vec<(String, StubResponse)> = vec![(
        "GET http://127.0.0.1:8420/v1/runtime/models".to_owned(),
        ok(&listed),
    )];
    all.extend(
        routes
            .into_iter()
            .map(|(route, response)| (route.to_owned(), response)),
    );
    if let Some(jobs) = jobs {
        all.push((
            "GET http://127.0.0.1:8420/v1/jobs".to_owned(),
            ok(&format!(r#"{{"jobs":[{jobs}]}}"#)),
        ));
    }
    let routes: Vec<(&str, StubResponse)> = all
        .into_iter()
        .map(|(route, response)| (leak(route), response))
        .collect();
    let scripts = vec![(
        "/v1/runtime/events",
        VecDeque::from([vec![("snapshot", snapshot)]]),
    )];
    start_full(vec![], routes, scripts)
}

/// A job as the server lists it.
fn job(id: &str, state: &str, error: Option<&str>) -> String {
    let error = error.map_or_else(
        || r#""error":null"#.to_owned(),
        |error| format!(r#""error":"{error}""#),
    );
    format!(
        r#"{{"id":"{id}","capability":"music","modelId":"ace-music","state":"{state}","progress":0.5,"stage":"loading model",{error}}}"#
    )
}

/// Whether a text on screen contains `needle`.
fn shows(app: &Headless, needle: &str) -> bool {
    shows_containing(app, needle)
}

#[test]
fn a_failed_load_shows_its_error_and_the_next_action_takes_it_away() {
    let routes = vec![
        (
            "POST http://127.0.0.1:8420/v1/runtime/models/load",
            failing(500, "the device is busy"),
        ),
        (
            "POST http://127.0.0.1:8420/v1/runtime/models/unload",
            ok(""),
        ),
    ];
    let mut app = start_runtime(
        &[model("qwen4-35b-a3b", "unloaded", 0, None, 0)],
        routes,
        None,
    );
    app.press("role:button[Runtime]").unwrap();
    app.wait_for("role:button[Load]").unwrap();
    assert!(!shows(&app, "the device is busy"));
    // With no work in flight, the rail shows no dot.
    assert!(
        !app.screen()
            .layout_nodes()
            .iter()
            .any(|node| node.test_id.as_deref() == Some("runtime-job-dot"))
    );
    app.press("role:button[Load]").unwrap();
    app.wait_until("the error banner", WAIT, |screen| {
        shows_containing_screen(screen, "the device is busy")
    })
    .unwrap();
    // The next action that works takes the banner away.
    app.press("role:button[Unload All Idle]").unwrap();
    wait_for_request(&mut app, "the unload", |request| {
        request.ends_with("/v1/runtime/models/unload")
    });
    app.wait_until("the banner gone", WAIT, |screen| {
        !shows_containing_screen(screen, "the device is busy")
    })
    .unwrap();
}

#[test]
fn unload_is_disabled_while_a_lease_holds_the_model() {
    let models = [
        model("leased", "ready", 2, None, 1024),
        model("free", "ready", 0, None, 1024),
    ];
    let mut app = start_runtime(&models, vec![], None);
    app.press("role:button[Runtime]").unwrap();
    app.wait_until("the models listed", WAIT, |screen| {
        screen.count("role:button[Unload]").unwrap() == 2
    })
    .unwrap();
    // The leased one cannot go; the free one can.
    assert!(
        !app.screen()
            .enabled("role:button[Unload] >> nth=0")
            .unwrap()
    );
    assert!(
        app.screen()
            .enabled("role:button[Unload] >> nth=1")
            .unwrap()
    );
    // A ready model shows Pin and Unload, not Load.
    assert_eq!(app.screen().count("role:button[Load]").unwrap(), 0);
    assert_eq!(app.screen().count("role:button[Pin]").unwrap(), 2);
}

#[test]
fn the_ttl_field_shows_the_servers_ttl_and_sends_only_what_was_typed() {
    let models = [
        model("with-ttl", "unloaded", 0, Some(300), 0),
        model("no-ttl", "unloaded", 0, None, 0),
    ];
    let mut app = start_runtime(
        &models,
        vec![("POST http://127.0.0.1:8420/v1/runtime/models/load", ok(""))],
        None,
    );
    app.press("role:button[Runtime]").unwrap();
    app.wait_for("label:TTL in seconds >> nth=1").unwrap();
    // The field shows the TTL the server gave the model, else nothing.
    assert!(app.screen().matches("text:300").unwrap());
    // Untouched, nothing is sent: the server's default stands.
    app.press("role:button[Load] >> nth=1").unwrap();
    let body = wait_for_body(&mut app, "no-ttl");
    assert!(!body.contains("keepAliveS"), "{body}");
    // Typed, the field's text is what goes out, as whole seconds.
    app.type_text("label:TTL in seconds >> nth=0", "42")
        .unwrap();
    app.press("role:button[Load] >> nth=0").unwrap();
    let body = wait_for_body(&mut app, "with-ttl");
    assert!(body.contains(r#""keepAliveS":30042"#), "{body}");
}

/// Waits for the body of the load of `model_id`, after the ones already made.
fn wait_for_body(app: &mut Headless, model_id: &str) -> String {
    let deadline = std::time::Instant::now() + WAIT;
    loop {
        if let Some(body) = last_request_body(app, "/v1/runtime/models/load")
            && body.contains(model_id)
        {
            return body;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no load of {model_id} went out"
        );
        app.wait(std::time::Duration::from_millis(20)).unwrap();
    }
}

#[test]
fn a_ready_model_shows_what_it_really_holds() {
    let models = [
        model("ready-one", "ready", 1, None, 1024 * 1024),
        model("idle-one", "unloaded", 0, None, 0),
    ];
    let mut app = start_runtime(&models, vec![], None);
    app.press("role:button[Runtime]").unwrap();
    app.wait_until("the actual size", WAIT, |screen| {
        shows_containing_screen(screen, "est: 1 KiB (actual 1.0 MiB) · leases: 1")
    })
    .unwrap();
    assert_eq!(app.screen().count("text:READY").unwrap(), 1);
    // A model not ready shows no actual size.
    let texts = app.screen().texts();
    assert_eq!(
        texts
            .iter()
            .filter(|text| text.contains("est: 1 KiB · leases: 0"))
            .count(),
        1
    );
    assert_eq!(
        texts.iter().filter(|text| text.contains("actual")).count(),
        1
    );
}

#[test]
fn a_failed_job_shows_its_error_and_the_figures_count_the_jobs() {
    let jobs = [
        job("job-running", "running", None),
        job("job-failed", "failed", Some("the GPU fell over")),
    ]
    .join(",");
    let mut app = start_runtime(
        &[model("qwen4-35b-a3b", "unloaded", 0, None, 0)],
        vec![],
        Some(&jobs),
    );
    // The work in flight shows on the rail's Runtime item.
    app.wait_until("the work dot", WAIT, |screen| {
        screen
            .layout_nodes()
            .iter()
            .any(|node| node.test_id.as_deref() == Some("runtime-job-dot"))
    })
    .unwrap();
    app.press("role:button[Runtime]").unwrap();
    app.wait_until("the job's error", WAIT, |screen| {
        shows_containing_screen(screen, "the GPU fell over")
    })
    .unwrap();
    // The section counts every job; the figure, the ones with a worker.
    app.wait_until("the jobs counted", WAIT, |screen| {
        shows_containing_screen(screen, "ASYNC JOBS (2)")
    })
    .unwrap();
    assert!(shows(&app, "1 active"));
    assert!(shows(&app, "Total tracked jobs: 2"));
    assert!(shows(&app, "1 jobs running"));
}

#[test]
fn the_decide_page_lists_a_decider_of_its_family_without_the_capability() {
    let models = [
        family_decider("strands-decider-e2b"),
        model("qwen4-35b-a3b", "unloaded", 0, None, 0),
    ];
    let mut app = start_runtime(&models, vec![], None);
    app.press("role:button[Decide]").unwrap();
    app.wait_for("text:Strands Decider v2").unwrap();
    // The choice names the decider with its state; the chat model is not one.
    app.wait_until("the decider listed", WAIT, |screen| {
        shows_containing_screen(screen, "strands-decider-e2b (unloaded)")
    })
    .unwrap();
    assert!(!shows(&app, "qwen4-35b-a3b ("));
}
