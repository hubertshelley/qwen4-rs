//! The Video page against the web Studio's: what a job says of itself
//! reaches the stage, a gallery line says what the server noted, Generate
//! stays put and inert while it has nothing to show or a clip renders, and a
//! cancelled clip is no error. The scaffolding is shared through
//! `tests/common`.

#![allow(clippy::unwrap_used)]

mod common;

use std::{collections::VecDeque, time::Duration};

use common::*;
use nsh_testing::{Headless, StubResponse};

const CREATE: &str = "POST http://127.0.0.1:8420/v1/videos/generations";
const HISTORY: &str = "GET http://127.0.0.1:8420/v1/history?capability=video&limit=40";
/// The prompt box, by what it holds to begin with (the first preset).
const PROMPT: &str = "text:Slow dolly shot through a rain-slicked Tokyo alley at night, warm \
                      paper lanterns and cyan neon reflections rippling on wet asphalt, gentle \
                      steady rainfall and distant city murmur.";

/// A `200` response whose body is `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// A job event: `state`, `progress`, the artifact by `artifact`, and whatever
/// else the record carries in `extra` (a stage, an error, its metadata).
fn job_event(state: &str, progress: &str, artifact: Option<&str>, extra: &str) -> Line {
    let artifact = artifact.map_or_else(
        || r#""artifactId":null"#.to_owned(),
        |artifact| format!(r#""artifactId":"{artifact}""#),
    );
    (
        "job",
        leak(format!(
            r#"{{"id":"job-media","capability":"video","modelId":"ltx","state":"{state}","progress":{progress},{artifact}{extra}}}"#
        )),
    )
}

/// The app on the Video page, answering the clips the server kept with
/// `history` and the job's event stream with `events`.
fn video_app(history: &str, events: Vec<Line>) -> Headless {
    let created = ok(
        r#"{"id":"job-media","capability":"video","modelId":"ltx","state":"running","progress":0.05,"stage":"queued"}"#,
    );
    let mut app = start_full(
        vec![],
        vec![(CREATE, created), (HISTORY, ok(history))],
        vec![("/v1/jobs/job-media/events", VecDeque::from([events]))],
    );
    app.press("role:button[Video]").unwrap();
    app.wait_for("text:LTX-2.5 Video Studio").unwrap();
    app
}

#[test]
fn a_jobs_stage_key_lights_its_stage_and_shows_its_time_and_gpu() {
    let mut app = video_app(
        r#"{"items":[]}"#,
        vec![job_event(
            "running",
            "0.4",
            None,
            r#","stage":"running","error":null,"metadata":{"stageKey":"stage_b_dit","message":"Sampling 12 / 30","elapsedSecs":12.3,"gpuAllocatedMib":5120}"#,
        )],
    );
    app.press("role:button[Generate Video]").unwrap();
    // The metadata's stage key, not the stage field, places the job: Stage A
    // is ticked, Stage B is the one on.
    app.wait_for("text:✓ Stage A · Gemma 4 12B").unwrap();
    app.wait_until("Stage B on", WAIT, |screen| {
        screen.shows("Stage B · 22B DiT")
    })
    .unwrap();
    assert_eq!(app.screen().count("text:✓ Stage B · 22B DiT").unwrap(), 0);
    assert_eq!(app.screen().count("text:✓ Stage C · VAE & MP4").unwrap(), 0);
    // The server's message, with its elapsed time and GPU memory beside it.
    app.wait_for("text:Sampling 12 / 30").unwrap();
    app.wait_for("text:40% · 12.3s · GPU 5.00 GiB").unwrap();
    // Generate stays where it was, saying it is generating, with Cancel beside.
    app.wait_for("role:button[Generating…]").unwrap();
    app.wait_for("role:button[Cancel the render]").unwrap();
    assert!(app.screen().shows("Cancel"));
    assert_eq!(
        app.screen().count("role:button[Generate Video]").unwrap(),
        0
    );
}

#[test]
fn a_gallery_line_says_the_size_the_frames_and_the_time_of_its_clip() {
    let history = r#"{"items":[
        {"id":"art-sized","capability":"video","modelId":"ltx-2.5","mimeType":"video/mp4","extension":"mp4","sizeBytes":2000000,"title":"Slow dolly shot…","createdAtUnixS":1797330000,"metadata":{"prompt":"Slow dolly shot through the alley","width":768,"height":512,"numFrames":97,"frameRate":24.0,"seed":77,"generationSecs":31.4}},
        {"id":"art-bare","capability":"video","modelId":"ltx-2.5","mimeType":"video/mp4","extension":"mp4","sizeBytes":100,"title":"Bare","createdAtUnixS":1797330001,"metadata":{"numFrames":25,"prompt":"A bare clip"}}
    ]}"#;
    let mut app = video_app(history, vec![]);
    app.wait_until("the gallery", WAIT, |screen| screen.shows("Gallery (2)"))
        .unwrap();
    // As the web's rows lead: the size, the frames, the time it took; MP4
    // while the size is unknown, and no time the server did not note.
    app.wait_for("text:768×512 · 97f · 31.4s").unwrap();
    app.wait_for("text:MP4 · 25f").unwrap();
    assert_eq!(app.screen().count("text:▷ MP4").unwrap(), 0);
}

#[test]
fn a_blank_prompt_keeps_generate_inert() {
    let mut app = video_app(r#"{"items":[]}"#, vec![]);
    app.clear(PROMPT).unwrap();
    app.wait(Duration::from_millis(100)).unwrap();
    // The button is disabled, and so does nothing: the driver refuses to
    // press it, and nothing goes out.
    assert!(
        app.press("role:button[Generate Video]")
            .unwrap_err()
            .contains("is disabled")
    );
    app.wait(Duration::from_millis(600)).unwrap();
    let requests = network_requests(&mut app);
    assert!(
        !requests
            .iter()
            .any(|request| request.contains("/v1/videos/generations")),
        "a request went out: {requests:?}"
    );
}

#[test]
fn a_blank_or_invalid_seed_is_sent_as_zero() {
    let mut app = video_app(
        r#"{"items":[]}"#,
        vec![job_event("running", "0.1", None, r#","stage":"queued""#)],
    );
    app.clear("label:Seed").unwrap();
    app.type_text("label:Seed", "abc").unwrap();
    app.press("role:button[Generate Video]").unwrap();
    wait_for_request(&mut app, "the video request", |request| {
        request.contains("/v1/videos/generations")
    });
    let body: serde_json::Value =
        serde_json::from_str(&last_request_body(&mut app, "/v1/videos/generations").unwrap())
            .unwrap();
    assert_eq!(body["seed"], 0);
}

#[test]
fn a_cancelled_clip_is_no_error() {
    let mut app = video_app(
        r#"{"items":[]}"#,
        vec![
            job_event("running", "0.3", None, r#","stage":"stage_a_gemma""#),
            job_event(
                "cancelled",
                "0.3",
                None,
                r#","stage":"cancelled","error":"cancelled by user""#,
            ),
        ],
    );
    app.press("role:button[Generate Video]").unwrap();
    // The job ended: the progress card goes and Generate is back.
    app.wait_until("the job ended", WAIT, |screen| {
        screen.matches("role:button[Generate Video]").unwrap() && !screen.shows("Stage B · 22B DiT")
    })
    .unwrap();
    // A cancelled clip says nothing of it, even when the record carries why.
    assert!(!app.screen().shows("cancelled by user"));
}

#[test]
fn a_failed_clip_says_why() {
    let mut app = video_app(
        r#"{"items":[]}"#,
        vec![job_event(
            "failed",
            "0.6",
            None,
            r#","stage":"stage_b_dit","error":"out of memory""#,
        )],
    );
    app.press("role:button[Generate Video]").unwrap();
    app.wait_for("text:out of memory").unwrap();
}
