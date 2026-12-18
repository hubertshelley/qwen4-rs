//! The Music page's parity with the web Studio: a Remix brings back every
//! field of a saved song and lands on the Studio tab, the equivalent command
//! carries every setting, the Library searches by preset and shows its songs'
//! figures, a failed song says so even without a reason, and the recent
//! generations ask for thirty. The network is a stub and the streams are
//! scripts, as in `tests/flows`; the scaffolding is shared through
//! `tests/common`.

#![allow(clippy::unwrap_used)]

mod common;

use std::collections::VecDeque;

use common::*;
use nsh_testing::{Headless, StubResponse};

/// The web's `SavedSongMeta` as the server answers it, with every field.
const SAVED_SONG: &str = r#"{"id":"s-1","title":"Rain","caption":"lofi rain on a tin roof","lyrics":"[Verse]\nRain on the roof","mode":"staged","preset":"lofi-chill","bpm":96,"keyscale":"A minor","seed":42,"durationSecs":90.4,"wavBytes":1024,"createdAtUnix":1797300000}"#;
/// A second saved song, with nothing noted beyond its name.
const BARE_SONG: &str = r#"{"id":"s-2","title":"Dune","caption":"desert blues","mode":"streamed","durationSecs":45.0,"wavBytes":5,"createdAtUnix":1797300001}"#;
/// The Library's search box's placeholder.
const SEARCH: &str = "label:Search saved tracks by title, prompt, or preset…";
/// What the Library says when nothing is left to show.
const EMPTY: &str = "No saved songs in Library yet.";

/// A `200` response whose body is `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// A job's event as the server sends it.
fn job_event(state: &str, progress: &str, error: Option<&str>) -> Line {
    job_event_of(state, progress, error, None)
}

/// [`job_event`] with the artifact a completed song is kept as.
fn job_event_of(state: &str, progress: &str, error: Option<&str>, artifact: Option<&str>) -> Line {
    let error = error.map_or_else(
        || r#""error":null"#.to_owned(),
        |error| format!(r#""error":"{error}""#),
    );
    let artifact_id = artifact.map_or_else(
        || r#""artifactId":null"#.to_owned(),
        |artifact| format!(r#""artifactId":"{artifact}""#),
    );
    (
        "job",
        leak(format!(
            r#"{{"id":"job-media","capability":"music","modelId":"ace-music","state":"{state}","progress":{progress},"stage":"",{artifact_id},{error}}}"#
        )),
    )
}

/// The job as `POST /v1/music/generations` answers it.
fn created() -> StubResponse {
    let mut response = ok(
        r#"{"id":"job-media","capability":"music","modelId":"ace-music","state":"running","progress":0.1,"stage":"loading model"}"#,
    );
    response.status = 202;
    response
}

/// The routes the Music page reads when it opens, with the two songs in
/// the Library.
fn routes() -> Vec<(&'static str, StubResponse)> {
    vec![
        (
            "GET http://127.0.0.1:8420/v1/music/presets",
            ok(r#"{"presets":[]}"#),
        ),
        (
            "GET http://127.0.0.1:8420/v1/music/library",
            ok(&format!(r#"{{"songs":[{SAVED_SONG},{BARE_SONG}]}}"#)),
        ),
        (
            "GET http://127.0.0.1:8420/v1/history?capability=music&limit=30",
            ok(r#"{"items":[]}"#),
        ),
    ]
}

/// Opens the Music page, then its Library tab, and waits for the songs.
fn open_library(app: &mut Headless) {
    app.press("role:button[Music]").unwrap();
    app.wait_for("text:ACE-Music Studio").unwrap();
    app.press("role:button[Library]").unwrap();
    app.wait_for("text:Dune").unwrap();
}

#[test]
fn remix_restores_every_field_and_lands_on_the_studio() {
    let mut routes: Vec<(String, StubResponse)> = routes()
        .into_iter()
        .map(|(route, response)| (route.to_owned(), response))
        .collect();
    routes.push((
        "POST http://127.0.0.1:8420/v1/music/generations".to_owned(),
        created(),
    ));
    routes.push((
        "GET http://127.0.0.1:8420/v1/artifacts/art-r".to_owned(),
        ok("RIFF\0\0\0WAVEfmt "),
    ));
    let mut app = start_full(
        vec![],
        routes
            .iter()
            .map(|(r, s)| (r.as_str(), s.clone()))
            .collect(),
        vec![(
            "/v1/jobs/job-media/events",
            VecDeque::from([vec![
                job_event("running", "0.5", None),
                job_event_of("completed", "1.0", None, Some("art-r")),
            ]]),
        )],
    );
    open_library(&mut app);
    app.press("role:button[Remix in Studio] >> nth=0").unwrap();
    // The Studio tab opens: its pipeline, and the song's words in the prompt.
    app.wait_for("text:3. Generation Pipeline").unwrap();
    app.wait_until("the caption in the prompt", WAIT, |screen| {
        shows_containing_screen(screen, "lofi rain on a tin roof")
    })
    .unwrap();
    assert!(
        shows_containing(&app, "Rain on the roof"),
        "the lyrics came back"
    );
    // Composing sends what the song was made from.
    app.press("role:button[Compose Music]").unwrap();
    wait_for_request(&mut app, "the generation", |request| {
        request.contains("POST http://127.0.0.1:8420/v1/music/generations")
    });
    let body = last_request_body(&mut app, "/v1/music/generations").unwrap();
    let value: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(value["prompt"], "lofi rain on a tin roof");
    assert_eq!(value["preset"], "lofi-chill");
    assert_eq!(value["lyrics"], "[Verse]\nRain on the roof");
    assert_eq!(value["durationSecs"], 90);
    assert_eq!(value["bpm"], 96);
    assert_eq!(value["seed"], 42);
    assert_eq!(value["mode"], "staged");
    // The song made is listed, and the equivalent command carries the remix's
    // settings too (its save name, `Rain (Remix)`, is `remix_of`'s, tested in
    // the store; a song made is named after its caption, as the web does).
    app.wait_for("text:Recent Generations (1)").unwrap();
    assert!(shows_containing(&app, "--mode staged --seed 42"));
}

#[test]
fn the_equivalent_command_carries_every_setting() {
    let mut app = start_with(vec![], routes());
    app.press("role:button[Music]").unwrap();
    app.wait_for("text:ACE-Music Studio").unwrap();
    // The default form: the caption falls back to the web's words, and the
    // length is there; nothing else is set, so nothing else is written.
    app.wait_until("the command", WAIT, |screen| {
        shows_containing_screen(
            screen,
            "acemusic compose --caption \"Warm cinematic synthwave",
        )
    })
    .unwrap();
    assert!(shows_containing(&app, "--duration 30"));
    assert!(!shows_containing(&app, "--bpm"));
    assert!(!shows_containing(&app, "--mode"));
    assert!(!shows_containing(&app, "--lyrics"));
}

#[test]
fn the_library_searches_by_title_caption_and_preset() {
    let mut app = start_with(vec![], routes());
    open_library(&mut app);
    // By preset: only the song made from it stays.
    app.type_text(SEARCH, "Lofi-Chill").unwrap();
    app.wait_until("the preset's song", WAIT, |screen| {
        screen.shows("Rain") && !screen.shows("Dune")
    })
    .unwrap();
    // By title.
    app.clear(SEARCH).unwrap();
    app.type_text(SEARCH, "dune").unwrap();
    app.wait_until("the titled song", WAIT, |screen| {
        screen.shows("Dune") && !screen.shows("Rain")
    })
    .unwrap();
    // Nothing matches: the empty card, as for a Library without songs.
    app.clear(SEARCH).unwrap();
    app.type_text(SEARCH, "zzz nomatch").unwrap();
    app.wait_until("the empty card", WAIT, |screen| {
        shows_containing_screen(screen, EMPTY) && !screen.shows("Dune") && !screen.shows("96 BPM")
    })
    .unwrap();
    // Cleared, the songs are back and the card gone.
    app.clear(SEARCH).unwrap();
    app.wait_until("the songs again", WAIT, |screen| {
        screen.shows("Dune") && screen.shows("96 BPM") && !shows_containing_screen(screen, EMPTY)
    })
    .unwrap();
}

#[test]
fn a_library_card_shows_its_songs_tempo_key_length_size_and_seed() {
    let mut app = start_with(vec![], routes());
    open_library(&mut app);
    for figure in ["96 BPM", "A minor", "90s", "1 KiB", "seed 42"] {
        assert!(app.screen().shows(figure), "{figure} is on the card");
    }
    // The bare song shows only its length and size.
    assert!(app.screen().shows("45s"));
    // The preset is no longer a figure: it is searched by, not shown.
    assert!(!app.screen().shows("lofi-chill"));
}

#[test]
fn a_failed_song_without_a_reason_says_generation_failed() {
    let mut app = start_full(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/music/generations", created())],
        vec![(
            "/v1/jobs/job-media/events",
            VecDeque::from([vec![
                job_event("running", "0.5", None),
                job_event("failed", "0.5", None),
            ]]),
        )],
    );
    app.press("role:button[Music]").unwrap();
    app.press("role:button[Compose Music]").unwrap();
    app.wait_until("the failure", WAIT, |screen| {
        screen.shows("Music generation failed")
    })
    .unwrap();
}

#[test]
fn a_failed_song_with_a_reason_shows_that_reason() {
    let mut app = start_full(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/music/generations", created())],
        vec![(
            "/v1/jobs/job-media/events",
            VecDeque::from([vec![job_event("failed", "0.5", Some("the model left"))]]),
        )],
    );
    app.press("role:button[Music]").unwrap();
    app.press("role:button[Compose Music]").unwrap();
    app.wait_until("the reason", WAIT, |screen| screen.shows("the model left"))
        .unwrap();
    assert!(!app.screen().shows("Music generation failed"));
}

#[test]
fn a_cancelled_song_shows_no_error() {
    let mut app = start_full(
        vec![],
        vec![("POST http://127.0.0.1:8420/v1/music/generations", created())],
        vec![(
            "/v1/jobs/job-media/events",
            VecDeque::from([vec![
                job_event("running", "0.5", None),
                job_event("cancelled", "0.5", None),
            ]]),
        )],
    );
    app.press("role:button[Music]").unwrap();
    app.press("role:button[Compose Music]").unwrap();
    app.wait_until("the job over", WAIT, |screen| {
        screen.matches("role:button[Compose Music]").unwrap()
            && !screen.matches("role:button[Cancel]").unwrap()
    })
    .unwrap();
    assert!(!app.screen().shows("Music generation failed"));
    assert_eq!(app.screen().count("Dismiss").unwrap(), 0, "no error banner");
}

#[test]
fn the_recent_generations_ask_for_thirty_and_are_read_again_after_a_delete() {
    let history = ok(
        r#"{"items":[{"id":"art-old","capability":"music","modelId":"ace-music","mimeType":"audio/wav","extension":"wav","sizeBytes":10,"title":"Earlier song","createdAtUnixS":5}]}"#,
    );
    let mut routes: Vec<(String, StubResponse)> = routes()
        .into_iter()
        .filter(|(route, _)| !route.contains("/v1/history?"))
        .map(|(route, response)| (route.to_owned(), response))
        .collect();
    let history_route = "GET http://127.0.0.1:8420/v1/history?capability=music&limit=30";
    routes.push((history_route.to_owned(), history));
    routes.push((
        "DELETE http://127.0.0.1:8420/v1/artifacts/art-old".to_owned(),
        ok(""),
    ));
    let mut app = start_with(
        vec![],
        routes
            .iter()
            .map(|(r, s)| (r.as_str(), s.clone()))
            .collect(),
    );
    app.press("role:button[Music]").unwrap();
    app.wait_for("text:Recent Generations (1)").unwrap();
    app.press("role:button[Delete]").unwrap();
    wait_for_request(&mut app, "the delete", |request| {
        request.starts_with("DELETE http://127.0.0.1:8420/v1/artifacts/art-old")
    });
    // The history is read again after the delete.
    wait_for_request(&mut app, "the history again", |request| {
        request.contains("/v1/history?capability=music&limit=30")
    });
    let reads = network_requests(&mut app)
        .iter()
        .filter(|request| request.contains("/v1/history?capability=music&limit=30"))
        .count();
    assert!(reads >= 2, "the history is read again: {reads} reads");
}
