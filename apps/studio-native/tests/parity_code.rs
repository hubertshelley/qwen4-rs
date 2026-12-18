//! The chat's code blocks as the web Studio shows them: one card per block
//! with its own run state and preview, Run only for a language that runs
//! once the reply is done, the Execution runtime only for JavaScript, Stop
//! and Clear output acting on their block, a page per previewable block
//! (SVG through the document too), and a React block that mentions
//! `</SCRIPT>` still rendering. The network is a stub, as in `tests/flows`.

#![allow(clippy::unwrap_used)]

mod common;

use std::time::Duration;

use common::*;
use nsh_testing::{Headless, Screen, StubResponse};

/// A `200` response whose body is `body`.
fn ok(body: &str) -> StubResponse {
    let mut response = StubResponse::default();
    response.status = 200;
    response.body = body.as_bytes().to_vec();
    response
}

/// The answer of a sandbox run that wrote `out`.
fn ran(out: &str) -> String {
    format!(
        r#"{{"language":"python","runtime":"python3","sandboxed":true,"exitCode":0,"timedOut":false,"durationMs":12,"stdout":"{out}\n","stderr":"","truncated":false}}"#
    )
}

/// A sandbox answer that takes `delay` to arrive.
fn slow(body: &str, delay: Duration) -> StubResponse {
    let mut response = ok(body);
    response.delay = delay;
    response
}

/// Starts the app with `messages` scripted, sends `prompt`, and waits for
/// the reply to end (the composer offers Send again).
fn reply_to(prompt: &str, messages: Vec<Vec<Line>>, routes: Vec<(&str, StubResponse)>) -> Headless {
    let mut app = start_with(messages, routes);
    app.type_text("text:How can I help you today?", prompt)
        .unwrap();
    app.press("role:button[Send]").unwrap();
    app.wait_until("the reply done", WAIT, |screen| {
        screen.matches("role:button[Send]").unwrap()
    })
    .unwrap();
    app
}

/// Sends `text` as a reply that may stay open (not `complete`); its
/// newlines become the `\n` the stream's JSON carries.
/// A reply of fenced blocks, each `(language, code)`, separated by blank
/// lines.
fn fenced_blocks(list: &[(&str, &str)]) -> String {
    list.iter()
        .map(|(language, code)| format!("```{language}\n{code}\n```"))
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn one_reply(text: &str, complete: bool) -> Vec<Vec<Line>> {
    vec![reply_lines(&text.replace('\n', "\\n"), complete)]
}

/// How many views on screen `selector` names.
fn count(screen: &Screen, selector: &str) -> usize {
    screen.count(selector).unwrap()
}

/// How many texts on screen contain `needle`.
fn texts_with(screen: &Screen, needle: &str) -> usize {
    screen
        .texts()
        .iter()
        .filter(|text| text.contains(needle))
        .count()
}

const RUN_ROUTE: &str = "POST http://127.0.0.1:8420/v1/sandbox/run";

#[test]
fn two_identical_blocks_run_at_once_and_each_shows_its_own_output() {
    // Two blocks saying the same thing, and a sandbox slow enough that the
    // second starts before the first ends.
    let mut app = reply_to(
        "run both",
        one_reply(
            "```python\nprint('same')\n```\n\n```python\nprint('same')\n```",
            true,
        ),
        vec![(RUN_ROUTE, slow(&ran("same"), Duration::from_millis(800)))],
    );
    assert_eq!(
        count(app.screen(), "role:button[Run]"),
        2,
        "one Run per block"
    );
    // The first block's Run; then the only Run left is the second's.
    app.press("role:button[Run] >> nth=0").unwrap();
    app.wait_for("role:button[Stop]").unwrap();
    app.press("role:button[Run] >> nth=0").unwrap();
    // Both run at once, each under its own block.
    app.wait_until("both running", WAIT, |screen| {
        count(screen, "role:button[Stop]") == 2
            && count(screen, "text:Executing safely in isolated sandbox...") == 2
    })
    .unwrap();
    wait_for_request(&mut app, "two sandbox runs", |request| {
        request.contains("/v1/sandbox/run")
    });
    app.wait_until("both ended", WAIT, |screen| {
        texts_with(screen, "exit 0") == 2 && texts_with(screen, "python3") == 2
    })
    .unwrap();
    assert_eq!(
        network_requests(&mut app)
            .iter()
            .filter(|request| request.contains("/v1/sandbox/run"))
            .count(),
        2
    );
    // Clear output acts on its block: the first's output goes, the second's
    // stays.
    app.press("role:button[Clear output] >> nth=0").unwrap();
    app.wait_until("one cleared", WAIT, |screen| {
        texts_with(screen, "exit 0") == 1 && texts_with(screen, "python3") == 1
    })
    .unwrap();
}

#[test]
fn only_runnable_languages_offer_run_and_only_javascript_the_runtime() {
    let mut app = reply_to(
        "which run",
        one_reply(
            "```json
{}
```\n\n```python\nprint('py')\n```\n\n```js\nconsole.log('js')\n```",
            true,
        ),
        vec![(RUN_ROUTE, ok(&ran("py")))],
    );
    // Every block has a card; only the languages that run have Run.
    app.wait_for("text:json").unwrap();
    assert_eq!(
        count(app.screen(), "role:button[Run]"),
        2,
        "python and js run, json does not"
    );
    assert_eq!(
        count(app.screen(), "role:button[Download]"),
        2,
        "the web's: download for previewable or runnable"
    );
    // The web's Execution runtime shows before any run, for JavaScript alone.
    assert_eq!(
        count(app.screen(), "text:Browser"),
        1,
        "the choice, for js alone"
    );
    app.wait_for("text:Browser").unwrap();
    // Choosing Node Sandbox there sends the js block to the server.
    app.press("text:Browser").unwrap();
    app.wait_for("role:option[Node Sandbox]").unwrap();
    app.press("role:option[Node Sandbox]").unwrap();
    app.press("role:button[Run] >> nth=1").unwrap();
    wait_for_request(&mut app, "the js run on node", |request| {
        request.contains("/v1/sandbox/run")
    });
    let body = last_request_body(&mut app, "/v1/sandbox/run").unwrap();
    assert!(body.contains("\"language\":\"js\""), "{body}");
    assert!(body.contains("console.log('js')"), "{body}");
    app.wait_for("text:exit 0").unwrap();
    // The python block's run did not happen: one request in all.
    assert_eq!(
        network_requests(&mut app)
            .iter()
            .filter(|request| request.contains("/v1/sandbox/run"))
            .count(),
        1
    );
}

#[test]
fn a_block_offers_no_run_while_its_reply_streams() {
    let mut app = start_with(one_reply("```python\nprint('later')\n```", false), vec![]);
    app.type_text("text:How can I help you today?", "stream a block")
        .unwrap();
    app.press("role:button[Send]").unwrap();
    // The card is there with its language; Run waits for the reply's end.
    app.wait_for("text:python").unwrap();
    app.wait(Duration::from_millis(300)).unwrap();
    let screen = app.screen();
    assert!(!screen.shows("role:button[Run]"));
    assert!(shows_containing_screen(screen, "later"));
}

#[test]
fn a_browser_run_without_the_web_view_lands_its_failure_and_never_reaches_the_server() {
    // The headless harness has no web view: the worker's answer is the
    // failure the web would show too, and it lands at once, so a Stop
    // cannot be pressed before it (the stopped-run semantics — a browser
    // run's late answer lands, a server run's drops — are the store's
    // ticket rules, exercised by the server-run flows).
    let mut app = reply_to(
        "stop js",
        one_reply("```js\nconsole.log('late')\n```", true),
        vec![],
    );
    app.wait_for("role:button[Run]").unwrap();
    app.press("role:button[Run]").unwrap();
    app.wait_until("the worker's answer landed", WAIT, |screen| {
        !screen.shows("role:button[Stop]")
            && shows_containing_screen(screen, "JavaScript needs the web view")
    })
    .unwrap();
    // Nothing went to the server's sandbox for it.
    assert!(last_request_body(&mut app, "/v1/sandbox/run").is_none());
    // The web's Clear output empties the block's panel.
    app.press("role:button[Clear output]").unwrap();
    app.wait_until("cleared", WAIT, |screen| {
        !shows_containing_screen(screen, "JavaScript needs the web view")
    })
    .unwrap();
}

#[test]
fn every_previewable_block_gets_its_own_preview_card() {
    // HTML, SVG (through the document, as the web's), CSS and React: each
    // a card with Preview / Split / Code, Reload and Expand.
    let mut app = reply_to(
        "show them",
        one_reply(
            &fenced_blocks(&[
                ("html", "<p>one</p>\n<script>console.log('inline')</script>"),
                ("svg", "<svg><rect width='4' height='4'/></svg>"),
                ("css", ".a { color: red }"),
                ("tsx", "export default () => <b>x</b>;"),
            ]),
            true,
        ),
        vec![],
    );
    app.wait_for("role:button[Expand artifact view]").unwrap();
    app.wait_until("every card", WAIT, |screen| {
        count(screen, "role:button[Expand artifact view]") == 4
            && count(screen, "role:button[Preview]") == 4
            && count(screen, "role:button[Reload preview]") == 3
    })
    .unwrap();
    let screen = app.screen();
    assert_eq!(count(screen, "role:button[Expand artifact view]"), 4);
    assert_eq!(count(screen, "role:button[Preview]"), 4);
    // The pages and the stylesheet open in Preview, Reload for each.
    assert_eq!(count(screen, "role:button[Reload preview]"), 3);
    // A stylesheet waits to be asked, as the web's.
    assert!(shows_containing_screen(screen, "color: red"));
    // Reload applies to its block's card: the buttons stay one per page.
    app.press("role:button[Reload preview] >> nth=0").unwrap();
    assert_eq!(count(app.screen(), "role:button[Reload preview]"), 3);
}

#[test]
fn a_react_block_naming_a_closing_script_tag_still_renders() {
    let mut app = reply_to(
        "script tag",
        one_reply(
            "```tsx\nconst s = '</SCRIPT><b>broken</b>';\nexport default () => \
             <i>{s}</i>;\n```\n\nAnd more words.",
            true,
        ),
        vec![],
    );
    // The card renders: the page was built with the tag escaped, whatever
    // its case, and the reply goes on after it.
    app.wait_for("role:button[Expand artifact view]").unwrap();
    app.wait_until("the words after the block", WAIT, |screen| {
        shows_containing_screen(screen, "And more words")
    })
    .unwrap();
}
