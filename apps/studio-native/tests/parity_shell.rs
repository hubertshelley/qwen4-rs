//! The shell's parity with the web Studio's `StudioShell`: the theme kept
//! in storage, the users' menu (the default user's delete hidden, any user
//! renamable from its row, the users read again when it opens, an action's
//! error shown in the menu until the next switch), and the work dot on the
//! Runtime item of the rail. The scaffolding is shared through
//! `tests/common`.

#![allow(clippy::unwrap_used)]

mod common;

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

/// The users the server has: its own profile, and Molly with three chats.
fn users_route() -> (&'static str, StubResponse) {
    (
        "GET http://127.0.0.1:8420/v1/users",
        ok(
            r##"{"users":[{"id":"default","name":"Default","avatarColor":"#d97757","conversationCount":0},{"id":"u-molly","name":"Molly","avatarColor":"#2d7a56","conversationCount":3}]}"##,
        ),
    )
}

/// Whether `request` is a read of the users.
fn is_users_read(request: &str) -> bool {
    request.starts_with("GET ") && request.ends_with("/v1/users")
}

/// Opens the users' menu and waits for it.
fn open_users_menu(app: &mut Headless) {
    app.press("role:button[Users]").unwrap();
    app.wait_until("the users menu", WAIT, |screen| screen.shows("Switch user"))
        .unwrap();
}

/// The color of the brand's word in the header, as the theme paints it.
fn brand_color(app: &Headless) -> nsh_core::Color {
    app.screen().span_style("text:STUDIO").unwrap().color
}

#[test]
fn the_theme_toggle_flips_the_scheme_shown() {
    let mut app = start(vec![]);
    let light = brand_color(&app);
    // One press: the other scheme's colors.
    app.press("role:button[Toggle light or dark theme]")
        .unwrap();
    app.wait_until("the dark theme", WAIT, |screen| {
        screen
            .span_style("text:STUDIO")
            .is_ok_and(|style| style.color != light)
    })
    .unwrap();
    let dark = brand_color(&app);
    // The press after: back to the first.
    app.press("role:button[Toggle light or dark theme]")
        .unwrap();
    app.wait_until("the light theme again", WAIT, |screen| {
        screen
            .span_style("text:STUDIO")
            .is_ok_and(|style| style.color == light)
    })
    .unwrap();
    assert_ne!(dark, light);
}

#[test]
fn the_default_users_delete_is_hidden_and_any_user_can_be_renamed() {
    let mut app = start_with(
        vec![],
        vec![
            users_route(),
            (
                "PATCH http://127.0.0.1:8420/v1/users/u-molly",
                ok(
                    r##"{"user":{"id":"u-molly","name":"Molly II","avatarColor":"#2d7a56","conversationCount":3}}"##,
                ),
            ),
        ],
    );
    wait_for_request(&mut app, "the users", is_users_read);
    open_users_menu(&mut app);
    app.wait_for("text:Molly").unwrap();
    // Each row names its user and its chats; only the one that can go
    // offers to delete it, and both offer to rename.
    app.wait_until("Molly's count", WAIT, |screen| {
        shows_containing_screen(screen, "3 chats · u-molly")
    })
    .unwrap();
    assert!(shows_containing(&app, "0 chats · default"));
    assert_eq!(
        app.screen()
            .count("role:button[Delete user and their chats]")
            .unwrap(),
        1
    );
    assert_eq!(
        app.screen().count("role:button[Rename Default]").unwrap(),
        1
    );
    assert_eq!(app.screen().count("role:button[Rename Molly]").unwrap(), 1);
    // Molly, not the user shown, is renamed from her row: the dialog opens
    // on her name.
    app.press("role:button[Rename Molly]").unwrap();
    app.wait_for("text:Rename user").unwrap();
    assert!(app.screen().matches("text:Molly").unwrap());
    app.type_text("label:Name", " II").unwrap();
    app.press("role:button[Save]").unwrap();
    let requests = wait_for_request(&mut app, "the rename", |request| {
        request.starts_with("PATCH ") && request.ends_with("/v1/users/u-molly")
    });
    assert!(
        !requests
            .iter()
            .any(|request| request.ends_with("/v1/users/default")),
        "the default user was not touched: {requests:?}"
    );
    let body = last_request_body(&mut app, "/v1/users/u-molly").expect("the rename went out");
    assert!(body.contains(r#""name":"Molly II""#), "{body}");
    // The users are read again after the rename.
    let requests = network_requests(&mut app);
    let rename = requests
        .iter()
        .position(|request| request.ends_with("/v1/users/u-molly"))
        .expect("the rename went out");
    assert!(
        requests[rename..]
            .iter()
            .any(|request| is_users_read(request)),
        "the users were not read again: {requests:?}"
    );
}

#[test]
fn the_users_menu_reads_the_users_again_when_it_opens() {
    let mut app = start_with(vec![], vec![users_route()]);
    // The app reads the users once as it starts.
    wait_for_request(&mut app, "the users at start", is_users_read);
    open_users_menu(&mut app);
    let requests = wait_for_request(&mut app, "the users read again", is_users_read);
    let reads = requests.iter().filter(|r| is_users_read(r)).count();
    assert!(
        reads >= 2,
        "opening the menu did not read the users: {requests:?}"
    );
}

#[test]
fn a_user_actions_error_shows_in_the_menu_until_the_next_switch() {
    let mut app = start_with(
        vec![],
        vec![
            users_route(),
            (
                "PATCH http://127.0.0.1:8420/v1/users/u-molly",
                failing(500, "the name is taken"),
            ),
        ],
    );
    wait_for_request(&mut app, "the users", is_users_read);
    open_users_menu(&mut app);
    app.wait_for("text:Molly").unwrap();
    // The rename fails: the menu says why.
    app.press("role:button[Rename Molly]").unwrap();
    app.wait_for("text:Rename user").unwrap();
    app.type_text("label:Name", " II").unwrap();
    app.press("role:button[Save]").unwrap();
    wait_for_request(&mut app, "the rename", |request| {
        request.starts_with("PATCH ") && request.ends_with("/v1/users/u-molly")
    });
    // The global banner says it too; put it away so the menu is what is read.
    app.wait_for("role:button[Dismiss]").unwrap();
    app.press("role:button[Dismiss]").unwrap();
    app.wait_until("the banner gone", WAIT, |screen| {
        !screen.matches("role:button[Dismiss]").unwrap()
    })
    .unwrap();
    open_users_menu(&mut app);
    app.wait_until("the error in the menu", WAIT, |screen| {
        shows_containing_screen(screen, "Could not rename the user")
    })
    .unwrap();
    assert!(
        shows_containing(&app, "the name is taken"),
        "the server's reason is shown"
    );
    // Switching to Molly clears it; the menu no longer says it.
    app.press("role:button[Switch to Molly]").unwrap();
    wait_for_request(&mut app, "Molly's conversations", |request| {
        request.starts_with("GET ") && request.ends_with("/v1/conversations")
    });
    open_users_menu(&mut app);
    app.wait_until("the menu without the error", WAIT, |screen| {
        !shows_containing_screen(screen, "Could not rename the user")
    })
    .unwrap();
}

#[test]
fn the_new_user_dialog_offers_the_eight_colors_and_sends_the_one_chosen() {
    let mut app = start_with(
        vec![],
        vec![
            users_route(),
            (
                "POST http://127.0.0.1:8420/v1/users",
                ok(
                    r##"{"user":{"id":"u-alice","name":"Alice","avatarColor":"#3b82f6","conversationCount":0}}"##,
                ),
            ),
        ],
    );
    wait_for_request(&mut app, "the users", is_users_read);
    open_users_menu(&mut app);
    app.press("text:New user…").unwrap();
    app.wait_for("text:New user").unwrap();
    // One swatch per color of the web Studio's palette, each named by it.
    for color in tensa_studio_native::store::AVATAR_PALETTE {
        app.wait_for(&format!("role:button[Select color {color}]"))
            .unwrap();
    }
    app.press("role:button[Select color #3b82f6]").unwrap();
    app.type_text("label:Name", "Alice").unwrap();
    app.press("role:button[Create]").unwrap();
    wait_for_request(&mut app, "the user made", |request| {
        request.starts_with("POST ") && request.ends_with("/v1/users")
    });
    let body = last_request_body_to(&mut app, "POST", "/v1/users").expect("the user was made");
    assert!(body.contains(r#""name":"Alice""#), "{body}");
    assert!(body.contains(r##""avatarColor":"#3b82f6""##), "{body}");
    // The dialog goes once the request is taken.
    app.wait_until("the dialog gone", WAIT, |screen| !screen.shows("New user"))
        .unwrap();
}
