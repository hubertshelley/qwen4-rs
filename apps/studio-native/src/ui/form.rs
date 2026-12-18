//! Form pieces the pages share: a field of a page's state, bound both ways,
//! one line or several.

use nsh_base::{input, theme};
use nsh_core::{element::SubmitBehavior, prelude::*};

/// A labeled one-line field of `page`'s state, bound to it both ways: what is
/// typed goes into the state, and the state's value is what the field shows.
pub fn bound_field<S: Clone + 'static>(
    page: fn() -> Signal<S>,
    label: &'static str,
    get: impl Fn(&S) -> String + Copy + 'static,
    set: impl Fn(&mut S, String) + Copy + 'static,
) -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .child(
            text(label)
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
        .child(
            input()
                .multiline(false)
                .value(move || page().with(get))
                .on_change(move |text: &str| {
                    let value = text.to_owned();
                    page().update(|state| set(state, value));
                })
                .placeholder(label)
                .label(label)
                .h_9()
                .px_3()
                .text_sm()
                .rounded(move || theme().radius)
                .border_1()
                .border_color(move || theme().input)
                .bg(move || theme().background)
                .text_color(move || theme().foreground)
                .focus(|s| s.border_color(move || theme().ring))
                .w_full(),
        )
}

/// A labeled field of several lines, `height` points tall, of `page`'s state,
/// bound to it both ways. Enter makes a new line.
pub fn bound_area<S: Clone + 'static>(
    page: fn() -> Signal<S>,
    label: &'static str,
    height: f32,
    get: impl Fn(&S) -> String + Copy + 'static,
    set: impl Fn(&mut S, String) + Copy + 'static,
) -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .child(
            text(label)
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
        .child(
            input()
                .multiline(true)
                .submit_behavior(SubmitBehavior::Newline)
                .value(move || page().with(get))
                .on_change(move |text: &str| {
                    let value = text.to_owned();
                    page().update(|state| set(state, value));
                })
                .placeholder(label)
                .label(label)
                .h(px(height))
                .p_3()
                .text_sm()
                .rounded(move || theme().radius)
                .border_1()
                .border_color(move || theme().input)
                .bg(move || theme().background)
                .text_color(move || theme().foreground)
                .focus(|s| s.border_color(move || theme().ring))
                .w_full(),
        )
}
