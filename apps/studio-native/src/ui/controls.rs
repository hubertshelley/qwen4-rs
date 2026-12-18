//! The app's controls: `nsh_base` has no look, so each of its components the
//! app uses is wrapped here once, with the Studio's, so no page writes a
//! button's colors, a field's border or a menu's look itself.

use std::rc::Rc;

use nsh_base::{SelectEntry, SelectItem, button, input, menu_item, select, switch, theme};
use nsh_core::{element::Input, prelude::*};

use super::icons::{IconName, Tint, icon};

/// The main action of a row: the brand's fill, a label.
pub fn primary_button(label: &'static str, on_press: impl Fn() + 'static) -> impl IntoElement {
    button()
        .on_press(on_press)
        .px_4()
        .py_2()
        .rounded(move || theme().radius)
        .bg(move || theme().primary)
        .active(|s| s.opacity(0.6))
        .accessibility_label(label)
        .child(
            text(label)
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().primary_foreground),
        )
}

/// A secondary action: the surface's fill and a border.
pub fn secondary_button(label: &'static str, on_press: impl Fn() + 'static) -> impl IntoElement {
    button()
        .on_press(on_press)
        .px_3()
        .py_2()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || theme().border)
        .active(|s| s.opacity(0.6))
        .accessibility_label(label)
        .child(text(label).text_sm().text_color(move || theme().foreground))
}

/// A round button of one glyph on the surface, for a secondary action.
pub fn ghost_icon_button(
    name: IconName,
    label: &'static str,
    on_press: impl Fn() + 'static,
) -> impl IntoElement {
    button()
        .on_press(on_press)
        .size(px(32.0))
        .items_center()
        .justify_center()
        .rounded(px(16.0))
        .active(|s| s.bg(move || theme().accent))
        .accessibility_label(label)
        .child(
            icon()
                .name(name)
                .size(16.0)
                .tint(move || Tint::from(theme().muted_foreground)),
        )
}

/// A small square button of one glyph on the surface, for a row's secondary
/// action (a conversation's delete).
pub fn ghost_row_button(
    name: IconName,
    label: &'static str,
    on_press: impl Fn() + 'static,
) -> impl IntoElement {
    button()
        .on_press(on_press)
        .size(px(26.0))
        .items_center()
        .justify_center()
        .rounded(px(6.0))
        .active(|s| s.bg(move || theme().accent))
        .accessibility_label(label)
        .child(
            icon()
                .name(name)
                .size(14.0)
                .tint(move || Tint::from(theme().muted_foreground)),
        )
}

/// A text field with its label above it.
pub fn field(label: &'static str, value: Signal<String>) -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .child(
            text(label)
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
        .child(text_field(value).placeholder(label).label(label).w_full())
}

/// The app's text field: one line, the Studio's border and fill.
pub fn text_field(value: Signal<String>) -> Input {
    input()
        .value(move || value.get())
        .on_change(move |text: &str| value.set(text.to_owned()))
        .h_9()
        .px_3()
        .text_sm()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || theme().input)
        .bg(move || theme().card)
        .text_color(move || theme().foreground)
        .focus(|s| s.border_color(move || theme().ring))
}

/// A labeled row with a switch at its end, bound to its state both ways.
pub fn toggle_field(
    label: &'static str,
    on: impl Fn() -> bool + 'static,
    set: impl Fn(bool) + 'static,
) -> impl IntoElement {
    toggle_field_enabled(label, on, set, || true)
}

/// [`toggle_field`] that goes dim and inert while `enabled` is false (a
/// switch that only means something with another one on).
pub fn toggle_field_enabled(
    label: &'static str,
    on: impl Fn() -> bool + 'static,
    set: impl Fn(bool) + 'static,
    enabled: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    let dim = Rc::new(enabled);
    let inert = dim.clone();
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .gap_3()
        .w_full()
        .opacity(move || if dim() { 1.0_f32 } else { 0.5_f32 })
        // The words give way to the switch, wrapping as they need to.
        .child(
            text(label)
                .text_sm()
                .flex_1()
                .min_w_0()
                .text_color(move || theme().foreground),
        )
        .child(
            switch()
                .checked(on)
                .disabled(move || !inert())
                .on_change(move |next: &bool| set(*next))
                .accessibility_label(label)
                .track_style(|s| {
                    s.w(px(36.0))
                        .h(px(20.0))
                        .rounded(px(10.0))
                        .bg(move || theme().input)
                        .checked(|s| s.bg(move || theme().primary))
                })
                .thumb_style(|s| {
                    s.size(px(16.0))
                        .rounded(px(8.0))
                        .bg(move || theme().background)
                        .translate_x(px(2.0))
                        .checked(|s| s.translate_x(px(18.0)))
                }),
        )
}

/// A choice among `items` (`(value, title)`), shown in a popup over the
/// trigger that names the one chosen, else `placeholder`; `on_pick` hears the
/// value. A controlled `select`.
pub fn choice(
    current: impl Fn() -> Option<SharedString> + 'static,
    items: Vec<(SharedString, SharedString)>,
    placeholder: &'static str,
    label: &'static str,
    on_pick: impl Fn(&SharedString) + 'static,
) -> impl IntoElement {
    let items: Vec<SelectItem> = items
        .into_iter()
        .map(|(value, title)| SelectItem::new(value, title))
        .collect();
    let current = Rc::new(current);
    let shown = current.clone();
    select()
        .items(items)
        .value(move || current())
        .on_change(move |next: &Option<SharedString>| {
            if let Some(value) = next {
                on_pick(value);
            }
        })
        .accessibility_label(label)
        .offset(px(4.0))
        .popup_style(|s| {
            s.p_1()
                .rounded_lg()
                .border_1()
                .border_color(move || theme().border)
                .bg(move || theme().popover)
                .shadow_md()
        })
        .item_class("rounded-md focus:bg-accent selected:font-medium disabled:opacity-50")
        .render_item(|entry: &SelectEntry| {
            view()
                .px_2()
                .py_1p5()
                .child(text(entry.title.clone()).text_sm())
        })
        .trigger(
            view()
                .h_9()
                .px_3()
                .justify_center()
                .rounded_md()
                .border_1()
                .border_color(move || theme().input)
                .bg(move || theme().card)
                .child(
                    text(move || shown().unwrap_or_else(|| placeholder.into()))
                        .text_sm()
                        .text_color(move || theme().foreground),
                ),
        )
}

/// A choice among `items` with its label above it; as [`choice`].
pub fn choice_field(
    label: &'static str,
    current: impl Fn() -> Option<SharedString> + 'static,
    items: Vec<(SharedString, SharedString)>,
    placeholder: &'static str,
    on_pick: impl Fn(&SharedString) + 'static,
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
        .child(choice(current, items, placeholder, label, on_pick))
}

/// One row of a menu.
pub fn menu_entry(label: &'static str, on_select: impl Fn() + 'static) -> impl IntoElement {
    menu_item()
        .on_select(on_select)
        .px_3()
        .py_2()
        .rounded_md()
        .hover(|s| s.bg(move || theme().accent))
        .child(text(label).text_sm().text_color(move || theme().foreground))
}

/// A menu's heading: a row that cannot be chosen.
pub fn menu_heading(label: &'static str) -> impl IntoElement {
    view().px_3().py_1().child(
        text(label)
            .text_xs()
            .text_color(move || theme().muted_foreground),
    )
}

/// A round avatar of `color` with the first letter of `name`.
pub fn avatar(color: AdaptiveColor, name: Signal<String>) -> impl IntoElement {
    view()
        .size(px(24.0))
        .items_center()
        .justify_center()
        .rounded(px(12.0))
        .bg(move || color)
        .child(
            text(move || {
                name.with(|name| {
                    name.chars()
                        .next()
                        .map_or_else(String::new, |first| first.to_uppercase().collect())
                })
            })
            .text_xs()
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(move || theme().primary_foreground),
        )
}

/// A user's color as a tint; the brand's when it cannot be read.
#[must_use]
pub fn avatar_tint(hex: &str) -> Tint {
    match Hsla::parse_hex(hex) {
        Ok(light) => Tint { light, dark: light },
        Err(_) => Tint::from(theme().primary),
    }
}
