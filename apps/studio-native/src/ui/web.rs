//! The web Studio's own pieces, drawn as it draws them: its 12px text, its
//! white cards on the cream page, its boxes within them, its segmented
//! switches and chips, its small buttons. A page that mirrors the web uses
//! these instead of the app's older controls.

use std::rc::Rc;

use nsh_base::{SelectEntry, SelectItem, button, input, select};
use nsh_core::{element::SubmitBehavior, prelude::*};

use super::{
    icons::{IconName, Tint, icon},
    palette,
    parts::MONO,
};

/// A white card with its border, 16 of padding.
pub fn card() -> View {
    view()
        .rounded(px(16.0))
        .border_1()
        .border_color(palette::border)
        .bg(palette::card)
        .p_4()
}

/// A box inside a card: the page's cream behind a softer border.
pub fn inner_box() -> View {
    view()
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border_soft)
        .bg(palette::inner)
}

/// The track a segmented switch or a chip row sits on.
pub fn track_box() -> View {
    view()
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border)
        .bg(palette::track)
        .p_0p5()
}

/// A figure, an id, a command: the monospace face at `size` points.
pub fn text_mono(
    content: impl IntoReactive<SharedString>,
    size: f32,
    tone: impl Fn() -> AdaptiveColor + 'static,
) -> Text {
    text(content)
        .text_size(px(size))
        .font_family(MONO)
        .text_color(tone)
}

/// What the dot before a card's title says about the card's subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dot {
    /// Nothing running, nothing finished.
    Idle,
    /// Working now.
    Running,
    /// Finished well.
    Done,
}

impl Dot {
    fn color(self) -> AdaptiveColor {
        match self {
            Self::Idle => palette::idle_dot(),
            Self::Running => palette::accent(),
            Self::Done => palette::ok(),
        }
    }
}

/// A card's title: a dot saying how its subject is, then its name.
pub fn card_title(
    label: impl IntoReactive<SharedString> + 'static,
    dot: impl Fn() -> Dot + 'static,
) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(dot_view(dot))
        .child(
            text(label)
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette::text),
        )
}

/// A dot of 8 points, in the color of `state`.
pub fn dot_view(state: impl Fn() -> Dot + 'static) -> impl IntoElement {
    view()
        .size(px(8.0))
        .rounded(px(4.0))
        .bg(move || state().color())
}

/// One segment of a segmented switch.
#[derive(Clone)]
pub struct Segment<T> {
    /// What it says.
    pub label: &'static str,
    /// Its glyph, if any.
    pub icon: Option<IconName>,
    /// What choosing it means.
    pub value: T,
    /// What follows its label (a count).
    pub suffix: Option<Rc<dyn Fn() -> String>>,
}

impl<T> Segment<T> {
    /// A segment of a label and a value.
    pub fn new(label: &'static str, value: T) -> Self {
        Self {
            label,
            icon: None,
            value,
            suffix: None,
        }
    }

    /// The segment with a glyph before its label.
    pub fn icon(mut self, icon: IconName) -> Self {
        self.icon = Some(icon);
        self
    }

    /// The segment with `suffix` after its label.
    pub fn suffix(mut self, suffix: impl Fn() -> String + 'static) -> Self {
        self.suffix = Some(Rc::new(suffix));
        self
    }
}

/// The web Studio's segmented switch: a tan track with the chosen segment
/// lifted out of it in white.
pub fn segmented<T: Copy + PartialEq + 'static>(
    segments: Vec<Segment<T>>,
    chosen: impl Fn() -> T + 'static,
    pick: impl Fn(T) + 'static,
) -> impl IntoElement {
    let chosen = Rc::new(chosen);
    let pick = Rc::new(pick);
    let mut row = track_box().flex_row().items_center().gap_1();
    for segment in segments {
        let value = segment.value;
        let style_chosen = chosen.clone();
        let glyph_chosen = chosen.clone();
        let text_chosen = chosen.clone();
        let suffix_chosen = chosen.clone();
        let pick = pick.clone();
        let glyph = segment.icon;
        let suffix = segment.suffix;
        row = row.child(
            button()
                .on_press(move || pick(value))
                .accessibility_label(segment.label)
                .flex_row()
                .items_center()
                .gap_1p5()
                .rounded(px(8.0))
                .px_3()
                .py_1()
                .style_when(
                    move || style_chosen() == value,
                    |s| s.bg(palette::segment()),
                )
                .children(glyph.map(|name| {
                    icon().name(name).size(14.0).tint(move || {
                        Tint::from(if glyph_chosen() == value {
                            palette::text()
                        } else {
                            palette::text_muted()
                        })
                    })
                }))
                .child(
                    text(segment.label)
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(move || {
                            if text_chosen() == value {
                                palette::text()
                            } else {
                                palette::text_muted()
                            }
                        }),
                )
                .children(suffix.map(|suffix| {
                    text(move || SharedString::from(suffix()))
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(move || {
                            if suffix_chosen() == value {
                                palette::text()
                            } else {
                                palette::text_muted()
                            }
                        })
                })),
        );
    }
    row
}

/// The web Studio's chip: a pill that is the brand's fill when chosen, a
/// bordered white pill otherwise.
pub fn chip(
    label: &'static str,
    on: impl Fn() -> bool + 'static,
    press: impl Fn() + 'static,
) -> impl IntoElement {
    pill_button(label, 11.0, false, on, press)
}

/// A mono chip (`30s`, `1m`): as [`chip`], in the monospace face.
pub fn mono_chip(
    label: &'static str,
    on: impl Fn() -> bool + 'static,
    press: impl Fn() + 'static,
) -> impl IntoElement {
    pill_button(label, 10.0, true, on, press)
}

/// A chip: `size` points, mono or not, the brand's fill when chosen.
fn pill_button(
    label: &'static str,
    size: f32,
    mono: bool,
    on: impl Fn() -> bool + 'static,
    press: impl Fn() + 'static,
) -> impl IntoElement {
    let on = Rc::new(on);
    let border_on = on.clone();
    let fill_on = on.clone();
    let off_on = on.clone();
    let text_on = on;
    button()
        .on_press(press)
        .accessibility_label(label)
        .rounded(px(999.0))
        .px_2p5()
        .py_0p5()
        .border_1()
        .border_color(move || {
            if border_on() {
                palette::accent()
            } else {
                palette::border()
            }
        })
        .style_when(move || fill_on(), |s| s.bg(palette::accent()))
        .style_when(move || !off_on(), |s| s.bg(palette::card()))
        .child(
            text(label)
                .text_size(px(size))
                .font_weight(FontWeight::MEDIUM)
                .when(mono, |text| text.font_family(MONO))
                .text_color(move || {
                    if text_on() {
                        palette::segment()
                    } else {
                        palette::text_muted()
                    }
                }),
        )
}

/// A bordered badge in the monospace face (`-16 LUFS · 24-bit · …`).
pub fn mono_badge(content: impl IntoReactive<SharedString> + 'static) -> impl IntoElement {
    view()
        .rounded(px(999.0))
        .border_1()
        .border_color(palette::border)
        .bg(palette::inner)
        .px_2p5()
        .py_0p5()
        .child(text_mono(content, 10.0, palette::text_muted))
}

/// A pill of a figure (`100 BPM`, `D major`): `fill` behind it.
pub fn figure(
    content: impl IntoReactive<SharedString> + 'static,
    fill: AdaptiveColor,
    tone: AdaptiveColor,
) -> impl IntoElement {
    view()
        .rounded(px(4.0))
        .bg(fill)
        .px_2()
        .py_0p5()
        .child(text_mono(content, 11.0, move || tone))
}

/// The brand's button at the web's size: 32 tall, 12 points.
pub fn accent_button(
    label: &'static str,
    glyph: Option<IconName>,
    on_press: impl Fn() + 'static,
    disabled: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    button()
        .on_press(on_press)
        .disabled(disabled)
        .accessibility_label(label)
        .h(px(32.0))
        .flex_row()
        .items_center()
        .gap_1p5()
        .rounded(px(8.0))
        .px_3()
        .bg(palette::accent)
        .active(|s| s.bg(palette::accent_deep()))
        .disabled_style(|s| s.opacity(0.45))
        .children(glyph.map(|name| {
            icon()
                .name(name)
                .size(14.0)
                .tint(move || Tint::from(palette::segment()))
        }))
        .child(
            text(label)
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette::segment),
        )
}

/// The page's one action, full width: 14 points, 10 of padding.
pub fn big_accent_button(
    label: impl IntoReactive<SharedString> + 'static,
    accessibility: &'static str,
    glyph: impl Fn() -> IconName + 'static,
    on_press: impl Fn() + 'static,
    disabled: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    button()
        .on_press(on_press)
        .disabled(disabled)
        .accessibility_label(accessibility)
        .w_full()
        .h(px(40.0))
        .flex_row()
        .items_center()
        .justify_center()
        .gap_2()
        .rounded(px(12.0))
        .bg(palette::accent)
        .active(|s| s.bg(palette::accent_deep()))
        .disabled_style(|s| s.opacity(0.45))
        .child(
            icon()
                .name(glyph)
                .size(16.0)
                .tint(move || Tint::from(palette::segment())),
        )
        .child(
            text(label)
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette::segment),
        )
}

/// A bordered button at the web's size.
pub fn border_button(
    label: &'static str,
    glyph: Option<IconName>,
    on_press: impl Fn() + 'static,
    disabled: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    button()
        .on_press(on_press)
        .disabled(disabled)
        .accessibility_label(label)
        .h(px(32.0))
        .flex_row()
        .items_center()
        .gap_1()
        .rounded(px(8.0))
        .border_1()
        .border_color(palette::border)
        .px_2p5()
        .active(|s| s.bg(palette::track()))
        .disabled_style(|s| s.opacity(0.45))
        .children(glyph.map(|name| {
            icon()
                .name(name)
                .size(14.0)
                .tint(move || Tint::from(palette::text_body()))
        }))
        .child(
            text(label)
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette::text),
        )
}

/// A button in the brand's tint with its deeper text, for an action next to
/// the brand's fill (Pin, Unload All Idle); in the danger tint with `danger`.
/// It cannot be pressed while `disabled` says so, and looks it.
pub fn tint_button(
    label: &'static str,
    glyph: Option<IconName>,
    danger: bool,
    disabled: impl Fn() -> bool + 'static,
    on_press: impl Fn() + 'static,
) -> impl IntoElement {
    let (fill, tone) = if danger {
        (palette::danger().opacity(0.1), palette::danger())
    } else {
        (palette::accent().opacity(0.1), palette::accent_deep())
    };
    let border = if danger {
        palette::danger().opacity(0.35)
    } else {
        palette::accent().opacity(0.5)
    };
    button()
        .on_press(on_press)
        .disabled(disabled)
        .accessibility_label(label)
        .h(px(32.0))
        .flex_row()
        .items_center()
        .gap_1p5()
        .rounded(px(8.0))
        .border_1()
        .border_color(border)
        .bg(fill)
        .active(|s| s.opacity(0.75))
        .disabled_style(|s| s.opacity(0.45))
        .children(glyph.map(|name| icon().name(name).size(14.0).tint(move || Tint::from(tone))))
        .child(
            text(label)
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(tone),
        )
}

/// A bar as wide as it is laid out, `height` tall, showing `fraction` of a
/// whole in the brand's color over the track's tan (memory against budget).
pub fn fraction_bar(height: f32, fraction: impl Fn() -> f32 + 'static) -> impl IntoElement {
    let width = signal(0.0_f32);
    view()
        .w_full()
        .h(px(height))
        .rounded(px(height / 2.0))
        .overflow_hidden()
        .bg(palette::border_soft())
        .on_layout(move |b: &Bounds<Points>| width.set(b.size.width.0))
        .child(
            view()
                .h_full()
                .rounded(px(height / 2.0))
                .bg(palette::accent())
                .w(move || px(width.get() * fraction().clamp(0.0, 1.0))),
        )
}

/// A round button of one glyph with no border, as the web Studio's ghost
/// icon buttons beside a player (Restart); dimmed while `disabled`.
pub fn icon_ghost(
    name: IconName,
    label: &'static str,
    on_press: impl Fn() + 'static,
    disabled: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    button()
        .on_press(on_press)
        .disabled(disabled)
        .accessibility_label(label)
        .size(px(32.0))
        .items_center()
        .justify_center()
        .rounded(px(16.0))
        .active(|s| s.bg(palette::track()))
        .disabled_style(|s| s.opacity(0.45))
        .child(
            icon()
                .name(name)
                .size(14.0)
                .tint(move || Tint::from(palette::text_body())),
        )
}

/// A square of one glyph, 32 on a side, bordered.
pub fn icon_square(
    name: IconName,
    label: &'static str,
    on_press: impl Fn() + 'static,
    disabled: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    button()
        .on_press(on_press)
        .disabled(disabled)
        .accessibility_label(label)
        .size(px(32.0))
        .items_center()
        .justify_center()
        .rounded(px(8.0))
        .border_1()
        .border_color(palette::border)
        .active(|s| s.bg(palette::track()))
        .disabled_style(|s| s.opacity(0.45))
        .child(
            icon()
                .name(name)
                .size(14.0)
                .tint(move || Tint::from(palette::text_body())),
        )
}

/// A field of several lines at the web's size, bound both ways to `page`.
#[allow(clippy::too_many_arguments)] // the web's textarea has as many knobs
pub fn small_area<S: Clone + 'static>(
    page: fn() -> Signal<S>,
    placeholder: &'static str,
    height: f32,
    mono: bool,
    get: impl Fn(&S) -> String + Copy + 'static,
    set: impl Fn(&mut S, String) + Copy + 'static,
) -> nsh_core::element::Input {
    input()
        .multiline(true)
        .submit_behavior(SubmitBehavior::Newline)
        .value(move || page().with(get))
        .on_change(move |text: &str| {
            let value = text.to_owned();
            page().update(|state| set(state, value));
        })
        .placeholder(placeholder)
        .label(placeholder)
        .h(px(height))
        .p_2p5()
        .text_xs()
        .when(mono, |input| input.font_family(MONO))
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border)
        .bg(palette::inner)
        .text_color(palette::text)
        .focus(|s| s.border_color(palette::accent))
        .w_full()
}

/// A one-line field of a page's state at the web's size, bound both ways.
pub fn small_field<S: Clone + 'static>(
    page: fn() -> Signal<S>,
    placeholder: &'static str,
    mono: bool,
    get: impl Fn(&S) -> String + Copy + 'static,
    set: impl Fn(&mut S, String) + Copy + 'static,
) -> impl IntoElement {
    input()
        .multiline(false)
        .value(move || page().with(get))
        .on_change(move |text: &str| {
            let value = text.to_owned();
            page().update(|state| set(state, value));
        })
        .placeholder(placeholder)
        .label(placeholder)
        .h(px(32.0))
        .px_2p5()
        .text_xs()
        .when(mono, |input| input.font_family(MONO))
        .rounded(px(8.0))
        .border_1()
        .border_color(palette::border)
        .bg(palette::inner)
        .text_color(palette::text)
        .focus(|s| s.border_color(palette::accent))
        .w_full()
}

/// A choice at the web's size: a trigger naming the one chosen.
pub fn small_choice(
    current: impl Fn() -> Option<SharedString> + 'static,
    items: Vec<(SharedString, SharedString)>,
    placeholder: &'static str,
    label: &'static str,
    on_pick: impl Fn(&SharedString) + 'static,
) -> impl IntoElement {
    let titles: Vec<(SharedString, SharedString)> = items
        .iter()
        .map(|(value, title)| (value.clone(), title.clone()))
        .collect();
    let items: Vec<SelectItem> = items
        .into_iter()
        .map(|(value, title)| SelectItem::new(value, title))
        .collect();
    let current = Rc::new(current);
    let shown = current.clone();
    // The chosen one's title, as the web's select shows it.
    let titles = Rc::new(titles);
    let title_of = move || {
        shown().map(|value| {
            titles
                .iter()
                .find(|(candidate, _)| *candidate == value)
                .map_or(value, |(_, title)| title.clone())
        })
    };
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
                .rounded(px(8.0))
                .border_1()
                .border_color(palette::border)
                .bg(palette::card)
        })
        .render_item(|entry: &SelectEntry| {
            view().px_2().py_1().child(
                text(entry.title.clone())
                    .text_xs()
                    .text_color(palette::text),
            )
        })
        .trigger(
            view()
                .h(px(32.0))
                .px_2p5()
                .justify_center()
                .rounded(px(8.0))
                .border_1()
                .border_color(palette::border)
                .bg(palette::inner)
                .child(
                    text(move || title_of().unwrap_or_else(|| placeholder.into()))
                        .text_xs()
                        .text_color(palette::text),
                ),
        )
}

/// A label over a field: 11 points, muted.
pub fn field_label(label: &'static str) -> impl IntoElement {
    text(label)
        .text_size(px(11.0))
        .text_color(palette::text_muted)
}

/// A copy button as the web draws it: a glyph and a word, 10 points.
pub fn copy_button(
    copied: impl Fn() -> bool + 'static,
    press: impl Fn() + 'static,
) -> impl IntoElement {
    let copied = Rc::new(copied);
    let glyph_copied = copied.clone();
    let tint_copied = copied.clone();
    let word_copied = copied;
    button()
        .on_press(press)
        .accessibility_label("Copy")
        .flex_row()
        .items_center()
        .gap_1()
        .child(
            icon()
                .name(move || {
                    if glyph_copied() {
                        IconName::Check
                    } else {
                        IconName::Copy
                    }
                })
                .size(12.0)
                .tint(move || {
                    Tint::from(if tint_copied() {
                        palette::ok()
                    } else {
                        palette::text_subtle()
                    })
                }),
        )
        .child(
            text(move || SharedString::from(if word_copied() { "Copied" } else { "Copy" }))
                .text_size(px(10.0))
                .text_color(palette::text_subtle),
        )
}
