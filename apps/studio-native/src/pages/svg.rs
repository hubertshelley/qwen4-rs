//! The SVG page: the image and the tracing's knobs on the left, the stage
//! with its toolbar on the right, as the web Studio lays it out.

use nsh_base::{SliderValue, button, slider, text_view, theme};
use nsh_core::{element::ImageSrc, prelude::*};

use crate::{
    api::{dto::format_bytes, speech::HistoryEntry},
    store::svg::{self, Canvas, ShownStats, SvgState, SvgView},
    ui::{
        controls::{ghost_icon_button, ghost_row_button},
        form::bound_field,
        icons::{IconName, Tint, icon},
        palette,
        parts::{MONO, SERIF, pill, time_ago},
        web,
        web::{Segment, text_mono},
    },
};

/// The page.
pub fn svg_page() -> impl IntoElement {
    svg::load();
    view()
        .flex_1()
        .min_h_0()
        .flex_row()
        .on_file_drop(|event: &FileDropEvent| {
            svg::set_drag_over(false);
            if let Some(path) = event
                .uris
                .first()
                .and_then(|uri| nsh_core::access::file_url_path(uri))
            {
                svg::drop_image(path);
            }
        })
        .on_file_drag_enter(|_: &nsh_core::element::FileDragEvent| svg::set_drag_over(true))
        .on_file_drag_leave(|| svg::set_drag_over(false))
        .on_key_down(|event: &KeyEvent| {
            let modifier = event.modifiers.cmd || event.modifiers.ctrl;
            if modifier && event.key.eq_ignore_ascii_case("v") {
                svg::paste_image();
            }
        })
        .child(sidebar())
        .child(stage())
}

/// The column's head: the serif title, what it does, and the model's badge.
fn column_head() -> impl IntoElement {
    view()
        .flex_row()
        .items_start()
        .justify_between()
        .gap_2()
        .p_4()
        .child(
            view()
                .flex_col()
                .gap_0p5()
                .items_start()
                .child(
                    text("Unlimited-SVG")
                        .text_size(px(16.0))
                        .font_family(SERIF)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::text()),
                )
                .child(
                    text("Live streaming raster-to-vector tracing")
                        .text_size(px(11.0))
                        .text_color(palette::text_muted()),
                ),
        )
        .child(web::mono_badge("meta14"))
}

// --- The sidebar ---------------------------------------------------------------

fn sidebar() -> impl IntoElement {
    view()
        .w(px(300.0))
        .flex_col()
        .min_h_0()
        .flex_shrink_0()
        .bg(palette::card())
        .border_r_1()
        .border_r_color(palette::border_page())
        .child(column_head())
        .child(
            scroll().flex_1().child(
                view()
                    .w_full()
                    .flex_col()
                    .gap_3()
                    .p_4()
                    .child(drop_zone())
                    .child(quick_samples())
                    .child(parameters())
                    .child(when(
                        move || svg::svg().with(|state| state.streaming),
                        || {
                            web::big_accent_button(
                                move || {
                                    svg::svg().with(|state| {
                                        SharedString::from(stop_label(
                                            state.tokens,
                                            state.tokens_per_sec,
                                        ))
                                    })
                                },
                                "Stop the trace",
                                || IconName::Square,
                                svg::cancel,
                                || false,
                            )
                        },
                    ))
                    .child(when(
                        move || !svg::svg().with(|state| state.streaming),
                        || {
                            web::big_accent_button(
                                "Trace to Vector SVG",
                                "Trace to Vector SVG",
                                || IconName::Sparkles,
                                || {
                                    let _ = svg::vectorize();
                                },
                                // The web's is disabled until an image is picked.
                                || svg::svg().with(|state| state.source.is_none()),
                            )
                        },
                    ))
                    .child(when(
                        move || svg::svg().with(|state| state.error.is_some()),
                        || {
                            text(move || {
                                svg::svg().with(|state| state.error.clone().unwrap_or_default())
                            })
                            .text_xs()
                            .text_color(move || theme().destructive)
                        },
                    ))
                    .child(history()),
            ),
        )
}

/// `Stop (12t · 40.0 tok/s)`: the Stop button's live counts, as the web's.
fn stop_label(tokens: u64, tokens_per_sec: f64) -> String {
    format!("Stop ({tokens}t · {tokens_per_sec:.1} tok/s)")
}

/// The image to trace: dropped on the page, or picked here; its thumbnail
/// once one is picked, lit while a file is dragged over the page.
fn drop_zone() -> impl IntoElement {
    let source = move || svg::svg().with(|state| state.source.clone());
    let over = move || svg::svg().with(|state| state.drag_over);
    button()
        .on_press(svg::pick_image)
        .accessibility_label("Choose an image")
        .flex_col()
        .w_full()
        .items_center()
        .gap_1()
        .p_4()
        .rounded(move || theme().radius)
        .bg(move || {
            if over() {
                theme().primary.opacity(0.1)
            } else {
                theme().card
            }
        })
        .border_1()
        .border_dashed()
        .border_color(move || {
            if over() {
                theme().primary
            } else {
                theme().input
            }
        })
        .active(|s| s.bg(move || theme().accent))
        .child(when(
            move || source().is_some(),
            move || {
                let preview = move || source().map_or_else(String::new, |image| image.preview);
                image(move || SharedString::from(preview()))
                    .w_full()
                    .h(px(96.0))
                    .object_fit(ResizeMode::Contain)
                    .rounded(move || theme().radius)
            },
        ))
        .child(when(
            move || source().is_some(),
            move || {
                view().flex_col().items_center().gap_1().child(
                    text(move || {
                        source().map_or_else(String::new, |image| {
                            match image.width.zip(image.height) {
                                Some((width, height)) => {
                                    format!("{} · {width} × {height} px", image.name)
                                }
                                None => image.name,
                            }
                        })
                    })
                    .text_sm()
                    .number_of_lines(1)
                    .text_color(move || theme().foreground),
                )
            },
        ))
        .child(when(
            move || source().is_none(),
            move || {
                icon()
                    .name(IconName::Upload)
                    .size(20.0)
                    .tint(move || Tint::from(theme().primary))
            },
        ))
        .child(when(
            move || source().is_none(),
            move || {
                text("Drop image, click, or paste (⌘V)")
                    .text_sm()
                    .number_of_lines(1)
                    .text_color(move || theme().foreground)
            },
        ))
        .child(
            text("PNG, JPG, WebP · up to 32 MB")
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
}

/// The four samples as thumbnails: one press makes one the source.
fn quick_samples() -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .w_full()
        .child(
            text("Quick Samples")
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
        .child(
            view()
                .flex_row()
                .gap_2()
                .children(
                    svg::SAMPLES
                        .iter()
                        .enumerate()
                        .map(|(index, (label, file, _, _))| {
                            let file = *file;
                            button()
                                .on_press(move || svg::load_sample(file))
                                .accessibility_label(format!("Trace the sample {label}"))
                                .size(px(56.0))
                                .items_center()
                                .justify_center()
                                .rounded(px(8.0))
                                .overflow_hidden()
                                .bg(move || theme().muted)
                                .active(|s| s.opacity(0.7))
                                .child(dynamic(move || {
                                    let file = svg::svg().with(|state| {
                                        state.thumbs.get(index).map(|thumb| thumb.file)
                                    });
                                    match file {
                                        Some(file) => image(move || {
                                            crate::store::url(&format!(
                                                "/samples/{}",
                                                crate::api::encode_path(file)
                                            ))
                                        })
                                        .w(px(56.0))
                                        .h(px(56.0))
                                        .object_fit(ResizeMode::Cover)
                                        .into_element(),
                                        None => icon()
                                            .name(IconName::Shapes)
                                            .size(18.0)
                                            .tint(move || Tint::from(theme().muted_foreground))
                                            .into_element(),
                                    }
                                }))
                        }),
                ),
        )
}

/// The tracing's knobs, as the web Studio's card: the temperature with its
/// presets, the most tokens, the top-p and the seed, and the early stop.
fn parameters() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .w_full()
        .p_4()
        .rounded(px(16.0))
        .bg(palette::card())
        .border_1()
        .border_color(palette::border())
        .child(temperature_block())
        .child(max_tokens_block())
        .child(top_p_and_seed())
        .child(stop_checkbox())
}

/// The web Studio's checkbox: an orange tick in a square, and its words.
fn stop_checkbox() -> impl IntoElement {
    let on = move || svg::svg().with(|state| state.stop_on_svg_close);
    button()
        .on_press(move || svg::update(|state| state.stop_on_svg_close = !state.stop_on_svg_close))
        .accessibility_label("Early stop on </svg>")
        .flex_row()
        .items_center()
        .gap_2()
        .child(
            view()
                .size(px(14.0))
                .items_center()
                .justify_center()
                .rounded(px(3.0))
                .border_1()
                .border_color(move || {
                    if on() {
                        palette::accent()
                    } else {
                        palette::border()
                    }
                })
                .bg(move || {
                    if on() {
                        palette::accent()
                    } else {
                        palette::card()
                    }
                })
                .child(when(on, || {
                    icon()
                        .name(IconName::Check)
                        .size(10.0)
                        .tint(move || Tint::from(palette::segment()))
                })),
        )
        .child(
            text("Early stop on </svg>")
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette::text_body()),
        )
}

/// A knob's name with its value at the right, in mono.
fn knob_label(name: &'static str, value: impl Fn() -> String + 'static) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .child(text(name).text_sm().text_color(move || theme().foreground))
        .child(
            text(value)
                .text_sm()
                .font_family(MONO)
                .text_color(move || theme().foreground),
        )
}

/// The temperature: its slider, and the web Studio's three presets.
fn temperature_block() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(knob_label("Temperature", move || {
            format!(
                "{:.2}",
                svg::svg()
                    .with(|state| state.temperature.parse::<f32>())
                    .unwrap_or(0.0)
            )
        }))
        .child(knob_slider(
            "Temperature",
            move || {
                svg::svg()
                    .with(|state| state.temperature.parse::<f64>())
                    .unwrap_or(0.0)
            },
            0.0,
            1.0,
            0.05,
            |value| svg::update(move |state| state.temperature = format!("{value:.2}")),
        ))
        .child(
            view().flex_row().gap_1().children(
                [
                    ("Diagram (0.0)", "0.0"),
                    ("Balanced (0.2)", "0.2"),
                    ("Scene (0.6)", "0.6"),
                ]
                .into_iter()
                .map(|(label, value)| preset_chip(label, value)),
            ),
        )
}

/// One of the temperature presets: pressed, it is the temperature.
fn preset_chip(label: &'static str, value: &'static str) -> impl IntoElement {
    let on = move || svg::svg().with(|state| state.temperature == value);
    let style_on = on;
    let text_on = on;
    button()
        .on_press(move || {
            svg::update(move |state| value.clone_into(&mut state.temperature));
        })
        .accessibility_label(label)
        .flex_1()
        .items_center()
        .justify_center()
        .px_1()
        .py_1()
        .rounded(px(6.0))
        .border_1()
        .border_color(move || {
            if style_on() {
                theme().primary
            } else {
                theme().border
            }
        })
        .style_when(text_on, |style| style.bg(theme().primary.opacity(0.12)))
        .child(text(label).text_xs().text_color(move || {
            if text_on() {
                theme().primary
            } else {
                theme().muted_foreground
            }
        }))
}

/// The most tokens the trace may write.
fn max_tokens_block() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(knob_label("Max Tokens", move || {
            thousands(
                svg::svg()
                    .with(|state| state.max_tokens.parse::<u64>())
                    .unwrap_or(0),
            )
        }))
        .child(knob_slider(
            "Max tokens",
            move || {
                svg::svg()
                    .with(|state| state.max_tokens.parse::<f64>())
                    .unwrap_or(0.0)
            },
            1024.0,
            16384.0,
            1024.0,
            |value| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a token count
                let tokens = value.round() as usize;
                svg::update(move |state| state.max_tokens = tokens.to_string());
            },
        ))
}

/// The top-p, and the seed beside it (blank for a random one).
fn top_p_and_seed() -> impl IntoElement {
    view()
        .flex_row()
        .items_end()
        .gap_3()
        .child(
            view()
                .flex_1()
                .flex_col()
                .gap_2()
                .child(knob_label("Top-P", move || {
                    format!(
                        "{:.2}",
                        svg::svg()
                            .with(|state| state.top_p.parse::<f32>())
                            .unwrap_or(0.95)
                    )
                }))
                .child(knob_slider(
                    "Top-p",
                    move || {
                        svg::svg()
                            .with(|state| state.top_p.parse::<f64>())
                            .unwrap_or(0.95)
                    },
                    0.1,
                    1.0,
                    0.05,
                    |value| svg::update(move |state| state.top_p = format!("{value:.2}")),
                )),
        )
        .child(view().w(px(96.0)).child(bound_field(
            svg::svg,
            "Random",
            |state| state.seed.clone(),
            |state, value| state.seed = value,
        )))
}

/// The traces the server kept: one press shows one.
fn history() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .w_full()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text(move || {
                        format!("History ({})", svg::svg().with(|state| state.history.len()))
                    })
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(move || theme().foreground),
                )
                .child(ghost_icon_button(
                    IconName::Refresh,
                    "Refresh the history",
                    svg::refresh_history,
                )),
        )
        .child(each(
            || {
                svg::svg().with(|state| {
                    state
                        .history
                        .iter()
                        .map(|entry| entry.id.clone())
                        .collect::<Vec<_>>()
                })
            },
            Clone::clone,
            |id, _| history_row(id),
        ))
}

fn history_row(id: ReadSignal<String>) -> impl IntoElement {
    let entry = move || {
        svg::svg().with(|state| {
            state
                .history
                .iter()
                .find(|entry| entry.id == id.get())
                .cloned()
        })
    };
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .child(trace_row_button(id, entry))
        .child(when(entry().is_some(), move || {
            ghost_row_button(IconName::Trash, "Delete the trace", move || {
                svg::delete_entry(&id.get_untracked());
            })
        }))
}

/// The row's pressable part: the trace's title and size, pressed to show it.
fn trace_row_button(
    id: ReadSignal<String>,
    entry: impl Fn() -> Option<HistoryEntry> + Copy + 'static,
) -> impl IntoElement {
    let active =
        move || svg::svg().with(|state| state.active_history.as_deref() == Some(id.get().as_str()));
    button()
        .on_press(move || svg::show_history(&id.get_untracked()))
        .accessibility_label("Show the trace")
        .w_full()
        .flex_col()
        .items_start()
        .gap_0p5()
        .px_3()
        .py_2()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || {
            if active() {
                theme().primary
            } else {
                theme().border
            }
        })
        .bg(move || {
            if active() {
                theme().primary.opacity(0.1)
            } else {
                theme().card
            }
        })
        .active(|s| s.bg(move || theme().accent))
        .child(
            text(move || entry().map_or_else(String::new, |entry: HistoryEntry| entry.title))
                .text_sm()
                .number_of_lines(1)
                .text_color(move || theme().foreground),
        )
        .child(
            text(move || {
                entry().map_or_else(String::new, |entry: HistoryEntry| {
                    let tps = entry
                        .metadata
                        .get("metrics")
                        .and_then(|metrics| {
                            metrics
                                .get("decodeTps")
                                .or_else(|| metrics.get("decode_tps"))
                        })
                        .and_then(serde_json::Value::as_f64)
                        .map_or_else(String::new, |tps| format!(" · {tps:.1} tok/s"));
                    format!(
                        "{}{tps} · {}",
                        format_bytes(entry.size_bytes),
                        time_ago(entry.created_at_unix_s)
                    )
                })
            })
            .text_xs()
            .text_color(move || theme().muted_foreground),
        )
}

/// `16,384`: a count with its thousands separated.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

// --- The stage -----------------------------------------------------------------

/// The stage: the toolbar over the drawing, and the status under it.
fn stage() -> impl IntoElement {
    view()
        .flex_1()
        .flex_col()
        .min_h_0()
        .gap_2()
        .child(toolbar())
        .child(canvas())
        .child(status_bar())
}

fn toolbar() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .gap_2()
        .flex_wrap()
        .flex_shrink_0()
        .px_4()
        .py_2()
        .min_h(px(48.0))
        .border_b_1()
        .border_b_color(palette::border_page())
        .bg(palette::card().opacity(0.8))
        .child(web::segmented(
            vec![
                Segment::new("Split Compare", SvgView::SplitCompare),
                Segment::new("Vector Only", SvgView::VectorOnly),
                Segment::new("SVG Source", SvgView::Source),
            ],
            move || svg::svg().with(|state| state.view),
            |view| svg::update(move |state| state.view = view),
        ))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(web::segmented(
                    vec![
                        Segment::new("Checker", Canvas::Checker),
                        Segment::new("Light", Canvas::Light),
                        Segment::new("Dark", Canvas::Dark),
                    ],
                    move || svg::svg().with(|state| state.canvas),
                    |canvas| svg::update(move |state| state.canvas = canvas),
                ))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .rounded(px(8.0))
                        .border_1()
                        .border_color(palette::border())
                        .px_1()
                        .child(ghost_icon_button(
                            IconName::Upload,
                            "Smaller",
                            svg::zoom_out,
                        ))
                        .child(text_mono(
                            move || {
                                let zoom = svg::svg().with(|state| state.zoom);
                                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                                // a percentage of a small number
                                let percent = (zoom * 100.0).round() as u32;
                                SharedString::from(format!("{percent}%"))
                            },
                            11.0,
                            palette::text_muted,
                        ))
                        .child(ghost_icon_button(
                            IconName::Download,
                            "Larger",
                            svg::zoom_in,
                        )),
                )
                // Both work on the markup on the stage — the result's, or the
                // partial one while the trace streams — so both wait for it.
                .child(web::border_button(
                    "Copy SVG",
                    Some(IconName::Copy),
                    svg::copy,
                    || svg::svg().with(|state| svg::display_markup(state).is_none()),
                ))
                .child(web::accent_button(
                    "Export .svg",
                    Some(IconName::Download),
                    svg::save,
                    || svg::svg().with(|state| svg::display_markup(state).is_none()),
                )),
        )
}

/// The drawing on its ground: the markup on the stage as the view asks —
/// the result's, or the partial one drawn live while the trace streams —
/// the samples to start from until there is one, the text before the model
/// writes an `<svg>`.
fn canvas() -> impl IntoElement {
    let ground = move || match svg::svg().with(|state| state.canvas) {
        Canvas::Checker => theme().muted,
        Canvas::Light => theme().card,
        Canvas::Dark => theme().foreground,
    };
    view()
        .flex_1()
        .min_h_0()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || theme().border)
        .bg(ground)
        .child(scroll().flex_1().child(dynamic(move || {
            let state = svg::svg().get();
            let shown = match state.view {
                SvgView::SplitCompare => state.source.clone(),
                SvgView::VectorOnly | SvgView::Source => None,
            };
            let markup = svg::display_markup(&state);
            if state.view == SvgView::Source {
                let text = markup.unwrap_or_else(|| state.text.clone());
                if !text.is_empty() {
                    return source_view(text).into_element();
                }
            } else if let Some(markup) = markup {
                if state.view == SvgView::SplitCompare
                    && let Some(image) = shown
                {
                    return compare_view(&markup, &image, state.zoom).into_element();
                }
                return drawing_view(&markup, state.zoom).into_element();
            }
            if state.streaming {
                return streaming_view(state.text).into_element();
            }
            hero().into_element()
        })))
}

/// The image beside the drawing.
fn compare_view(
    markup: &str,
    source: &crate::store::svg::SourceImage,
    zoom: f32,
) -> impl IntoElement {
    view()
        .w_full()
        .flex_row()
        .gap_4()
        .items_start()
        .justify_center()
        .p_4()
        .child(
            view()
                .flex_col()
                .gap_1()
                .items_center()
                .child(
                    text("Image")
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                )
                .child(
                    image(source.preview.clone())
                        .w_full()
                        .max_w(px(360.0))
                        .h(px(360.0 * zoom))
                        .object_fit(ResizeMode::Contain)
                        .rounded(move || theme().radius)
                        .bg(move || theme().muted),
                ),
        )
        .child(
            view()
                .flex_col()
                .gap_1()
                .items_center()
                .child(
                    text("SVG")
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                )
                .child(drawing_view(markup, zoom)),
        )
}

/// The markup as selectable text.
fn source_view(markup: String) -> impl IntoElement {
    view().w_full().p_4().child(
        text_view()
            .markdown(move || Some(SharedString::from(markup.clone())))
            .selectable(true)
            .gap_1()
            .text_xs()
            .text_color(move || theme().muted_foreground)
            .w_full(),
    )
}

/// The drawing, centered.
fn drawing_view(markup: &str, zoom: f32) -> impl IntoElement {
    view()
        .test_id("svg-drawing")
        .w_full()
        .items_center()
        .justify_center()
        .p_4()
        .child(
            svg(ImageSrc::svg_markup(markup))
                .w(px(720.0 * zoom))
                .h(px(480.0 * zoom)),
        )
}

/// The markup as it arrives.
fn streaming_view(written: String) -> impl IntoElement {
    view().w_full().p_4().child(
        text(written)
            .text_xs()
            .font_family(MONO)
            .text_color(move || theme().muted_foreground),
    )
}

/// Before anything is traced: what the page does, and the samples to try.
fn hero() -> impl IntoElement {
    view()
        .w_full()
        .flex_col()
        .items_center()
        .gap_2()
        .py(px(56.0))
        .child(
            view()
                .size(px(48.0))
                .items_center()
                .justify_center()
                .rounded(px(12.0))
                .bg(move || theme().primary.opacity(0.12))
                .child(
                    icon()
                        .name(IconName::Shapes)
                        .size(22.0)
                        .tint(move || Tint::from(theme().primary)),
                ),
        )
        .child(
            text("Turn Any Image into Clean, Editable SVG")
                .text_size(px(22.0))
                .font_family(SERIF)
                .text_color(move || theme().foreground),
        )
        .child(
            text(
                "Drop an image, paste from clipboard (⌘V), or pick a built-in sample below to \
                 watch vector paths draw live with interactive Split Compare.",
            )
            .text_sm()
            .text_center()
            .text_color(move || theme().muted_foreground),
        )
        .child(
            view().flex_row().gap_4().pt(px(12.0)).children(
                svg::SAMPLES
                    .iter()
                    .enumerate()
                    .map(|(index, (label, file, kind, _))| sample_card(index, label, file, kind)),
            ),
        )
        .child(
            text("Tip: Choose Diagram (0.0) for charts, Scene (0.6) for photos")
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
}

/// What the trace is doing, under the stage, with what it wrote and what it
/// took, and the markup's elements and most common tags at the right.
fn status_bar() -> impl IntoElement {
    view()
        .flex_1()
        .flex_row()
        .items_center()
        .justify_between()
        .gap_2()
        .px_2()
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(view().size(px(7.0)).rounded(px(3.5)).bg(move || {
                    if svg::svg().with(|state| state.streaming) {
                        theme().primary
                    } else {
                        theme().muted_foreground
                    }
                }))
                .child(
                    text(move || svg::svg().with(|state| state.phase.clone()))
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(move || theme().foreground),
                )
                .child(
                    text(move || {
                        let state = svg::svg().get();
                        let metrics = state.result.as_ref().and_then(|result| result.metrics);
                        let mut parts = Vec::new();
                        if let Some((width, height)) = state
                            .result
                            .as_ref()
                            .and_then(|result| result.width.zip(result.height))
                        {
                            parts.push(format!("{width} × {height} px"));
                        }
                        // What the server counted once it is done, else what
                        // the stream reports as it goes.
                        let tokens = metrics
                            .and_then(|metrics| metrics.output_tokens)
                            .unwrap_or(state.tokens);
                        let tps = metrics
                            .and_then(|metrics| metrics.decode_tps)
                            .unwrap_or(state.tokens_per_sec);
                        if tokens > 0 {
                            parts.push(format!("{} tok", thousands(tokens)));
                        }
                        if tps > 0.0 {
                            parts.push(format!("{tps:.1} tok/s"));
                        }
                        if let Some(total) = metrics.and_then(|metrics| metrics.total_ms)
                            && total > 0.0
                        {
                            parts.push(format!("total {:.2}s", total / 1000.0));
                        }
                        if let Some(vision) = &state.vision {
                            parts.push(format!(
                                "{:.0} ms preprocess · {:.0} ms vision · {:.0} ms prefill",
                                vision.preprocess_ms, vision.vision_ms, vision.prefill_ms
                            ));
                        }
                        parts.join(" · ")
                    })
                    .text_xs()
                    .font_family(MONO)
                    .text_color(move || theme().muted_foreground),
                )
                .child(when(
                    move || svg::svg().with(|state| state.copied),
                    || pill("copied", || crate::ui::parts::Tone::Accent),
                )),
        )
        .child(when(
            move || svg::svg().with(|state| shown_stats(state).is_some()),
            move || {
                let stats = svg::svg().with(shown_stats);
                let Some(stats) = stats else {
                    return view().into_element();
                };
                let bytes = f64::from(u32::try_from(stats.svg_bytes).unwrap_or(u32::MAX)) / 1024.0;
                let head = format!("{bytes:.1} KB · {} els", stats.element_count);
                view()
                    .flex_row()
                    .flex_wrap()
                    .items_center()
                    .gap_1()
                    .child(stat_chip(head, true))
                    .children(
                        stats
                            .tags
                            .into_iter()
                            .map(|(tag, count)| stat_chip(format!("<{tag}>×{count}"), false)),
                    )
                    .into_element()
            },
        ))
}

/// What the footer shows of the markup on the stage: what the server
/// counted when it did, else what the markup says.
fn shown_stats(state: &SvgState) -> Option<ShownStats> {
    let markup = svg::display_markup(state)?;
    svg::resolve_stats(state, &markup).or_else(|| Some(svg::client_svg_stats(&markup)))
}

/// A stat chip: `12.3 KB · 40 els` filled, `<path>×12` outlined.
fn stat_chip(content: String, filled: bool) -> impl IntoElement {
    view()
        .px_2()
        .py_0p5()
        .rounded(px(6.0))
        .bg(move || if filled { theme().muted } else { theme().card })
        .border_1()
        .border_color(move || {
            if filled {
                theme().muted
            } else {
                theme().border
            }
        })
        .child(
            text(content)
                .text_size(px(10.0))
                .font_family(MONO)
                .text_color(move || {
                    if filled {
                        theme().foreground
                    } else {
                        theme().muted_foreground
                    }
                }),
        )
}

/// A sample as the web Studio's empty stage offers it: the picture, its
/// name and its kind; pressed, it is the source.
fn sample_card(
    index: usize,
    label: &'static str,
    file: &'static str,
    kind: &'static str,
) -> impl IntoElement {
    button()
        .on_press(move || svg::load_sample(file))
        .accessibility_label(format!("Trace the sample {label}"))
        .flex_col()
        .gap_1()
        .items_start()
        .p_2()
        .w(px(168.0))
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || theme().border)
        .bg(move || theme().card)
        .active(|s| s.opacity(0.8))
        .child(dynamic(move || {
            let file = svg::svg().with(|state| state.thumbs.get(index).map(|thumb| thumb.file));
            match file {
                Some(file) => image(move || {
                    crate::store::url(&format!("/samples/{}", crate::api::encode_path(file)))
                })
                .w(px(152.0))
                .h(px(112.0))
                .object_fit(ResizeMode::Cover)
                .rounded(px(6.0))
                .into_element(),
                None => view()
                    .w(px(152.0))
                    .h(px(112.0))
                    .items_center()
                    .justify_center()
                    .rounded(px(6.0))
                    .bg(move || theme().muted)
                    .child(
                        icon()
                            .name(IconName::Shapes)
                            .size(20.0)
                            .tint(move || Tint::from(theme().muted_foreground)),
                    )
                    .into_element(),
            }
        }))
        .child(
            text(label)
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().foreground),
        )
        .child(
            text(kind)
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
}

/// A knob's slider: the web Studio's track with the brand's thumb, taking
/// the row's width.
fn knob_slider(
    label: &'static str,
    value: impl Fn() -> f64 + 'static,
    min: f64,
    max: f64,
    step: f64,
    set: impl Fn(f64) + 'static,
) -> impl IntoElement {
    slider()
        .accessibility_label(label)
        .w_full()
        .h(px(22.0))
        .value(move || Some(SliderValue::Single(value())))
        .min(min)
        .max(max)
        .step(step)
        .track_style(|style| style.w_full().h(px(22.0)).justify_center())
        .indicator_style(|style| style.h(px(4.0)).rounded(px(2.0)).bg(theme().input))
        .range_style(|style| style.h(px(4.0)).rounded(px(2.0)).bg(theme().primary))
        .thumb_style(|style| {
            style
                .size(px(14.0))
                .rounded(px(7.0))
                .bg(theme().card)
                .border_1()
                .border_color(theme().primary)
        })
        .on_change(move |next: &SliderValue| {
            if let SliderValue::Single(next) = next {
                set(*next);
            }
        })
}
