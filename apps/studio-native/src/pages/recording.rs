//! The recording studio: datasets of clips to say, recorded here with the
//! microphone, exported for training the voice (`LoRA`).

use std::rc::Rc;

use nsh_base::{button, theme};
use nsh_core::{keymap::When, prelude::*};

use crate::{
    store::recording::{self, STYLE_FILTERS, STYLES, StatusFilter},
    ui::{
        controls::{choice_field, ghost_row_button, primary_button, secondary_button},
        form::{bound_area, bound_field},
        icons::{IconName, Tint, icon},
        palette,
        parts::meter,
        web::{self, chip, text_mono},
    },
};

/// The studio: the datasets on the left, the one open with its clips on the
/// right.
pub fn recording_studio() -> impl IntoElement {
    // The web Studio's booth shortcuts, while this page is open: Space
    // records and stops, the arrows move, R replays.
    on_key_with(
        "space",
        KeyOptions {
            when: When::NotEditing,
            ..Default::default()
        },
        |_| booth_toggle_recording(),
    );
    on_key_with(
        "left",
        KeyOptions {
            when: When::NotEditing,
            ..Default::default()
        },
        |_| recording::navigate_clip(-1),
    );
    on_key_with(
        "right",
        KeyOptions {
            when: When::NotEditing,
            ..Default::default()
        },
        |_| recording::navigate_clip(1),
    );
    on_key_with(
        "r",
        KeyOptions {
            when: When::NotEditing,
            ..Default::default()
        },
        |_| recording::replay_clip(),
    );
    recording::load();
    view()
        .flex_1()
        .flex_row()
        .min_h_0()
        .gap_4()
        .child(datasets())
        .child(clips())
}

fn datasets() -> impl IntoElement {
    view()
        .w(px(300.0))
        .flex_col()
        .gap_2()
        .min_h_0()
        .child(
            text("Datasets")
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().foreground),
        )
        .child(
            scroll()
                .flex_1()
                .child(view().flex_col().gap_1().child(each(
                    || {
                        recording::recording().with(|state| {
                            state
                                .datasets
                                .iter()
                                .map(|dataset| dataset.name.clone())
                                .collect::<Vec<_>>()
                        })
                    },
                    Clone::clone,
                    |name, _| dataset_row(name),
                ))),
        )
        .child(
            view()
                .flex_col()
                .gap_2()
                .child(
                    view()
                        .flex_row()
                        .items_end()
                        .gap_2()
                        .child(view().flex_1().child(bound_field(
                            recording::recording,
                            "New dataset",
                            |state| state.new_name.clone(),
                            |state, value| state.new_name = value,
                        )))
                        .child(web::border_button(
                            "Create",
                            None,
                            || {
                                let _ = recording::create();
                            },
                            || !recording::can_create(),
                        )),
                )
                // The web's checkbox: whether the 70 curated prompts are seeded.
                .child(check_row(
                    "Pre-fill 70 curated bilingual prompts (Natural / Podcast / Energetic / Calm)",
                    move || recording::recording().with(|state| state.new_seed),
                    move |on| recording::update(move |state| state.new_seed = on),
                )),
        )
}

fn dataset_row(name: ReadSignal<String>) -> impl IntoElement {
    let summary = move || {
        recording::recording().with(|state| {
            state
                .datasets
                .iter()
                .find(|dataset| dataset.name == name.get())
                .cloned()
        })
    };
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .child(
            button()
                .on_press(move || recording::open(&name.get_untracked()))
                .accessibility_label(move || SharedString::from(name.get()))
                .flex_col()
                .items_start()
                .flex_1()
                .px_2()
                .py_1p5()
                .rounded(move || theme().radius)
                .active(|s| s.bg(move || theme().accent))
                .style_when(
                    move || {
                        recording::recording()
                            .with(|state| state.active_name() == Some(name.get().as_str()))
                    },
                    |style| style.bg(theme().accent),
                )
                .child(
                    text(move || name.get())
                        .text_sm()
                        .number_of_lines(1)
                        .text_color(move || theme().foreground),
                )
                .child(
                    text(move || {
                        summary().map_or_else(String::new, |dataset| {
                            format!(
                                "{} / {} recorded · {:.0} s",
                                dataset.recorded_clips,
                                dataset.total_clips,
                                dataset.recorded_duration_secs
                            )
                        })
                    })
                    .text_xs()
                    .text_color(move || theme().muted_foreground),
                ),
        )
        .child(ghost_row_button(
            IconName::Trash,
            "Delete the dataset",
            move || {
                recording::delete_dataset(&name.get_untracked());
            },
        ))
}

fn clips() -> impl IntoElement {
    view()
        .flex_1()
        .flex_col()
        .gap_3()
        .min_h_0()
        .child(dynamic(move || {
            let Some(dataset) = recording::recording().with(|state| state.active.clone()) else {
                return text("Pick a dataset on the left, or make one.")
                    .text_sm()
                    .text_color(move || theme().muted_foreground)
                    .into_element();
            };
            view()
                .flex_col()
                .gap_3()
                .min_h_0()
                .flex_1()
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(
                            text(dataset.name.clone())
                                .text_lg()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(move || theme().foreground),
                        )
                        .child(secondary_button("Export for training", recording::export)),
                )
                .child(export_note())
                .child(when(
                    move || recording::recording().with(|state| state.recording),
                    recording_meter,
                ))
                .child(
                    view()
                        .flex_row()
                        .items_start()
                        .gap_4()
                        .flex_1()
                        .min_h_0()
                        .child(
                            view()
                                .flex_col()
                                .gap_2()
                                .min_h_0()
                                .flex_1()
                                .min_w_0()
                                .child(clip_filters())
                                .child(scroll().flex_1().min_w_0().child(
                                    view().flex_col().gap_1().child(each(
                                        move || {
                                            recording::recording().with(|state| {
                                                state
                                                    .filtered_clips()
                                                    .into_iter()
                                                    .map(|clip| clip.id.clone())
                                                    .collect::<Vec<_>>()
                                            })
                                        },
                                        Clone::clone,
                                        |id, _| clip_row(id),
                                    )),
                                )),
                        )
                        .child(booth()),
                )
                .child(add_clip_row())
                .into_element()
        }))
        .child(when(
            move || recording::recording().with(|state| state.error.is_some()),
            || {
                text(move || {
                    recording::recording().with(|state| state.error.clone().unwrap_or_default())
                })
                .text_xs()
                .text_color(move || theme().destructive)
            },
        ))
}

/// The web Studio's teleprompter booth, at the list's right: the clip shown
/// with its delivery's tip, the record button, the saved take with its
/// quality, and the ways on.
fn booth() -> impl IntoElement {
    view().child(dynamic(move || {
        let state = recording::recording().get();
        let Some(clip) = state.booth_clip().cloned() else {
            return view().into_element();
        };
        let (page, total) = state.booth_position();
        let this_recording: Rc<dyn Fn() -> bool> = {
            let id = clip.id.clone();
            Rc::new(move || {
                recording::recording().with(|state| {
                    state.recording && state.recording_clip.as_deref() == Some(id.as_str())
                })
            })
        };
        let clip_id = Rc::new(clip.id.clone());
        let clip: Rc<crate::api::speech::DatasetClip> = Rc::new(clip);
        let tip = recording::STYLE_TIPS
            .iter()
            .find(|(style, _)| *style == clip.style)
            .map_or(STYLE_TIPS_DEFAULT, |(_, tip)| *tip);
        view()
            .w(px(320.0))
            .flex_shrink_0()
            .flex_col()
            .gap_3()
            .p_4()
            .rounded(px(16.0))
            .border_1()
            .border_color(move || theme().border)
            .bg(move || theme().card)
            .child(booth_head(&clip, page, total))
            .child(
                text(clip.text.clone())
                    .text_size(px(18.0))
                    .line_height(px(28.0))
                    .text_color(move || theme().foreground),
            )
            .child(
                text(format!("Tip: {tip}"))
                    .text_xs()
                    .text_color(move || theme().muted_foreground),
            )
            .child(
                text("Shortcuts: Space = Rec/Stop · ←/→ = Prev/Next · R = Replay")
                    .text_size(px(10.0))
                    .text_color(move || theme().muted_foreground),
            )
            .child(booth_record_row(this_recording, &clip_id))
            .child(when(clip.recorded, move || {
                let clip = (*clip).clone();
                take_card(clip)
            }))
            .child(booth_ways())
            .into_element()
    }))
}

/// The booth's head: where the clip sits in the dataset, and its delivery.
fn booth_head(
    clip: &Rc<crate::api::speech::DatasetClip>,
    page: usize,
    total: usize,
) -> impl IntoElement {
    let style = clip.style.clone();
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .child(text_mono(
            move || SharedString::from(format!("{page} / {total}")),
            11.0,
            move || theme().muted_foreground,
        ))
        .child(
            view()
                .px_2()
                .py_0p5()
                .rounded(px(999.0))
                .bg(palette::accent().opacity(0.12))
                .child(
                    text(style)
                        .text_size(px(10.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette::accent_deep()),
                ),
        )
}

/// Record or stop, and the meter while it records.
fn booth_record_row(
    this_recording: Rc<dyn Fn() -> bool>,
    clip_id: &Rc<String>,
) -> impl IntoElement {
    let clip_id = clip_id.clone();
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(dynamic({
            let this_recording = this_recording.clone();
            let clip_id = clip_id.clone();
            move || {
                if this_recording() {
                    primary_button("Stop & Inspect (Space)", recording::stop_recording)
                        .into_element()
                } else {
                    let clip_id = clip_id.clone();
                    primary_button("Record Clip (Space)", move || {
                        recording::start_recording(&clip_id);
                    })
                    .into_element()
                }
            }
        }))
        .child(when(move || this_recording(), recording_meter))
}

/// The ways on, and whether a saved take replays and moves the booth by
/// itself.
fn booth_ways() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(secondary_button("← Prev", || {
                    recording::navigate_clip(-1);
                }))
                .child(secondary_button("Next →", || {
                    recording::navigate_clip(1);
                }))
                .child(secondary_button(
                    "Next unrecorded →",
                    recording::jump_next_unrecorded,
                ))
                .child(secondary_button("↻ Replay (R)", recording::replay_clip)),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_4()
                .child(check_row(
                    "Auto-replay",
                    move || recording::recording().with(|state| state.auto_replay),
                    |_| recording::toggle_auto_replay(),
                ))
                .child(check_row(
                    "Auto-advance",
                    move || recording::recording().with(|state| state.auto_advance),
                    |_| recording::toggle_auto_advance(),
                )),
        )
}

/// The tip for a delivery the list does not name.
const STYLE_TIPS_DEFAULT: &str = "Speak naturally at your everyday conversational pace and volume.";

/// How loud a take must get, by its sample peak, to clip.
const CLIP_LEVEL: f32 = crate::audio::recorder::CLIP_LEVEL;

/// A saved take: its quality and what it measured, with a way to clear it.
#[allow(
    clippy::needless_pass_by_value,
    reason = "the card's closures take the clip's id and metrics out of it"
)]
fn take_card(clip: crate::api::speech::DatasetClip) -> impl IntoElement {
    let clip_id = clip.id;
    let metrics = clip.metrics;
    let good = metrics
        .as_ref()
        .is_some_and(|metrics| metrics.quality == "good");
    view()
        .flex_col()
        .gap_1p5()
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    view()
                        .px_2()
                        .py_0p5()
                        .rounded(px(999.0))
                        .bg(move || {
                            if good {
                                palette::ok().opacity(0.15)
                            } else {
                                AdaptiveColor::rgb(0x00F5_9E0B, 0x00FB_BF24).opacity(0.15)
                            }
                        })
                        .child(
                            text(format!(
                                "Quality: {}",
                                metrics.as_ref().map_or_else(
                                    || "recorded".to_owned(),
                                    |metrics| metrics.quality.clone()
                                )
                            ))
                            .text_size(px(10.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(move || {
                                if good {
                                    palette::ok()
                                } else {
                                    AdaptiveColor::rgb(0x00B4_5309, 0x00FB_BF24)
                                }
                            }),
                        ),
                )
                .child(when(metrics.is_some(), move || {
                    let Some(metrics) = metrics.clone() else {
                        return view().into_element();
                    };
                    view()
                        .child(text_mono(
                            move || {
                                SharedString::from(format!(
                                    "{:.2}s · {} Hz · Peak {:.1} dBFS · RMS {:.1} dBFS",
                                    metrics.duration_secs,
                                    metrics.sample_rate,
                                    metrics.peak_dbfs,
                                    metrics.rms_dbfs
                                ))
                            },
                            10.0,
                            move || theme().muted_foreground,
                        ))
                        .into_element()
                })),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(secondary_button("Play take", recording::replay_clip))
                .child(secondary_button("Clear Take", move || {
                    recording::clear_take(&clip_id);
                })),
        )
}

/// Space: recording, or stopping and saving.
fn booth_toggle_recording() {
    if recording::recording().with(|state| state.recording) {
        recording::stop_recording();
    } else if let Some(clip) =
        recording::recording().with(|state| state.booth_clip().map(|clip| clip.id.clone()))
    {
        recording::start_recording(&clip);
    }
}

/// The web's checkbox: an orange tick in a square, and its words.
fn check_row(
    label: &'static str,
    on: impl Fn() -> bool + Copy + 'static,
    set: impl Fn(bool) + Copy + 'static,
) -> impl IntoElement {
    button()
        .on_press(move || set(!on()))
        .accessibility_label(label)
        .flex_row()
        .items_center()
        .gap_1p5()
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
        .child(text(label).text_xs().text_color(move || theme().foreground))
}

/// What the microphone hears while a clip records: the time and the level.
fn recording_meter() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(
            text(move || {
                recording::recording().with(|state| {
                    format!(
                        "Recording… {}.{} s",
                        state.elapsed_ms / 1000,
                        (state.elapsed_ms % 1000) / 100
                    )
                })
            })
            .text_xs()
            .tabular_nums()
            .text_color(move || theme().destructive),
        )
        .child(meter(px(200.0), px(16.0), move || {
            vec![recording::recording().with(|state| state.level)]
        }))
        // The web's CLIP: the take got too loud.
        .child(when(
            move || recording::recording().with(|state| state.peak >= CLIP_LEVEL),
            || {
                text("CLIP")
                    .text_size(px(10.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(palette::danger)
            },
        ))
}

fn clip_row(id: ReadSignal<String>) -> impl IntoElement {
    let clip = move || {
        recording::recording().with(|state| {
            state.active.as_ref().and_then(|dataset| {
                dataset
                    .clips
                    .iter()
                    .find(|clip| clip.id == id.get())
                    .cloned()
            })
        })
    };
    // The row shows the clip; the booth records it. Chosen, the row is tinted.
    let shown = move || {
        recording::recording()
            .with(|state| state.booth_clip().is_some_and(|shown| shown.id == id.get()))
    };
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .px_2()
        .py_1()
        .rounded(px(8.0))
        .style_when(shown, |style| style.bg(palette::accent().opacity(0.1)))
        .child(
            button()
                .on_press(move || recording::select_clip(&id.get_untracked()))
                .accessibility_label(move || {
                    SharedString::from(clip().map_or_default(|clip| clip.text))
                })
                .flex_1()
                .min_w_0()
                .flex_col()
                .gap_1()
                .items_start()
                .child(
                    text(move || clip().map_or_default(|clip| clip.text))
                        .text_sm()
                        .number_of_lines(2)
                        .text_color(move || theme().foreground),
                )
                .child(
                    text(move || {
                        clip().map_or_else(String::new, |clip| {
                            let metrics = clip.metrics.map_or_else(String::new, |metrics| {
                                format!(" · {:.1} s", metrics.duration_secs)
                            });
                            format!("{}{metrics}", clip.style)
                        })
                    })
                    .text_xs()
                    .text_color(move || theme().muted_foreground),
                ),
        )
        .child(when(
            move || clip().is_some(),
            move || {
                let Some(clip) = clip() else {
                    return view().into_element();
                };
                quality_badge(clip).into_element()
            },
        ))
        .child(recorded_play_button(id))
        .child(ghost_row_button(
            IconName::Trash,
            "Delete the clip",
            move || {
                recording::delete_clip(&id.get_untracked());
            },
        ))
}

/// The web's chip rows over the clip list: the styles, then the statuses.
fn clip_filters() -> impl IntoElement {
    let chosen = |id: &'static str| recording::recording().with(|state| state.style_filter == id);
    let status_chosen =
        |it: StatusFilter| recording::recording().with(|state| state.status_filter == it);
    view()
        .flex_col()
        .gap_1()
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .gap_1()
                .children(STYLE_FILTERS.iter().map(|(id, label)| {
                    let id = *id;
                    chip(
                        label,
                        move || chosen(id),
                        move || recording::filter_style(id),
                    )
                })),
        )
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .gap_1()
                .children(status_chips(status_chosen)),
        )
}

/// The status chips: each pressed shows the takes of its filter.
fn status_chips(
    status_chosen: impl Fn(StatusFilter) -> bool + Copy + 'static,
) -> impl Iterator<Item = impl IntoElement> {
    StatusFilter::ALL.into_iter().map(move |it| {
        let press = move || recording::filter_status(it);
        chip(it.label(), move || status_chosen(it), press)
    })
}

/// The web's badge for a clip: its take's quality, green when `good` and
/// amber otherwise (`recorded` when the server graded it nothing), and
/// `pending` grey without a take.
fn quality_badge(clip: crate::api::speech::DatasetClip) -> impl IntoElement {
    let (word, good) = if clip.recorded {
        let graded = clip.metrics.as_ref();
        (
            graded.map_or("recorded", |metrics| metrics.quality.as_str()),
            graded.is_some_and(|metrics| metrics.quality == "good"),
        )
    } else {
        ("pending", false)
    };
    let word = if word.is_empty() {
        "recorded".to_owned()
    } else {
        word.to_owned()
    };
    let recorded = clip.recorded;
    drop(clip);
    view()
        .px_2()
        .py_0p5()
        .rounded(px(6.0))
        .bg(move || {
            if recorded {
                if good {
                    palette::ok().opacity(0.15)
                } else {
                    AdaptiveColor::rgb(0x00F5_9E0B, 0x00FB_BF24).opacity(0.15)
                }
            } else {
                palette::track()
            }
        })
        .child(
            text(word)
                .text_size(px(10.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(move || {
                    if recorded {
                        if good {
                            palette::ok()
                        } else {
                            AdaptiveColor::rgb(0x00B4_5309, 0x00FB_BF24)
                        }
                    } else {
                        theme().muted_foreground
                    }
                }),
        )
}

/// Plays the recording of a clip, once it has one.
fn recorded_play_button(id: ReadSignal<String>) -> impl IntoElement {
    let recorded = move || {
        recording::recording().with(|state| {
            state
                .active
                .as_ref()
                .and_then(|dataset| dataset.clips.iter().find(|clip| clip.id == id.get()))
                .is_some_and(|clip| clip.recorded)
        })
    };
    when(recorded, move || {
        let url = recording::recording().with(|state| {
            state
                .active_name()
                .map(|name| recording::take_url(name, &id.get_untracked()))
        });
        let Some(url) = url else {
            return view().into_element();
        };
        crate::ui::playback::play_button(format!("dataset-clip-{}", id.get_untracked()), url)
            .into_element()
    })
}

/// The text of the next clips, its delivery, and the button that adds them.
/// What exporting gave, once it did, with the web's Copy Path beside it.
fn export_note() -> impl IntoElement {
    when(
        move || recording::recording().with(|state| state.exported.is_some()),
        || {
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(
                    text(move || {
                        recording::recording().with(|state| {
                            state.exported.as_ref().map_or_else(String::new, |export| {
                                format!(
                                    "Exported {} clips ({} train, {} validation) to {}",
                                    export.total_exported,
                                    export.train_clips,
                                    export.val_clips,
                                    export.export_dir
                                )
                            })
                        })
                    })
                    .text_xs()
                    .text_color(move || theme().muted_foreground),
                )
                // The web's Copy Path: the export's folder, to the clipboard.
                .child(secondary_button("Copy Path", recording::copy_export_dir))
        },
    )
}

fn add_clip_row() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(bound_area(
            recording::recording,
            "Text to add as clips",
            70.0,
            |state| state.new_text.clone(),
            |state, value| state.new_text = value,
        ))
        .child(
            view()
                .flex_row()
                .items_end()
                .gap_2()
                .child(
                    view().flex_1().child(choice_field(
                        "Delivery",
                        move || {
                            let style = recording::recording().with(|state| state.style.clone());
                            STYLES
                                .iter()
                                .find(|(value, _)| *value == style)
                                .map(|(_, label)| SharedString::from(*label))
                                .or(Some(SharedString::from("Natural")))
                        },
                        STYLES
                            .iter()
                            .map(|(_, label)| {
                                (SharedString::from(*label), SharedString::from(*label))
                            })
                            .collect(),
                        "Delivery",
                        |picked: &SharedString| {
                            if let Some((value, _)) =
                                STYLES.iter().find(|(_, label)| *label == picked.as_str())
                            {
                                let value = (*value).to_owned();
                                recording::update(move |state| state.style = value);
                            }
                        },
                    )),
                )
                .child(web::border_button(
                    "Add clips",
                    None,
                    || {
                        let _ = recording::add_clips();
                    },
                    || {
                        recording::recording().with(|state| {
                            state.active_name().is_none() || state.new_text.trim().is_empty()
                        })
                    },
                )),
        )
        .child(
            text(move || {
                format!(
                    "Tip: {}",
                    recording::style_tip(&recording::recording().with(|state| state.style.clone()))
                )
            })
            .text_xs()
            .text_color(move || theme().muted_foreground),
        )
}
