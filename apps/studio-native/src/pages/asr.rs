//! The Transcribe page: an audio file picked, or the microphone recorded
//! here with its meter; what was said, as said and as written, or a reference
//! script placed on the words, with their times; the server's history.

use nsh_base::{button, text_view, theme};
use nsh_core::prelude::*;

use crate::{
    api::speech::{
        AlignResult, DiffSegment, DualTranscript, Transcript, TranscriptMetrics, TranscriptStyle,
        WordTimestamp,
    },
    audio::recorder::CLIP_LEVEL,
    store::asr::{self, AsrMode, AsrState},
    ui::{
        controls::{choice, choice_field, ghost_icon_button, ghost_row_button, secondary_button},
        form::bound_field,
        icons::{IconName, Tint, icon},
        palette,
        parts::{Tone, meter, pill, time_ago, waveform_highlighted},
        web,
        web::text_mono,
    },
};

/// The page.
pub fn asr_page() -> impl IntoElement {
    asr::load();
    let show_history = signal(false);
    view()
        .flex_1()
        .min_h_0()
        .flex_row()
        .on_file_drop(|event: &FileDropEvent| {
            if let Some(path) = event
                .uris
                .first()
                .and_then(|uri| nsh_core::access::file_url_path(uri))
            {
                asr::drop_audio(path);
            }
        })
        .child(controls(show_history))
        .child(
            view()
                .flex_1()
                .min_w_0()
                .flex_col()
                .min_h_0()
                .gap_4()
                .p_5()
                .child(player_card())
                .child(results()),
        )
}

/// The languages the model hears, as the web Studio lists them.
const LANGUAGES: [(&str, &str); 15] = [
    ("", "Auto-detect"),
    ("en", "English (en)"),
    ("zh", "Chinese (zh)"),
    ("ja", "Japanese (ja)"),
    ("ko", "Korean (ko)"),
    ("de", "German (de)"),
    ("fr", "French (fr)"),
    ("es", "Spanish (es)"),
    ("it", "Italian (it)"),
    ("pt", "Portuguese (pt)"),
    ("nl", "Dutch (nl)"),
    ("pl", "Polish (pl)"),
    ("vi", "Vietnamese (vi)"),
    ("ar", "Arabic (ar)"),
    ("el", "Greek (el)"),
];

fn history_toggle(show: Signal<bool>) -> impl IntoElement {
    view().flex_shrink_0().child(
        button()
            .on_press(move || show.update(|show| *show = !*show))
            .accessibility_label("History")
            .flex_row()
            .items_center()
            .gap_2()
            .px_2p5()
            .py_1()
            .rounded(px(8.0))
            .border_1()
            .border_color(move || {
                if show.get() {
                    palette::accent()
                } else {
                    palette::border()
                }
            })
            .style_when(
                move || show.get(),
                |s| s.bg(palette::accent().opacity(0.12)),
            )
            .style_when(move || !show.get(), |s| s.bg(palette::card()))
            .child(
                icon()
                    .name(IconName::Refresh)
                    .size(14.0)
                    .tint(move || Tint::from(palette::text_muted())),
            )
            .child(
                text(move || format!("History ({})", asr::asr().with(|state| state.history.len())))
                    .text_size(px(11.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(palette::text_body()),
            ),
    )
}

/// The column's head: the serif title, what it does, and History.
fn column_head(show_history: Signal<bool>) -> impl IntoElement {
    view()
        .flex_row()
        .items_start()
        .justify_between()
        .gap_2()
        .child(
            view()
                .flex_1()
                .min_w_0()
                .flex_col()
                .gap_0p5()
                .items_start()
                .child(
                    text("Cohere Transcribe 2")
                        .text_size(px(18.0))
                        .font_family(crate::ui::parts::SERIF)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::text()),
                )
                .child(
                    text("15-language ASR, CutDesk dual filler diff & 10ms alignment")
                        .text_size(px(11.0))
                        .number_of_lines(2)
                        .text_color(palette::text_muted()),
                ),
        )
        .child(history_toggle(show_history))
}

// --- The controls ------------------------------------------------------------

fn controls(show_history: Signal<bool>) -> impl IntoElement {
    view()
        .w(px(360.0))
        .flex_col()
        .min_h_0()
        .flex_shrink_0()
        .bg(move || AdaptiveColor::rgb(0x00F5_F3EC, 0x0018_1816).opacity(0.7))
        .border_r_1()
        .border_r_color(palette::border_page())
        .child(
            scroll().flex_1().child(
                view()
                    .w_full()
                    .flex_col()
                    .gap_3()
                    .p_4()
                    .child(column_head(show_history))
                    .child(mode_switch())
                    .child(drop_zone())
                    .child(when(
                        move || asr::asr().with(|state| state.mode == AsrMode::Transcribe),
                        || card("Style", view().w_full().child(style_choice())),
                    ))
                    .child(when(
                        move || asr::asr().with(|state| state.mode == AsrMode::Align),
                        || {
                            card(
                                "Reference script",
                                bound_field(
                                    asr::asr,
                                    "Exact words spoken",
                                    |state: &AsrState| state.script.clone(),
                                    |state, value| state.script = value,
                                ),
                            )
                        },
                    ))
                    .child(card(
                        "Language (15 supported)",
                        view().w_full().child(language_choice()),
                    ))
                    // Always there, as the web's: dimmed until there is audio,
                    // and made again per mode so its name follows the mode.
                    .child(each(
                        move || vec![asr::asr().with(|state| state.mode)],
                        |mode| format!("{mode:?}"),
                        |mode, _| {
                            web::big_accent_button(
                                move || SharedString::from(mode.with(|mode| label_of(*mode))),
                                run_label(),
                                || IconName::AudioLines,
                                || {
                                    let _ = asr::transcribe();
                                },
                                move || {
                                    asr::asr()
                                        .with(|state| state.audio.is_none() || state.recording)
                                },
                            )
                        },
                    ))
                    .child(when(
                        move || asr::asr().with(|state| state.error.is_some()),
                        || {
                            text(move || {
                                asr::asr().with(|state| state.error.clone().unwrap_or_default())
                            })
                            .text_xs()
                            .text_color(palette::danger())
                        },
                    ))
                    .child(when(
                        move || asr::asr().with(|state| state.busy),
                        || {
                            text("Analyzing… the first request loads the model first.")
                                .text_xs()
                                .text_color(palette::text_muted())
                        },
                    ))
                    .child(when(show_history, history)),
            ),
        )
}

/// What the run button says for the mode, as the web Studio's does.
fn run_label() -> &'static str {
    label_of(asr::asr().with(|state| state.mode))
}

/// What the run button says for a mode.
fn label_of(mode: AsrMode) -> &'static str {
    match mode {
        AsrMode::Dual => "Run Dual CutDesk Diff",
        AsrMode::Transcribe => "Transcribe Audio",
        AsrMode::Align => "Align Words (10ms)",
    }
}

/// The three ways to read audio, as the web Studio's segmented switch.
fn mode_switch() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .p_1()
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border())
        .bg(move || AdaptiveColor::rgb(0x00EC_E9DF, 0x0014_1413).opacity(0.7))
        .children(AsrMode::ALL.into_iter().map(|mode| {
            let on = move || asr::asr().with(|state| state.mode == mode);
            button()
                .on_press(move || asr::asr().update(move |state| state.mode = mode))
                .accessibility_label(mode.web_label())
                .flex_1()
                .px_2()
                .py_1p5()
                .rounded(px(8.0))
                .style_when(on, |style| style.bg(palette::card()))
                .child(
                    text(mode.web_label())
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_center()
                        .text_color(move || {
                            if on() {
                                palette::text()
                            } else {
                                palette::text_muted()
                            }
                        }),
                )
        }))
}

/// The audio to read: dropped on the page, picked here, or taken from the
/// microphone, as the web Studio's card offers.
fn drop_zone() -> impl IntoElement {
    view()
        .flex_col()
        .w_full()
        .items_center()
        .gap_2()
        .p_4()
        .rounded(move || theme().radius)
        .bg(move || theme().card)
        .border_1()
        .border_color(move || theme().border)
        .child(
            button()
                .on_press(asr::pick_audio)
                .accessibility_label("Choose a file")
                .w_full()
                .flex_col()
                .items_center()
                .gap_1()
                .py_4()
                .rounded(move || theme().radius)
                .border_1()
                .border_dashed()
                .border_color(move || theme().input)
                .active(|s| s.bg(move || theme().accent))
                .child(
                    icon()
                        .name(IconName::Upload)
                        .size(18.0)
                        .tint(move || Tint::from(theme().primary)),
                )
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(
                            text(move || {
                                asr::asr().with(|state| {
                                    state.audio.as_ref().map_or_else(
                                        || "Drop audio or click to browse".to_owned(),
                                        |audio| audio.name.clone(),
                                    )
                                })
                            })
                            .text_sm()
                            .number_of_lines(1)
                            .text_color(move || theme().foreground),
                        )
                        // The file's size beside its name, as the web's dropzone
                        // shows a loaded file.
                        .child(when(
                            move || asr::asr().with(|state| state.audio.is_some()),
                            move || {
                                text(move || {
                                    asr::asr().with(|state| {
                                        state.audio.as_ref().map_or_else(String::new, |audio| {
                                            asr::size_label(audio.bytes.len())
                                        })
                                    })
                                })
                                .text_xs()
                                .text_color(move || theme().muted_foreground)
                            },
                        )),
                )
                .child(
                    text("WAV, MP3, FLAC, M4A, OGG, WEBM")
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                ),
        )
        .child(when(
            move || asr::asr().with(|state| state.audio.is_some()),
            || ghost_row_button(IconName::Trash, "Drop the audio", asr::clear_audio),
        ))
        .child(recorder())
}

/// The language heard, among the web Studio's fifteen.
fn language_choice() -> impl IntoElement {
    choice(
        move || {
            let code = asr::asr().with(|state| state.language.trim().to_owned());
            Some(SharedString::from(
                LANGUAGES
                    .iter()
                    .find(|(value, _)| *value == code)
                    .map_or("Auto-detect", |(_, label)| *label),
            ))
        },
        LANGUAGES
            .iter()
            .map(|(value, label)| (SharedString::from(*value), SharedString::from(*label)))
            .collect(),
        "Auto-detect",
        "Language",
        |picked: &SharedString| {
            let code = picked.to_string();
            asr::asr().update(move |state| state.language = code);
        },
    )
}

// --- The controls ------------------------------------------------------------

fn style_choice() -> impl IntoElement {
    choice_field(
        "Style",
        move || {
            Some(SharedString::from(
                asr::asr().with(|state| state.style.label()),
            ))
        },
        TranscriptStyle::ALL
            .iter()
            .map(|style| {
                (
                    SharedString::from(style.label()),
                    SharedString::from(style.label()),
                )
            })
            .collect(),
        "Style",
        |picked: &SharedString| {
            if let Some(style) = TranscriptStyle::ALL
                .into_iter()
                .find(|style| style.label() == picked.as_str())
            {
                asr::asr().update(move |state| state.style = style);
            }
        },
    )
}

/// The microphone: a button to record or stop, the time, the meter while it
/// records and the last recording's shape after.
fn recorder() -> impl IntoElement {
    let recording = move || asr::asr().with(|state| state.recording);
    view()
        .flex_col()
        .gap_2()
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(
                    button()
                        .on_press(move || {
                            if recording() {
                                asr::stop_recording();
                            } else {
                                asr::start_recording();
                            }
                        })
                        .accessibility_label(move || {
                            SharedString::from(if recording() {
                                "Stop recording"
                            } else {
                                "Record"
                            })
                        })
                        .flex_row()
                        .items_center()
                        .self_start()
                        .h(px(32.0))
                        .px_2p5()
                        .gap_1p5()
                        .rounded(px(8.0))
                        .border_1()
                        .border_color(move || {
                            if recording() {
                                palette::danger().opacity(0.35)
                            } else {
                                palette::border()
                            }
                        })
                        .style_when(recording, |s| s.bg(palette::danger().opacity(0.1)))
                        .style_when(move || !recording(), |s| s.bg(palette::card()))
                        .active(|s| s.opacity(0.7))
                        .child(
                            icon()
                                .name(move || {
                                    if recording() {
                                        IconName::Square
                                    } else {
                                        IconName::Mic
                                    }
                                })
                                .size(14.0)
                                .tint(move || {
                                    Tint::from(if recording() {
                                        palette::danger()
                                    } else {
                                        palette::text_body()
                                    })
                                }),
                        )
                        .child(
                            text(move || if recording() { "Stop" } else { "Record Mic" })
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(move || {
                                    if recording() {
                                        palette::danger()
                                    } else {
                                        palette::text()
                                    }
                                }),
                        ),
                )
                .child(when(recording, move || {
                    text(move || {
                        asr::asr().with(|state| {
                            format!(
                                "{}.{:01} s",
                                state.elapsed_ms / 1000,
                                (state.elapsed_ms % 1000) / 100
                            )
                        })
                    })
                    .text_size(px(11.0))
                    .font_family(crate::ui::parts::MONO)
                    .tabular_nums()
                    .text_color(palette::text_muted())
                })),
        )
        // The live waveform, only while something is being recorded.
        .child(when(
            move || recording() || !asr::asr().with(|state| state.waveform.is_empty()),
            live_waveform,
        ))
}

/// The microphone's live waveform, the last bar following how loud it is.
fn live_waveform() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(meter(px(256.0), px(36.0), move || {
            asr::asr().with(|state| {
                let mut bars = state.waveform.clone();
                if state.recording && !bars.is_empty() {
                    let last = bars.len() - 1;
                    bars[last] = state.level;
                }
                bars
            })
        }))
        // The web's CLIP: the take got too loud.
        .child(when(
            move || asr::asr().with(|state| state.peak >= CLIP_LEVEL),
            || {
                text("CLIP")
                    .text_size(px(10.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(palette::danger)
            },
        ))
}

/// The server's history of transcriptions, to load back or delete, with
/// the web Studio's Refresh; empty, it says so.
fn history() -> impl IntoElement {
    card(
        "History",
        view()
            .flex_col()
            .gap_1()
            .w_full()
            .child(secondary_button("Refresh", asr::refresh_history))
            .child(when(
                move || asr::asr().with(|state| state.history.is_empty()),
                || {
                    text("No saved transcriptions yet.")
                        .text_xs()
                        .text_color(move || theme().muted_foreground)
                },
            ))
            .child(each(
                || {
                    asr::asr().with(|state| {
                        state
                            .history
                            .iter()
                            .map(|entry| entry.id.clone())
                            .collect::<Vec<_>>()
                    })
                },
                Clone::clone,
                |id, _| history_row(id),
            )),
    )
}

fn history_row(id: ReadSignal<String>) -> impl IntoElement {
    let entry = move || {
        asr::asr().with(|state| {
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
        .child(
            button()
                .on_press(move || asr::load_history_item(&id.get_untracked()))
                .accessibility_label(move || {
                    SharedString::from(entry().map_or_default(|entry| entry.title))
                })
                .flex_row()
                .items_center()
                .gap_2()
                .flex_1()
                .px_1()
                .py_1()
                .rounded(move || theme().radius)
                .active(|s| s.bg(move || theme().accent))
                .child(
                    text(move || entry().map_or_default(|entry| entry.title))
                        .text_xs()
                        .number_of_lines(1)
                        .flex_1()
                        .text_color(move || theme().foreground),
                )
                .child(
                    text(move || entry().map_or_default(|entry| time_ago(entry.created_at_unix_s)))
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                ),
        )
        .child(ghost_row_button(
            IconName::Trash,
            "Delete the entry",
            move || {
                asr::delete_history_item(&id.get_untracked());
            },
        ))
}

// --- The results -------------------------------------------------------------

fn player_card() -> impl IntoElement {
    let has_audio = move || asr::asr().with(|state| state.audio.is_some());
    let peaks = move || {
        asr::asr().with(|state| {
            let mut bars = state.waveform.clone();
            if state.recording && !bars.is_empty() {
                let last = bars.len() - 1;
                bars[last] = state.level;
            }
            bars
        })
    };
    let (spans, audio_seconds) = filler_overlays();
    view()
        .flex_col()
        .w_full()
        .gap_3()
        .p_4()
        .rounded(px(16.0))
        .bg(palette::card())
        .border_1()
        .border_color(palette::border())
        .child(waveform_highlighted(
            84.0,
            peaks,
            move || crate::ui::playback::fraction_of(asr::PLAYER_ID),
            |fraction: f32| {
                let duration = crate::audio::playback::view()
                    .duration_ms
                    .get()
                    .unwrap_or(0.0);
                if duration > 0.0 {
                    asr::play_from(f64::from(fraction) * duration / 1000.0);
                }
            },
            spans,
            audio_seconds,
        ))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(play_button(has_audio))
                .child(web::icon_ghost(
                    IconName::RotateCcw,
                    "Restart",
                    move || asr::play_from(0.0),
                    move || !has_audio(),
                ))
                .child(text_mono(
                    move || SharedString::from(crate::ui::playback::timecode_of(asr::PLAYER_ID)),
                    12.0,
                    palette::text_muted,
                ))
                .child(filler_badge()),
        )
}

/// The player's button: Play, Pause while it plays, and Resume once a
/// pause left it somewhere; inert without audio.
fn play_button(has_audio: impl Fn() -> bool + 'static) -> impl IntoElement {
    let playing = move || crate::ui::playback::is_playing(asr::PLAYER_ID);
    let has_position = move || {
        crate::audio::playback::is_current(asr::PLAYER_ID)
            && crate::ui::playback::position_of(asr::PLAYER_ID) > 0.0
    };
    let word = move || {
        if playing() {
            "Pause"
        } else if has_position() {
            "Resume"
        } else {
            "Play"
        }
    };
    button()
        .on_press(asr::toggle_play)
        .disabled(move || !has_audio())
        .accessibility_label(move || SharedString::from(word()))
        .h(px(32.0))
        .flex_row()
        .items_center()
        .gap_1p5()
        .rounded(px(8.0))
        .px_3()
        .bg(palette::accent())
        .active(|s| s.bg(palette::accent_deep()))
        .disabled_style(|s| s.opacity(0.4))
        .child(
            icon()
                .name(move || {
                    if playing() {
                        IconName::Pause
                    } else {
                        IconName::Play
                    }
                })
                .size(14.0)
                .tint(move || Tint::from(palette::segment())),
        )
        .child(
            text(move || SharedString::from(word()))
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette::segment),
        )
}

/// What the player draws over the bars for the dual read: the filler
/// spans' seconds, and how long the audio is.
fn filler_overlays() -> (
    impl Fn() -> Vec<(f64, f64)> + 'static,
    impl Fn() -> Option<f64> + 'static,
) {
    let spans = move || {
        asr::asr().with(|state| {
            state.dual_shown().map_or_else(Vec::new, |dual| {
                dual.fillers
                    .iter()
                    .filter_map(|filler| filler.start.zip(filler.end))
                    .collect()
            })
        })
    };
    let seconds = move || {
        asr::asr().with(|state| {
            state
                .dual_shown()
                .and_then(|dual| dual.metrics)
                .and_then(|metrics| metrics.audio_duration_s)
        })
    };
    (spans, seconds)
}

/// The web's pill under the player: how many filler spans the dual read
/// found, and how much they add up to.
fn filler_badge() -> impl IntoElement {
    let spans = move || {
        asr::asr().with(|state| {
            state.dual_shown().map_or_else(Vec::new, |dual| {
                dual.fillers
                    .iter()
                    .filter_map(|filler| filler.start.zip(filler.end))
                    .collect::<Vec<(f64, f64)>>()
            })
        })
    };
    let red = AdaptiveColor::rgb(0x00DC_2626, 0x00F8_7171);
    when(
        move || !spans().is_empty(),
        move || {
            let spans = spans();
            let count = spans.len();
            let trimmable: f64 = spans
                .iter()
                .map(|(start, end)| (end - start).max(0.0))
                .sum();
            view()
                .flex_row()
                .items_center()
                .gap_1p5()
                .rounded_full()
                .px_2p5()
                .py_0p5()
                .bg(move || red.opacity(0.12))
                .child(
                    icon()
                        .name(IconName::Scissors)
                        .size(12.0)
                        .tint(move || Tint::from(red)),
                )
                .child(text_mono(
                    move || {
                        SharedString::from(format!(
                            "{count} filler spans · {trimmable:.2}s trimmable"
                        ))
                    },
                    11.0,
                    move || red,
                ))
        },
    )
}

fn results() -> impl IntoElement {
    scroll().flex_1().child(dynamic(move || {
        let state = asr::asr().get();
        // The mode chooses what is shown, as the web Studio's does: a dual
        // read had before stays had, but is not shown once the mode is
        // Transcribe.
        match state.mode {
            AsrMode::Dual => {
                if let Some(dual) = state.dual_shown() {
                    return dual_result(dual).into_element();
                }
            }
            AsrMode::Transcribe => {
                if let Some(transcript) = state.transcript_shown() {
                    return single_result(transcript).into_element();
                }
            }
            AsrMode::Align => {
                if let Some(align) = state.align_shown() {
                    return align_result(align).into_element();
                }
            }
        }
        view()
            .w_full()
            .flex_col()
            .items_center()
            .justify_center()
            .gap_2()
            .py(px(48.0))
            .rounded(move || theme().radius)
            .border_1()
            .border_color(move || theme().border)
            .child(
                icon()
                    .name(IconName::Mic)
                    .size(28.0)
                    .tint(move || Tint::from(theme().primary)),
            )
            .child(
                text("Ready to Transcribe & Align")
                    .text_size(px(20.0))
                    .font_family(crate::ui::parts::SERIF)
                    .text_color(move || theme().foreground),
            )
            .child(
                text(
                    "Drop an audio file or record directly from your microphone on the left. \
                     Click any word or filler span in the result to jump straight to that \
                     timestamp on the waveform.",
                )
                .text_xs()
                .text_center()
                .px(px(120.0))
                .text_color(move || theme().muted_foreground),
            )
            .into_element()
    }))
}

fn single_result(transcript: &Transcript) -> impl IntoElement {
    let duration = transcript.duration;
    let count = transcript.words.len();
    let words_list = transcript.words.clone();
    card(
        "Transcript",
        view()
            .flex_col()
            .gap_3()
            .w_full()
            .child(selectable(&transcript.text))
            .child(metrics_line(transcript.metrics, duration, count))
            .child(when(!words_list.is_empty(), move || {
                words(words_list.clone())
            })),
    )
}

fn dual_result(dual: &DualTranscript) -> impl IntoElement {
    let fillers: Vec<crate::api::speech::FillerSpan> = dual.fillers.clone();
    let warning = dual.alignment_warning.clone();
    let words_list = dual.words.clone();
    let verbatim = dual.verbatim.clone();
    let clean = dual.clean.clone();
    let duration = dual.metrics.and_then(|metrics| metrics.audio_duration_s);
    let count = dual.words.len();
    let diff = dual.diff.clone();
    let diff_words = dual.words.clone();
    card(
        "As said and as written",
        view()
            .flex_col()
            .gap_3()
            .w_full()
            .child(
                view()
                    .flex_row()
                    .gap_2()
                    .items_start()
                    .child(pill(move || "as said".to_owned(), || Tone::Neutral))
                    .child(selectable(&verbatim)),
            )
            .child(
                view()
                    .flex_row()
                    .gap_2()
                    .items_start()
                    .child(pill(move || "as written".to_owned(), || Tone::Accent))
                    .child(selectable(&clean)),
            )
            .child(metrics_line(dual.metrics, duration, count))
            .child(interactive_diff(&diff, &diff_words))
            .child(filler_spans(&fillers))
            .child(when(warning.is_some(), move || {
                text(warning.clone().unwrap_or_default())
                    .text_xs()
                    .text_color(move || theme().destructive)
            }))
            .child(when(!words_list.is_empty(), move || {
                words(words_list.clone())
            })),
    )
}

/// The web Studio's `Detected CutDesk Filler Spans`: the filler words the
/// clean read leaves out, each with where it was said — pressed, the audio
/// jumps there — or the word that none was found.
fn filler_spans(fillers: &[crate::api::speech::FillerSpan]) -> impl IntoElement {
    let count = fillers.len();
    view()
        .flex_col()
        .gap_2()
        .w_full()
        .pt_2()
        .border_t_1()
        .border_t_color(palette::border())
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text("Detected CutDesk Filler Spans")
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::text()),
                )
                .child(text_mono(
                    move || SharedString::from(format!("{count} spans")),
                    10.0,
                    palette::text_subtle,
                )),
        )
        .child(if fillers.is_empty() {
            text("No removable filler spans detected — recording is already clean.")
                .text_xs()
                .text_color(palette::text_subtle())
                .into_element()
        } else {
            view()
                .flex_row()
                .flex_wrap()
                .gap_1p5()
                .children(fillers.iter().map(|filler| {
                    let (text_word, start, end) = (
                        filler.text.clone(),
                        filler.start.unwrap_or(0.0),
                        filler.end.unwrap_or(0.0),
                    );
                    let label_word = text_word.clone();
                    button()
                        .on_press(move || asr::play_from(start))
                        .accessibility_label(move || {
                            SharedString::from(format!("Play from {label_word}"))
                        })
                        .flex_row()
                        .items_center()
                        .gap_1p5()
                        .px_2p5()
                        .py_1()
                        .rounded(px(8.0))
                        .border_1()
                        .border_color(move || palette::danger().opacity(0.3))
                        .bg(move || palette::danger().opacity(0.1))
                        .child(
                            text(text_word)
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(palette::text()),
                        )
                        .child(text_mono(
                            move || SharedString::from(format!("{start:.2}s–{end:.2}s")),
                            10.0,
                            move || palette::danger().opacity(0.85),
                        ))
                }))
                .into_element()
        })
}

/// A word of the said-vs-written diff: whether the clean read removed it
/// or wrote it, and when it was said.
#[derive(Debug, Clone)]
struct DiffWord {
    /// A filler the clean read left out.
    removed: bool,
    /// A word only the clean read has.
    inserted: bool,
    /// The word.
    text: String,
    /// When it was said, when the timestamps place it.
    time: Option<(f64, f64)>,
}

/// The web Studio's "Verbatim vs Clean Interactive Diff": each word in its
/// kind's colour — the removed fillers struck through in red, the
/// normalized words green — pressed to play from where it was said, the
/// word playing in the brand's colour. Without a diff, the words themselves.
fn interactive_diff(diff: &[DiffSegment], words: &[WordTimestamp]) -> impl IntoElement {
    let removed_ink = AdaptiveColor::rgb(0x00B9_1C1C, 0x00F8_7171);
    let removed_bg = AdaptiveColor::rgb(0x00EF_4444, 0x00EF_4444).opacity(0.15);
    let inserted_ink = AdaptiveColor::rgb(0x0004_7857, 0x006E_E7B7);
    let inserted_bg = AdaptiveColor::rgb(0x0010_B981, 0x0010_B981).opacity(0.15);
    let segments: Vec<DiffWord> = diff_words(diff, words);
    view()
        .flex_col()
        .gap_2()
        .w_full()
        .pt_2()
        .border_t_1()
        .border_t_color(palette::border())
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    text("Verbatim vs Clean Interactive Diff (click any word to seek)")
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::text()),
                )
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(legend_chip("Removed filler", removed_ink, removed_bg, true))
                        .child(legend_chip("Normalized", inserted_ink, inserted_bg, false)),
                ),
        )
        .child(
            view().flex_row().flex_wrap().gap_1().children(
                segments
                    .into_iter()
                    .enumerate()
                    .map(|(index, word)| diff_word_chip(index, word)),
            ),
        )
}

/// The diff's words: the server's diff, or the words themselves when it
/// gave none, as the web's.
fn diff_words(diff: &[DiffSegment], words: &[WordTimestamp]) -> Vec<DiffWord> {
    if diff.is_empty() {
        return words
            .iter()
            .map(|word| DiffWord {
                removed: false,
                inserted: false,
                text: word.text.clone(),
                time: Some((word.start, word.end)),
            })
            .collect();
    }
    diff.iter()
        .map(|segment| {
            let kind = segment.kind.to_ascii_lowercase();
            DiffWord {
                removed: matches!(kind.as_str(), "removed" | "delete"),
                inserted: matches!(kind.as_str(), "inserted" | "insert"),
                text: segment.text.clone(),
                time: segment.start.zip(segment.end),
            }
        })
        .collect()
}

/// One word of the diff: a green tag when only the clean read has it, else
/// a button that plays from where it was said, struck through in red when
/// it was removed, tinted while it plays.
fn diff_word_chip(index: usize, word: DiffWord) -> impl IntoElement {
    let removed_ink = AdaptiveColor::rgb(0x00B9_1C1C, 0x00F8_7171);
    let removed_bg = AdaptiveColor::rgb(0x00EF_4444, 0x00EF_4444).opacity(0.15);
    let removed_active = AdaptiveColor::rgb(0x00DC_2626, 0x00DC_2626);
    let inserted_ink = AdaptiveColor::rgb(0x0004_7857, 0x006E_E7B7);
    let inserted_bg = AdaptiveColor::rgb(0x0010_B981, 0x0010_B981).opacity(0.15);
    let key = format!("{index}");
    let DiffWord {
        removed,
        inserted,
        text: word,
        time,
    } = word;
    if inserted {
        return view()
            .key(key)
            .rounded(px(6.0))
            .px_1p5()
            .py_0p5()
            .bg(move || inserted_bg)
            .child(text(word).text_sm().text_color(move || inserted_ink))
            .into_element();
    }
    let start = time.map(|(start, _)| start);
    let active = move || {
        time.is_some_and(|(start, end)| {
            let now = crate::ui::playback::position_of(asr::PLAYER_ID);
            now >= start && now <= end
        })
    };
    let label = word.clone();
    let ink = if removed {
        removed_ink
    } else {
        palette::text()
    };
    let tinted = active;
    button()
        .key(key)
        .on_press(move || {
            if let Some(start) = start {
                asr::play_from(start);
            }
        })
        .accessibility_label(move || SharedString::from(format!("Play from {label}")))
        .rounded(px(6.0))
        .px(if removed { px(1.5) } else { px(1.0) })
        .py_0p5()
        .when(removed, |button| button.bg(move || removed_bg))
        .style_when(active, move |style| {
            style.bg(if removed {
                removed_active
            } else {
                palette::accent()
            })
        })
        .child(
            text(word)
                .text_sm()
                .when(removed, Styled::line_through)
                .text_color(move || if tinted() { palette::segment() } else { ink }),
        )
        .into_element()
}

/// A legend chip: the words in their colour over their tint, struck through
/// when `struck`.
fn legend_chip(
    words: &'static str,
    ink: AdaptiveColor,
    bg: AdaptiveColor,
    struck: bool,
) -> impl IntoElement {
    view()
        .rounded(px(4.0))
        .px_1p5()
        .py_0p5()
        .bg(move || bg)
        .child(
            text(words)
                .text_size(px(10.0))
                .when(struck, Styled::line_through)
                .text_color(move || ink),
        )
}

fn align_result(align: &AlignResult) -> impl IntoElement {
    let warning = align.alignment_warning.clone();
    let unaligned = align.unaligned_words.clone();
    let words_list = align.words.clone();
    let duration = align.metrics.and_then(|metrics| metrics.audio_duration_s);
    let count = align.words.len();
    card(
        "Script placed",
        view()
            .flex_col()
            .gap_3()
            .w_full()
            .child(selectable(&align.text))
            .child(metrics_line(align.metrics, duration, count))
            .child(when(!unaligned.is_empty(), move || {
                text(format!("Not placed: {}", unaligned.join(", ")))
                    .text_xs()
                    .text_color(move || theme().muted_foreground)
            }))
            .child(when(warning.is_some(), move || {
                text(warning.clone().unwrap_or_default())
                    .text_xs()
                    .text_color(move || theme().destructive)
            }))
            .child(when(!words_list.is_empty(), move || {
                words(words_list.clone())
            })),
    )
}

fn card(title: &'static str, body: impl IntoElement) -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .p_4()
        .w_full()
        .rounded(move || theme().radius)
        .bg(move || theme().card)
        .border_1()
        .border_color(move || theme().border)
        .items_start()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .w_full()
                .child(
                    text(title)
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(move || theme().foreground),
                )
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .child(when(
                            move || asr::asr().with(|state| state.copied),
                            || pill("copied", || Tone::Accent),
                        ))
                        .child(when(
                            move || asr::asr().with(|state| state.audio.is_some()),
                            || {
                                ghost_icon_button(IconName::Play, "Play the audio", || {
                                    asr::play_from(0.0);
                                })
                            },
                        ))
                        .child(when(
                            move || asr::asr().with(AsrState::has_result),
                            || {
                                web::border_button(
                                    "Copy",
                                    Some(IconName::Copy),
                                    asr::copy_result,
                                    || false,
                                )
                            },
                        ))
                        .child(when(
                            move || asr::asr().with(|state| !asr::active_words(state).is_empty()),
                            || {
                                web::border_button(
                                    "SRT",
                                    Some(IconName::Download),
                                    || asr::save_subtitles(false),
                                    || false,
                                )
                            },
                        ))
                        .child(when(
                            move || asr::asr().with(|state| !asr::active_words(state).is_empty()),
                            || {
                                web::border_button(
                                    "VTT",
                                    Some(IconName::Download),
                                    || asr::save_subtitles(true),
                                    || false,
                                )
                            },
                        ))
                        .child(when(
                            move || asr::asr().with(AsrState::has_result),
                            || web::border_button("TXT", None, asr::save_transcript, || false),
                        ))
                        .child(when(
                            move || asr::asr().with(AsrState::has_result),
                            || web::border_button("JSON", None, asr::save_json, || false),
                        )),
                ),
        )
        .child(body)
}

/// The words as they can be selected and copied.
fn selectable(text_value: &str) -> impl IntoElement {
    let text_value = text_value.to_owned();
    text_view()
        .markdown(move || Some(SharedString::from(text_value.clone())))
        .selectable(true)
        .gap_2()
        .text_size(px(14.0))
        .line_height(px(28.0))
        .font_family(crate::ui::parts::SERIF)
        .text_color(move || theme().foreground)
        .w_full()
}

/// The result's telemetry: how many words, how long, and what it cost the
/// server (realtime factor, encoder, decoder, alignment, total), each as the
/// web Studio words it and only when the server said it.
fn metrics_line(
    metrics: Option<TranscriptMetrics>,
    duration: Option<f64>,
    count: usize,
) -> impl IntoElement {
    let mut parts = vec![format!("{count} words")];
    if let Some(duration) = duration {
        parts.push(format!("{duration:.1} s of audio"));
    }
    parts.extend(metrics.map_or_else(Vec::new, TranscriptMetrics::telemetry));
    let line = parts.join(" · ");
    text(line)
        .text_xs()
        .text_color(move || theme().muted_foreground)
}

/// The words with their times, as the web Studio's chips: each a press that
/// plays the audio from the word, the one playing in the brand's colour;
/// wrapped in a scroll, so a long transcript stays inside its card.
fn words(words: Vec<WordTimestamp>) -> impl IntoElement {
    let rows: Vec<(usize, String, String, f64, f64)> = words
        .into_iter()
        .enumerate()
        .map(|(index, word)| {
            (
                index,
                word.text.clone(),
                format!("{:.2}s", word.start),
                word.start,
                word.end,
            )
        })
        .collect();
    scroll()
        .max_h(px(320.0))
        .child(view().flex_row().flex_wrap().gap_1p5().child(each(
            move || rows.clone(),
            |row| row.0,
            |row, _| {
                let current = move || {
                    let now = crate::ui::playback::position_of(asr::PLAYER_ID);
                    let (start, end) = row.with(|(_, _, _, start, end)| (*start, *end));
                    now >= start && now <= end
                };
                let word = move || row.with(|(_, word, _, _, _)| word.clone());
                button()
                    .on_press(move || asr::play_from(row.with(|(_, _, _, start, _)| *start)))
                    .accessibility_label(move || {
                        SharedString::from(format!("Play from {}", word()))
                    })
                    .flex_row()
                    .items_baseline()
                    .gap_1()
                    .px_2()
                    .py_1()
                    .rounded(px(8.0))
                    .border_1()
                    .border_color(palette::border)
                    .bg(palette::card)
                    .style_when(current, |style| {
                        style.bg(palette::accent()).border_color(palette::accent())
                    })
                    .child(text(word).text_xs().text_color(move || {
                        if current() {
                            palette::segment()
                        } else {
                            palette::text()
                        }
                    }))
                    .child(
                        text(move || row.with(|(_, _, time, _, _)| time.clone()))
                            .text_size(px(9.0))
                            .font_family(crate::ui::parts::MONO)
                            .text_color(move || {
                                if current() {
                                    palette::segment().opacity(0.85)
                                } else {
                                    palette::text_muted()
                                }
                            }),
                    )
            },
        )))
}
