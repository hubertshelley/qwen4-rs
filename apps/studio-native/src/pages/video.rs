//! The Video page: what to show and how, on the left; the clip shown and
//! the stages of the one rendering, in the middle; the clips the server
//! kept, to show again, start from or delete, on the right.

use std::{cmp::Ordering, rc::Rc};

use nsh_base::{button, theme};
use nsh_core::prelude::*;

use crate::{
    api::media::VideoQuality,
    store::video::{self, VideoEntry, VideoState},
    ui::{
        controls::{ghost_icon_button, ghost_row_button, secondary_button, toggle_field},
        form::{bound_area, bound_field},
        icons::{IconName, Tint, icon},
        palette,
        parts::{self, MONO, job_progress},
        web,
    },
};

pub fn video_page() -> impl IntoElement {
    video::load();
    view()
        .flex_1()
        .min_h_0()
        .flex_row()
        .child(form())
        .child(stage())
        .child(gallery())
}

/// The column's head: the serif title, what the model is, and its badge.
fn column_head() -> impl IntoElement {
    view()
        .w_full()
        .flex_row()
        .items_start()
        .justify_between()
        .gap_2()
        .p_4()
        .border_b_1()
        .border_b_color(palette::border_soft())
        .child(
            view()
                .flex_1()
                .min_w_0()
                .flex_col()
                .gap_0p5()
                .items_start()
                .child(
                    text("LTX-2.5 Video Studio")
                        .text_size(px(16.0))
                        .font_family(parts::SERIF)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::text()),
                )
                .child(
                    text("Joint 22B DiT video + synchronized 48 kHz stereo audio")
                        .text_size(px(11.0))
                        .number_of_lines(2)
                        .text_color(palette::text_muted()),
                ),
        )
        .child(view().flex_shrink_0().child(web::mono_badge(move || {
            SharedString::from(video::model_id())
        })))
}
fn form() -> impl IntoElement {
    view()
        .w(px(340.0))
        .flex_col()
        .min_h_0()
        .flex_shrink_0()
        .bg(palette::card())
        .border_r_1()
        .border_r_color(palette::border_page())
        .overflow_hidden()
        .child(column_head())
        .child(
            scroll().flex_1().child(
                view()
                    .w_full()
                    .flex_col()
                    .gap_3()
                    .p_4()
                    .child(
                        view()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                text("Prompt")
                                    .text_sm()
                                    .text_color(move || theme().foreground),
                            )
                            .child(
                                text("⌘+Enter to generate")
                                    .text_xs()
                                    .text_color(move || theme().muted_foreground),
                            ),
                    )
                    .child(bound_area(
                        video::video,
                        "Describe camera motion, lighting, subject, and ambient sound…",
                        120.0,
                        |state| state.prompt.clone(),
                        |state, value| state.prompt = value,
                    ))
                    .child(preset_chips())
                    .child(field_label("Quality / Speed Preset"))
                    .child(quality_cards())
                    .child(size_and_frames())
                    .child(final_output())
                    .child(toggle_card(
                        "Two-Stage ×2 Spatial Upscale",
                        "Upscale Stage-1 latents ×2 and refine high-frequency detail",
                        || video::video().with(|state| state.two_stage),
                        |on| video::update(move |state| state.two_stage = on),
                        || true,
                    ))
                    .child(toggle_card(
                        "Fast 2-Step Stage-2 Refinement",
                        "Distilled 2-step sigma schedule (~33% faster Stage-2)",
                        || video::video().with(|state| state.fast_stage2),
                        |on| video::update(move |state| state.fast_stage2 = on),
                        || video::video().with(|state| state.two_stage),
                    ))
                    .child(toggle_card(
                        "Synchronized 48 kHz Stereo Audio",
                        "Joint audio-video DiT generation muxed directly into MP4",
                        || video::video().with(|state| state.enable_audio),
                        |on| video::update(move |state| state.enable_audio = on),
                        || true,
                    ))
                    .child(image_to_video())
                    .child(when(
                        move || video::video().with(|state| state.error.is_some()),
                        || {
                            text(move || {
                                video::video().with(|state| state.error.clone().unwrap_or_default())
                            })
                            .text_xs()
                            .text_color(move || theme().destructive)
                        },
                    ))
                    // The stages and the progress show on the stage, over the clip.
                    .child(actions()),
            ),
        )
}

/// Whether a clip can be asked for now: the prompt says something, and no
/// clip is being rendered.
fn can_generate() -> bool {
    video::video().with(|state| !state.busy() && !state.prompt.trim().is_empty())
}

/// Generate, kept in its place while a clip renders (then dimmed, saying so,
/// with a spinner), and inert while the prompt is blank; Cancel beside it
/// while one renders, as the web Studio's row.
fn actions() -> impl IntoElement {
    let busy = move || video::video().with(VideoState::busy);
    let ready = move || can_generate();
    view()
        .w_full()
        .flex_row()
        .items_center()
        .gap_2()
        .child(
            button()
                .on_press(move || {
                    let _ = video::generate();
                })
                .disabled(move || !ready())
                .accessibility_label(move || {
                    SharedString::from(if busy() {
                        "Generating…"
                    } else {
                        "Generate Video"
                    })
                })
                .flex_1()
                .min_w_0()
                .flex_row()
                .items_center()
                .justify_center()
                .gap_2()
                .px_4()
                .py_2()
                .rounded(move || theme().radius)
                .bg(move || theme().primary)
                .opacity(move || if ready() { 1.0_f32 } else { 0.5_f32 })
                .disabled_style(|style| style.opacity(0.5))
                .child(when(busy, spinner))
                .child(
                    text(move || {
                        SharedString::from(if busy() {
                            "Generating…"
                        } else {
                            "Generate Video"
                        })
                    })
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .number_of_lines(1)
                    .text_color(move || theme().primary_foreground),
                ),
        )
        .child(when(busy, || {
            button()
                .on_press(video::cancel)
                .accessibility_label("Cancel the render")
                .px_3()
                .py_2()
                .flex_shrink_0()
                .rounded(move || theme().radius)
                .border_1()
                .border_color(move || theme().destructive.opacity(0.4))
                .bg(move || theme().destructive.opacity(0.1))
                .active(|s| s.opacity(0.6))
                .child(
                    text("Cancel")
                        .text_sm()
                        .text_color(move || theme().destructive),
                )
        }))
}

/// A glyph turning in place while it is shown: the web Studio's spinner.
fn spinner() -> impl IntoElement {
    const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    let frame = signal(0_usize);
    let turning = frame;
    // The glyph is shown only while a clip renders; the turns stop with it.
    drop(spawn(async move {
        let mut tick = 0_usize;
        while video::video().with(VideoState::busy) {
            turning.set(tick % FRAMES.len());
            tick += 1;
            timer(std::time::Duration::from_millis(90)).await;
        }
    }));
    text(move || SharedString::from(FRAMES[frame.get()]))
        .text_sm()
        .text_color(move || theme().primary_foreground)
}

/// The frames a clip starts and ends at, the loop, and the frame rate: what
/// the web Studio leaves out and the server takes.
fn image_to_video() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(field_label("Image-to-video (optional)"))
        .child(frame_row("First frame", true))
        .child(frame_row("Last frame", false))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(view().flex_1().min_w_0().child(toggle_field(
                    "Loop the first frame",
                    || video::video().with(|state| state.loop_image),
                    |on| video::update(move |state| state.loop_image = on),
                )))
                .child(view().flex_shrink_0().child(fps_field())),
        )
}

/// The Stage-1 size and the frames, then the seed and the context, as the
/// web Studio's two rows of two.
fn size_and_frames() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(
            view()
                .flex_row()
                .gap_2()
                .items_start()
                .child(view().flex_1().child(field_label("Stage-1 Resolution")))
                .child(view().flex_1().child(field_label("Frames @ 24 fps"))),
        )
        .child(
            view()
                .flex_row()
                .gap_2()
                .items_start()
                .child(view().flex_1().child(size_choice()))
                .child(view().flex_1().child(frames_choice())),
        )
        .child(
            view()
                .flex_row()
                .gap_2()
                .items_start()
                .child(view().flex_1().child(seed_field()))
                .child(view().flex_1().child(context_choice())),
        )
}

/// A field's name above it.
fn field_label(label: &'static str) -> impl IntoElement {
    text(label)
        .text_xs()
        .text_color(move || theme().muted_foreground)
}

fn preset_chips() -> impl IntoElement {
    view()
        .flex_row()
        .flex_wrap()
        .gap_1()
        .children(video::PROMPT_PRESETS.iter().map(|(label, prompt)| {
            let prompt = *prompt;
            web::chip(
                label,
                || false,
                move || video::update(move |state| prompt.clone_into(&mut state.prompt)),
            )
        }))
}

fn quality_cards() -> impl IntoElement {
    view()
        .flex_row()
        .gap_2()
        .children(VideoQuality::ALL.into_iter().map(|quality| {
            let on = move || video::video().with(|state| state.quality) == quality;
            button()
                .on_press(move || video::pick_quality(quality))
                .accessibility_label(format!("Quality {}", quality.label()))
                .flex_col()
                .items_start()
                .gap_0p5()
                .flex_1()
                .p_2p5()
                .rounded(px(12.0))
                .border_1()
                .border_color(move || {
                    if on() {
                        palette::accent()
                    } else {
                        palette::border()
                    }
                })
                .style_when(on, |style| style.bg(palette::accent().opacity(0.12)))
                .style_when(move || !on(), |style| style.bg(palette::card()))
                .child(
                    text(quality.label())
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::text()),
                )
                .child(
                    text(quality.summary())
                        .text_size(px(10.0))
                        .font_family(MONO)
                        .text_color(palette::text_subtle()),
                )
        }))
}

/// The seed, with the die beside it.
fn seed_field() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .child(view().flex_1().child(bound_field(
            video::video,
            "Seed",
            |state| state.seed.clone(),
            |state, value| state.seed = value,
        )))
        .child(view().pt(px(20.0)).child(ghost_icon_button(
            IconName::Refresh,
            "Pick another seed",
            video::randomize_seed,
        )))
}

/// The frame rate, as typed (the web's is fixed at 24).
fn fps_field() -> impl IntoElement {
    view().w(px(96.0)).child(bound_field(
        video::video,
        "FPS",
        |state| state.frame_rate.clone(),
        |state, value| state.frame_rate = value,
    ))
}

/// What the clip will be, as the web's Final Output box.
fn final_output() -> impl IntoElement {
    let state = move || video::video().get();
    view()
        .w_full()
        .flex_row()
        .items_center()
        .gap_3()
        .p_3()
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border)
        .bg(palette::card)
        .child(
            view().flex_shrink_0().child(
                text("Final\nOutput")
                    .text_xs()
                    .font_family(MONO)
                    .text_color(palette::text_muted),
            ),
        )
        .child(
            text(move || {
                let state = state();
                let (width, height) = state.final_size();
                let stage_name = if !state.two_stage {
                    "1-stage"
                } else if state.fast_stage2 {
                    "2-step S2"
                } else {
                    "3-step S2"
                };
                #[allow(clippy::cast_precision_loss)] // a short clip's frames
                let seconds = state.frames() as f32 / state.fps();
                format!(
                    "{width}×{height} · {}f ({seconds:.1}s) · {stage_name} · ctx {}",
                    state.frames(),
                    state.text_context_len.trim()
                )
            })
            .flex_1()
            .min_w_0()
            .number_of_lines(2)
            .text_xs()
            .font_family(MONO)
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(palette::text),
        )
}

/// A switch with its name and a line under it, as the web's toggle cards.
fn toggle_card(
    title: &'static str,
    description: &'static str,
    on: impl Fn() -> bool + 'static,
    set: impl Fn(bool) + 'static,
    enabled: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    let enabled = Rc::new(enabled);
    let is_on = Rc::new(on);
    let tint_on = is_on.clone();
    let shown = is_on.clone();
    let press_enabled = enabled.clone();
    let press_on = is_on.clone();
    view()
        .flex_row()
        .items_start()
        .justify_between()
        .gap_3()
        .p_3()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || theme().border)
        .bg(move || theme().card)
        .opacity(move || if enabled() { 1.0_f32 } else { 0.5_f32 })
        .child(
            view()
                .flex_col()
                .gap_0p5()
                .items_start()
                .flex_1()
                .child(
                    text(title)
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(move || theme().foreground),
                )
                .child(
                    text(description)
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                ),
        )
        .child(
            view()
                .size(px(20.0))
                .items_center()
                .justify_center()
                .rounded(px(4.0))
                .border_1()
                .border_color(move || {
                    if tint_on() {
                        theme().primary
                    } else {
                        theme().input
                    }
                })
                .bg(move || {
                    if is_on() {
                        theme().primary
                    } else {
                        theme().card
                    }
                })
                .child(when(
                    move || shown(),
                    move || {
                        text("✓")
                            .text_size(px(12.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(move || theme().primary_foreground)
                    },
                )),
        )
        .on_press(move || {
            if press_enabled() {
                set(!press_on());
            }
        })
}

/// Where a stage stands in the strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StageStand {
    /// Behind the job: ticked, in green.
    Done,
    /// The one it is on: in the brand's color.
    Active,
    /// Still to come: faint.
    Pending,
}

impl StageStand {
    fn colors(self) -> (AdaptiveColor, AdaptiveColor, AdaptiveColor) {
        // The strip lies over the near-black stage in both appearances.
        match self {
            StageStand::Done => (
                AdaptiveColor::rgb(0x0010_B981, 0x0010_B981).opacity(0.4),
                AdaptiveColor::rgb(0x0010_B981, 0x0010_B981).opacity(0.15),
                AdaptiveColor::rgb(0x006E_E7B7, 0x006E_E7B7),
            ),
            StageStand::Active => (
                palette::accent().opacity(0.6),
                palette::accent().opacity(0.2),
                AdaptiveColor::rgb(0x00F4_B49E, 0x00F4_B49E),
            ),
            StageStand::Pending => (
                stage_text().opacity(0.1),
                stage_text().opacity(0.05),
                AdaptiveColor::rgb(0x0071_717A, 0x0071_717A),
            ),
        }
    }
}

/// The three stages of the render, even in width: the ones done ticked in
/// green, the one it is on in the brand's color, the rest faint, as the web
/// Studio's strip over the clip.
fn stage_strip() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .w_full()
        .child(each(
            || {
                video::STAGES
                    .iter()
                    .enumerate()
                    .map(|(index, label)| (index, SharedString::from(*label)))
                    .collect::<Vec<_>>()
            },
            |(index, _)| *index,
            |item, _| {
                let phase = move || {
                    video::video()
                        .with(|state| state.job.as_ref().map(video::stage_phase))
                        .unwrap_or(usize::MAX)
                };
                let stand = {
                    move || {
                        let (index, _) = item.get();
                        match phase().cmp(&index) {
                            Ordering::Greater => StageStand::Done,
                            Ordering::Equal => StageStand::Active,
                            Ordering::Less => StageStand::Pending,
                        }
                    }
                };
                let tint = stand;
                view()
                    .flex_1()
                    .min_w_0()
                    .items_center()
                    .px_2p5()
                    .py_1p5()
                    .rounded(px(8.0))
                    .border_1()
                    .border_color(move || tint().colors().0)
                    .bg(move || tint().colors().1)
                    .child(
                        text(move || {
                            let (index, label) = item.get();
                            SharedString::from(if phase() > index {
                                format!("✓ {label}")
                            } else {
                                label.to_string()
                            })
                        })
                        .text_size(px(11.0))
                        .font_weight(FontWeight::MEDIUM)
                        .number_of_lines(1)
                        .text_color(move || stand().colors().2),
                    )
            },
        ))
}

/// The Stage-1 size a clip is made at.
fn size_choice() -> impl IntoElement {
    web::small_choice(
        move || {
            Some(SharedString::from(video::video().with(|state| {
                video::SIZE_PRESETS
                    .get(state.size)
                    .map_or("256×384 (Fast HD)", |(label, _, _)| *label)
            })))
        },
        video::SIZE_PRESETS
            .iter()
            .map(|(label, _, _)| (SharedString::from(*label), SharedString::from(*label)))
            .collect(),
        "Size",
        "Stage-1 Resolution",
        |picked: &SharedString| {
            if let Some(index) = video::SIZE_PRESETS
                .iter()
                .position(|(label, _, _)| *label == picked.as_str())
            {
                video::update(move |state| state.size = index);
            }
        },
    )
}

/// The frame count a clip is made of, among the Studio's presets.
fn frames_choice() -> impl IntoElement {
    web::small_choice(
        move || {
            let frames = video::video().with(|state| state.num_frames.clone());
            video::FRAME_PRESETS
                .iter()
                .find(|(count, _)| count.to_string() == frames)
                .map(|(_, label)| SharedString::from(*label))
        },
        video::FRAME_PRESETS
            .iter()
            .map(|(_, label)| (SharedString::from(*label), SharedString::from(*label)))
            .collect(),
        "Frames",
        "Frames @ 24 fps",
        |picked: &SharedString| {
            if let Some((count, _)) = video::FRAME_PRESETS
                .iter()
                .find(|(_, label)| *label == picked.as_str())
            {
                let frames = count.to_string();
                video::update(move |state| state.num_frames = frames);
            }
        },
    )
}

/// How much of the prompt the text encoder reads, in tokens.
fn context_choice() -> impl IntoElement {
    web::small_choice(
        move || {
            let context = video::video().with(|state| state.text_context_len.trim().to_owned());
            video::CTX_PRESETS
                .iter()
                .find(|tokens| tokens.to_string() == context)
                .map(|tokens| SharedString::from(format!("{tokens} tokens")))
        },
        video::CTX_PRESETS
            .iter()
            .map(|tokens| {
                (
                    SharedString::from(tokens.to_string()),
                    SharedString::from(format!("{tokens} tokens")),
                )
            })
            .collect(),
        "Text context",
        "Text Context",
        |picked: &SharedString| {
            if let Some(tokens) = video::CTX_PRESETS
                .iter()
                .find(|tokens| tokens.to_string() == picked.as_str())
            {
                let context = tokens.to_string();
                video::update(move |state| state.text_context_len = context);
            }
        },
    )
}

/// A frame's picker: the button, what was picked, and a way to drop it.
fn frame_row(label: &'static str, first: bool) -> impl IntoElement {
    let pick = move || {
        if first {
            video::pick_first_frame();
        } else {
            video::pick_last_frame();
        }
    };
    let picked = move || {
        video::video().with(|state| {
            if first {
                state.first_frame.clone()
            } else {
                state.last_frame.clone()
            }
        })
    };
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(secondary_button(label, pick))
        .child(
            text(move || picked().map_or_else(|| "none: text only".to_owned(), |frame| frame.name))
                .text_xs()
                .number_of_lines(1)
                .flex_1()
                .text_color(move || theme().muted_foreground),
        )
        .child(when(
            move || picked().is_some(),
            move || {
                ghost_icon_button(IconName::Trash, "Drop the frame", move || {
                    video::update(move |state| {
                        if first {
                            state.first_frame = None;
                        } else {
                            state.last_frame = None;
                        }
                    });
                })
            },
        ))
}

/// The stage behind a clip: near-black in both appearances, as the web's
/// cinema stage is.
fn stage_bg() -> AdaptiveColor {
    AdaptiveColor::rgb(0x0014_1413, 0x000F_0F0E)
}

/// Words on the stage.
fn stage_text() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00F4_F3EE, 0x00F4_F3EE)
}

fn stage() -> impl IntoElement {
    view()
        .flex_1()
        .flex_col()
        .min_h_0()
        .rounded(move || theme().radius)
        .bg(stage_bg())
        .overflow_hidden()
        .child(
            view()
                .flex_1()
                .min_h_0()
                .relative()
                .items_center()
                .justify_center()
                .p_4()
                .child(dynamic(move || {
                    let Some(clip) = video::video().with(|state| state.shown().cloned()) else {
                        return empty_stage().into_element();
                    };
                    video(clip.url())
                        .controls(true)
                        .repeat(true)
                        .paused(false)
                        .w_full()
                        .max_w(px(760.0))
                        .aspect_ratio(16.0 / 9.0)
                        .rounded(move || theme().radius)
                        .into_element()
                })),
        )
        // The stages and the progress float over the clip, near-black
        // on the near-black stage, as the web Studio's frosted card.
        .child(when(
            move || video::video().with(VideoState::busy),
            || {
                view()
                    .absolute()
                    .left(px(24.0))
                    .right(px(24.0))
                    .bottom(px(24.0))
                    .z_index(10)
                    .flex_col()
                    .gap_3()
                    .p_4()
                    .rounded(px(16.0))
                    .border_1()
                    .border_color(move || stage_text().opacity(0.15))
                    .bg(AdaptiveColor::rgb(0x0016_1616, 0x0016_1616).opacity(0.85))
                    .child(stage_strip())
                    .child(job_progress(move || {
                        video::video().with(|state| state.job.clone())
                    }))
            },
        ))
        .child(
            view()
                .flex_col()
                .gap_2()
                .p_3()
                .bg(stage_bg())
                .child(dynamic(move || {
                    let Some(clip) = video::video().with(|state| state.shown().cloned()) else {
                        return view().into_element();
                    };
                    meta_bar(&clip).into_element()
                })),
        )
}

fn empty_stage() -> impl IntoElement {
    view()
        .flex_col()
        .items_center()
        .justify_center()
        .gap_2()
        .py(px(40.0))
        .child(
            text("LTX-2.5 Cinema Stage")
                .text_size(px(20.0))
                .font_family(crate::ui::parts::SERIF)
                .text_color(stage_text),
        )
        .child(
            text(move || {
                let device = crate::store::runtime().with(|state| {
                    state.status.as_ref().map_or_else(
                        || "local GPU".to_owned(),
                        |status| status.device_name.clone(),
                    )
                });
                format!(
                    "Choose a scene preset or describe your shot on the left, then press ⌘+Enter \
                     to render native joint audio-video MP4 on {device}."
                )
            })
            .text_sm()
            .text_center()
            .max_w(px(420.0))
            .text_color(move || stage_text().opacity(0.7)),
        )
}

fn meta_bar(clip: &VideoEntry) -> impl IntoElement {
    let id = clip.id().to_owned();
    let facts = clip_facts(clip);
    view()
        .flex_row()
        .items_center()
        .gap_3()
        .child(
            view()
                .flex_col()
                .gap_0p5()
                .items_start()
                .flex_1()
                .min_w_0()
                .child(
                    text(clip.shows().to_owned())
                        .text_sm()
                        .number_of_lines(2)
                        .text_color(stage_text),
                )
                .child(
                    text(facts)
                        .text_xs()
                        .font_family(MONO)
                        .text_color(move || stage_text().opacity(0.7)),
                ),
        )
        .child(
            button()
                .on_press(move || video::reuse_entry(&id))
                .accessibility_label("Reuse Seed")
                .flex_row()
                .items_center()
                .gap_1()
                .px_3()
                .py_1p5()
                .rounded(move || theme().radius)
                .border_1()
                .border_color(move || stage_text().opacity(0.3))
                .active(|s| s.opacity(0.7))
                .child(text("Reuse Seed").text_xs().text_color(stage_text)),
        )
        .child(
            button()
                .on_press(video::save_shown)
                .accessibility_label("Save the clip as a file")
                .flex_row()
                .items_center()
                .gap_1()
                .px_3()
                .py_1p5()
                .rounded(move || theme().radius)
                .bg(move || theme().primary)
                .active(|s| s.opacity(0.7))
                .child(
                    icon()
                        .name(IconName::Download)
                        .size(12.0)
                        .tint(move || Tint::from(theme().primary_foreground)),
                )
                .child(
                    text("Download MP4")
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(move || theme().primary_foreground),
                ),
        )
}

/// `{size} · {frames}f @ {fps}fps · seed {seed} · {secs}s · 48kHz Stereo ·
/// Metal 4 NAX`, each part only once the server noted it.
fn clip_facts(clip: &VideoEntry) -> String {
    let meta = &clip.meta;
    let mut facts = Vec::new();
    if let Some(size) = meta.size() {
        facts.push(size);
    }
    if let Some(frames) = meta.num_frames {
        // A frame rate is a small whole number (24); the server sends 24.0,
        // and the Studio's 24 stands in when it sent none.
        #[allow(clippy::cast_possible_truncation)]
        let fps = meta.rate() as i64;
        facts.push(format!("{frames}f @ {fps}fps"));
    }
    if let Some(seed) = meta.seed {
        facts.push(format!("seed {seed}"));
    }
    if let Some(secs) = meta.generation_secs {
        facts.push(format!("{secs:.1}s"));
    }
    facts.push(if meta.enable_audio == Some(false) {
        "Silent".to_owned()
    } else {
        "48kHz Stereo".to_owned()
    });
    if meta.metal4_nax == Some(true) {
        facts.push("Metal 4 NAX".to_owned());
    }
    facts.join(" · ")
}

/// The clips the server kept: the one shown marked, each one click to show
/// and with a way to delete it.
fn gallery() -> impl IntoElement {
    view().w(px(300.0)).flex_col().min_h_0().gap_2().child(
        view()
            .flex_col()
            .flex_1()
            .min_h_0()
            .gap_2()
            .p_4()
            .rounded(move || theme().radius)
            .bg(move || theme().card)
            .border_1()
            .border_color(move || theme().border)
            .child(
                view()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        text(move || {
                            format!(
                                "Gallery ({})",
                                video::video().with(|state| state.history.len())
                            )
                        })
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(move || theme().foreground),
                    )
                    .child(ghost_icon_button(
                        IconName::Refresh,
                        "Refresh the gallery",
                        video::refresh_history,
                    )),
            )
            .child(when(
                move || video::video().with(|state| state.history.is_empty()),
                || {
                    text("Generated videos will appear here.")
                        .text_sm()
                        .text_color(move || theme().muted_foreground)
                },
            ))
            .child(
                scroll()
                    .flex_1()
                    .child(view().flex_col().gap_2().child(each(
                        || {
                            video::video().with(|state| {
                                state
                                    .history
                                    .iter()
                                    .map(|entry| entry.id().to_owned())
                                    .collect::<Vec<_>>()
                            })
                        },
                        Clone::clone,
                        |id, _| gallery_row(id),
                    ))),
            ),
    )
}
fn gallery_row(id: ReadSignal<String>) -> impl IntoElement {
    let entry = move || {
        video::video().with(|state| {
            state
                .history
                .iter()
                .find(|entry| entry.id() == id.get())
                .cloned()
        })
    };
    let shown = move || {
        video::video().with(|state| state.shown().is_some_and(|clip| clip.id() == id.get()))
    };
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .child(
            button()
                .on_press(move || video::select_entry(&id.get_untracked()))
                .flex_1()
                .min_w_0()
                .flex_col()
                .items_start()
                .gap_0p5()
                .p_2p5()
                .rounded(px(12.0))
                .border_1()
                .border_color(move || {
                    if shown() {
                        palette::accent()
                    } else {
                        palette::border_soft()
                    }
                })
                .style_when(shown, |style| style.bg(palette::accent().opacity(0.1)))
                .style_when(move || !shown(), |style| style.bg(palette::inner()))
                .accessibility_label(move || {
                    SharedString::from(entry().map_or_else(
                        || "Show the clip".to_owned(),
                        |clip| {
                            format!("Show {}", clip.shows().chars().take(40).collect::<String>())
                        },
                    ))
                })
                .child(
                    text(move || entry().map_or_else(String::new, |clip| clip.headline()))
                        .text_size(px(10.0))
                        .font_family(MONO)
                        .number_of_lines(1)
                        .text_color(palette::text_subtle()),
                )
                .child(
                    text(move || {
                        entry().map_or_else(String::new, |clip| {
                            clip.shows().chars().take(60).collect::<String>()
                        })
                    })
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .number_of_lines(2)
                    .text_color(palette::text()),
                )
                .child(
                    text(move || entry().map_or_else(String::new, |clip| gallery_footnote(&clip)))
                        .text_size(px(10.0))
                        .font_family(MONO)
                        .text_color(palette::text_subtle()),
                ),
        )
        .child(when(entry().is_some(), move || {
            ghost_row_button(IconName::Trash, "Delete the clip", move || {
                video::delete_entry(&id.get_untracked());
            })
        }))
}

/// `seed {seed} · AV | Video · {age}`: what a gallery line ends with.
fn gallery_footnote(clip: &VideoEntry) -> String {
    let meta = &clip.meta;
    let mut parts = Vec::new();
    if let Some(seed) = meta.seed {
        parts.push(format!("seed {seed}"));
    }
    parts.push(if meta.enable_audio == Some(false) {
        "Video".to_owned()
    } else {
        "AV".to_owned()
    });
    parts.push(clip.age());
    parts.join(" · ")
}
