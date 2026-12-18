//! The Runtime page: the device and its memory, the registered models with
//! where each is in its lifecycle and what to do about it, the jobs, and the
//! server itself, as `/health` and `/v1/runtime/*` report them.

use std::{rc::Rc, time::Duration};

use nsh_base::{button, theme};
use nsh_core::prelude::*;

use crate::{
    api::dto::{JobState, ModelSnapshot, ModelState, StateHandle, format_bytes},
    store::{self, info, jobs, runtime},
    ui::{
        controls::{ghost_icon_button, ghost_row_button},
        icons::{IconName, Tint, icon},
        palette,
        parts::{self, Tone, pill},
        web,
        web::text_mono,
    },
};

/// The page: what the server says of itself in four cards, then its models
/// and, beside them, its jobs and saved states (the web Studio's), with the
/// last error of a load or unload in a red banner over them.
pub fn runtime_page() -> impl IntoElement {
    let wide = signal(false);
    view().flex_1().min_h_0().child(
        scroll().flex_1().child(
            view()
                .flex_col()
                .gap_5()
                .p_5()
                .on_layout(move |bounds: &Bounds<Points>| {
                    wide.set(bounds.size.width.0 >= 1200.0);
                })
                .child(runtime_head())
                .child(error_banner())
                .child(stat_cards(wide))
                .child(when(move || wide.get(), runtime_wide).otherwise(runtime_narrow)),
        ),
    )
}

/// The last error of a load, an unload or the events, as the web Studio's
/// red banner; the next action that works takes it away.
fn error_banner() -> impl IntoElement {
    when(
        move || runtime().with(|state| state.last_error.is_some()),
        move || {
            view()
                .px_4()
                .py_2p5()
                .rounded(px(12.0))
                .border_1()
                .border_color(move || theme().destructive.opacity(0.3))
                .bg(move || theme().destructive.opacity(0.1))
                .child(
                    text(move || {
                        SharedString::from(
                            runtime().with(|state| state.last_error.clone().unwrap_or_default()),
                        )
                    })
                    .text_xs()
                    .text_color(move || theme().destructive),
                )
        },
    )
}

/// The page's head: the chip in its tile, the serif title, and what it says.
fn runtime_head() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .gap_3()
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(
                    view()
                        .size(px(36.0))
                        .items_center()
                        .justify_center()
                        .rounded(px(12.0))
                        .bg(palette::accent().opacity(0.15))
                        .child(
                            icon()
                                .name(IconName::Cpu)
                                .size(20.0)
                                .tint(move || Tint::from(palette::accent())),
                        ),
                )
                .child(
                    view()
                        .flex_col()
                        .gap_0p5()
                        .items_start()
                        .child(
                            text("Runtime Control Plane")
                                .text_size(px(20.0))
                                .font_family(parts::SERIF)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette::text()),
                        )
                        .child(
                            text(
                                "Shared GPU memory budget, on-demand model pinning & TTL \
                                 eviction, live async jobs, and Qwen4 Hybrid State pool",
                            )
                            .text_size(px(12.0))
                            .text_color(palette::text_muted()),
                        ),
                ),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(web::border_button(
                    "Refresh",
                    Some(IconName::Refresh),
                    store::refresh_runtime,
                    || false,
                ))
                .child(web::tint_button(
                    "Unload All Idle",
                    Some(IconName::Power),
                    false,
                    store::any_model_busy,
                    || store::unload_model(None),
                )),
        )
}

/// The models beside the jobs and the states, on a wide window.
fn runtime_wide() -> impl IntoElement {
    view()
        .flex_row()
        .items_start()
        .gap_5()
        .child(view().flex_1().min_w_0().child(models_section()))
        .child(
            view()
                .w(px(360.0))
                .flex_col()
                .gap_5()
                .child(jobs_section())
                .child(states_section()),
        )
}

/// The models, then the jobs, then the states, on a narrow one.
fn runtime_narrow() -> impl IntoElement {
    view()
        .flex_col()
        .gap_5()
        .child(models_section())
        .child(jobs_section())
        .child(states_section())
}

/// A card of one figure: its name, the figure, and a line under it.
fn stat_card(
    label: &'static str,
    figure: impl Fn() -> SharedString + 'static,
    mono: bool,
    foot: impl Fn() -> SharedString + 'static,
    trailing: impl Fn() -> Option<SharedString> + 'static,
) -> impl IntoElement {
    let family = if mono { parts::MONO } else { parts::SERIF };
    let figure_size = if mono { 15.0 } else { 18.0 };
    let trailing = Rc::new(trailing);
    let has_trailing = trailing.clone();
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .flex_1()
        .min_w_0()
        .p_4()
        .rounded(move || theme().radius)
        .bg(move || theme().card)
        .border_1()
        .border_color(move || theme().border)
        .child(
            view()
                .w_full()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text(label)
                        .text_size(px(11.0))
                        .text_color(palette::text_muted),
                )
                .child(when(
                    move || has_trailing().is_some(),
                    move || {
                        let trailing = trailing.clone();
                        text(move || trailing().unwrap_or_default())
                            .text_xs()
                            .font_family(parts::MONO)
                            .text_color(move || theme().destructive)
                    },
                )),
        )
        .child(
            text(figure)
                .text_size(px(figure_size))
                .font_weight(FontWeight::SEMIBOLD)
                .font_family(family)
                .number_of_lines(1)
                .text_color(move || theme().foreground),
        )
        .child(
            text(foot)
                .text_size(px(11.0))
                .font_family(parts::MONO)
                .text_color(palette::text_muted),
        )
}

/// The four figures across the top: the device, its memory, the models in
/// it, and the work in flight.
fn stat_cards(wide: Signal<bool>) -> impl IntoElement {
    when(
        move || wide.get(),
        || {
            view()
                .flex_row()
                .items_start()
                .gap_3()
                .child(device_card())
                .child(memory_card())
                .child(resident_card())
                .child(work_card())
        },
    )
    .otherwise(|| {
        view()
            .flex_col()
            .gap_3()
            .child(
                view()
                    .flex_row()
                    .items_start()
                    .gap_3()
                    .child(device_card())
                    .child(memory_card()),
            )
            .child(
                view()
                    .flex_row()
                    .items_start()
                    .gap_3()
                    .child(resident_card())
                    .child(work_card()),
            )
    })
}

fn device_card() -> impl IntoElement {
    stat_card(
        "GPU Device",
        move || {
            SharedString::from(runtime().with(|state| {
                state.status.as_ref().map_or_else(
                    || "no server".to_owned(),
                    |status| status.device_name.clone(),
                )
            }))
        },
        false,
        move || {
            SharedString::from(runtime().with(|state| {
                let version = info().with(|info| {
                    info.health
                        .as_ref()
                        .map_or_else(String::new, |health| format!(" · tensa {}", health.version))
                });
                state.status.as_ref().map_or_else(String::new, |status| {
                    let tier = status
                        .metal_tier
                        .clone()
                        .map_or_else(String::new, |tier| format!(" · {}", tier.to_uppercase()));
                    format!("{}{tier}{version}", status.backend.to_uppercase())
                })
            }))
        },
        || None,
    )
}

fn memory_card() -> impl IntoElement {
    #[allow(clippy::cast_precision_loss)] // byte counts as figures
    let fraction = move || {
        runtime().with(|state| {
            state.status.as_ref().map_or(0.0, |status| {
                if status.memory_budget_bytes == 0 {
                    0.0
                } else {
                    status.device_allocated_bytes as f32 / status.memory_budget_bytes as f32
                }
            })
        })
    };
    let percent = fraction;
    let bar_fraction = fraction;
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .flex_1()
        .min_w_0()
        .p_4()
        .rounded(px(16.0))
        .bg(palette::card())
        .border_1()
        .border_color(palette::border())
        .child(
            view()
                .w_full()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text("VRAM / Unified Memory")
                        .text_size(px(11.0))
                        .text_color(palette::text_muted),
                )
                .child(text_mono(
                    move || {
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        // a share, 0..=1
                        let percent = (percent() * 100.0).round() as u32;
                        SharedString::from(format!("{percent}%"))
                    },
                    11.0,
                    palette::danger,
                )),
        )
        .child(
            text(move || {
                SharedString::from(runtime().with(|state| {
                    state.status.as_ref().map_or_else(String::new, |status| {
                        format!(
                            "{} / {}",
                            format_bytes(status.device_allocated_bytes),
                            format_bytes(status.memory_budget_bytes)
                        )
                    })
                }))
            })
            .text_size(px(15.0))
            .font_weight(FontWeight::SEMIBOLD)
            .font_family(parts::MONO)
            .number_of_lines(1)
            .text_color(palette::text()),
        )
        .child(web::fraction_bar(6.0, bar_fraction))
}

fn resident_card() -> impl IntoElement {
    stat_card(
        "Resident Models",
        move || {
            SharedString::from(runtime().with(|state| {
                let ready = state
                    .models
                    .iter()
                    .filter(|model| model.state == ModelState::Ready)
                    .count();
                format!("{ready} / {} registered", state.models.len())
            }))
        },
        true,
        move || {
            SharedString::from(runtime().with(|state| {
                let tracked = state
                    .status
                    .as_ref()
                    .map_or(0, |status| status.tracked_model_bytes);
                format!("Tracked: {}", format_bytes(tracked))
            }))
        },
        || None,
    )
}

fn work_card() -> impl IntoElement {
    stat_card(
        "Async Jobs & States",
        move || {
            SharedString::from(format!(
                "{} active · {} GPU states",
                jobs().with(|jobs| store::working_job_count(jobs)),
                info().with(|info| info.states.len())
            ))
        },
        true,
        move || SharedString::from(format!("Total tracked jobs: {}", jobs().with(Vec::len))),
        || None,
    )
}

fn models_section() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .p_4()
        .rounded(move || theme().radius)
        .bg(move || theme().card)
        .border_1()
        .border_color(move || theme().border)
        .child(section_title(move || {
            format!(
                "REGISTERED MODELS ({})",
                runtime().with(|state| state.models.len())
            )
        }))
        .child(each(
            || {
                runtime().with(|state| {
                    state
                        .models
                        .iter()
                        .map(|model| model.descriptor.id.clone())
                        .collect::<Vec<_>>()
                })
            },
            Clone::clone,
            |id, _| model_row(id),
        ))
        .child(when(
            move || runtime().with(|state| state.models.is_empty()),
            || {
                text("No models registered: is `tensa serve` running?")
                    .text_sm()
                    .text_color(move || theme().muted_foreground)
            },
        ))
}
fn model_row(id: ReadSignal<String>) -> impl IntoElement {
    let model = move || {
        runtime().with(|state| {
            state
                .models
                .iter()
                .find(|model| model.descriptor.id == id.get())
                .cloned()
        })
    };
    let state = move || model().map(|model| model.state);
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .gap_3()
        .p_3()
        .rounded(px(12.0))
        .bg(palette::card())
        .border_1()
        .border_color(palette::border_soft())
        .child(
            view()
                .flex_col()
                .gap_1()
                .items_start()
                .flex_1()
                .min_w_0()
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(
                            text(move || id.get())
                                .text_xs()
                                .font_family(parts::MONO)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette::text()),
                        )
                        .child(state_pill(state)),
                )
                .child(
                    text(move || SharedString::from(model_meta(model().as_ref())))
                        .text_size(px(11.0))
                        .font_family(parts::MONO)
                        .number_of_lines(2)
                        .text_color(palette::text_subtle()),
                ),
        )
        .child(ttl_field(id))
        .child(model_actions(id, model))
}

/// What the server says of a model, in a line, as the web Studio writes it:
/// the estimated size and, once it is ready, what it really holds, then
/// its leases, and its idle time when the server names one.
fn model_meta(model: Option<&ModelSnapshot>) -> String {
    use std::fmt::Write as _;
    let Some(model) = model else {
        return String::new();
    };
    let capabilities = model.descriptor.capabilities.join(", ");
    let size = format_bytes(model.descriptor.estimated_bytes);
    let mut line = format!(
        "family: {} · caps: {} · est: {size}",
        model.descriptor.family, capabilities
    );
    if model.state == ModelState::Ready {
        let _ = write!(line, " (actual {})", format_bytes(model.allocated_bytes));
    }
    let _ = write!(line, " · leases: {}", model.active_leases);
    if let Some(idle) = model.idle_seconds {
        let _ = write!(line, " · idle: {}s", idle.round());
    }
    if model.pinned {
        line.push_str(" · pinned");
    }
    line
}

/// `TTL(s)` and the field: how long the model stays once idle. It shows what
/// the user typed, else the TTL the server gave the model (its own, else its
/// default), and sends only what the user typed.
fn ttl_field(id: ReadSignal<String>) -> impl IntoElement {
    let model_id = move || id.get_untracked().clone();
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(text_mono(
            || SharedString::from("TTL(s)"),
            11.0,
            palette::text_muted,
        ))
        .child(
            view().w(px(64.0)).child(
                nsh_base::input()
                    .multiline(false)
                    .value(move || store::ttl_of(&model_id()))
                    .on_change(move |text: &str| {
                        store::set_ttl(&model_id(), text);
                    })
                    .placeholder("default")
                    .label("TTL in seconds")
                    .h(px(28.0))
                    .px_2()
                    .text_size(px(11.0))
                    .font_family(parts::MONO)
                    .rounded(px(8.0))
                    .border_1()
                    .border_color(palette::border())
                    .bg(palette::inner())
                    .text_color(palette::text())
                    .w_full(),
            ),
        )
}

/// What can be done with the model where it is: load or pin it, or unpin
/// or unload it; nothing while the page is busy with it, and no unload
/// while a lease holds it.
fn model_actions(
    id: ReadSignal<String>,
    model: impl Fn() -> Option<ModelSnapshot> + Copy + 'static,
) -> impl IntoElement {
    let ready = move || matches!(model().map(|model| model.state), Some(ModelState::Ready));
    let busy = move || store::runtime_busy(id.get_untracked().as_str());
    let leased = move || model().is_some_and(|model| model.active_leases > 0);
    view()
        .flex_row()
        .items_center()
        .gap_2()
        // A model loading or unloading shows Load and Pin, both inert.
        .child(when(
            move || !ready(),
            move || {
                view()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(when(busy, move || spinner(busy)))
                    .child(web::accent_button(
                        "Load",
                        None,
                        move || store::load_model(id.get_untracked().as_str(), false),
                        busy,
                    ))
                    .child(web::tint_button(
                        "Pin",
                        Some(IconName::Bookmark),
                        false,
                        busy,
                        move || store::load_model(id.get_untracked().as_str(), true),
                    ))
            },
        ))
        .child(when(ready, move || {
            let pinned = model().is_some_and(|model| model.pinned);
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(web::tint_button(
                    if pinned { "Unpin" } else { "Pin" },
                    Some(IconName::Bookmark),
                    false,
                    busy,
                    move || store::load_model(id.get_untracked().as_str(), !pinned),
                ))
                .child(web::tint_button(
                    "Unload",
                    Some(IconName::Power),
                    true,
                    move || busy() || leased(),
                    move || store::unload_model(Some(id.get_untracked().as_str())),
                ))
        }))
}

/// A glyph turning in place while `active` says so: the web Studio's
/// spinner, beside a Load that waits or in a header pill.
pub(crate) fn spinner(active: impl Fn() -> bool + 'static) -> impl IntoElement {
    const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    let frame = signal(0_usize);
    let turning = frame;
    // The turns end with what the glyph stands for.
    drop(spawn(async move {
        let mut tick = 0_usize;
        while active() {
            turning.set(tick % FRAMES.len());
            tick += 1;
            timer(Duration::from_millis(90)).await;
        }
    }));
    text(move || SharedString::from(FRAMES[frame.get()]))
        .text_sm()
        .font_family(parts::MONO)
        .text_color(palette::accent_deep)
}

/// The model's state as the web Studio's uppercase mono pill.
fn state_pill(state: impl Fn() -> Option<ModelState> + 'static) -> impl IntoElement {
    let state = Rc::new(state);
    let fill_state = state.clone();
    let text_state = state.clone();
    view()
        .px_2()
        .py_0p5()
        .rounded(px(999.0))
        .bg(move || match fill_state() {
            Some(ModelState::Ready) => palette::ok().opacity(0.15),
            _ => palette::track(),
        })
        .child(text_mono(
            move || {
                SharedString::from(
                    text_state().map_or_else(String::new, |state| state.label().to_uppercase()),
                )
            },
            10.0,
            move || match state() {
                Some(ModelState::Ready) => palette::ok(),
                _ => palette::text_muted(),
            },
        ))
}

/// The saved states the server keeps in its pool, each freeable.
fn states_section() -> impl IntoElement {
    view()
        .flex_col()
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
                .child(section_title(move || {
                    format!(
                        "RESIDENT QWEN4 HYBRID STATES ({})",
                        info().with(|info| info.states.len())
                    )
                }))
                .child(ghost_icon_button(
                    IconName::Refresh,
                    "Refresh the states",
                    store::refresh_runtime,
                )),
        )
        .child(when(
            move || info().with(|info| info.states.is_empty()),
            || {
                text("No pinned `/v1/state` KV/DeltaNet handles resident.")
                    .text_sm()
                    .text_center()
                    .py(px(12.0))
                    .text_color(move || theme().muted_foreground)
            },
        ))
        .child(view().flex_col().gap_1().child(each(
            || {
                info().with(|info| {
                    info.states
                        .iter()
                        .map(|state| state.state_id.clone())
                        .collect::<Vec<_>>()
                })
            },
            Clone::clone,
            |id, _| state_row(id),
        )))
}

fn state_row(id: ReadSignal<String>) -> impl IntoElement {
    let handle = move || {
        info().with(|info| {
            info.states
                .iter()
                .find(|state| state.state_id == id.get())
                .cloned()
        })
    };
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .px_2()
        .py_1p5()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || theme().border)
        .child(
            text(move || id.get())
                .text_xs()
                .font_family(parts::MONO)
                .text_color(move || theme().foreground),
        )
        .child(
            text(move || {
                handle().map_or_else(String::new, |state: StateHandle| {
                    format!("{} tok", state.tokens)
                })
            })
            .text_xs()
            .text_color(move || theme().muted_foreground),
        )
        .child(
            text(move || {
                handle()
                    .and_then(|state| state.bytes)
                    .map_or_else(String::new, |bytes| format!("{} ", format_bytes(bytes)))
            })
            .text_xs()
            .text_color(move || theme().muted_foreground),
        )
        .child(
            text(move || {
                handle().map_or_else(String::new, |state| format!("{} s old", state.age_secs))
            })
            .text_xs()
            .text_color(move || theme().muted_foreground),
        )
        .child(view().flex_1())
        .child(ghost_row_button(
            IconName::Trash,
            "Free the state",
            move || {
                store::delete_state(&id.get_untracked());
            },
        ))
}

fn jobs_section() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .p_4()
        .rounded(move || theme().radius)
        .bg(move || theme().card)
        .border_1()
        .border_color(move || theme().border)
        .child(section_title(move || {
            format!("ASYNC JOBS ({})", jobs().with(Vec::len))
        }))
        .child(each(
            || jobs().with(|jobs| jobs.iter().map(|job| job.id.clone()).collect::<Vec<_>>()),
            Clone::clone,
            |id, _| job_row(id),
        ))
        .child(when(
            move || jobs().with(Vec::is_empty),
            || {
                text("No async multimodal jobs recorded yet.")
                    .text_sm()
                    .text_center()
                    .py(px(12.0))
                    .text_color(move || theme().muted_foreground)
            },
        ))
}

/// A card's name, as the web Studio's small caps label.
fn section_title(title: impl Fn() -> String + 'static) -> impl IntoElement {
    text(move || SharedString::from(title()))
        .text_size(px(11.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(move || theme().muted_foreground)
}

/// One job: what it is and where it is, its stage, a bar across the row,
/// and its error in red when it failed, as the web Studio's row.
fn job_row(id: ReadSignal<String>) -> impl IntoElement {
    let job =
        computed(move || jobs().with(|jobs| jobs.iter().find(|job| job.id == id.get()).cloned()));
    let tone = move || match job.with(|job| job.as_ref().map(|job| job.state)) {
        Some(JobState::Completed) => Tone::Accent,
        Some(JobState::Failed) => Tone::Danger,
        _ => Tone::Neutral,
    };
    view()
        .flex_col()
        .gap_2()
        .py_2()
        .px_3()
        .rounded(move || theme().radius)
        .bg(move || theme().card)
        .border_1()
        .border_color(move || theme().border)
        .child(
            view()
                .flex_row()
                .items_start()
                .gap_2()
                .child(
                    view()
                        .flex_col()
                        .gap_1()
                        .items_start()
                        .flex_1()
                        .min_w_0()
                        .child(
                            text(move || {
                                job.with(|job| {
                                    job.as_ref().map_or_default(|job| {
                                        format!("{} · {}", job.capability, job.model_id)
                                    })
                                })
                            })
                            .text_sm()
                            .text_color(move || theme().foreground),
                        )
                        .child(
                            text(move || {
                                job.with(|job| job.as_ref().map_or_default(|job| job.stage.clone()))
                            })
                            .text_xs()
                            .text_color(move || theme().muted_foreground),
                        ),
                )
                .child(pill(
                    move || {
                        job.with(|job| {
                            job.as_ref()
                                .map_or_else(String::new, |job| job.state.label().to_owned())
                        })
                    },
                    tone,
                ))
                .child(when(
                    move || {
                        job.with(|job| job.as_ref().is_some_and(|job| !job.state.is_terminal()))
                    },
                    move || {
                        secondary_button("Cancel", move || store::cancel_job(&id.get_untracked()))
                    },
                )),
        )
        .child(web::fraction_bar(6.0, move || {
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            // a 0..1 progress
            {
                job.with(|job| job.as_ref().map_or(0.0, |job| job.progress)) as f32
            }
        }))
        .child(when(
            move || job.with(|job| job.as_ref().is_some_and(|job| job.error.is_some())),
            move || {
                text(move || {
                    job.with(|job| {
                        job.as_ref()
                            .and_then(|job| job.error.clone())
                            .unwrap_or_default()
                    })
                })
                .text_size(px(11.0))
                .text_color(move || theme().destructive)
            },
        ))
}

/// A button of the surface's fill and a border: the page's secondary action.
fn secondary_button(label: &'static str, on_press: impl Fn() + 'static) -> impl IntoElement {
    button()
        .on_press(on_press)
        .px_3()
        .py_1p5()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || theme().border)
        .active(|s| s.opacity(0.6))
        .accessibility_label(label)
        .child(text(label).text_xs().text_color(move || theme().foreground))
}
