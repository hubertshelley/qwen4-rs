//! The shell: the rail of tabs on the left, the telemetry bar on top with the
//! user, and the selected page between them (the web Studio's `StudioShell`).
//! A page, once opened, stays mounted and is only hidden, so a reply
//! streaming in it is not cut by switching away.

use std::time::Duration;

use nsh_base::{MenuEvent, button, dialog, menu, menu_separator, theme};
use nsh_core::{keymap::When, prelude::*};

use crate::{
    api::{
        self,
        dto::{ModelState, StudioUser, format_bytes},
    },
    pages::{
        asr::asr_page,
        chat::chat_page,
        decide::decide_page,
        music::music_page,
        realtime::realtime_page,
        runtime::{runtime_page, spinner},
        speech::speech_page,
        svg::svg_page,
        video::video_page,
    },
    store::{self, READY_GLOW_MS, Tab, active_job_count, active_user},
    ui::{
        controls::{
            avatar, avatar_tint, field, ghost_icon_button, ghost_row_button, menu_entry,
            menu_heading, primary_button,
        },
        icons::{IconName, Tint, icon},
        logo, palette,
        parts::{self, Tone, pill},
    },
};

/// The whole surface under the window's title bar.
pub fn shell() -> impl IntoElement {
    let new_user_open = signal(false);
    let renaming = signal(None::<StudioUser>);
    // ⌘+Enter on the page that names it, in a text box too: the web Studio's
    // textareas take it themselves.
    on_key_with(
        "mod+enter",
        KeyOptions {
            when: When::Always,
            ..Default::default()
        },
        move |_| page_shortcut(),
    );
    view()
        .flex_row()
        .flex_1()
        .child(rail())
        .child(
            view()
                .flex_1()
                .flex_col()
                .child(header(new_user_open, renaming))
                .child(notice_banner())
                .child(model_notices())
                .child(pages()),
        )
        .child(when(new_user_open, move || new_user_dialog(new_user_open)))
        .child(when(
            move || renaming.with(Option::is_some),
            move || rename_user_dialog(renaming),
        ))
        .child(js_sandbox_page())
}

/// The page that runs JavaScript and TypeScript blocks (the web Studio's
/// browser worker, here a web view of one pixel, bound once and ready once
/// it has loaded; see `store::run_code`).
fn js_sandbox_page() -> impl IntoElement {
    let view_ref = element_ref();
    store::attach_js_sandbox(view_ref);
    web_view_html(
        crate::api::sandbox::SANDBOX_HTML.to_owned(),
        Some("https://tensa.sandbox/"),
    )
    .size(px(1.0))
    .opacity(0.0)
    // Only its own origin: the page may go nowhere, so a script cannot leave.
    .allow_navigation(["tensa.sandbox"])
    .element_ref(&view_ref)
    .on_load(|_: &WebNavigation| {
        store::js_sandbox_ready().set(store::JsSandboxReady(true));
    })
}

/// ⌘+Enter on the page that names it: compose, generate, or say the text.
fn page_shortcut() {
    match store::tab().get() {
        Tab::Music => {
            let _ = crate::store::music::generate();
        }
        Tab::Video => {
            let _ = crate::store::video::generate();
        }
        Tab::Speech => {
            let _ = crate::store::speech::generate();
        }
        _ => {}
    }
}

fn rail() -> impl IntoElement {
    view()
        .w(px(64.0))
        .flex_col()
        .items_center()
        .py_3()
        .gap_2()
        .bg(move || theme().secondary)
        .border_r_1()
        .border_r_color(move || theme().border)
        .child(logo_button())
        .child(
            view()
                .flex_1()
                .flex_col()
                .items_center()
                .gap_1()
                .children(Tab::ALL.into_iter().map(rail_item)),
        )
        .child(ghost_icon_button(
            IconName::Moon,
            "Toggle light or dark theme",
            store::toggle_appearance,
        ))
}

/// The logo, a button back to the Chat as the web Studio's rail makes it.
fn logo_button() -> impl IntoElement {
    button()
        .on_press(|| store::select(Tab::Chat))
        .accessibility_label("Tensa Studio")
        .size(px(40.0))
        .items_center()
        .justify_center()
        .rounded(px(12.0))
        .active(|s| s.opacity(0.7))
        .child(logo::logo(36.0))
}

fn rail_item(tab: Tab) -> impl IntoElement {
    let selected = move || store::tab().with(|current| *current == tab);
    let foreground = move || {
        if selected() {
            theme().primary
        } else {
            theme().muted_foreground
        }
    };
    let jobs_active =
        move || tab == Tab::Runtime && store::jobs().with(|jobs| active_job_count(jobs)) > 0;
    button()
        .disabled(move || !tab.available())
        .disabled_style(|s| s.opacity(0.35))
        .on_press(move || store::select(tab))
        .w(px(52.0))
        .flex_col()
        .items_center()
        .justify_center()
        .py_2()
        .gap_1()
        .relative()
        .rounded(move || theme().radius)
        .active(|s| s.opacity(0.7))
        .style_when(selected, |s| s.bg(theme().primary.opacity(0.15)))
        .accessibility_label(tab.label())
        .child(
            icon()
                .name(icon_for(tab))
                .size(18.0)
                .tint(move || Tint::from(foreground())),
        )
        .child(text(tab.label()).text_size(px(10.0)).text_color(foreground))
        // The work in flight shows on the Runtime item, as a pulsing dot.
        .child(when(jobs_active, move || job_dot(jobs_active)))
}

/// A small dot in the corner of the rail item, pulsing while `active` says
/// there is work: the web Studio's `animate-pulse` dot.
fn job_dot(active: impl Fn() -> bool + 'static) -> impl IntoElement {
    let bright = signal(true);
    let pulsing = bright;
    drop(spawn(async move {
        while active() {
            pulsing.set(!pulsing.get_untracked());
            timer(Duration::from_millis(600)).await;
        }
    }));
    view()
        .absolute()
        .top(px(6.0))
        .right(px(8.0))
        .size(px(8.0))
        .rounded(px(4.0))
        .bg(move || theme().primary)
        .opacity(move || if bright.get() { 1.0 } else { 0.35_f32 })
        .test_id("runtime-job-dot")
        .label("Jobs running")
}

fn icon_for(tab: Tab) -> IconName {
    match tab {
        Tab::Chat => IconName::Chat,
        Tab::Realtime => IconName::Radio,
        Tab::Decide => IconName::Scale,
        Tab::Speech => IconName::AudioLines,
        Tab::Transcribe => IconName::Mic,
        Tab::Music => IconName::Music,
        Tab::Video => IconName::Film,
        Tab::Svg => IconName::Shapes,
        Tab::Runtime => IconName::Cpu,
    }
}

fn header(new_user_open: Signal<bool>, renaming: Signal<Option<StudioUser>>) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .h(px(44.0))
        .px_4()
        .gap_3()
        .border_b_1()
        .border_b_color(move || theme().border)
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(brand())
                .child(device_label())
                .child(memory_pill())
                .child(model_pills())
                .child(jobs_pill()),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(stream_pill())
                .child(user_menu(new_user_open, renaming)),
        )
}

fn brand() -> impl IntoElement {
    view()
        .flex_row()
        .items_baseline()
        .gap_1p5()
        .child(
            text("Tensa")
                .text_size(px(15.0))
                .font_family(parts::SERIF)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().foreground),
        )
        .child(
            text("STUDIO")
                .text_size(px(10.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().muted_foreground),
        )
}

fn device_label() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_1p5()
        .child(view().size(px(7.0)).rounded(px(3.5)).bg(move || {
            if store::runtime().with(|state| state.status.is_some()) {
                theme().primary
            } else {
                theme().muted_foreground
            }
        }))
        .child(
            text(move || {
                store::runtime().with(|state| {
                    state.status.as_ref().map_or_else(
                        || "no server".to_owned(),
                        |status| status.device_name.clone(),
                    )
                })
            })
            .text_xs()
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(move || theme().foreground),
        )
}

/// The device's tier and its memory: a bar of what is held, and the figures,
/// as the web Studio's header shows them.
#[allow(clippy::cast_precision_loss)] // a ratio of byte counts
fn memory_pill() -> impl IntoElement {
    let fraction = move || {
        store::runtime().with(|state| {
            state.status.as_ref().map_or(0.0, |status| {
                if status.memory_budget_bytes == 0 {
                    0.0
                } else {
                    status.device_allocated_bytes as f32 / status.memory_budget_bytes as f32
                }
            })
        })
    };
    // The backend's name in a pill, as the web's header: the Metal tier when
    // the server names one, else the backend.
    let tier = move || {
        store::runtime().with(|state| {
            state.status.as_ref().map(|status| {
                status
                    .metal_tier
                    .clone()
                    .unwrap_or_else(|| status.backend.clone())
                    .to_uppercase()
            })
        })
    };
    let used = move || {
        store::runtime().with(|state| {
            state.status.as_ref().map_or_else(String::new, |status| {
                format!(
                    "{} / {}",
                    format_bytes(status.device_allocated_bytes),
                    format_bytes(status.memory_budget_bytes)
                )
            })
        })
    };
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(when(
            move || tier().is_some(),
            move || {
                let tier = tier().unwrap_or_default();
                view()
                    .px_1p5()
                    .py_0p5()
                    .rounded(px(6.0))
                    .border_1()
                    .border_color(palette::border())
                    .bg(move || AdaptiveColor::rgb(0x00F2_EFE7, 0x0022_2220))
                    .child(
                        text(tier)
                            .text_size(px(10.0))
                            .font_family(parts::MONO)
                            .text_color(move || AdaptiveColor::rgb(0x0057_564F, 0x00B5_B2A8)),
                    )
            },
        ))
        .child(
            view()
                .w(px(96.0))
                .h(px(6.0))
                .rounded_full()
                .overflow_hidden()
                .bg(palette::border())
                .child(
                    view()
                        .h_full()
                        .w(move || px(96.0 * fraction().clamp(0.0, 1.0)))
                        .rounded_full()
                        .bg(move || {
                            let used = fraction();
                            if used >= 0.85 {
                                AdaptiveColor::rgb(0x00EF_4444, 0x00F8_7171)
                            } else if used >= 0.65 {
                                AdaptiveColor::rgb(0x00F5_9E0B, 0x00FB_BF24)
                            } else {
                                palette::accent()
                            }
                        }),
                ),
        )
        .child(
            text(used)
                .text_size(px(11.0))
                .font_family(parts::MONO)
                .text_color(palette::text_muted()),
        )
}

fn model_pills() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .child(when(
            || store::runtime().with(|state| store::resident_models(state).is_empty()),
            || {
                text("On-demand · 0 resident")
                    .text_size(px(11.0))
                    .text_color(palette::text_subtle())
            },
        ))
        .child(each(
            || {
                store::runtime().with(|state| {
                    store::resident_models(state)
                        .into_iter()
                        .map(|model| (model.descriptor.id.clone(), model.state, model.pinned))
                        .collect::<Vec<_>>()
                })
            },
            |(id, _, _)| id.clone(),
            |model, _| model_pill(model),
        ))
}

/// A model in the header as the web Studio's pill: amber and counting while
/// it loads, grey and turning while it unloads, green once ready (a check
/// for a moment after it became so), with the way to unload it.
fn model_pill(model: ReadSignal<(String, ModelState, bool)>) -> impl IntoElement {
    let loading = move || model.with(|(_, state, _)| *state == ModelState::Loading);
    let unloading = move || model.with(|(_, state, _)| *state == ModelState::Unloading);
    let ready = move || model.with(|(_, state, _)| *state == ModelState::Ready);
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .child(when(loading, move || loading_pill(model)))
        .child(when(unloading, move || unloading_pill(model)))
        .child(when(ready, move || ready_pill(model)))
}

/// The pill's amber: the loading tint and its words.
fn amber() -> (AdaptiveColor, AdaptiveColor) {
    (
        AdaptiveColor::rgb(0x00F5_9E0B, 0x00FB_BF24),
        AdaptiveColor::rgb(0x0092_400E, 0x00FE_F3C7),
    )
}

/// The pill's green: the ready tint and its words.
fn emerald() -> (AdaptiveColor, AdaptiveColor) {
    (
        AdaptiveColor::rgb(0x0010_B981, 0x0034_D399),
        AdaptiveColor::rgb(0x0004_7857, 0x00A7_F3D0),
    )
}

/// A pill's frame: rounded full, tinted border and fill.
fn pill_frame(tint: AdaptiveColor, fill: f32) -> View {
    view()
        .flex_row()
        .items_center()
        .gap_1p5()
        .px_2p5()
        .py_0p5()
        .rounded(px(999.0))
        .border_1()
        .border_color(move || tint.opacity(0.45))
        .bg(move || tint.opacity(fill))
}

/// When the model's current load began, in unix milliseconds: the notice's
/// start, else what the runtime said of it, else now.
fn model_started_at(model_id: &str) -> u64 {
    store::runtime().with(|state| {
        state
            .notices
            .iter()
            .find(|notice| notice.model_id == model_id)
            .map(|notice| notice.started_at_ms)
            .or_else(|| {
                state
                    .models
                    .iter()
                    .find(|model| model.descriptor.id == model_id)
                    .and_then(|model| model.loading_started_at_unix_ms)
            })
            .unwrap_or_else(api::dto::unix_millis)
    })
}

/// Whether the model's load is its first since the server started.
fn model_first_load(model_id: &str) -> bool {
    store::runtime().with(|state| {
        state
            .notices
            .iter()
            .find(|notice| notice.model_id == model_id)
            .map_or_else(
                || {
                    state
                        .models
                        .iter()
                        .find(|model| model.descriptor.id == model_id)
                        .is_none_or(|model| model.load_count.unwrap_or(0) == 0)
                },
                |notice| notice.first_load,
            )
    })
}

/// How long the model has been loading, in whole seconds, by the clock
/// that moves while it does.
fn model_elapsed_secs(model_id: &str) -> u64 {
    store::notice_clock()
        .get()
        .saturating_sub(model_started_at(model_id))
        / 1000
}

/// The loading pill: a spinner, the model, and `加载中 {n}s` (`首次启动`
/// on its first load) counting as the web Studio's does.
fn loading_pill(model: ReadSignal<(String, ModelState, bool)>) -> impl IntoElement {
    let (tint, ink) = amber();
    let model_id = move || model.with(|(id, _, _)| id.clone());
    pill_frame(tint, 0.12)
        .child(spinner(move || {
            model.with(|(_, state, _)| *state == ModelState::Loading)
        }))
        .child(
            text(move || SharedString::from(model_id()))
                .text_size(px(11.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(move || ink),
        )
        .child(
            view()
                .rounded(px(999.0))
                .px_1p5()
                .bg(move || tint.opacity(0.15))
                .child(
                    text(move || {
                        let id = model_id();
                        let word = if model_first_load(&id) {
                            "首次启动"
                        } else {
                            "加载中"
                        };
                        SharedString::from(format!("{word} {}s", model_elapsed_secs(&id)))
                    })
                    .text_size(px(10.0))
                    .font_family(parts::MONO)
                    .text_color(move || ink),
                ),
        )
}

/// The unloading pill: a spinner, the model, and `卸载中`.
fn unloading_pill(model: ReadSignal<(String, ModelState, bool)>) -> impl IntoElement {
    pill_frame(palette::text_muted(), 0.1)
        .child(spinner(move || {
            model.with(|(_, state, _)| *state == ModelState::Unloading)
        }))
        .child(
            text(move || SharedString::from(model.with(|(id, _, _)| id.clone())))
                .text_size(px(11.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette::text_muted()),
        )
        .child(
            text("卸载中")
                .text_size(px(10.0))
                .text_color(palette::text_muted()),
        )
}

/// Whether the model became ready a moment ago, so its pill still glows.
fn model_just_ready(model_id: &str) -> bool {
    let now = store::notice_clock().get();
    store::runtime().with(|state| {
        state
            .ready_at_ms
            .get(model_id)
            .is_some_and(|ready_at| now.saturating_sub(*ready_at) < READY_GLOW_MS)
    })
}

/// The ready pill: a dot (a check while it glows), the model, its pin, and
/// the way to unload it.
fn ready_pill(model: ReadSignal<(String, ModelState, bool)>) -> impl IntoElement {
    let (tint, ink) = emerald();
    let model_id = move || model.with(|(id, _, _)| id.clone());
    pill_frame(tint, 0.1)
        .child(when(
            move || model_just_ready(&model_id()),
            move || {
                icon()
                    .name(IconName::Check)
                    .size(12.0)
                    .tint(move || Tint::from(tint))
            },
        ))
        .child(when(
            move || !model_just_ready(&model_id()),
            move || view().size(px(6.0)).rounded(px(3.0)).bg(move || tint),
        ))
        .child(
            text(move || {
                SharedString::from(model.with(|(id, state, pinned)| {
                    let pins = if *pinned { " · pin" } else { "" };
                    format!("{id} · {}{pins}", state.label())
                }))
            })
            .text_size(px(11.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(move || ink),
        )
        .child(ghost_row_button(
            IconName::Power,
            "Unload the model",
            move || {
                store::unload_model(Some(&model_id()));
            },
        ))
}

fn jobs_pill() -> impl IntoElement {
    when(
        move || store::jobs().with(|jobs| active_job_count(jobs)) > 0,
        move || {
            pill(
                move || {
                    format!(
                        "{} jobs running",
                        store::jobs().with(|jobs| active_job_count(jobs))
                    )
                },
                || Tone::Neutral,
            )
        },
    )
}

/// The stream's state, once it is not live: the web Studio's header shows
/// nothing while all is well.
fn stream_pill() -> impl IntoElement {
    when(
        move || store::runtime().with(|state| state.stream) != store::StreamState::Live,
        stream_state_pill,
    )
}

fn stream_state_pill() -> impl IntoElement {
    pill(
        move || {
            store::runtime()
                .with(|state| state.stream.label())
                .to_owned()
        },
        move || match store::runtime().with(|state| state.stream) {
            store::StreamState::Live => Tone::Accent,
            store::StreamState::Failed => Tone::Danger,
            store::StreamState::Connecting | store::StreamState::Reconnecting => Tone::Neutral,
        },
    )
}

/// The users' menu: the heading, the last error of a user action, a row per
/// user (switch to it, rename it, delete it unless it is the default one),
/// and the way to make another. It reads the users again each time it
/// opens, as the web Studio's does.
fn user_menu(
    new_user_open: Signal<bool>,
    renaming: Signal<Option<StudioUser>>,
) -> impl IntoElement {
    let name = signal(active_user().map_or_else(|| "Studio".to_owned(), |user| user.name));
    let color = active_user().map_or_else(
        || theme().primary,
        |user| AdaptiveColor::from(avatar_tint(&user.avatar_color).light),
    );
    // The app owns the menu's open state, so a row's action can close it.
    let open = signal(false);
    menu()
        .open(move || Some(open.get()))
        .on_open_change(move |event: &MenuEvent| {
            if let MenuEvent::OpenChange(next, _) = event {
                open.set(*next);
                if *next {
                    drop(spawn(store::load_users()));
                }
            }
        })
        .offset(px(4.0))
        .popup_style(|s| {
            s.p_1()
                .rounded_lg()
                .border_1()
                .border_color(move || theme().border)
                .bg(move || theme().popover)
                .shadow_md()
        })
        .trigger(
            button()
                .accessibility_label("Users")
                .px_1p5()
                .py_1()
                .rounded(move || theme().radius)
                .active(|s| s.bg(move || theme().accent))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(avatar(color, name)),
                ),
        )
        .child(menu_heading("Switch user"))
        .child(user_error_line())
        .child(each(
            || {
                store::users()
                    .with(|users| users.iter().map(|user| user.id.clone()).collect::<Vec<_>>())
            },
            Clone::clone,
            move |id, _| user_row(id, renaming, open),
        ))
        .child(
            menu_separator()
                .h(px(1.0))
                .my_1()
                .bg(move || theme().border),
        )
        .child(menu_entry("New user…", move || {
            open.set(false);
            new_user_open.set(true);
        }))
}

/// The last error of the users' actions, in the menu in red until the next
/// switch or create, as the web Studio's menu shows it.
fn user_error_line() -> impl IntoElement {
    when(
        move || store::user_error().with(|error| error.0.is_some()),
        move || {
            view()
                .mx_1()
                .mb_1()
                .px_2p5()
                .py_1p5()
                .rounded_md()
                .border_1()
                .border_color(move || theme().destructive.opacity(0.3))
                .bg(move || theme().destructive.opacity(0.1))
                .child(
                    text(move || {
                        SharedString::from(
                            store::user_error().with(|error| error.0.clone().unwrap_or_default()),
                        )
                    })
                    .text_size(px(11.0))
                    .text_color(move || theme().destructive),
                )
        },
    )
}

/// One user in the menu: its dot, its name over its count and id (pressed,
/// it becomes the user shown), and the way to rename it, and to delete it
/// when it is not the default one; the rename closes the menu.
fn user_row(
    id: ReadSignal<String>,
    renaming: Signal<Option<StudioUser>>,
    menu_open: Signal<bool>,
) -> impl IntoElement {
    let user =
        move || store::users().with(|users| users.iter().find(|user| user.id == id.get()).cloned());
    let current = move || store::config().with(|config| config.user_id == id.get());
    let dot = move || {
        user().map_or(AdaptiveColor::TRANSPARENT, |user| {
            AdaptiveColor::from(avatar_tint(&user.avatar_color).light)
        })
    };
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .px_2()
        .py_1p5()
        .rounded_md()
        .style_when(current, |s| s.bg(theme().accent.opacity(0.15)))
        .child(view().size(px(10.0)).rounded(px(5.0)).bg(dot))
        .child(
            button()
                .on_press(move || {
                    if let Some(user) = user() {
                        // The user shown changes: the menu goes.
                        menu_open.set(false);
                        store::select_user(&user);
                    }
                })
                .accessibility_label(move || {
                    SharedString::from(format!(
                        "Switch to {}",
                        user().map_or_default(|user| user.name)
                    ))
                })
                .flex_col()
                .items_start()
                .flex_1()
                .min_w_0()
                .child(
                    text(move || SharedString::from(user().map_or_default(|user| user.name)))
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(move || theme().foreground),
                )
                .child(
                    text(move || {
                        SharedString::from(user().map_or_else(String::new, |user| {
                            format!("{} chats · {}", user.conversation_count, user.id)
                        }))
                    })
                    .text_size(px(10.0))
                    .text_color(move || theme().muted_foreground),
                ),
        )
        .child(row_glyph_button(
            IconName::Pencil,
            move || {
                SharedString::from(format!(
                    "Rename {}",
                    user().map_or_else(|| "user".to_owned(), |user| user.name)
                ))
            },
            move || {
                if let Some(user) = user() {
                    // The dialog takes over; the menu goes.
                    menu_open.set(false);
                    renaming.set(Some(user));
                }
            },
        ))
        .child(when(
            move || id.get() != DEFAULT_USER_ID,
            move || {
                row_glyph_button(
                    IconName::Trash,
                    || SharedString::from("Delete user and their chats"),
                    move || store::delete_user(&id.get_untracked()),
                )
            },
        ))
}

/// A small square button of one glyph on the surface, named by `label`.
fn row_glyph_button(
    name: IconName,
    label: impl Fn() -> SharedString + 'static,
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

/// The user that cannot go: the server's own profile.
const DEFAULT_USER_ID: &str = "default";

fn new_user_dialog(open: Signal<bool>) -> impl IntoElement {
    let name = signal(String::new());
    let color = signal(store::NEW_USER_COLOR.to_owned());
    let create = move || {
        if store::create_user(&name.get_untracked(), &color.get_untracked()) {
            // The next one starts on the color after, as the web Studio's form.
            color.set(store::next_avatar_color().to_owned());
            open.set(false);
        }
    };
    dialog()
        .presentation(ModalPresentation::FormSheet)
        .on_cancel(move || open.set(false))
        .w(px(400.0))
        .p_6()
        .gap_4()
        .rounded(move || theme().radius)
        .bg(move || theme().background)
        .child(
            text("New user")
                .text_lg()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().foreground),
        )
        .child(field("Name", name))
        .child(color_swatches(color))
        .child(
            view()
                .flex_row()
                .gap_2()
                .justify_end()
                .child(primary_button("Create", create)),
        )
}

/// The avatar's colors to choose from, as the web Studio's new-user form:
/// one swatch each, the chosen one ringed.
fn color_swatches(color: Signal<String>) -> impl IntoElement {
    view().flex_row().items_center().gap_1p5().children(
        store::AVATAR_PALETTE
            .iter()
            .map(|swatch| color_swatch(swatch, color)),
    )
}

/// One swatch of the avatar colors: pressed, it is the one chosen.
fn color_swatch(swatch: &'static str, color: Signal<String>) -> impl IntoElement {
    let chosen = move || color.with(|color| color == swatch);
    button()
        .on_press(move || color.set(swatch.to_owned()))
        .accessibility_label(SharedString::from(format!("Select color {swatch}")))
        .size(px(16.0))
        .rounded(px(8.0))
        .bg(AdaptiveColor::from(avatar_tint(swatch).light))
        .border_2()
        .border_color(move || {
            if chosen() {
                theme().foreground
            } else {
                AdaptiveColor::TRANSPARENT
            }
        })
        .active(|s| s.opacity(0.7))
}

fn rename_user_dialog(renaming: Signal<Option<StudioUser>>) -> impl IntoElement {
    let user = renaming.get_untracked();
    let draft = signal(
        user.as_ref()
            .map_or_else(String::new, |user| user.name.clone()),
    );
    dialog()
        .presentation(ModalPresentation::FormSheet)
        .on_cancel(move || renaming.set(None))
        .w(px(400.0))
        .p_6()
        .gap_4()
        .rounded(move || theme().radius)
        .bg(move || theme().background)
        .child(
            text("Rename user")
                .text_lg()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().foreground),
        )
        .child(field("Name", draft))
        .child(
            view()
                .flex_row()
                .gap_2()
                .justify_end()
                .child(primary_button("Save", move || {
                    if let Some(user) = &user {
                        store::rename_user(&user.id, &draft.get_untracked());
                    }
                    renaming.set(None);
                })),
        )
}

/// The model startup notices, as the web Studio floats them over the page:
/// a model being loaded with its time so far, then ready or failed.
fn model_notices() -> impl IntoElement {
    dynamic(move || {
        let notices = store::runtime().with(|state| state.notices.clone());
        if notices.is_empty() {
            return view().into_element();
        }
        // Floating over the top of the page, as the web's: centered, above
        // everything, taking no room in the flow, and letting a press
        // through where no card is to what is under it (the header).
        view()
            .absolute()
            .pointer_events(PointerEvents::BoxNone)
            .top(px(12.0))
            .left(px(0.0))
            .right(px(0.0))
            .z_index(40)
            .flex_col()
            .items_center()
            .gap_2()
            .px_4()
            .children(notices.iter().map(notice_card))
            .into_element()
    })
}

/// A notice's colors and glyph, by where the load stands.
struct NoticeLook {
    /// The card's fill.
    surface: AdaptiveColor,
    /// Its words.
    ink: AdaptiveColor,
    /// Its accent: the border's tint, the pill, the glyph.
    accent: AdaptiveColor,
    /// Its glyph.
    glyph: IconName,
}

/// The colors and glyph of a notice in `phase`.
fn notice_look(phase: store::NoticePhase) -> NoticeLook {
    use store::NoticePhase;
    match phase {
        NoticePhase::Loading => NoticeLook {
            surface: AdaptiveColor::rgb(0x00FF_FDF8, 0x001E_1C17),
            ink: AdaptiveColor::rgb(0x0014_1413, 0x00F4_F3EE),
            accent: AdaptiveColor::rgb(0x00F5_9E0B, 0x00FB_BF24),
            glyph: IconName::Refresh,
        },
        NoticePhase::Ready => NoticeLook {
            surface: AdaptiveColor::rgb(0x00F3_FCF7, 0x0010_241B),
            ink: AdaptiveColor::rgb(0x0002_2C22, 0x00D1_FAE5),
            accent: AdaptiveColor::rgb(0x0010_B981, 0x0034_D399),
            glyph: IconName::Check,
        },
        NoticePhase::Failed => NoticeLook {
            surface: AdaptiveColor::rgb(0x00FF_F6F6, 0x0026_1414),
            ink: AdaptiveColor::rgb(0x0045_0A0A, 0x00FE_E2E2),
            accent: AdaptiveColor::rgb(0x00EF_4444, 0x00F8_7171),
            glyph: IconName::Square,
        },
    }
}

/// What a notice says: its headline, the pill after it, and the line under.
fn notice_words(notice: &store::ModelNotice, elapsed_ms: u64) -> (String, String, String) {
    use store::NoticePhase;
    let model_id = &notice.model_id;
    match notice.phase {
        NoticePhase::Loading => (
            if notice.first_load {
                format!("正在首次启动模型 {model_id}")
            } else {
                format!("正在加载模型 {model_id}")
            },
            format!("已耗时 {}s", elapsed_ms / 1000),
            if notice.first_load {
                "这是首次启动该模型，需要加载权重并初始化 GPU 管线，会额外花一些时间，请稍候…"
                    .to_owned()
            } else {
                "正在将模型权重载入显存，完成后会自动开始推理…".to_owned()
            },
        ),
        NoticePhase::Ready => (
            format!("模型 {model_id} 已启动就绪"),
            format!("耗时 {}", compact_duration(elapsed_ms)),
            "模型已完成加载并常驻显存，后续请求将直接响应。".to_owned(),
        ),
        NoticePhase::Failed => (
            format!("模型 {model_id} 启动失败"),
            format!("耗时 {}", compact_duration(elapsed_ms)),
            notice
                .error
                .clone()
                .unwrap_or_else(|| "模型加载过程发生错误，请检查模型权重或日志。".to_owned()),
        ),
    }
}

/// One startup notice: its glyph, what it says, and the way to dismiss it.
fn notice_card(notice: &store::ModelNotice) -> impl IntoElement {
    let NoticeLook {
        surface,
        ink,
        accent,
        glyph,
    } = notice_look(notice.phase);
    let elapsed_ms = if notice.phase == store::NoticePhase::Loading {
        store::notice_clock()
            .get()
            .saturating_sub(notice.started_at_ms)
    } else {
        notice.elapsed_ms.unwrap_or(0)
    };
    let (title, pill_text, detail) = notice_words(notice, elapsed_ms);
    let id = notice.model_id.clone();
    view()
        .w_full()
        .max_w(px(576.0))
        .flex_row()
        .items_start()
        .gap_3()
        .rounded(px(16.0))
        .border_1()
        .border_color(accent.opacity(0.4))
        .bg(surface)
        .px_4()
        .py_2p5()
        .child(
            view()
                .size(px(24.0))
                .flex_shrink_0()
                .items_center()
                .justify_center()
                .rounded(px(12.0))
                .bg(accent.opacity(0.15))
                .child(
                    icon()
                        .name(glyph)
                        .size(14.0)
                        .tint(move || Tint::from(accent)),
                ),
        )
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
                        .flex_wrap()
                        .items_center()
                        .gap_2()
                        .child(
                            text(title)
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(ink),
                        )
                        .child(
                            text(pill_text)
                                .text_size(px(10.0))
                                .font_family(parts::MONO)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(accent)
                                .rounded(px(999.0))
                                .px_1p5()
                                .py_0p5()
                                .bg(accent.opacity(0.15)),
                        ),
                )
                .child(
                    text(detail)
                        .text_size(px(11.0))
                        .text_color(ink.opacity(0.8)),
                ),
        )
        .child(
            button()
                .on_press(move || store::dismiss_notice(&id))
                .accessibility_label("Dismiss the notice")
                .size(px(24.0))
                .flex_shrink_0()
                .items_center()
                .justify_center()
                .rounded(px(6.0))
                .active(|s| s.bg(accent.opacity(0.15)))
                .child(
                    icon()
                        .name(IconName::XClose)
                        .size(12.0)
                        .tint(move || Tint::from(ink)),
                ),
        )
}

/// `{ms}ms`, `{s:.1}s` or `{m}m {s}s`, as the web Studio's notices count.
fn compact_duration(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        #[allow(clippy::cast_precision_loss)] // a few seconds in milliseconds
        {
            format!("{:.1}s", ms as f64 / 1000.0)
        }
    } else {
        format!("{}m {}s", ms / 60_000, (ms % 60_000) / 1000)
    }
}

fn notice_banner() -> impl IntoElement {
    when(
        move || store::notice().with(Option::is_some),
        move || {
            let notice = store::notice();
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .px_4()
                .py_2()
                .bg(move || theme().destructive.opacity(0.1))
                .child(
                    text(move || notice.with(|notice| notice.clone().unwrap_or_default()))
                        .text_xs()
                        .flex_1()
                        .text_color(move || theme().destructive),
                )
                .child(ghost_icon_button(IconName::XClose, "Dismiss", move || {
                    store::notice().set(None);
                }))
        },
    )
}

fn pages() -> impl IntoElement {
    view()
        .flex_1()
        .flex_col()
        .min_h_0()
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Chat)),
            || page(Tab::Chat, chat_page()),
        ))
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Realtime)),
            || page(Tab::Realtime, realtime_page()),
        ))
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Decide)),
            || page(Tab::Decide, decide_page()),
        ))
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Speech)),
            || page(Tab::Speech, speech_page()),
        ))
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Transcribe)),
            || page(Tab::Transcribe, asr_page()),
        ))
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Music)),
            || page(Tab::Music, music_page()),
        ))
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Video)),
            || page(Tab::Video, video_page()),
        ))
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Svg)),
            || page(Tab::Svg, svg_page()),
        ))
        .child(when(
            move || store::mounted().with(|mounted| mounted.has(Tab::Runtime)),
            || page(Tab::Runtime, runtime_page()),
        ))
}

fn page(tab: Tab, content: impl IntoElement) -> impl IntoElement {
    view()
        .flex_1()
        .flex_col()
        .min_h_0()
        .style_when(
            move || store::tab().with(|current| *current != tab),
            Styled::hidden,
        )
        .child(content)
}
