//! The pieces that play a clip: the round button that plays or stops it, and
//! how far in it is.

use std::{cell::RefCell, rc::Rc};

use nsh_base::{button, theme};
use nsh_core::prelude::*;

use crate::{
    audio::playback::{self, PlaybackState},
    ui::{
        icons::{IconName, Tint, icon},
        parts::bar,
    },
};

/// Whether the clip `id` is the one loading or playing.
#[must_use]
pub fn is_playing(id: &str) -> bool {
    let view = playback::view();
    view.id.with(|current| current.as_deref() == Some(id))
        && view
            .state
            .with(|state| matches!(*state, PlaybackState::Playing | PlaybackState::Loading))
}

/// How far the clip `id` has played, 0..1; 0 when it is not the one playing
/// or its length is not known yet.
#[must_use]
pub fn fraction_of(id: &str) -> f32 {
    let view = playback::view();
    if !view.id.with(|current| current.as_deref() == Some(id)) {
        return 0.0;
    }
    let duration = view.duration_ms.get().unwrap_or(0.0);
    if duration <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_possible_truncation)] // a share of a clip, 0..=1
    {
        (view.position_ms.get() / duration).clamp(0.0, 1.0) as f32
    }
}

/// Where the clip `id` has played to, in seconds; 0 when it is not the one
/// playing.
#[must_use]
pub fn position_of(id: &str) -> f64 {
    let view = playback::view();
    if !view.id.with(|current| current.as_deref() == Some(id)) {
        return 0.0;
    }
    view.position_ms.get() / 1000.0
}

/// `00:00.00 / 01:29.95`: where the clip `id` is and how long it runs.
#[must_use]
pub fn timecode_of(id: &str) -> String {
    let view = playback::view();
    let (position, duration) = if view.id.with(|current| current.as_deref() == Some(id)) {
        (
            view.position_ms.get(),
            view.duration_ms.get().unwrap_or(0.0),
        )
    } else {
        (0.0, 0.0)
    };
    format!("{} / {}", timecode(position), timecode(duration))
}

/// `mm:ss.cc` of a position in milliseconds.
#[must_use]
pub fn timecode(ms: f64) -> String {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // a position in milliseconds, non-negative and far below u64::MAX
    let centis = (ms.max(0.0).round() / 10.0) as u64;
    format!(
        "{:02}:{:02}.{:02}",
        centis / 6000,
        (centis / 100) % 60,
        centis % 100
    )
}

/// A seek asked before the clip said how long it is: the clip and where,
/// in 0..1; played once its duration is known.
#[derive(Debug, Clone, PartialEq)]
struct PendingSeek {
    /// The clip.
    id: String,
    /// Where, in 0..1.
    fraction: f32,
}

#[derive(Default)]
struct Pending(Rc<RefCell<Option<PendingSeek>>>);

/// Plays the clip `id` at `url` from `fraction` of the way in, as the web
/// Studio's waveform click does whether or not the clip played before: a
/// clip not yet loaded starts, and jumps to the place once it says how long
/// it is.
pub fn seek_to(id: &str, url: &str, fraction: f32) {
    let view = playback::view();
    let duration = view.duration_ms.get().unwrap_or(0.0);
    let fraction = fraction.clamp(0.0, 1.0);
    if playback::is_current(id) && duration > 0.0 {
        #[allow(clippy::cast_precision_loss)] // a share of a clip, 0..=1
        let from = f64::from(fraction) * duration;
        playback::play(id, url, Some(from));
        return;
    }
    global::<Pending>().with(|pending| {
        pending.0.replace(Some(PendingSeek {
            id: id.to_owned(),
            fraction,
        }))
    });
    // From the start, until the length is known.
    playback::play(id, url, None);
}

/// The jump a [`seek_to`] asked of the clip `id` before its length was
/// known, in milliseconds of `duration_ms`; taken, so it is asked once.
pub fn take_pending_seek(id: &str, duration_ms: f64) -> Option<f64> {
    global::<Pending>().with(|pending| {
        let mut pending = pending.0.borrow_mut();
        let asked = pending.as_ref().filter(|asked| asked.id == id)?;
        let fraction = asked.fraction;
        *pending = None;
        #[allow(clippy::cast_precision_loss)] // a share of a clip, 0..=1
        Some(f64::from(fraction) * duration_ms)
    })
}

/// Plays the clip `id` at `url` from the start again.
pub fn restart(id: &str, url: &str) {
    playback::play(id, url, Some(0.0));
}

/// A round button that plays, pauses or resumes the clip `id` at `url`,
/// showing which it would do.
pub fn play_button(id: String, url: String) -> impl IntoElement {
    let icon_id = id.clone();
    let playing = move || {
        playback::view()
            .id
            .with(|current| current.as_deref() == Some(icon_id.as_str()))
            && playback::view()
                .state
                .with(|state| matches!(*state, PlaybackState::Playing | PlaybackState::Loading))
    };
    button()
        .on_press(move || playback::toggle(&id, &url))
        .size(px(32.0))
        .items_center()
        .justify_center()
        .rounded(px(16.0))
        .bg(move || theme().primary)
        .active(|s| s.opacity(0.6))
        .accessibility_label("Play or pause")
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
                .tint(move || Tint::from(theme().primary_foreground)),
        )
}

/// How far the clip `id` is, and how long, while it is the one playing.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a player's position in milliseconds: non-negative, far below u64::MAX
pub fn progress_of(id: &str, bar_width: f32) -> impl IntoElement {
    let playback_view = playback::view();
    let id = id.to_owned();
    let id_for_bar = id.clone();
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(bar(bar_width, move || {
            let is_this = playback_view
                .id
                .with(|current| current.as_deref() == Some(id_for_bar.as_str()));
            if !is_this {
                return 0.0;
            }
            let duration = playback_view.duration_ms.get().unwrap_or(0.0);
            if duration <= 0.0 {
                return 0.0;
            }
            #[allow(clippy::cast_possible_truncation)] // a 0..1 fraction
            {
                (playback_view.position_ms.get() / duration) as f32
            }
        }))
        .child(
            text(move || {
                let is_this = playback_view
                    .id
                    .with(|current| current.as_deref() == Some(id.as_str()));
                if !is_this {
                    return String::new();
                }
                let state = playback_view.state.get();
                if state == PlaybackState::Failed {
                    return "could not play".to_owned();
                }
                let text = format!(
                    "{} / {}",
                    crate::ui::parts::clock(playback_view.position_ms.get() as u64),
                    playback_view
                        .duration_ms
                        .get()
                        .map_or_else(|| "—".to_owned(), |ms| crate::ui::parts::clock(ms as u64))
                );
                if state.label().is_empty() {
                    text
                } else {
                    format!("{} · {text}", state.label())
                }
            })
            .text_xs()
            .text_color(move || theme().muted_foreground),
        )
}
