//! Small pieces the pages and the header share: pills, bars and dots.

use std::{fmt::Write as _, rc::Rc};

use nsh_base::theme;
use nsh_core::prelude::*;

use crate::api::dto::JobRecord;

/// What a pill says about its subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    /// Nothing to warn about.
    Neutral,
    /// The brand's color: resident, live.
    Accent,
    /// Something went wrong.
    Danger,
}

impl Tone {
    fn colors(self) -> (AdaptiveColor, AdaptiveColor) {
        let theme = theme();
        match self {
            Tone::Neutral => (theme.muted, theme.muted_foreground),
            Tone::Accent => (theme.primary.opacity(0.15), theme.primary),
            Tone::Danger => (theme.destructive.opacity(0.15), theme.destructive),
        }
    }
}

/// A small rounded label (`device · 12.4 GiB / 64 GiB`, `qwen4 · ready`), in
/// the look of `tone`, which may follow the state it names.
pub fn pill(
    content: impl IntoReactive<SharedString>,
    tone: impl Fn() -> Tone + 'static,
) -> impl IntoElement {
    let tone = Rc::new(tone);
    let fill_tone = tone.clone();
    view()
        .px_2()
        .py_1()
        .rounded(px(6.0))
        .bg(move || fill_tone().colors().0)
        .child(
            text(content)
                .text_xs()
                .text_color(move || tone().colors().1),
        )
}

/// A bar `width` points wide showing `fraction` of a whole (GPU memory
/// against its budget).
pub fn bar(width: f32, fraction: impl Fn() -> f32 + 'static) -> impl IntoElement {
    view()
        .w(px(width))
        .h(px(6.0))
        .rounded(px(3.0))
        .bg(move || theme().muted)
        .child(
            view()
                .h_full()
                .rounded(px(3.0))
                .bg(move || theme().primary)
                .w(move || px(width * fraction().clamp(0.0, 1.0))),
        )
}

/// A meter of `levels` (0..1 each) drawn as bars across `width`, the newest
/// at the right: a recording's loudness over time.
#[allow(clippy::cast_precision_loss)] // bar counts as pixels
pub fn meter(
    width: Points,
    height: Points,
    levels: impl Fn() -> Vec<f32> + 'static,
) -> impl IntoElement {
    view()
        .w(width)
        .h(height)
        .rounded(px(6.0))
        .bg(move || theme().muted)
        .overflow_hidden()
        .child(
            canvas(move || {
                let levels = levels();
                let count = levels.len().max(1);
                let total = width.0;
                let bar_w = (total / count as f32).max(1.0);
                let gap = (bar_w * 0.3).min(1.5);
                let painter = Painter::new()
                    .fill_color(color(theme().primary))
                    .stroke_color(color(theme().primary));
                levels
                    .iter()
                    .enumerate()
                    .fold(painter, |painter, (index, level)| {
                        let bar_h = (*level * height.0 * 0.9).max(1.5);
                        let x = index as f32 * bar_w;
                        let y = (height.0 - bar_h) / 2.0;
                        painter
                            .begin_path()
                            .round_rect(
                                Bounds::new(point(px(x), px(y)), size(px(bar_w - gap), px(bar_h))),
                                px(1.0),
                            )
                            .fill()
                    })
            })
            .size_full(),
        )
}

/// A waveform of `peaks` (0..1 each, as many as bars) across whatever width
/// it is laid out at, `height` tall, as the web Studio's player draws it:
/// the part already played in the brand's color, the rest faint, a playhead
/// between them; pressed, it seeks to where. Without peaks, a flat line of
/// faint bars.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
// bar positions as pixels: small and positive
pub fn waveform(
    height: f32,
    peaks: impl Fn() -> Vec<f32> + 'static,
    progress: impl Fn() -> f32 + 'static,
    seek: impl Fn(f32) + 'static,
) -> impl IntoElement {
    waveform_highlighted(height, peaks, progress, seek, Vec::new, || None)
}

/// [`waveform`] with spans tinted red behind the bars over their seconds of
/// `duration`, as the web Studio's player marks the `CutDesk` filler spans.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
// bar positions as pixels: small and positive
pub fn waveform_highlighted(
    height: f32,
    peaks: impl Fn() -> Vec<f32> + 'static,
    progress: impl Fn() -> f32 + 'static,
    seek: impl Fn(f32) + 'static,
    highlights: impl Fn() -> Vec<(f64, f64)> + 'static,
    duration: impl Fn() -> Option<f64> + 'static,
) -> impl IntoElement {
    let width = signal(0.0_f32);
    let peaks = Rc::new(peaks);
    let progress = Rc::new(progress);
    let draw_peaks = peaks.clone();
    let draw_progress = progress;
    let highlights = Rc::new(highlights);
    let duration = Rc::new(duration);
    view()
        .w_full()
        .h(px(height))
        .rounded(px(6.0))
        .bg(crate::ui::palette::track())
        .overflow_hidden()
        .on_layout(move |b: &Bounds<Points>| width.set(b.size.width.0))
        .on_press(move |e: &PressEvent| {
            let width = width.get();
            if width > 0.0 {
                seek((e.position.x.0 / width).clamp(0.0, 1.0));
            }
        })
        .child(
            canvas(move || {
                let width = width.get();
                let read = draw_peaks();
                let flat = [0.08; 180];
                let peaks: &[f32] = if read.is_empty() { &flat } else { &read };
                let progress = draw_progress();
                let count = peaks.len().max(1);
                let step = width / count as f32;
                let bar_w = (step * 0.64).max(1.5);
                let mid = height / 2.0;
                let max_h = height * 0.84;
                let played = color(crate::ui::palette::accent());
                let rest = color(AdaptiveColor::rgb(0x0014_1413, 0x00F4_F3EE).opacity(0.22));
                // The marked spans behind the bars, then the faint bars, then
                // the played ones over them.
                let painter = Painter::new().fill_color(color(
                    AdaptiveColor::rgb(0x00EF_4444, 0x00F8_7171).opacity(0.18),
                ));
                let painter = match duration() {
                    Some(seconds) if seconds > 0.0 => {
                        highlights().iter().fold(painter, |painter, (start, end)| {
                            let x = (start / seconds) as f32 * width;
                            let w = ((end - start).max(0.0) / seconds) as f32 * width;
                            painter
                                .begin_path()
                                .rect(Bounds::new(point(px(x), px(0.0)), size(px(w), px(height))))
                                .fill()
                        })
                    }
                    _ => painter,
                };
                let painter = painter.fill_color(rest);
                let painter = peaks
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| (*index as f32 / count as f32) > progress)
                    .fold(painter, |painter, (index, peak)| {
                        let bar_h = (*peak * max_h).max(3.0);
                        let x = index as f32 * step + (step - bar_w) / 2.0;
                        let y = mid - bar_h / 2.0;
                        let bounds = Bounds::new(point(px(x), px(y)), size(px(bar_w), px(bar_h)));
                        painter.begin_path().round_rect(bounds, px(2.0)).fill()
                    });
                let painter = painter.fill_color(played);
                let painter = peaks
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| (*index as f32 / count as f32) <= progress)
                    .fold(painter, |painter, (index, peak)| {
                        let bar_h = (*peak * max_h).max(3.0);
                        let x = index as f32 * step + (step - bar_w) / 2.0;
                        let y = mid - bar_h / 2.0;
                        let bounds = Bounds::new(point(px(x), px(y)), size(px(bar_w), px(bar_h)));
                        painter.begin_path().round_rect(bounds, px(2.0)).fill()
                    });
                // The playhead, a hair of the brand's color across the box.
                let head_x = (progress * width).max(1.0);
                painter
                    .begin_path()
                    .rect(Bounds::new(
                        point(px(head_x - 1.0), px(0.0)),
                        size(px(2.0), px(height)),
                    ))
                    .fill()
            })
            .size_full(),
        )
}

/// How far a job's bar is at least filled while it runs, as the web Studio's
/// shimmers from: 4 %.
pub const PROGRESS_FLOOR: f64 = 0.04;

/// What a job says of its numbers, as the web Studio's progress line ends:
/// `{percent}%`, then ` · {elapsed}s` and ` · GPU {gib} GiB` once the job
/// wrote them down.
#[must_use]
pub fn job_facts(job: &JobRecord) -> String {
    let percent = (job.progress.clamp(0.0, 1.0) * 100.0).round();
    let mut facts = format!("{percent:.0}%");
    if let Some(secs) = job.elapsed_secs() {
        let _ = write!(facts, " · {secs:.1}s");
    }
    if let Some(mib) = job.gpu_allocated_mib() {
        let _ = write!(facts, " · GPU {:.2} GiB", mib / 1024.0);
    }
    facts
}

/// How much of a job's bar is filled: its progress, at least
/// [`PROGRESS_FLOOR`] while it still runs.
#[must_use]
pub fn job_fill(job: &JobRecord) -> f64 {
    let progress = job.progress.clamp(0.0, 1.0);
    if job.state.is_terminal() {
        progress
    } else {
        progress.max(PROGRESS_FLOOR)
    }
}

/// How a job is going: what it is doing in the server's words with its
/// numbers beside it, and a bar as wide as the room it is given; nothing
/// while there is no job.
pub fn job_progress(job: impl Fn() -> Option<JobRecord> + 'static) -> impl IntoElement {
    let job = Rc::new(job);
    let shown = job.clone();
    let label = job.clone();
    let shown_again = job.clone();
    let bar_job = job;
    let width = signal(0.0_f32);
    let bar_width = width;
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .w_full()
        .on_layout(move |bounds: &Bounds<Points>| width.set(bounds.size.width.0))
        .child(when(
            move || shown().is_some(),
            move || {
                let label = label.clone();
                let facts = label.clone();
                view()
                    .w_full()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        text(move || label().map_or_default(|job| job.message().to_owned()))
                            .flex_1()
                            .min_w_0()
                            .number_of_lines(1)
                            .text_xs()
                            .text_color(move || theme().muted_foreground),
                    )
                    .child(
                        text(move || facts().map_or_default(|job| job_facts(&job)))
                            .text_size(px(11.0))
                            .font_family(MONO)
                            .text_color(move || theme().muted_foreground),
                    )
            },
        ))
        .child(when(
            move || shown_again().is_some(),
            move || {
                let bar_job = bar_job.clone();
                let measured = bar_width;
                dynamic(move || {
                    let job = bar_job.clone();
                    let width = measured.get();
                    if width <= 0.0 {
                        return view().into_element();
                    }
                    bar(width, move || {
                        #[allow(clippy::cast_possible_truncation)] // a 0..1 fraction
                        {
                            job().map_or(0.0, |job| job_fill(&job) as f32)
                        }
                    })
                    .into_element()
                })
            },
        ))
}

/// `m:ss` of a duration in milliseconds.
#[must_use]
pub fn clock(millis: u64) -> String {
    let seconds = millis / 1000;
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

/// How long ago `unix_seconds` was, in words (`3m ago`).
#[must_use]
pub fn time_ago(unix_seconds: u64) -> String {
    crate::api::dto::format_time_ago(
        (unix_seconds * 1000).cast_signed(),
        crate::api::dto::unix_millis().cast_signed(),
    )
}

/// The web Studio's editorial serif: page titles and the wordmark.
pub const SERIF: &str = "Charter, Iowan Old Style, New York, Songti SC, Georgia, Cambria, serif";

/// What the machine says: ids, sizes, speeds, commands.
pub const MONO: &str = "JetBrains Mono, SFMono-Regular, Menlo, Monaco, monospace";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::dto::JobState;

    #[test]
    fn test_should_clock_a_duration() {
        assert_eq!(clock(0), "0:00");
        assert_eq!(clock(61_500), "1:01");
        assert_eq!(clock(600_000), "10:00");
    }

    fn job(state: &str, progress: f64, metadata: &serde_json::Value) -> JobRecord {
        serde_json::from_str(&format!(
            r#"{{"id":"j","state":"{state}","progress":{progress},"metadata":{metadata}}}"#
        ))
        .unwrap()
    }

    #[test]
    fn test_should_say_what_a_job_is_doing_from_its_metadata_then_its_stage() {
        let told = job(
            "running",
            0.4,
            &serde_json::json!({"message": "Sampling 12 / 30", "stageKey": "stage_b_dit"}),
        );
        assert_eq!(told.message(), "Sampling 12 / 30");
        assert_eq!(told.stage_key(), "stage_b_dit");
        let bare = job("running", 0.4, &serde_json::Value::Null);
        assert_eq!(bare.message(), "Starting…");
        assert_eq!(bare.stage_key(), "");
        let staged = JobRecord {
            stage: "queued".to_owned(),
            ..bare
        };
        assert_eq!(staged.message(), "queued");
        assert_eq!(staged.stage_key(), "queued");
        assert_eq!(staged.state, JobState::Running);
    }

    #[test]
    fn test_should_word_the_elapsed_time_and_the_gpu_memory_of_a_job() {
        let told = job(
            "running",
            0.456,
            &serde_json::json!({"elapsedSecs": 12.34, "gpuAllocatedMib": 5120}),
        );
        assert_eq!(job_facts(&told), "46% · 12.3s · GPU 5.00 GiB");
        let bare = job("queued", 0.0, &serde_json::Value::Null);
        assert_eq!(job_facts(&bare), "0%");
        // A string where a number belongs is nothing, as on the web.
        let wrong = job("running", 0.0, &serde_json::json!({"elapsedSecs": "12.3"}));
        assert_eq!(job_facts(&wrong), "0%");
    }

    #[test]
    fn test_should_fill_a_running_jobs_bar_from_four_percent() {
        let starting = job("running", 0.0, &serde_json::Value::Null);
        assert_eq!(job_fill(&starting), PROGRESS_FLOOR);
        let going = job("running", 0.5, &serde_json::Value::Null);
        assert_eq!(job_fill(&going), 0.5);
        // A job that ended shows exactly how far it got.
        let cancelled = job("cancelled", 0.0, &serde_json::Value::Null);
        assert_eq!(job_fill(&cancelled), 0.0);
        let done = job("completed", 1.0, &serde_json::Value::Null);
        assert_eq!(job_fill(&done), 1.0);
    }
}
