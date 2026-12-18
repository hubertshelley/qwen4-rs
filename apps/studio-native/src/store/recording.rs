//! The voice recording studio (LoRA): datasets of clips to say, recorded here
//! with the microphone, and exported for training the voice.

impl Default for RecordingState {
    /// The web Studio's booth as it opens: a saved take plays back by
    /// itself, and new clips are asked in the natural delivery.
    fn default() -> Self {
        Self {
            datasets: Vec::new(),
            active: None,
            new_name: String::new(),
            // The web's checkbox is ticked: the 70 curated prompts are seeded.
            new_seed: true,
            new_text: String::new(),
            style: DEFAULT_STYLE.to_owned(),
            style_filter: "all".to_owned(),
            status_filter: StatusFilter::All,
            error: None,
            recording_clip: None,
            recording: false,
            level: 0.0,
            peak: 0.0,
            elapsed_ms: 0,
            exported: None,
            selected: None,
            auto_replay: true,
            auto_advance: false,
        }
    }
}

/// The delivery new clips are asked in until another is chosen, as the web
/// Studio's `bulkStyle`.
pub const DEFAULT_STYLE: &str = "natural";

use std::{cell::RefCell, rc::Rc};

use nsh_core::prelude::*;

use crate::{
    api::speech::{self, base64},
    audio::recorder::Recorder,
    store::media as runner,
};

/// The deliveries a clip is said in, as `(value, label)`.
pub const STYLES: [(&str, &str); 4] = [
    ("natural", "Natural"),
    ("podcast", "Podcast"),
    ("energetic", "Energetic"),
    ("calm", "Calm"),
];

/// The style filter of the clip list (`all`, or a style's id).
pub const STYLE_FILTERS: [(&str, &str); 5] = [
    ("all", "all"),
    ("natural", "natural"),
    ("podcast", "podcast"),
    ("energetic", "energetic"),
    ("calm", "calm"),
];

/// Which clips the list shows by their take, as the web Studio's status
/// filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StatusFilter {
    /// Every clip.
    #[default]
    All,
    /// Those without a take.
    Unrecorded,
    /// Those with a take.
    Recorded,
    /// Those whose take is recorded but not graded `good`.
    Check,
}

impl StatusFilter {
    /// Every filter, in the order the chips show them.
    pub const ALL: [StatusFilter; 4] = [
        StatusFilter::All,
        StatusFilter::Unrecorded,
        StatusFilter::Recorded,
        StatusFilter::Check,
    ];

    /// The word the chip shows.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            StatusFilter::All => "All",
            StatusFilter::Unrecorded => "Unrecorded",
            StatusFilter::Recorded => "Recorded",
            StatusFilter::Check => "Needs Check",
        }
    }
}

/// A word on what each delivery sounds like, as the web Studio's tip says.
pub const STYLE_TIPS: [(&str, &str); 4] = [
    (
        "natural",
        "Speak naturally at your everyday conversational pace and volume.",
    ),
    (
        "podcast",
        "Relaxed, clear tech-podcast delivery with natural emphasis on key terms.",
    ),
    (
        "energetic",
        "Upbeat, expressive demo narration with slightly brighter energy.",
    ),
    (
        "calm",
        "Unhurried, gentle storytelling tone with soft phrasing.",
    ),
];

/// The delivery clips are added in: the one chosen, else the default.
#[must_use]
pub fn style_or_default(style: &str) -> &str {
    if STYLES.iter().any(|(value, _)| *value == style) {
        style
    } else {
        DEFAULT_STYLE
    }
}

/// The tip for `style`, and the natural one when it has none of its own.
#[must_use]
pub fn style_tip(style: &str) -> &'static str {
    STYLE_TIPS
        .iter()
        .find(|(value, _)| *value == style)
        .map_or(STYLE_TIPS[0].1, |(_, tip)| *tip)
}

/// The voice recording studio.
#[allow(clippy::struct_excessive_bools)] // a form of switches: the switches themselves
#[derive(Debug, Clone, PartialEq)]
pub struct RecordingState {
    /// The datasets, by name.
    pub datasets: Vec<speech::DatasetSummary>,
    /// The dataset shown, with its clips.
    pub active: Option<speech::DatasetRecord>,
    /// The name typed for a new dataset.
    pub new_name: String,
    /// Whether a new dataset is seeded with the 70 curated prompts.
    pub new_seed: bool,
    /// The text typed for new clips.
    pub new_text: String,
    /// The delivery new clips are said in (an id from [`STYLES`]);
    /// [`DEFAULT_STYLE`] until another is chosen.
    pub style: String,
    /// Which styles the clip list shows (`all`, or a style's id).
    pub style_filter: String,
    /// Which takes the clip list shows.
    pub status_filter: StatusFilter,
    /// Why the last attempt failed.
    pub error: Option<String>,
    /// The clip the microphone is recording, when one is.
    pub recording_clip: Option<String>,
    /// Whether the microphone records.
    pub recording: bool,
    /// How loud the microphone is while it records, 0..1: the chunk's RMS
    /// as the web's bar scales it (`rms × 3.5`, at most 1).
    pub level: f32,
    /// The loudest sample the microphone got during the recording, 0..1 (a
    /// take clips at [`crate::audio::recorder::CLIP_LEVEL`]).
    pub peak: f32,
    /// How long the recording has run, in milliseconds.
    pub elapsed_ms: u64,
    /// What exporting the dataset gave, once done.
    pub exported: Option<speech::DatasetExport>,
    /// The clip the booth shows (the web Studio's teleprompter), when one is.
    pub selected: Option<String>,
    /// Whether a saved take plays back by itself.
    pub auto_replay: bool,
    /// Whether saving a take moves the booth to the next clip without one.
    pub auto_advance: bool,
}

impl RecordingState {
    /// Whether `clip` passes the style and status filters, as the web Studio
    /// filters its list (`Needs Check`: a take that is not graded `good`).
    #[must_use]
    pub fn shows(&self, clip: &speech::DatasetClip) -> bool {
        if self.style_filter != "all" && clip.style != self.style_filter {
            return false;
        }
        match self.status_filter {
            StatusFilter::All => true,
            StatusFilter::Unrecorded => !clip.recorded,
            StatusFilter::Recorded => clip.recorded,
            StatusFilter::Check => {
                clip.recorded
                    && clip
                        .metrics
                        .as_ref()
                        .is_none_or(|metrics| metrics.quality != "good")
            }
        }
    }

    /// The clips the list shows: the dataset's, filtered.
    #[must_use]
    pub fn filtered_clips(&self) -> Vec<&speech::DatasetClip> {
        self.active.as_ref().map_or_else(Vec::new, |dataset| {
            dataset
                .clips
                .iter()
                .filter(|clip| self.shows(clip))
                .collect()
        })
    }

    /// The clip the booth shows: the chosen one while it is in the dataset,
    /// else the first of the list without a take, else the list's first.
    #[must_use]
    pub fn booth_clip(&self) -> Option<&speech::DatasetClip> {
        let clips = self
            .active
            .as_ref()
            .map(|dataset| dataset.clips.as_slice())?;
        let shown = self.filtered_clips();
        clips
            .iter()
            .find(|clip| Some(&clip.id) == self.selected.as_ref())
            .or_else(|| shown.iter().copied().find(|clip| !clip.recorded))
            .or_else(|| shown.first().copied())
    }

    /// The booth's clip's page in the list, 1-based, and how many the list
    /// shows.
    #[must_use]
    pub fn booth_position(&self) -> (usize, usize) {
        let shown = self.filtered_clips();
        let index = self
            .booth_clip()
            .and_then(|clip| shown.iter().position(|other| other.id == clip.id))
            .unwrap_or(0);
        (index + 1, shown.len())
    }
    /// The active dataset's name, when one is shown.
    #[must_use]
    pub fn active_name(&self) -> Option<&str> {
        self.active.as_ref().map(|dataset| dataset.name.as_str())
    }
}

/// The recording studio's state.
#[must_use]
pub fn recording() -> Signal<RecordingState> {
    global()
}

/// Changes the state with `change`.
pub fn update(change: impl FnOnce(&mut RecordingState) + 'static) {
    recording().update(|state| change(state));
}

/// Opens the studio: reads the datasets.
pub fn load() {
    runner::root_spawn(async move { load_datasets().await });
}

/// Reads the datasets.
pub async fn load_datasets() {
    match speech::datasets().await {
        Ok(datasets) => update(move |state| state.datasets = datasets),
        Err(error) => update(move |state| state.error = Some(error.to_string())),
    }
}

/// Reads the active dataset again (its clips).
async fn reload_active() {
    let Some(name) = recording().with(|state| state.active_name().map(str::to_owned)) else {
        return;
    };
    match speech::dataset(&name).await {
        Ok(dataset) => update(move |state| state.active = Some(dataset)),
        Err(error) => update(move |state| state.error = Some(error.to_string())),
    }
}

/// Whether a new dataset can be created: its name says something.
#[must_use]
pub fn can_create() -> bool {
    recording().with(|state| !state.new_name.trim().is_empty())
}

/// Shows the clips of `style` (`all`, or a style's id) in the list.
pub fn filter_style(style: &str) {
    let style = style.to_owned();
    update(move |state| state.style_filter = style);
}

/// Shows the clips whose take is `filter`.
pub fn filter_status(filter: StatusFilter) {
    update(move |state| state.status_filter = filter);
}

/// Creates a dataset under the name typed, slugified as the web Studio does
/// and described by that name, seeded with the curated prompts when the
/// checkbox is ticked, and opens it. `false` when the name is empty.
#[must_use]
pub fn create() -> bool {
    let Some((display, seed)) = recording().with(|state| {
        let display = state.new_name.trim().to_owned();
        (!display.is_empty()).then_some((display, state.new_seed))
    }) else {
        return false;
    };
    let slug = slug_of(&display);
    runner::root_spawn(async move {
        match speech::create_dataset(&slug, Some(&display), seed).await {
            Ok(()) => {
                update(|state| {
                    state.new_name.clear();
                    state.error = None;
                });
                load_datasets().await;
                open(&slug);
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
    true
}

/// A dataset's name as the web Studio makes it: the voice slug of what was
/// typed.
#[must_use]
pub fn slug_of(display: &str) -> String {
    super::speech::slugify_voice_name(display)
}

/// Opens a dataset: reads its clips.
/// Shows `clip` in the booth.
pub fn select_clip(id: &str) {
    let id = id.to_owned();
    update(move |state| state.selected = Some(id));
}

/// Moves the booth to the clip `steps` away in the list, wrapping around.
pub fn navigate_clip(steps: i64) {
    let target = recording().with(|state| {
        let shown = state.filtered_clips();
        if shown.is_empty() {
            return String::new();
        }
        let len = i64::try_from(shown.len()).unwrap_or(i64::MAX);
        let current = i64::try_from(
            shown
                .iter()
                .position(|clip| state.booth_clip().is_some_and(|booth| booth.id == clip.id))
                .unwrap_or(0),
        )
        .unwrap_or(0);
        shown
            .get(usize::try_from((current + steps).rem_euclid(len)).unwrap_or(0))
            .map_or_else(String::new, |clip| clip.id.clone())
    });
    if !target.is_empty() {
        select_clip(&target);
    }
}

/// Moves the booth to the next clip in the list without a take, around from
/// the first.
pub fn jump_next_unrecorded() {
    let target = recording().with(|state| {
        let shown = state.filtered_clips();
        let len = shown.len();
        let current = shown
            .iter()
            .position(|clip| state.booth_clip().is_some_and(|booth| booth.id == clip.id))
            .unwrap_or(0);
        (1..=len)
            .map(|step| shown[(current + step) % len])
            .find(|clip| !clip.recorded)
            .or_else(|| shown.first().copied())
            .map_or_else(String::new, |clip| clip.id.clone())
    });
    if !target.is_empty() {
        select_clip(&target);
    }
}

/// The URL the booth's clip's saved take is served at.
#[must_use]
pub fn take_url(dataset: &str, clip_id: &str) -> String {
    super::url(&take_path(dataset, clip_id))
}

/// The path a clip's take is served at.
#[must_use]
pub fn take_path(dataset: &str, clip_id: &str) -> String {
    format!(
        "/v1/audio/datasets/{}/clips/{}/audio",
        crate::api::encode_path(dataset),
        crate::api::encode_path(clip_id)
    )
}

/// Plays the booth's clip's saved take again, as the web's R does.
pub fn replay_clip() {
    let Some((name, id)) = recording().with(|state| {
        let name = state.active_name().map(str::to_owned)?;
        let clip = state.booth_clip()?;
        Some((name, clip.id.clone()))
    }) else {
        return;
    };
    crate::audio::playback::play(&format!("take-{id}"), &take_url(&name, &id), None);
}

/// Toggles whether a saved take plays back by itself.
pub fn toggle_auto_replay() {
    update(|state| state.auto_replay = !state.auto_replay);
}

/// Toggles whether saving a take moves the booth on.
pub fn toggle_auto_advance() {
    update(|state| state.auto_advance = !state.auto_advance);
}

/// Opens the dataset `name`: its clips, and the booth on the first without a
/// take.
pub fn open(name: &str) {
    let name = name.to_owned();
    runner::root_spawn(async move {
        match speech::dataset(&name).await {
            Ok(dataset) => update(move |state| {
                state.selected = None;
                state.active = Some(dataset);
                state.exported = None;
                state.error = None;
            }),
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Deletes a dataset (its clips go with it).
pub fn delete_dataset(name: &str) {
    let name = name.to_owned();
    runner::root_spawn(async move {
        match speech::delete_dataset(&name).await {
            Ok(()) => {
                update(move |state| {
                    if state.active_name() == Some(name.as_str()) {
                        state.active = None;
                    }
                });
                load_datasets().await;
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Adds clips for the text typed, in the delivery chosen, to the active
/// dataset.
#[must_use]
pub fn add_clips() -> bool {
    let prepared = recording().with(|state| {
        let name = state.active_name()?.to_owned();
        let text = state.new_text.trim().to_owned();
        if text.is_empty() {
            return None;
        }
        Some((name, style_or_default(&state.style).to_owned(), text))
    });
    let Some((name, style, text)) = prepared else {
        return false;
    };
    runner::root_spawn(async move {
        match speech::add_dataset_clips(&name, &style, &text).await {
            Ok(()) => {
                update(|state| {
                    state.new_text.clear();
                    state.error = None;
                });
                reload_active().await;
                load_datasets().await;
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
    true
}

/// Deletes a clip of the active dataset.
pub fn delete_clip(clip_id: &str) {
    let Some(name) = recording().with(|state| state.active_name().map(str::to_owned)) else {
        return;
    };
    let clip_id = clip_id.to_owned();
    runner::root_spawn(async move {
        match speech::delete_dataset_clip(&name, &clip_id).await {
            Ok(()) => {
                reload_active().await;
                load_datasets().await;
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Clears a clip's recording and keeps its text, as the web's Clear Take.
pub fn clear_take(clip_id: &str) {
    let Some(name) = recording().with(|state| state.active_name().map(str::to_owned)) else {
        return;
    };
    let clip_id = clip_id.to_owned();
    runner::root_spawn(async move {
        match speech::clear_dataset_clip_audio(&name, &clip_id).await {
            Ok(()) => {
                reload_active().await;
                load_datasets().await;
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// The microphone while a clip is recorded.
#[derive(Debug, Default)]
struct Microphone(Rc<RefCell<Option<Recorder>>>);

/// Records the microphone for the clip `clip_id`; the level follows it.
pub fn start_recording(clip_id: &str) {
    if recording().with(|state| state.recording) {
        return;
    }
    let clip_id = clip_id.to_owned();
    runner::root_spawn(async move {
        let opened = super::off_thread(Recorder::start).await;
        match opened {
            Ok(recorder) => {
                global::<Microphone>().with(|microphone| microphone.0.replace(Some(recorder)));
                update(move |state| {
                    state.recording = true;
                    state.recording_clip = Some(clip_id);
                    state.elapsed_ms = 0;
                    state.level = 0.0;
                    state.peak = 0.0;
                    state.error = None;
                });
                // The meter eases toward each chunk's loudness frame by frame.
                let mut smoothed = 0.0_f32;
                loop {
                    timer(super::asr::METER_FRAME).await;
                    let live =
                        global::<Microphone>().with(|microphone| {
                            microphone.0.borrow().as_ref().map(|recorder| {
                                (recorder.level(), recorder.peak(), recorder.elapsed())
                            })
                        });
                    let Some((rms, peak, elapsed)) = live else {
                        break;
                    };
                    smoothed += (super::asr::meter_level(rms) - smoothed) * super::asr::METER_EASE;
                    update(move |state| {
                        state.level = smoothed;
                        state.peak = state.peak.max(peak);
                        state.elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
                    });
                }
                update(|state| state.recording = false);
            }
            Err(error) => update(move |state| state.error = Some(error)),
        }
    });
}

/// Stops the recording and saves it as the clip's audio.
pub fn stop_recording() {
    let Some(recorder) = global::<Microphone>().with(|microphone| microphone.0.borrow_mut().take())
    else {
        update(|state| state.recording = false);
        return;
    };
    let clip_id = recording().with(|state| state.recording_clip.clone());
    runner::root_spawn(async move {
        let stopped = super::off_thread(move || recorder.stop()).await;
        update(|state| {
            state.recording = false;
            state.recording_clip = None;
        });
        let clip = match stopped {
            Ok(clip) => clip,
            Err(error) => {
                update(move |state| state.error = Some(error));
                return;
            }
        };
        let Some(clip_id) = clip_id else {
            return;
        };
        let Some(name) = recording().with(|state| state.active_name().map(str::to_owned)) else {
            return;
        };
        let wav = base64(&clip.wav());
        match speech::save_clip_audio(&name, &clip_id, &wav).await {
            Ok(()) => {
                // The take is new under the same URL: what was fetched of it
                // before must not be played again.
                crate::api::download::bust(&take_url(&name, &clip_id));
                reload_active().await;
                load_datasets().await;
                // The web's booth: a take plays back by itself, and the
                // booth moves on to the next clip without one.
                let (replay, advance) =
                    recording().with(|state| (state.auto_replay, state.auto_advance));
                if replay {
                    select_clip(&clip_id);
                    replay_clip();
                }
                if advance {
                    runner::root_spawn(async move {
                        timer(std::time::Duration::from_millis(if replay {
                            900
                        } else {
                            150
                        }))
                        .await;
                        jump_next_unrecorded();
                    });
                }
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Copies the export's folder to the clipboard, as the web's Copy Path does.
pub fn copy_export_dir() {
    let Some(dir) = recording().with(|state| {
        state
            .exported
            .as_ref()
            .map(|export| export.export_dir.clone())
    }) else {
        return;
    };
    runner::root_spawn(async move {
        let _ = set_clipboard_text(dir).await;
    });
}

/// Exports the active dataset for training.
pub fn export() {
    let Some(name) = recording().with(|state| state.active_name().map(str::to_owned)) else {
        return;
    };
    runner::root_spawn(async move {
        match speech::export_dataset(&name).await {
            Ok(summary) => update(move |state| state.exported = Some(summary)),
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_open_the_booth_as_the_web_studio_does() {
        let state = RecordingState::default();
        assert!(state.auto_replay, "a saved take plays back by itself");
        assert!(!state.auto_advance);
        assert_eq!(state.style, "natural");
        assert_eq!(style_tip(&state.style), STYLE_TIPS[0].1);
    }

    fn clip(id: &str, style: &str, recorded: bool, quality: Option<&str>) -> speech::DatasetClip {
        speech::DatasetClip {
            id: id.to_owned(),
            style: style.to_owned(),
            text: id.to_owned(),
            recorded,
            metrics: quality.map(|quality| speech::ClipAudioMetrics {
                quality: quality.to_owned(),
                ..speech::ClipAudioMetrics::default()
            }),
        }
    }

    #[test]
    fn test_should_filter_the_clips_as_the_web_studio_does() {
        let state = RecordingState {
            active: Some(speech::DatasetRecord {
                clips: vec![
                    clip("a", "natural", false, None),
                    clip("b", "podcast", true, Some("good")),
                    clip("c", "calm", true, Some("clipping")),
                    clip("d", "calm", true, None),
                ],
                ..speech::DatasetRecord::default()
            }),
            ..RecordingState::default()
        };
        let ids = |state: &RecordingState| {
            state
                .filtered_clips()
                .into_iter()
                .map(|clip| clip.id.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&state), ["a", "b", "c", "d"]);
        let calm = RecordingState {
            style_filter: "calm".to_owned(),
            ..state.clone()
        };
        assert_eq!(ids(&calm), ["c", "d"]);
        let check = RecordingState {
            status_filter: StatusFilter::Check,
            ..state.clone()
        };
        assert_eq!(
            ids(&check),
            ["c", "d"],
            "a take not graded good needs a check"
        );
        let unrecorded = RecordingState {
            status_filter: StatusFilter::Unrecorded,
            ..state.clone()
        };
        assert_eq!(ids(&unrecorded), ["a"]);
        // The booth pages over the list it shows.
        assert_eq!(calm.booth_position(), (1, 2));
    }

    #[test]
    fn test_should_create_a_dataset_as_the_web_does() {
        assert_eq!(slug_of("My Podcast Voice"), "my-podcast-voice");
        assert!(RecordingState::default().new_seed);
        assert!(
            RecordingState::default().new_name.is_empty(),
            "nothing to create until named"
        );
        assert_eq!(StatusFilter::Check.label(), "Needs Check");
    }

    #[test]
    fn test_should_add_clips_in_the_delivery_chosen_or_the_default() {
        assert_eq!(style_or_default(""), DEFAULT_STYLE);
        assert_eq!(style_or_default("podcast"), "podcast");
        assert_eq!(style_or_default("shouting"), DEFAULT_STYLE);
        assert_eq!(
            take_path("my voice", "c/1"),
            "/v1/audio/datasets/my%20voice/clips/c%2F1/audio"
        );
    }
}
