//! Video: the words and the quality of a clip, a first (or last) frame to
//! steer it, the job that renders it, and the clips the server kept, to
//! play, save and start another from.

use nsh_core::{
    file_dialog::{FileFilter, OpenDialog},
    prelude::*,
};
use serde::Deserialize;

use crate::{
    api::{
        self,
        dto::{JOB_FAILED_MESSAGE, JobRecord, JobState, unix_millis},
        media::{self, VideoQuality, VideoRequest},
        speech::{HistoryEntry, artifact_url, base64},
    },
    store::media as runner,
    ui::parts::time_ago,
};

/// The frame counts the Studio offers: a clip of `frames` at 24 fps.
pub const FRAME_PRESETS: [(usize, &str); 5] = [
    (17, "17 (0.7 s)"),
    (25, "25 (1.0 s)"),
    (49, "49 (2.0 s)"),
    (97, "97 (4.0 s)"),
    (121, "121 (5.0 s)"),
];

/// The Stage-1 sizes the Studio offers, as `(label, width, height)`.
pub const SIZE_PRESETS: [(&str, usize, usize); 4] = [
    ("256×384 (Fast HD)", 384, 256),
    ("512×768 (Cinema)", 768, 512),
    ("768×512 (Portrait)", 512, 768),
    ("512×512 (Square)", 512, 512),
];

/// How much of the prompt the text encoder reads, in tokens.
pub const CTX_PRESETS: [usize; 3] = [256, 512, 1024];

/// The three stages a render goes through, as the progress strip names them.
pub const STAGES: [&str; 3] = [
    "Stage A · Gemma 4 12B",
    "Stage B · 22B DiT",
    "Stage C · VAE & MP4",
];

/// The prompts the Studio offers to start a clip from, as `(label, prompt)`.
pub const PROMPT_PRESETS: [(&str, &str); 5] = [
    (
        "Neon Rain Alley",
        "Slow dolly shot through a rain-slicked Tokyo alley at night, warm paper lanterns and \
         cyan neon reflections rippling on wet asphalt, gentle steady rainfall and distant city \
         murmur.",
    ),
    (
        "Macro Espresso",
        "Cinematic macro close-up of rich golden espresso pouring into a warmed ceramic cup, \
         thick tiger-striped crema swirling in slow motion, soft morning window light, crisp \
         pouring sound.",
    ),
    (
        "Stormy Lighthouse",
        "Dramatic aerial push-in toward a solitary stone lighthouse perched on jagged coastal \
         cliffs as towering ocean waves crash in mist, rotating warm beacon beam cutting through \
         twilight fog, roaring surf.",
    ),
    (
        "Morning Bamboo",
        "Serene tracking shot gliding through a sunlit Kyoto bamboo forest at dawn, golden shafts \
         of light filtering through swaying green stalks, rustling leaves and gentle wooden wind \
         chimes.",
    ),
    (
        "Orbital Sunrise",
        "Cinematic wide shot from low Earth orbit looking over the curved horizon as a brilliant \
         blue-gold sunrise illuminates thin cloud bands and glowing city lights below, slow \
         subtle deep ambient hum.",
    ),
];

/// A frame picked on this device, as the request takes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PickedFrame {
    /// The file's name.
    pub name: String,
    /// `data:<type>;base64,…`.
    pub data_url: String,
}

/// What the server wrote down with a clip, as the web Studio reads it back.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct VideoMeta {
    /// What it shows.
    pub prompt: Option<String>,
    /// Its width, once made.
    pub width: Option<usize>,
    /// Its height, once made.
    pub height: Option<usize>,
    /// How many frames it has.
    pub num_frames: Option<usize>,
    /// Its frame rate.
    pub frame_rate: Option<f32>,
    /// Its seed.
    pub seed: Option<u64>,
    /// Whether its second stage ran.
    pub two_stage: Option<bool>,
    /// Whether its second stage was the fast one.
    pub fast_stage2: Option<bool>,
    /// How much of the prompt was read.
    pub text_context_len: Option<usize>,
    /// Whether it carries sound.
    pub enable_audio: Option<bool>,
    /// How long it took, in seconds.
    pub generation_secs: Option<f64>,
    /// The device that made it.
    pub device_name: Option<String>,
    /// Whether Metal 4 NAX was used.
    pub metal4_nax: Option<bool>,
}

impl VideoMeta {
    /// The metadata as written, with what is missing left out.
    fn of(metadata: &serde_json::Value) -> Self {
        serde_json::from_value(metadata.clone()).unwrap_or_default()
    }

    /// `{width}×{height}`, once the clip was made at a size.
    #[must_use]
    pub fn size(&self) -> Option<String> {
        self.width
            .zip(self.height)
            .map(|(width, height)| format!("{width}×{height}"))
    }

    /// `{frames}f · {secs}s`: how long the clip is and how long it took, each
    /// part only once the server noted it.
    #[must_use]
    pub fn length(&self) -> String {
        let mut parts = Vec::new();
        if let Some(frames) = self.num_frames {
            parts.push(format!("{frames}f"));
        }
        if let Some(secs) = self.generation_secs {
            parts.push(format!("{secs:.1}s"));
        }
        parts.join(" · ")
    }

    /// The frame rate the clip plays at: the server's, else the Studio's 24.
    #[must_use]
    pub fn rate(&self) -> f32 {
        self.frame_rate.unwrap_or(24.0)
    }
}

/// A clip the server rendered and kept, with what it noted of it.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoEntry {
    /// The history line.
    pub entry: HistoryEntry,
    /// What the server wrote down with it.
    pub meta: VideoMeta,
    /// Written from what was asked before the server listed it: replaced by
    /// the server's own line, kept while the server has none.
    pub provisional: bool,
}

impl VideoEntry {
    /// The entry, with its metadata read.
    #[must_use]
    pub fn new(entry: HistoryEntry) -> Self {
        Self {
            meta: VideoMeta::of(&entry.metadata),
            entry,
            provisional: false,
        }
    }

    /// A clip the server just made, known from what was asked of it until
    /// the server lists it.
    #[must_use]
    pub fn pending(entry: HistoryEntry) -> Self {
        Self {
            provisional: true,
            ..Self::new(entry)
        }
    }

    /// The artifact's id.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.entry.id
    }

    /// The URL the player takes.
    #[must_use]
    pub fn url(&self) -> String {
        artifact_url(&self.entry.id)
    }

    /// What it shows: its prompt, else its title.
    #[must_use]
    pub fn shows(&self) -> &str {
        self.meta.prompt.as_deref().unwrap_or(&self.entry.title)
    }

    /// The file name it is saved under (the web Studio's).
    #[must_use]
    pub fn file_name(&self) -> String {
        let start = self.entry.id.get(..8).unwrap_or(&self.entry.id);
        format!("ltx-{start}.mp4")
    }

    /// How long ago it was made.
    #[must_use]
    pub fn age(&self) -> String {
        time_ago(self.entry.created_at_unix_s)
    }

    /// The line a gallery row leads with: `{size} · {frames}f · {secs}s`,
    /// `MP4` while the size is unknown, as the web Studio's.
    #[must_use]
    pub fn headline(&self) -> String {
        let mut parts = vec![self.meta.size().unwrap_or_else(|| "MP4".to_owned())];
        let length = self.meta.length();
        if !length.is_empty() {
            parts.push(length);
        }
        parts.join(" · ")
    }
}

/// The Video page.
#[allow(clippy::struct_excessive_bools)] // a form of switches: the switches themselves
#[derive(Debug, Clone, PartialEq)]
pub struct VideoState {
    /// What the clip shows, in words.
    pub prompt: String,
    /// How big and how many steps.
    pub quality: VideoQuality,
    /// The Stage-1 size chosen (its index into [`SIZE_PRESETS`]).
    pub size: usize,
    /// How many frames, as typed.
    pub num_frames: String,
    /// Frames per second, as typed.
    pub frame_rate: String,
    /// A seed, as typed.
    pub seed: String,
    /// Whether the second stage runs separately.
    pub two_stage: bool,
    /// Whether the second stage uses fewer steps.
    pub fast_stage2: bool,
    /// How many tokens of the prompt the model reads, as typed.
    pub text_context_len: String,
    /// Whether the clip carries sound.
    pub enable_audio: bool,
    /// The first frame to start from (image-to-video).
    pub first_frame: Option<PickedFrame>,
    /// The last frame to end at.
    pub last_frame: Option<PickedFrame>,
    /// Anchors both ends to the first frame, for a seamless loop.
    pub loop_image: bool,
    /// The job rendering the clip, while one is.
    pub job: Option<JobRecord>,
    /// Why the last attempt failed.
    pub error: Option<String>,
    /// The clips the server kept, newest first.
    pub history: Vec<VideoEntry>,
    /// The clip shown, by artifact id: the newest when none was chosen.
    pub selected: Option<String>,
}

impl Default for VideoState {
    fn default() -> Self {
        Self {
            prompt: PROMPT_PRESETS[0].1.to_owned(),
            quality: VideoQuality::default(),
            size: 0,
            num_frames: "49".to_owned(),
            frame_rate: "24".to_owned(),
            seed: "10".to_owned(),
            two_stage: true,
            fast_stage2: true,
            text_context_len: "256".to_owned(),
            enable_audio: true,
            first_frame: None,
            last_frame: None,
            loop_image: false,
            job: None,
            error: None,
            history: Vec::new(),
            selected: None,
        }
    }
}

impl VideoState {
    /// Whether a clip is being rendered.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.job
            .as_ref()
            .is_some_and(|job| !job.state.is_terminal())
    }

    /// The Stage-1 size chosen, as `(width, height)`.
    #[must_use]
    pub fn stage1_size(&self) -> (usize, usize) {
        SIZE_PRESETS
            .get(self.size)
            .map_or((384, 256), |(_, width, height)| (*width, *height))
    }

    /// The frame size the clip ends at: twice each way with the second stage.
    #[must_use]
    pub fn final_size(&self) -> (usize, usize) {
        let (width, height) = self.stage1_size();
        if self.two_stage {
            (width * 2, height * 2)
        } else {
            (width, height)
        }
    }

    /// The frames a clip is made of, as typed (49 when not a number).
    #[must_use]
    pub fn frames(&self) -> usize {
        self.num_frames.trim().parse().unwrap_or(49)
    }

    /// The clip's frame rate, as typed (24 when not a number or not positive).
    #[must_use]
    pub fn fps(&self) -> f32 {
        self.frame_rate
            .trim()
            .parse()
            .ok()
            .filter(|rate: &f32| rate.is_finite() && *rate > 0.0)
            .unwrap_or(24.0)
    }

    /// The clip's seed, as typed: 0 when blank or not a whole number of 0 or
    /// more, as the web Studio's field makes of what is typed into it.
    #[must_use]
    pub fn seed(&self) -> u64 {
        parse_seed(&self.seed).unwrap_or(0)
    }

    /// The clip shown: the one chosen, else the newest.
    #[must_use]
    pub fn shown(&self) -> Option<&VideoEntry> {
        self.selected
            .as_deref()
            .and_then(|id| self.history.iter().find(|entry| entry.id() == id))
            .or_else(|| self.history.first())
    }

    /// The summary under the knobs: the final size, the frames and their
    /// duration, the stages and the context, as the web Studio's pill.
    #[must_use]
    pub fn summary(&self) -> String {
        let (width, height) = self.final_size();
        let frames = self.frames();
        let stage = if !self.two_stage {
            "1-stage"
        } else if self.fast_stage2 {
            "2-step S2"
        } else {
            "3-step S2"
        };
        #[allow(clippy::cast_precision_loss)] // a frame count of a short clip
        let seconds = frames as f32 / self.fps();
        format!(
            "{width}×{height} · {frames}f ({seconds:.1}s) · {stage} · ctx {}",
            self.text_context_len.trim()
        )
    }
}

/// The seed a field holds, when it is a whole number of 0 or more.
#[must_use]
pub fn parse_seed(typed: &str) -> Option<u64> {
    typed.trim().parse().ok()
}

/// The Video page's state.
#[must_use]
pub fn video() -> Signal<VideoState> {
    global()
}

/// Changes the state with `change`.
pub fn update(change: impl FnOnce(&mut VideoState) + 'static) {
    video().update(|state| change(state));
}

/// Reads the clips the server kept, when the page opens.
pub fn load() {
    runner::root_spawn(load_history());
}

/// Picks a quality: its Stage-1 size, stages and context come with it, as
/// the web Studio's presets do.
pub fn pick_quality(quality: VideoQuality) {
    update(move |state| {
        state.quality = quality;
        let (size, two_stage, fast_stage2, context) = match quality {
            VideoQuality::Draft => (0, false, true, 256),
            VideoQuality::Balanced => (0, true, true, 256),
            VideoQuality::Cinema => (1, true, false, 1024),
        };
        state.size = size;
        state.two_stage = two_stage;
        state.fast_stage2 = fast_stage2;
        state.text_context_len = context.to_string();
    });
}

/// Picks another seed out of the clock, as the web Studio's die does.
pub fn randomize_seed() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());
    update(move |state| state.seed = (nanos % 1_000_000).to_string());
}

/// Which of the [`STAGES`] a job is on (`0..=2`), `3` once it is done, from
/// the stage key the server words it with.
#[must_use]
pub fn stage_phase(job: &JobRecord) -> usize {
    let stage = job.stage_key().to_ascii_lowercase();
    if job.state == JobState::Completed || stage.contains("done") || stage == "completed" {
        return 3;
    }
    if ["stage_c", "decode", "mux", "vae"]
        .iter()
        .any(|key| stage.contains(key))
    {
        return 2;
    }
    if ["stage_b", "dit", "upscale"]
        .iter()
        .any(|key| stage.contains(key))
    {
        return 1;
    }
    0
}

/// Picks the first frame of the clip, or of its loop.
pub fn pick_first_frame() {
    pick_frame(true);
}

/// Picks the last frame of the clip.
pub fn pick_last_frame() {
    pick_frame(false);
}

fn pick_frame(first: bool) {
    runner::root_spawn(async move {
        let filter = FileFilter::new("Images", ["png", "jpg", "jpeg", "webp", "bmp"]);
        let picked = pick_paths(OpenDialog::files().filter(filter)).await;
        let Some(path) = picked
            .unwrap_or_else(|error| {
                log::warn!("video frame: {error}");
                None
            })
            .and_then(|paths| paths.into_iter().next())
        else {
            return;
        };
        let bytes = tokio::fs::read(&path).await.unwrap_or_default();
        let name = path.file_name().map_or_else(
            || "frame".to_owned(),
            |name| name.to_string_lossy().into_owned(),
        );
        let mime = image_mime(&name);
        let frame = PickedFrame {
            data_url: format!("data:{mime};base64,{}", base64(&bytes)),
            name,
        };
        update(move |state| {
            if first {
                state.first_frame = Some(frame);
            } else {
                state.last_frame = Some(frame);
            }
        });
    });
}

fn image_mime(name: &str) -> &'static str {
    let extension = std::path::Path::new(name)
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();
    if extension.eq_ignore_ascii_case("png") {
        "image/png"
    } else if extension.eq_ignore_ascii_case("webp") {
        "image/webp"
    } else if extension.eq_ignore_ascii_case("bmp") {
        "image/bmp"
    } else {
        "image/jpeg"
    }
}

/// The model the page names, as the web Studio does: the first one the
/// server lists with the `video` capability, else the usual one.
#[must_use]
pub fn model_id() -> String {
    crate::store::runtime().with(|runtime| {
        runtime
            .models
            .iter()
            .find(|model| {
                model
                    .descriptor
                    .capabilities
                    .iter()
                    .any(|capability| capability == "video")
            })
            .map_or_else(|| "ltx-2.5".to_owned(), |model| model.descriptor.id.clone())
    })
}

/// Starts rendering a clip; the job says how it goes. `false` when there is
/// nothing to show, or a clip is being rendered already.
#[must_use]
pub fn generate() -> bool {
    let request = video().with(|state| {
        if state.busy() {
            return None;
        }
        let prompt = state.prompt.trim();
        if prompt.is_empty() {
            return None;
        }
        let (width, height) = state.stage1_size();
        Some(VideoRequest {
            prompt: prompt.to_owned(),
            quality: state.quality,
            stage1_width: Some(width),
            stage1_height: Some(height),
            num_frames: state.frames(),
            frame_rate: state.fps(),
            seed: state.seed(),
            two_stage: Some(state.two_stage),
            fast_stage2: Some(state.fast_stage2),
            text_context_len: state.text_context_len.trim().parse().ok(),
            enable_audio: state.enable_audio,
            image: state
                .first_frame
                .as_ref()
                .map(|frame| frame.data_url.clone()),
            last_image: state
                .last_frame
                .as_ref()
                .map(|frame| frame.data_url.clone()),
            loop_image: state.loop_image.then_some(true),
        })
    });
    let Some(request) = request else {
        return false;
    };
    let (width, height) = video().with(VideoState::final_size);
    // What the clip will have been, for its line in the gallery until the
    // server's own entry arrives.
    let made = VideoEntry::pending(HistoryEntry {
        id: String::new(),
        capability: "video".to_owned(),
        model_id: String::new(),
        mime_type: "video/mp4".to_owned(),
        extension: "mp4".to_owned(),
        size_bytes: 0,
        title: request.prompt.chars().take(40).collect(),
        created_at_unix_s: unix_millis() / 1000,
        metadata: serde_json::json!({
            "prompt": request.prompt,
            "numFrames": request.num_frames,
            "frameRate": request.frame_rate,
            "seed": request.seed,
            "twoStage": request.two_stage,
            "fastStage2": request.fast_stage2,
            "textContextLen": request.text_context_len,
            "enableAudio": request.enable_audio,
        }),
    });
    update(|state| {
        state.error = None;
        state.job = None;
    });
    runner::root_spawn(async move {
        match media::create_video(&request).await {
            Ok(job) => {
                let id = job.id.clone();
                update(move |state| state.job = Some(job));
                let made = std::rc::Rc::new(made);
                runner::follow_reporting(
                    &id,
                    move |job| handle_job(&made, width, height, job),
                    move |error| update(move |state| state.error = Some(error)),
                );
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
    true
}

fn handle_job(made: &VideoEntry, width: usize, height: usize, job: JobRecord) {
    if job.state == JobState::Completed
        && let Some(artifact_id) = job.artifact_id.clone()
    {
        let fresh =
            video().with(|state| state.history.iter().all(|entry| entry.id() != artifact_id));
        if fresh {
            // Shown at once from what was asked; the server's entry replaces it.
            let chosen = artifact_id.clone();
            let mut entry = made.clone();
            entry.entry.id.clone_from(&chosen);
            entry.entry.model_id.clone_from(&job.model_id);
            entry.meta.width = Some(width);
            entry.meta.height = Some(height);
            update(move |state| {
                state.history.insert(0, entry);
                state.selected = Some(chosen);
                state.error = None;
            });
        } else {
            let chosen = artifact_id.clone();
            update(move |state| {
                state.selected = Some(chosen);
                state.error = None;
            });
        }
        runner::root_spawn(async move {
            // The server's own line, with all it noted, in place of ours.
            if let Ok(entry) = api::speech::artifact_meta(&artifact_id).await {
                let entry = VideoEntry::new(entry);
                update(move |state| {
                    state.history.retain(|kept| kept.id() != entry.id());
                    state.history.insert(0, entry);
                });
            }
            load_history().await;
            update(move |state| state.selected = Some(artifact_id));
        });
    }
    // A clip that failed says why; one that was cancelled says nothing.
    if job.state == JobState::Failed {
        let error = job
            .error
            .clone()
            .unwrap_or_else(|| JOB_FAILED_MESSAGE.to_owned());
        update(move |state| state.error = Some(error));
    }
    update(move |state| state.job = Some(job));
}

/// Reads the clips the server kept, newest first; a chosen clip that is
/// gone is unchosen.
pub async fn load_history() {
    match api::speech::history("video", 40).await {
        Ok(entries) => update(move |state| {
            let mut history: Vec<VideoEntry> = entries.into_iter().map(VideoEntry::new).collect();
            // A clip made just now stays shown until the server lists it.
            let pending: Vec<VideoEntry> = state
                .history
                .drain(..)
                .filter(|entry| entry.provisional)
                .filter(|entry| !history.iter().any(|kept| kept.id() == entry.id()))
                .collect();
            history.extend(pending);
            state.history = history;
            if let Some(id) = &state.selected
                && !state.history.iter().any(|entry| entry.id() == id)
            {
                state.selected = None;
            }
        }),
        Err(error) => log::debug!("video history: {error}"),
    }
}

/// Reads the clips again (the gallery's Refresh).
pub fn refresh_history() {
    runner::root_spawn(load_history());
}

/// Shows a clip of the gallery.
pub fn select_entry(id: &str) {
    let id = id.to_owned();
    update(move |state| state.selected = Some(id));
}

/// Deletes a clip of the gallery from the server, and reads them again.
pub fn delete_entry(id: &str) {
    let id = id.to_owned();
    runner::root_spawn(async move {
        match api::speech::delete_artifact(&id).await {
            Ok(()) => {
                update(move |state| {
                    state.history.retain(|entry| entry.id() != id);
                    if state.selected.as_deref() == Some(id.as_str()) {
                        state.selected = None;
                    }
                });
                load_history().await;
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Puts a clip's prompt, seed, frames, sound, stages and context back into
/// the form, to make it again (the web Studio's Reuse Seed).
pub fn reuse_entry(id: &str) {
    let Some(entry) =
        video().with(|state| state.history.iter().find(|entry| entry.id() == id).cloned())
    else {
        return;
    };
    update(move |state| {
        if let Some(prompt) = entry.meta.prompt.clone() {
            state.prompt = prompt;
        } else if !entry.entry.title.is_empty() {
            state.prompt.clone_from(&entry.entry.title);
        }
        if let Some(seed) = entry.meta.seed {
            state.seed = seed.to_string();
        }
        if let Some(frames) = entry.meta.num_frames {
            state.num_frames = frames.to_string();
        }
        if let Some(audio) = entry.meta.enable_audio {
            state.enable_audio = audio;
        }
        if let Some(two_stage) = entry.meta.two_stage {
            state.two_stage = two_stage;
        }
        if let Some(fast_stage2) = entry.meta.fast_stage2 {
            state.fast_stage2 = fast_stage2;
        }
        if let Some(context) = entry.meta.text_context_len {
            state.text_context_len = context.to_string();
        }
    });
}

/// Saves the clip shown where the user chooses.
pub fn save_shown() {
    let Some(clip) = video().with(|state| state.shown().cloned()) else {
        return;
    };
    runner::save_artifact(clip.id(), &clip.file_name(), "MP4", "mp4", |error| {
        update(move |state| state.error = Some(error));
    });
}

/// Cancels the clip being rendered.
pub fn cancel() {
    let job_id = video().with(|state| {
        state
            .job
            .as_ref()
            .filter(|job| !job.state.is_terminal())
            .map(|job| job.id.clone())
    });
    let Some(job_id) = job_id else {
        return;
    };
    runner::root_spawn(async move {
        if let Err(error) = api::client::cancel_job(&job_id).await {
            update(move |state| state.error = Some(error.to_string()));
        }
    });
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn running_job(stage: &str) -> JobRecord {
        serde_json::from_str(&format!(
            r#"{{"id":"j","capability":"video","modelId":"ltx-2.5","state":"running","progress":0.1,"stage":"{stage}"}}"#
        ))
        .unwrap()
    }

    #[test]
    fn test_should_read_the_type_of_a_picked_frame() {
        assert_eq!(image_mime("frame.PNG"), "image/png");
        assert_eq!(image_mime("still.jpg"), "image/jpeg");
        assert_eq!(image_mime("shot.webp"), "image/webp");
        assert_eq!(image_mime("noext"), "image/jpeg");
    }

    #[test]
    fn test_should_start_a_clip_with_the_defaults_of_the_page() {
        let state = VideoState::default();
        assert_eq!(state.quality, VideoQuality::Balanced);
        assert_eq!(state.num_frames, "49");
        assert_eq!(state.seed, "10");
        assert!(state.two_stage);
        assert!(state.fast_stage2);
        assert!(state.enable_audio);
        // The web Studio opens with the first prompt preset in the box.
        assert_eq!(state.prompt, PROMPT_PRESETS[0].1);
        assert_eq!(
            state.summary(),
            "768×512 · 49f (2.0s) · 2-step S2 · ctx 256"
        );
        assert!(!state.busy());
    }

    #[test]
    fn test_should_summarize_the_final_clip_from_the_stages() {
        let one_stage = VideoState {
            two_stage: false,
            ..VideoState::default()
        };
        assert_eq!(
            one_stage.summary(),
            "384×256 · 49f (2.0s) · 1-stage · ctx 256"
        );
        let mut state = VideoState {
            size: 1,
            fast_stage2: false,
            num_frames: "121".to_owned(),
            text_context_len: "1024".to_owned(),
            ..VideoState::default()
        };
        assert_eq!(
            state.summary(),
            "1536×1024 · 121f (5.0s) · 3-step S2 · ctx 1024"
        );
        state.frame_rate = "nonsense".to_owned();
        assert!(
            state.summary().contains("121f (5.0s)"),
            "24 fps when not a number"
        );
    }

    #[test]
    fn test_should_place_a_job_on_its_stage_from_the_stage_key() {
        assert_eq!(stage_phase(&running_job("loading ltx")), 0);
        assert_eq!(stage_phase(&running_job("stage_a_gemma")), 0);
        assert_eq!(stage_phase(&running_job("stage_b_upscale")), 1);
        assert_eq!(stage_phase(&running_job("stage_c_decode")), 2);
        assert_eq!(stage_phase(&running_job("stage_c_mux")), 2);
        let mut done = running_job("completed");
        done.state = JobState::Completed;
        assert_eq!(stage_phase(&done), 3);
    }

    #[test]
    fn test_should_place_a_job_on_the_stage_its_metadata_names() {
        // The server words the stage in the metadata; the stage field may
        // still say something broader, as the web Studio reads it.
        let job: JobRecord = serde_json::from_str(
            r#"{"id":"j","state":"running","progress":0.4,"stage":"running","metadata":{"stageKey":"stage_b_dit","message":"Sampling","elapsedSecs":3.5,"gpuAllocatedMib":2048}}"#,
        )
        .unwrap();
        assert_eq!(stage_phase(&job), 1);
        assert_eq!(job.stage_key(), "stage_b_dit");
        assert_eq!(job.message(), "Sampling");
        assert_eq!(job.elapsed_secs(), Some(3.5));
        assert_eq!(job.gpu_allocated_mib(), Some(2048.0));
    }

    #[test]
    fn test_should_read_the_seed_as_zero_when_it_is_blank_or_not_a_number() {
        assert_eq!(parse_seed("10"), Some(10));
        assert_eq!(parse_seed(" 42 "), Some(42));
        assert_eq!(parse_seed("0"), Some(0));
        assert_eq!(parse_seed(""), None);
        assert_eq!(parse_seed("   "), None);
        assert_eq!(parse_seed("abc"), None);
        assert_eq!(parse_seed("-3"), None);
        assert_eq!(parse_seed("3.7"), None);
        let state = VideoState {
            seed: String::new(),
            ..VideoState::default()
        };
        assert_eq!(state.seed(), 0);
    }

    #[test]
    fn test_should_lead_a_gallery_row_with_the_size_the_frames_and_the_time() {
        let told = VideoEntry::new(HistoryEntry {
            metadata: serde_json::json!({
                "width": 768,
                "height": 512,
                "numFrames": 49,
                "frameRate": null,
                "generationSecs": 31.4
            }),
            ..serde_json::from_str::<HistoryEntry>(
                r#"{"id":"a","capability":"video","mimeType":"video/mp4","extension":"mp4","sizeBytes":1,"title":"T","createdAtUnixS":1}"#
            )
            .unwrap()
        });
        assert_eq!(told.headline(), "768×512 · 49f · 31.4s");
        // A frame rate the server left out is the Studio's 24.
        assert_eq!(told.meta.rate(), 24.0);
        let bare = VideoEntry::new(HistoryEntry {
            metadata: serde_json::Value::Null,
            ..told.entry.clone()
        });
        assert_eq!(bare.headline(), "MP4");
        let no_size = VideoEntry::new(HistoryEntry {
            metadata: serde_json::json!({"numFrames": 25}),
            ..told.entry.clone()
        });
        assert_eq!(no_size.headline(), "MP4 · 25f");
    }

    #[test]
    fn test_should_read_a_kept_clip_from_its_history_line() {
        let entry = HistoryEntry {
            id: "bc00b32f-017a".to_owned(),
            capability: "video".to_owned(),
            model_id: "ltx-2.5".to_owned(),
            mime_type: "video/mp4".to_owned(),
            extension: "mp4".to_owned(),
            size_bytes: 2_000_000,
            title: "Neon Rain Alley…".to_owned(),
            created_at_unix_s: 1_000,
            metadata: serde_json::json!({
                "prompt": "Slow dolly shot",
                "width": 768,
                "height": 512,
                "numFrames": 49,
                "frameRate": 24.0,
                "seed": 10,
                "twoStage": true,
                "fastStage2": true,
                "textContextLen": 256,
                "enableAudio": false,
                "generationSecs": 31.4,
                "metal4Nax": true
            }),
        };
        let clip = VideoEntry::new(entry);
        assert_eq!(clip.id(), "bc00b32f-017a");
        // `url` reads the server address off the engine, which a unit test
        // has none of; the flows cover it.
        assert_eq!(clip.file_name(), "ltx-bc00b32f.mp4");
        assert_eq!(clip.shows(), "Slow dolly shot");
        assert_eq!(clip.meta.size().as_deref(), Some("768×512"));
        assert_eq!(clip.meta.seed, Some(10));
        assert_eq!(clip.meta.enable_audio, Some(false));
        assert_eq!(clip.meta.metal4_nax, Some(true));
        assert_eq!(clip.age(), time_ago(1_000));
        // A line without metadata is still a clip.
        let bare = VideoEntry::new(HistoryEntry {
            metadata: serde_json::Value::Null,
            ..clip.entry.clone()
        });
        assert_eq!(bare.shows(), "Neon Rain Alley…");
        assert_eq!(bare.meta.size(), None);
    }
}
