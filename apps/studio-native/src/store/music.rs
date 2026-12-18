//! Music: the presets to start from, the words and the length of a song, the
//! job that makes it, the song shown in the audition, the library of songs
//! kept, and playing either.

use nsh_core::prelude::*;

use crate::{
    api::{
        self,
        dto::{JobRecord, JobState},
        media::{self, MusicMode, MusicPreset, MusicRequest, SavedSong, music_audio_url},
        speech::{HistoryEntry, artifact_url},
    },
    audio::{playback, wav},
    store::{self, media as runner},
};

/// How many recent generations are listed, as the web Studio asks for.
pub const RECENT_LIMIT: usize = 30;

/// The web Studio's category chips: the id a preset's category contains, and
/// its label; `all` lets everything through.
pub const CATEGORY_CHIPS: [(&str, &str); 5] = [
    ("all", "All"),
    ("motif", "Motif BGM"),
    ("pop", "Pop & Electronic"),
    ("acoustic", "Acoustic"),
    ("ambient", "Ambient"),
];

/// The web Studio's lengths as chips: the seconds, and their label.
pub const DURATION_QUICK: [(u16, &str); 5] = [
    (30, "30s"),
    (60, "1m"),
    (120, "2m"),
    (240, "4m"),
    (600, "10m"),
];

/// The web Studio's structural tags, appended to the lyrics.
pub const LYRIC_TAGS: [&str; 4] = ["[Verse]", "[Chorus]", "[Bridge]", "[Outro]"];

/// What the composer says before the user writes, as the web Studio's does.
pub const DEFAULT_PROMPT: &str = "Warm cinematic synthwave and soft acoustic guitar pulse for a \
                                  late-night coding session, atmospheric pads, crisp electronic \
                                  drums";

/// The shortest and the longest song, as the web Studio's slider runs.
pub const DURATION_RANGE: (u16, u16) = (15, 600);
/// The slider's step.
pub const DURATION_STEP: u16 = 5;
/// The bars a song's waveform draws, as the web Studio's player does.
pub const WAVE_BARS: usize = 180;

/// The name a WAV is kept under when a song has none.
pub const UNTITLED_FILE: &str = "track";

/// A song in the audition: the one made last, or one picked out of the
/// recent generations.
#[derive(Debug, Clone, PartialEq)]
pub struct ShownSong {
    /// The artifact's id.
    pub id: String,
    /// What it is (the prompt, or the preset's name).
    pub title: String,
    /// How big the WAV is, once known.
    pub size_bytes: u64,
    /// When it was made, in unix seconds, once known.
    pub created_at_unix_s: u64,
    /// What the server noted of it (the plan, the tempo, the length).
    pub metadata: serde_json::Value,
    /// Made in this session and not yet listed by the server.
    pub provisional: bool,
    /// How long the song runs, in milliseconds, once its WAV was read for the
    /// waveform; 0 before, as the web Studio's player shows before it
    /// decodes.
    pub duration_ms: f64,
}

impl ShownSong {
    /// The URL the player takes.
    #[must_use]
    pub fn url(&self) -> String {
        artifact_url(&self.id)
    }

    /// The plan the model wrote for the song, as the job noted it.
    #[must_use]
    pub fn plan(&self) -> Option<&serde_json::Value> {
        self.metadata.get("plan").filter(|plan| plan.is_object())
    }

    /// The ABC score the model wrote, when it did.
    #[must_use]
    pub fn abc(&self) -> Option<&str> {
        self.metadata.get("abc").and_then(serde_json::Value::as_str)
    }

    /// The tempo the song was made at, once known.
    #[must_use]
    pub fn bpm(&self) -> Option<u64> {
        self.metadata.get("bpm").and_then(serde_json::Value::as_u64)
    }

    /// The song's length in seconds, once known.
    #[must_use]
    pub fn duration_secs(&self) -> Option<f64> {
        self.metadata
            .get("durationSecs")
            .and_then(serde_json::Value::as_f64)
    }
}

/// A recent generation as the history lists it, with what its metadata says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecentSong {
    /// The artifact's id.
    pub id: String,
    /// What it is.
    pub title: String,
    /// The WAV's size.
    pub size_bytes: u64,
    /// When it was made, in unix seconds.
    pub created_at_unix_s: u64,
    /// What the server noted of it.
    pub metadata: serde_json::Value,
    /// Made in this session and not yet listed by the server.
    pub provisional: bool,
}

impl RecentSong {
    /// The song as the audition would show it.
    #[must_use]
    pub fn shown(&self) -> ShownSong {
        ShownSong {
            id: self.id.clone(),
            title: self.title.clone(),
            size_bytes: self.size_bytes,
            created_at_unix_s: self.created_at_unix_s,
            metadata: self.metadata.clone(),
            provisional: self.provisional,
            duration_ms: 0.0,
        }
    }
}

impl From<&HistoryEntry> for RecentSong {
    fn from(entry: &HistoryEntry) -> Self {
        Self {
            id: entry.id.clone(),
            title: entry.title.clone(),
            size_bytes: entry.size_bytes,
            created_at_unix_s: entry.created_at_unix_s,
            metadata: entry.metadata.clone(),
            provisional: false,
        }
    }
}

/// The Music page.
#[derive(Debug, Clone, PartialEq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "a page's switches are each a yes or no"
)]
pub struct MusicState {
    /// What the song is about.
    pub prompt: String,
    /// The preset category shown, `None` for all.
    pub category: Option<String>,
    /// What the library is searched for.
    pub query: String,
    /// The preset chosen, by id.
    pub preset: Option<String>,
    /// The words, when singing.
    pub lyrics: String,
    /// Whether the song has words.
    pub with_lyrics: bool,
    /// How long the song is, in seconds.
    pub duration_secs: u16,
    /// Its tempo, as typed.
    pub bpm: String,
    /// A seed, as typed.
    pub seed: String,
    /// How the work is scheduled.
    pub mode: MusicMode,
    /// Whether the language model writes ABC notation too.
    pub use_abc: bool,
    /// The job making the song, while one is.
    pub job: Option<JobRecord>,
    /// Why the last attempt failed.
    pub error: Option<String>,
    /// The song shown in the audition: the one made last, or one picked
    /// out of the recent generations.
    pub shown: Option<ShownSong>,
    /// The song made last in this session, while the server has not listed it.
    pub made: Option<RecentSong>,
    /// The bars of the shown song's waveform; empty until they are read.
    pub peaks: Vec<f32>,
    /// The songs the server kept as artifacts, newest first.
    pub recent: Vec<HistoryEntry>,
    /// The name the shown song is kept under.
    pub title: String,
    /// Whether a song is being kept.
    pub saving: bool,
    /// What keeping it said, for a moment.
    pub saved_notice: Option<String>,
    /// Whether the equivalent command was just copied.
    pub copied_cli: bool,
    /// Whether the advanced settings are open.
    pub advanced_open: bool,
    /// Whether the Library tab is shown rather than the Studio.
    pub in_library: bool,
}

impl Default for MusicState {
    fn default() -> Self {
        Self {
            prompt: DEFAULT_PROMPT.to_owned(),
            category: None,
            query: String::new(),
            preset: None,
            lyrics: String::new(),
            with_lyrics: false,
            duration_secs: 30,
            bpm: String::new(),
            seed: String::new(),
            mode: MusicMode::Streamed,
            use_abc: false,
            job: None,
            error: None,
            shown: None,
            made: None,
            peaks: Vec::new(),
            recent: Vec::new(),
            title: String::new(),
            saving: false,
            saved_notice: None,
            copied_cli: false,
            advanced_open: false,
            in_library: false,
        }
    }
}

impl MusicState {
    /// Whether a song is being made.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.job
            .as_ref()
            .is_some_and(|job| !job.state.is_terminal())
    }

    /// The plan the model wrote for the song: the job's while one runs, else
    /// the shown song's.
    #[must_use]
    pub fn plan(&self) -> Option<serde_json::Value> {
        if self.busy()
            && let Some(plan) = self.job.as_ref().and_then(|job| job.metadata.get("plan"))
            && plan.is_object()
        {
            return Some(plan.clone());
        }
        self.shown.as_ref().and_then(|song| song.plan().cloned())
    }

    /// The ABC score the model wrote, with the plan.
    #[must_use]
    pub fn abc(&self) -> Option<String> {
        if self.busy()
            && let Some(abc) = self.job.as_ref().and_then(|job| job.metadata.get("abc"))
        {
            return abc
                .as_str()
                .map(str::to_owned)
                .or_else(|| Some(abc.to_string()));
        }
        self.shown
            .as_ref()
            .and_then(|song| song.abc().map(str::to_owned))
    }

    /// The recent generations: the server's list with the song made in this
    /// session at its head, while the server has not listed it.
    #[must_use]
    pub fn recent_songs(&self) -> Vec<RecentSong> {
        let mut songs: Vec<RecentSong> = self.recent.iter().map(RecentSong::from).collect();
        if let Some(made) = &self.made
            && !songs.iter().any(|song| song.id == made.id)
        {
            songs.insert(0, made.clone());
        }
        songs
    }

    /// Whether the form has what a song is made from: a prompt of at most
    /// 4096 bytes, or a preset.
    #[must_use]
    pub fn can_compose(&self) -> bool {
        !self.busy()
            && self.prompt.len() <= 4096
            && (!self.prompt.trim().is_empty() || self.preset.is_some())
    }
}

/// The Music page's state.
#[must_use]
pub fn music() -> Signal<MusicState> {
    global()
}

/// What the server offers to start from.
#[must_use]
pub fn presets() -> Signal<Vec<MusicPreset>> {
    global()
}

/// The songs the server keeps.
#[must_use]
pub fn library() -> Signal<Vec<SavedSong>> {
    global()
}

/// Changes the state with `change`.
pub fn update(change: impl FnOnce(&mut MusicState) + 'static) {
    music().update(|state| change(state));
}

/// Reads the presets, the library and the recent songs, when the page opens.
pub fn load() {
    runner::root_spawn(async move {
        load_presets().await;
        load_library().await;
        load_recent().await;
        load_shown().await;
    });
}

/// Reads the presets again (the Style Inspiration's Refresh).
pub fn refresh_presets() {
    runner::root_spawn(load_presets());
}

/// Reads the library again (the Library's Refresh).
pub fn refresh_library() {
    runner::root_spawn(load_library());
}

/// Reads the recent songs again (the Recent Generations' Refresh).
pub fn refresh_recent() {
    runner::root_spawn(load_recent());
}

/// Reads the songs the server kept as artifacts.
pub async fn load_recent() {
    match api::speech::history("music", RECENT_LIMIT).await {
        Ok(entries) => {
            let had_shown = music().with(|state| state.shown.is_some());
            update(move |state| state.recent = entries);
            if !had_shown {
                load_shown().await;
            }
        }
        Err(error) => log::debug!("music history: {error}"),
    }
}

/// Saves the shown song as a file where the user chooses (the web's
/// Download WAV).
pub fn save_latest_file() {
    let Some((song, typed)) =
        music().with(|state| state.shown.clone().map(|song| (song, state.title.clone())))
    else {
        return;
    };
    let file_name = wav_file_name(&typed);
    runner::save_artifact(&song.id, &file_name, "WAV", "wav", |error| {
        update(move |state| state.error = Some(error));
    });
}

/// The file a song's WAV is kept under: its title, made a file name (`/`,
/// `\` and `:` become `-`, as a file name cannot hold them), with `.wav`;
/// `track.wav` when there is nothing to name it by, as the web's download
/// falls back to `track`.
#[must_use]
pub fn wav_file_name(title: &str) -> String {
    let name: String = title
        .trim()
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' => '-',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    let name = name.trim();
    if name.is_empty() {
        format!("{UNTITLED_FILE}.wav")
    } else {
        format!("{name}.wav")
    }
}

/// Reads the presets the server offers.
pub async fn load_presets() {
    match media::music_presets().await {
        Ok(list) => presets().set(list),
        Err(error) => log::debug!("music presets: {error}"),
    }
}

/// Reads the songs the server keeps.
pub async fn load_library() {
    match media::music_library().await {
        Ok(songs) => library().set(songs),
        Err(error) => log::debug!("music library: {error}"),
    }
}

/// Picks a preset to start from: its length and tempo come with it.
pub fn pick_preset(id: &str) {
    let id = id.to_owned();
    update(move |state| {
        if state.preset.as_deref() == Some(id.as_str()) {
            state.preset = None;
            return;
        }
        let preset = presets()
            .get_untracked()
            .into_iter()
            .find(|preset| preset.id == id);
        state.preset = Some(id);
        // As the web Studio applies a preset: its caption, its length (within
        // the slider's range), lyrics unless it is instrumental, the tempo
        // left automatic, and the title the saved song gets.
        if let Some(preset) = preset {
            state.prompt.clone_from(&preset.caption);
            if preset.default_duration_secs > 0 {
                state.duration_secs = preset
                    .default_duration_secs
                    .clamp(DURATION_RANGE.0, DURATION_RANGE.1);
            }
            state.with_lyrics = !preset.instrumental;
            state.bpm.clear();
            state.title = preset.label;
        }
    });
}

/// Picks a seed out of the clock, as the web Studio's die does.
pub fn randomize_seed() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());
    update(move |state| state.seed = (nanos % 1_000_000).to_string());
}

/// Shows the Library tab (`true`) or the Studio (`false`); the Library is
/// read again as it opens.
pub fn show_library(to_library: bool) {
    update(move |state| state.in_library = to_library);
    if to_library {
        refresh_library();
    }
}

/// Starts a song; the job says how it goes. `false` when there is nothing to
/// make it from, or one is being made already.
#[must_use]
pub fn generate() -> bool {
    let request = music().with(|state| {
        if state.busy() {
            return None;
        }
        let prompt = state.prompt.trim();
        if prompt.is_empty() && state.preset.is_none() {
            return None;
        }
        Some(MusicRequest {
            prompt: (!prompt.is_empty()).then(|| prompt.to_owned()),
            preset: state.preset.clone(),
            lyrics: if state.with_lyrics && !state.lyrics.trim().is_empty() {
                state.lyrics.trim().to_owned()
            } else {
                "[Instrumental]".to_owned()
            },
            duration_secs: state
                .duration_secs
                .clamp(DURATION_RANGE.0, DURATION_RANGE.1),
            bpm: bpm_of(&state.bpm),
            seed: state.seed.trim().parse::<u64>().ok(),
            mode: state.mode,
            use_abc: state.use_abc,
        })
    });
    let Some(request) = request else {
        return false;
    };
    let title: String = music().with(|state| {
        let prompt = state.prompt.trim();
        if prompt.is_empty() {
            state.preset.as_ref().map_or_else(
                || "Untitled track".to_owned(),
                |id| {
                    presets()
                        .get_untracked()
                        .into_iter()
                        .find(|preset| &preset.id == id)
                        .map_or_else(|| id.clone(), |preset| preset.label)
                },
            )
        } else {
            prompt.chars().take(40).collect()
        }
    });
    let typed_title = title.clone();
    update(move |state| {
        state.error = None;
        state.job = None;
        state.saved_notice = None;
        state.title = typed_title;
    });
    runner::root_spawn(async move {
        match media::create_music(&request).await {
            Ok(job) => {
                // The model may be loading now: the runtime says so.
                store::refresh_runtime();
                let id = job.id.clone();
                update(move |state| state.job = Some(job));
                runner::follow(&id, move |job| handle_job(&title, job));
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
    true
}

/// Takes a job's record into the page: the song plays the moment it is done.
/// The beats per minute as the web reads the field: a finite number,
/// rounded, then kept within 20..=300; nothing when it does not parse.
fn bpm_of(text: &str) -> Option<u16> {
    let bpm = text
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|bpm| bpm.is_finite())?;
    let kept = bpm.round().clamp(20.0, 300.0);
    // Clamped to 20..=300 first, so the value is a whole number in `u16`'s range.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 20..=300 above"
    )]
    Some(kept as u16)
}

/// What a failed song says when the server gave no reason.
pub const FAILED_MESSAGE: &str = "Music generation failed";

fn handle_job(title: &str, job: JobRecord) {
    let mut made: Option<String> = None;
    if job.state == JobState::Completed
        && let Some(artifact_id) = job.artifact_id.clone()
    {
        let fresh = music().with(|state| {
            state
                .shown
                .as_ref()
                .is_none_or(|shown| shown.id != artifact_id)
        });
        if fresh {
            let name = music().with(|state| {
                let typed = state.title.trim();
                if typed.is_empty() {
                    title.to_owned()
                } else {
                    typed.to_owned()
                }
            });
            let listed = artifact_id.clone();
            let metadata = job.metadata.clone();
            update(move |state| {
                let song = RecentSong {
                    id: listed.clone(),
                    title: name,
                    size_bytes: 0,
                    created_at_unix_s: 0,
                    metadata,
                    provisional: true,
                };
                state.shown = Some(song.shown());
                state.made = Some(song);
                state.peaks.clear();
                state.error = None;
            });
            made = Some(artifact_id);
        }
    }
    if job.state == JobState::Failed {
        // Only a failure says why; a cancelled song is simply over, as the
        // web Studio has it.
        let error = job
            .error
            .clone()
            .unwrap_or_else(|| FAILED_MESSAGE.to_owned());
        update(move |state| state.error = Some(error));
    }
    let done = job.state.is_terminal();
    update(move |state| state.job = Some(job));
    if done {
        // The model was unloaded, or not: the runtime says so.
        store::refresh_runtime();
    }
    if let Some(artifact_id) = made {
        playback::play(&artifact_id, &artifact_url(&artifact_id), None);
        runner::root_spawn(async move { load_peaks(artifact_id.clone()).await });
    }
    if done {
        runner::root_spawn(async move {
            load_library().await;
            load_recent().await;
        });
    }
}

/// The bars drawn while a song's waveform cannot be read, as the web's player
/// draws when the browser cannot decode the file.
#[must_use]
pub fn placeholder_peaks() -> Vec<f32> {
    (0..WAVE_BARS)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            // a bar's place among 180
            let place = i as f32;
            0.25 + 0.4 * (place * 0.23).sin().abs()
        })
        .collect()
}

/// Reads the shown song's waveform from its WAV.
async fn load_peaks(artifact_id: String) {
    let Ok(bytes) = api::speech::artifact(&artifact_id).await else {
        return;
    };
    let (peaks, duration_ms) = match wav::read_wav(&bytes).ok() {
        Some(wav) => {
            #[allow(clippy::cast_precision_loss)] // a sample count, far below f64's exact range
            let duration_ms =
                wav.samples.len() as f64 * 1_000.0 / f64::from(wav.sample_rate.max(1));
            (wav::peaks(&wav.samples, WAVE_BARS), duration_ms)
        }
        // Not a WAV the player can read: placeholder bars rather than nothing.
        None => (placeholder_peaks(), 0.0),
    };
    update(move |state| {
        if state
            .shown
            .as_ref()
            .is_some_and(|song| song.id == artifact_id)
        {
            state.peaks = peaks;
            if let Some(song) = &mut state.shown {
                song.size_bytes = u64::try_from(bytes.len()).unwrap_or(0);
                if duration_ms > 0.0 {
                    song.duration_ms = duration_ms;
                }
            }
        }
    });
}

/// The song the audition shows: the one made last, or the first of the
/// recent generations once they are read.
pub async fn load_shown() {
    let first = music().with(|state| {
        state
            .shown
            .is_none()
            .then(|| state.recent.first().cloned())
            .flatten()
    });
    if let Some(entry) = first
        && music().with(|state| state.shown.is_none())
    {
        let id = entry.id.clone();
        let size_bytes = entry.size_bytes;
        update(move |state| {
            let mut song = RecentSong::from(&entry).shown();
            song.size_bytes = size_bytes;
            state.shown = Some(song);
            state.title = entry.title.chars().take(48).collect();
        });
        load_peaks(id).await;
    }
}

/// Cancels the song being made.
pub fn cancel() {
    let job_id = music().with(|state| {
        state
            .job
            .as_ref()
            .filter(|job| !job.state.is_terminal())
            .map(|job| job.id.clone())
    });
    let Some(job_id) = job_id else {
        return;
    };
    // The job is let go of: the runtime's jobs say so.
    store::refresh_runtime();
    runner::root_spawn(async move {
        if let Err(error) = api::client::cancel_job(&job_id).await {
            update(move |state| state.error = Some(error.to_string()));
        }
    });
}

/// Plays or stops the shown song.
pub fn toggle_latest() {
    let Some(song) = music().with(|state| state.shown.clone()) else {
        return;
    };
    playback::toggle(&song.id, &song.url());
}

/// Shows a recent generation in the audition.
pub fn select_recent(id: &str) {
    let Some(song) =
        music().with(|state| state.recent_songs().into_iter().find(|song| song.id == id))
    else {
        return;
    };
    let title: String = song.title.chars().take(48).collect();
    let id = song.id.clone();
    update(move |state| {
        state.shown = Some(song.shown());
        state.title = title;
        state.saved_notice = None;
        state.peaks.clear();
    });
    runner::root_spawn(async move { load_peaks(id).await });
}

/// Deletes a recent generation from the server.
pub fn delete_recent(id: &str) {
    let id = id.to_owned();
    runner::root_spawn(async move {
        match api::speech::delete_artifact(&id).await {
            Ok(()) => {
                let gone = id.clone();
                update(move |state| {
                    state.recent.retain(|entry| entry.id != gone);
                    if state.shown.as_ref().is_some_and(|song| song.id == gone) {
                        state.shown = None;
                        state.made = None;
                        state.peaks.clear();
                    }
                });
                // The list is read again, as the web Studio's delete does;
                // the song shown falls back to the first of it.
                load_recent().await;
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// The form a library song brings back, as the web Studio remixes it: every
/// field the song was made from, and the name the remix is kept under.
#[derive(Debug, Clone, PartialEq)]
pub struct Remix {
    /// What the song is about.
    pub prompt: String,
    /// Whether the song has words.
    pub with_lyrics: bool,
    /// The words.
    pub lyrics: String,
    /// How long the song is, in seconds.
    pub duration_secs: u16,
    /// Its tempo, as typed (blank for automatic).
    pub bpm: String,
    /// Its seed, as typed (blank for none).
    pub seed: String,
    /// The preset it came from, when one was.
    pub preset: Option<String>,
    /// How the work is scheduled.
    pub mode: MusicMode,
    /// The name the remix is kept under (`{title} (Remix)`).
    pub title: String,
}

/// What a saved song gives the studio to make it again another way.
#[must_use]
pub fn remix_of(song: &SavedSong) -> Remix {
    let instrumental = song.lyrics.trim().is_empty() || song.lyrics.trim() == "[Instrumental]";
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // clamped to the slider's 15..=600 first: whole, small and positive
    let duration_secs = if song.duration_secs > 0.0 {
        song.duration_secs
            .round()
            .clamp(f32::from(DURATION_RANGE.0), f32::from(DURATION_RANGE.1)) as u16
    } else {
        0
    };
    Remix {
        prompt: song.caption.clone(),
        with_lyrics: !instrumental,
        lyrics: if instrumental {
            String::new()
        } else {
            song.lyrics.clone()
        },
        duration_secs,
        bpm: song.bpm.map_or_else(String::new, |bpm| bpm.to_string()),
        seed: song.seed.map_or_else(String::new, |seed| seed.to_string()),
        preset: song.preset.clone(),
        mode: song.schedule(),
        title: format!("{} (Remix)", song.title),
    }
}

/// Brings a library song back into the studio: its words, length, tempo and
/// seed, to make it again another way, on the Studio tab.
pub fn remix_song(id: &str) {
    let Some(song) = library().with(|songs| songs.iter().find(|song| song.id == id).cloned())
    else {
        return;
    };
    let remix = remix_of(&song);
    update(move |state| {
        state.prompt = remix.prompt;
        state.with_lyrics = remix.with_lyrics;
        state.lyrics = remix.lyrics;
        if remix.duration_secs > 0 {
            state.duration_secs = remix.duration_secs;
        }
        state.bpm = remix.bpm;
        state.seed = remix.seed;
        state.preset = remix.preset;
        state.mode = remix.mode;
        state.title = remix.title;
        state.error = None;
        state.in_library = false;
    });
}

/// Whether the words are sung.
pub fn set_with_lyrics(with: bool) {
    update(move |state| state.with_lyrics = with);
}

/// Appends a structural tag to the lyrics, as the web's tag chips do.
pub fn append_lyric_tag(tag: &'static str) {
    update(move |state| {
        if state.lyrics.trim().is_empty() {
            state.lyrics = format!("{tag}\n");
        } else {
            state.lyrics = format!("{}\n\n{tag}\n", state.lyrics.trim_end());
        }
    });
}

/// Sets how long the song is.
pub fn set_duration(secs: u16) {
    update(move |state| state.duration_secs = secs.clamp(DURATION_RANGE.0, DURATION_RANGE.1));
}

/// Sets the preset category shown (`None` for all).
pub fn set_category(category: Option<&str>) {
    let category = category.map(str::to_owned);
    update(move |state| state.category = category);
}

/// Forgets the preset chosen.
pub fn clear_preset() {
    update(|state| state.preset = None);
}

/// Opens or shuts the advanced settings.
pub fn toggle_advanced() {
    update(|state| state.advanced_open = !state.advanced_open);
}

/// Sets how the work is scheduled.
pub fn set_mode(mode: MusicMode) {
    update(move |state| state.mode = mode);
}

/// Sets whether the model writes ABC notation too.
pub fn set_use_abc(on: bool) {
    update(move |state| state.use_abc = on);
}

/// Searches the library for `query`.
pub fn set_query(query: &str) {
    let query = query.to_owned();
    update(move |state| state.query = query);
}

/// The name the shown song is kept under.
pub fn set_title(title: &str) {
    let title = title.to_owned();
    update(move |state| state.title = title);
}

/// Plays or stops a song of the library.
pub fn toggle_song(id: &str) {
    playback::toggle(id, &music_audio_url(id));
}

/// Keeps the shown song in the library under the name typed.
pub fn save_latest() {
    let Some(artifact_id) = music().with(|state| state.shown.as_ref().map(|song| song.id.clone()))
    else {
        return;
    };
    let title = music().with(|state| state.title.trim().to_owned());
    if title.is_empty() {
        update(|state| state.error = Some("Give the song a name to keep it under.".to_owned()));
        return;
    }
    let preset = music().with(|state| state.preset.clone());
    update(|state| {
        state.saving = true;
        state.error = None;
    });
    runner::root_spawn(async move {
        match media::save_music(&artifact_id, &title, preset.as_deref()).await {
            Ok(()) => {
                update(move |state| {
                    state.saving = false;
                    state.saved_notice = Some(format!("Saved \"{title}\" to Library."));
                });
                load_library().await;
            }
            Err(error) => update(move |state| {
                state.saving = false;
                state.error = Some(error.to_string());
            }),
        }
    });
}

/// Deletes a song from the library.
pub fn delete_song(id: &str) {
    let id = id.to_owned();
    runner::root_spawn(async move {
        match media::delete_music(&id).await {
            Ok(()) => load_library().await,
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// The presets the category chip lets through: `None` for all, else the
/// presets whose category contains the chip's id, as the web Studio filters.
#[must_use]
pub fn visible_presets(list: &[MusicPreset], category: Option<&str>) -> Vec<MusicPreset> {
    list.iter()
        .filter(|preset| match category {
            None => true,
            Some(id) => preset
                .category
                .to_ascii_lowercase()
                .contains(&id.to_ascii_lowercase()),
        })
        .cloned()
        .collect()
}

/// The songs the library's search lets through: `query` inside the title,
/// the caption or the preset, any case.
#[must_use]
pub fn visible_songs<'a>(songs: &'a [SavedSong], query: &str) -> Vec<&'a SavedSong> {
    let needle = query.trim().to_ascii_lowercase();
    songs
        .iter()
        .filter(|song| needle.is_empty() || song_matches(song, &needle))
        .collect()
}

/// Whether `needle` (lower-cased) is in the song's title, caption or preset.
fn song_matches(song: &SavedSong, needle: &str) -> bool {
    song.title.to_ascii_lowercase().contains(needle)
        || song.caption.to_ascii_lowercase().contains(needle)
        || song
            .preset
            .as_deref()
            .is_some_and(|preset| preset.to_ascii_lowercase().contains(needle))
}

/// One figure of a saved song's card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SongFigure {
    /// What it says (`96 BPM`, `30s`, `seed 42`).
    pub text: String,
    /// Whether it is drawn in the brand's tint (the tempo), as the web
    /// Studio's card does.
    pub accent: bool,
}

/// The figures a saved song's card shows, in the web Studio's order: its
/// tempo, its key, its length, its size and its seed; only what the server
/// noted.
#[must_use]
pub fn song_figures(song: &SavedSong) -> Vec<SongFigure> {
    let plain = |text: String| SongFigure {
        text,
        accent: false,
    };
    let mut figures = Vec::with_capacity(5);
    if let Some(bpm) = song.bpm {
        figures.push(SongFigure {
            text: format!("{bpm} BPM"),
            accent: true,
        });
    }
    if let Some(key) = &song.keyscale {
        figures.push(plain(key.clone()));
    }
    figures.push(plain(format!("{}s", song.duration_secs.round())));
    figures.push(plain(crate::api::dto::format_bytes(song.wav_bytes)));
    if let Some(seed) = song.seed {
        figures.push(plain(format!("seed {seed}")));
    }
    figures
}

/// A word as the command line takes it: in double quotes, with the quotes
/// inside escaped, as the web mirrors the command with `JSON.stringify`.
#[must_use]
pub fn quote_cli(text: &str) -> String {
    use std::fmt::Write as _;

    let mut quoted = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            '\t' => quoted.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(quoted, "\\u{:04x}", u32::from(c));
            }
            c => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

/// The `acemusic compose` command that makes the song as the form says, as
/// the web Studio mirrors it.
#[must_use]
pub fn cli_command() -> String {
    music().with(cli_command_of)
}

/// [`cli_command`] for a state: every setting the form holds, as the web
/// Studio mirrors it (`--mode` only when not streamed).
#[must_use]
pub fn cli_command_of(state: &MusicState) -> String {
    let prompt = state.prompt.trim();
    let mut parts = vec![
        "acemusic compose".to_owned(),
        format!(
            "--caption {}",
            quote_cli(if prompt.is_empty() {
                "ambient synth"
            } else {
                prompt
            })
        ),
        format!("--duration {}", state.duration_secs),
    ];
    let bpm = state.bpm.trim();
    if !bpm.is_empty() {
        parts.push(format!("--bpm {bpm}"));
    }
    if state.mode != MusicMode::Streamed {
        parts.push(format!("--mode {}", state.mode.as_saved()));
    }
    let seed = state.seed.trim();
    if !seed.is_empty() {
        parts.push(format!("--seed {seed}"));
    }
    if state.use_abc {
        parts.push("--use-abc".to_owned());
    }
    let lyrics = state.lyrics.trim();
    if state.with_lyrics && !lyrics.is_empty() {
        parts.push(format!("--lyrics {}", quote_cli(lyrics)));
    }
    parts.join(" ")
}

/// Copies the equivalent command, and says so for a moment.
pub fn copy_command() {
    let command = cli_command();
    update(|state| state.copied_cli = true);
    runner::root_spawn(async move {
        set_clipboard_text(command).await;
    });
    drop(set_timeout(std::time::Duration::from_millis(1600), || {
        update(|state| state.copied_cli = false);
    }));
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_start_with_the_web_studios_default_caption() {
        assert_eq!(MusicState::default().prompt, DEFAULT_PROMPT);
    }

    #[test]
    fn test_should_read_the_bpm_as_the_web_does() {
        assert_eq!(bpm_of("128"), Some(128));
        assert_eq!(bpm_of(" 120.5 "), Some(121));
        assert_eq!(bpm_of("5"), Some(20));
        assert_eq!(bpm_of("999"), Some(300));
        assert_eq!(bpm_of("fast"), None);
        assert_eq!(bpm_of(""), None);
    }

    #[test]
    fn test_should_tell_a_running_job_from_a_finished_one() {
        let running = MusicState {
            job: Some(JobRecord {
                id: "j-1".to_owned(),
                capability: "music".to_owned(),
                model_id: "ace-music".to_owned(),
                state: JobState::Running,
                progress: 0.5,
                stage: "sampling".to_owned(),
                artifact_id: None,
                error: None,
                metadata: serde_json::Value::Null,
                created_at_unix_s: None,
            }),
            ..MusicState::default()
        };
        assert!(running.busy());
        let finished = MusicState {
            job: running.job.clone().map(|job| JobRecord {
                state: JobState::Completed,
                artifact_id: Some("art-1".to_owned()),
                ..job
            }),
            ..MusicState::default()
        };
        assert!(!finished.busy());
    }

    fn saved(id: &str) -> SavedSong {
        SavedSong {
            id: id.to_owned(),
            title: "Rain".to_owned(),
            caption: "lofi rain".to_owned(),
            lyrics: "[Verse]\nRain on the roof".to_owned(),
            mode: "staged".to_owned(),
            preset: Some("lofi-chill".to_owned()),
            bpm: Some(96),
            keyscale: Some("A minor".to_owned()),
            seed: Some(42),
            duration_secs: 90.4,
            wav_bytes: 100,
            created_at_unix: 5,
        }
    }

    #[test]
    fn test_should_remix_every_field_of_a_saved_song() {
        let remix = remix_of(&saved("s-1"));
        assert_eq!(remix.prompt, "lofi rain");
        assert!(remix.with_lyrics);
        assert_eq!(remix.lyrics, "[Verse]\nRain on the roof");
        assert_eq!(remix.duration_secs, 90);
        assert_eq!(remix.bpm, "96");
        assert_eq!(remix.seed, "42");
        assert_eq!(remix.preset.as_deref(), Some("lofi-chill"));
        assert_eq!(remix.mode, MusicMode::Staged);
        assert_eq!(remix.title, "Rain (Remix)");
    }

    #[test]
    fn test_should_remix_an_instrumental_song_without_words_or_tempo() {
        let song = SavedSong {
            lyrics: "[Instrumental]".to_owned(),
            bpm: None,
            seed: None,
            mode: "wholeSong".to_owned(),
            duration_secs: 0.0,
            ..saved("s-2")
        };
        let remix = remix_of(&song);
        assert!(!remix.with_lyrics);
        assert_eq!(remix.lyrics, "");
        assert_eq!(remix.bpm, "");
        assert_eq!(remix.seed, "");
        assert_eq!(remix.mode, MusicMode::WholeSong);
        assert_eq!(remix.duration_secs, 0);
    }

    #[test]
    fn test_should_find_a_library_song_by_title_caption_or_preset() {
        let songs = vec![saved("a"), saved("b"), saved("c")];
        assert_eq!(visible_songs(&songs, "").len(), 3);
        assert_eq!(visible_songs(&songs, "rain").len(), 3);
        assert_eq!(visible_songs(&songs, "Lofi-Chill").len(), 3);
        let mut other = saved("d");
        other.preset = None;
        other.caption = "desert blues".to_owned();
        other.title = "Dune".to_owned();
        let all = [songs[0].clone(), other];
        let found = visible_songs(&all, "lofi-chill");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "a");
        assert_eq!(visible_songs(&all, "nomatch"), Vec::<&SavedSong>::new());
    }

    #[test]
    fn test_should_mirror_the_command_with_every_setting() {
        let state = MusicState {
            prompt: "  rainy \"lofi\"  ".to_owned(),
            lyrics: "[Verse]\nRain".to_owned(),
            with_lyrics: true,
            duration_secs: 120,
            bpm: " 96 ".to_owned(),
            seed: "42".to_owned(),
            mode: MusicMode::WholeSong,
            use_abc: true,
            ..MusicState::default()
        };
        assert_eq!(
            cli_command_of(&state),
            "acemusic compose --caption \"rainy \\\"lofi\\\"\" --duration 120 --bpm 96 --mode \
             whole-song --seed 42 --use-abc --lyrics \"[Verse]\\nRain\""
        );
    }

    #[test]
    fn test_should_mirror_the_command_without_what_is_not_set() {
        let state = MusicState {
            prompt: "  ".to_owned(),
            ..MusicState::default()
        };
        assert_eq!(
            cli_command_of(&state),
            "acemusic compose --caption \"ambient synth\" --duration 30"
        );
        let staged = MusicState {
            mode: MusicMode::Staged,
            lyrics: "[Verse]\nRain".to_owned(),
            with_lyrics: false,
            prompt: "  ".to_owned(),
            ..MusicState::default()
        };
        assert_eq!(
            cli_command_of(&staged),
            "acemusic compose --caption \"ambient synth\" --duration 30 --mode staged"
        );
    }

    #[test]
    fn test_should_name_a_wav_after_its_title() {
        assert_eq!(wav_file_name("Rain (Remix)"), "Rain (Remix).wav");
        assert_eq!(wav_file_name("  a/b:c\\d  "), "a-b-c-d.wav");
        assert_eq!(wav_file_name("   "), "track.wav");
    }

    #[test]
    fn test_should_show_a_saved_songs_tempo_key_length_size_and_seed() {
        let texts: Vec<String> = song_figures(&saved("s-1"))
            .into_iter()
            .map(|figure| figure.text)
            .collect();
        assert_eq!(texts, ["96 BPM", "A minor", "90s", "1 KiB", "seed 42"]);
        assert!(
            song_figures(&saved("s-1"))
                .iter()
                .any(|figure| figure.accent)
        );
        let mut bare = saved("s-2");
        bare.bpm = None;
        bare.keyscale = None;
        bare.seed = None;
        let figures = song_figures(&bare);
        let texts: Vec<String> = figures.iter().map(|figure| figure.text.clone()).collect();
        assert_eq!(texts, ["90s", "1 KiB"]);
        assert!(figures.iter().all(|figure| !figure.accent));
    }

    #[test]
    fn test_should_draw_placeholder_bars_when_the_wav_cannot_be_read() {
        let peaks = placeholder_peaks();
        assert_eq!(peaks.len(), WAVE_BARS);
        assert!(peaks.iter().all(|peak| (0.2..=0.7).contains(peak)));
    }
}
