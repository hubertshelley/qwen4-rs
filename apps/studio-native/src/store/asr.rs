//! Transcription: an audio file picked or a recording made here, read as said,
//! as written, or a reference script placed on its words; the words' times;
//! the server's history of them; the microphone through
//! [`crate::audio::recorder`].

use std::{cell::RefCell, rc::Rc};

use nsh_core::{
    file_dialog::{FileFilter, SaveDialog},
    prelude::*,
};

use crate::{
    api::{
        self,
        speech::{
            AlignResult, DualTranscript, HistoryEntry, Transcript, TranscriptStyle, WordTimestamp,
        },
    },
    audio::{playback, recorder::Recorder, wav},
    store::media as runner,
};

/// How many bars the player's waveform draws, as the web Studio's does.
pub const WAVEFORM_BARS: usize = 180;

/// The bars shown for a file that could not be read (not a WAV): the web
/// Studio's fallback, a gentle wave.
#[must_use]
pub fn fallback_waveform(bars: usize) -> Vec<f32> {
    (0..bars)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)] // a bar's index, far below 2^24
            let phase = i as f32 * 0.23;
            0.25 + 0.4 * phase.sin().abs()
        })
        .collect()
}

/// The bars a picked file draws: its peaks when it is a WAV this client
/// reads, else the fallback wave.
#[must_use]
pub fn waveform_of(bytes: &[u8]) -> Vec<f32> {
    wav::read_wav(bytes).map_or_else(
        |_| fallback_waveform(WAVEFORM_BARS),
        |wav| wav::peaks(&wav.samples, WAVEFORM_BARS),
    )
}

/// `12 KB` of a file's size, as the web Studio shows it beside the name.
#[must_use]
pub fn size_label(bytes: usize) -> String {
    format!("{} KB", (bytes / 1024).max(1))
}

/// An audio file to transcribe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PickedAudio {
    /// Its name, as the server sees it.
    pub name: String,
    /// Its bytes.
    pub bytes: Vec<u8>,
}

/// How the audio is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AsrMode {
    /// As said, and in the same pass as written too.
    #[default]
    Dual,
    /// Written one way: verbatim or clean, as the style says.
    Transcribe,
    /// A reference script placed on the audio's words (no decoding).
    Align,
}

impl AsrMode {
    /// Every mode, in the order the choice shows them.
    pub const ALL: [AsrMode; 3] = [AsrMode::Dual, AsrMode::Transcribe, AsrMode::Align];

    /// The word the choice shows.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            AsrMode::Dual => "As said and as written",
            AsrMode::Transcribe => "One way",
            AsrMode::Align => "Place a script",
        }
    }

    /// What the web Studio's segmented switch calls it.
    #[must_use]
    pub fn web_label(self) -> &'static str {
        match self {
            AsrMode::Dual => "Dual Diff",
            AsrMode::Transcribe => "Transcribe",
            AsrMode::Align => "Align 10ms",
        }
    }
}

/// The Transcribe page.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AsrState {
    /// The language heard (`en`, `zh`), empty for the model's guess.
    pub language: String,
    /// How the audio is read.
    pub mode: AsrMode,
    /// How a single transcription writes.
    pub style: TranscriptStyle,
    /// The reference script to place on the audio, for [`AsrMode::Align`].
    pub script: String,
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
    /// The audio's peaks over time, for the player's waveform: the last
    /// recording's, the picked file's, or the fallback wave.
    pub waveform: Vec<f32>,
    /// The audio to transcribe, once picked or recorded.
    pub audio: Option<PickedAudio>,
    /// Whether a transcription runs.
    pub busy: bool,
    /// Why the last one failed.
    pub error: Option<String>,
    /// The words as said or written, with their times.
    pub transcript: Option<Transcript>,
    /// The words as said and as written, when asked twice.
    pub dual_result: Option<DualTranscript>,
    /// The script's words and their times, when placing a script.
    pub align_result: Option<AlignResult>,
    /// Each mode's result as the server gave it, for the JSON export.
    pub raw_results: RawResults,
    /// The server's history of transcriptions.
    pub history: Vec<HistoryEntry>,
    /// Whether the current result's text was copied just now.
    pub copied: bool,
}

/// Each mode's result as the server gave it: the web Studio's JSON export is
/// the server's own JSON, so a field this client does not read is not lost.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RawResults {
    /// The dual read's.
    pub dual: Option<serde_json::Value>,
    /// The transcript's.
    pub transcript: Option<serde_json::Value>,
    /// The placed script's.
    pub align: Option<serde_json::Value>,
}

impl RawResults {
    /// The JSON kept for `mode`.
    #[must_use]
    pub fn of(&self, mode: AsrMode) -> Option<&serde_json::Value> {
        match mode {
            AsrMode::Dual => self.dual.as_ref(),
            AsrMode::Transcribe => self.transcript.as_ref(),
            AsrMode::Align => self.align.as_ref(),
        }
    }

    /// Keeps `raw` for `mode`.
    pub fn keep(&mut self, mode: AsrMode, raw: serde_json::Value) {
        *match mode {
            AsrMode::Dual => &mut self.dual,
            AsrMode::Transcribe => &mut self.transcript,
            AsrMode::Align => &mut self.align,
        } = Some(raw);
    }

    /// Forgets `mode`'s.
    pub fn forget(&mut self, mode: AsrMode) {
        *match mode {
            AsrMode::Dual => &mut self.dual,
            AsrMode::Transcribe => &mut self.transcript,
            AsrMode::Align => &mut self.align,
        } = None;
    }
}

impl AsrState {
    /// The dual read, when the mode is the one that shows it.
    #[must_use]
    pub fn dual_shown(&self) -> Option<&DualTranscript> {
        (self.mode == AsrMode::Dual)
            .then_some(self.dual_result.as_ref())
            .flatten()
    }

    /// The transcript, when the mode is the one that shows it.
    #[must_use]
    pub fn transcript_shown(&self) -> Option<&Transcript> {
        (self.mode == AsrMode::Transcribe)
            .then_some(self.transcript.as_ref())
            .flatten()
    }

    /// The placed script, when the mode is the one that shows it.
    #[must_use]
    pub fn align_shown(&self) -> Option<&AlignResult> {
        (self.mode == AsrMode::Align)
            .then_some(self.align_result.as_ref())
            .flatten()
    }

    /// What the mode's result says, if it has one: the dual read, the
    /// transcript, or the placed script.
    #[must_use]
    pub fn shown(&self) -> Option<&dyn Shown> {
        self.dual_shown()
            .map(|dual| dual as &dyn Shown)
            .or_else(|| {
                self.transcript_shown()
                    .map(|transcript| transcript as &dyn Shown)
            })
            .or_else(|| self.align_shown().map(|align| align as &dyn Shown))
    }

    /// The text a copy takes: what was written (the clean text of a dual
    /// run, the transcript, or the script placed), in the mode shown.
    #[must_use]
    pub fn result_text(&self) -> Option<String> {
        self.shown().map(Shown::text)
    }

    /// Whether the mode shown has a result.
    #[must_use]
    pub fn has_result(&self) -> bool {
        self.shown().is_some()
    }

    /// The metrics of the mode's result, when it says what it cost.
    #[must_use]
    pub fn metrics(&self) -> Option<crate::api::speech::TranscriptMetrics> {
        self.shown().and_then(Shown::metrics)
    }
}

/// What each kind of result lets the page read of it, so the page follows
/// the mode with one lookup.
pub trait Shown {
    /// What was written.
    fn text(&self) -> String;
    /// The words with their times.
    fn words(&self) -> Vec<WordTimestamp>;
    /// What it cost.
    fn metrics(&self) -> Option<crate::api::speech::TranscriptMetrics>;
}

impl Shown for DualTranscript {
    fn text(&self) -> String {
        self.clean.clone()
    }
    fn words(&self) -> Vec<WordTimestamp> {
        self.words.clone()
    }
    fn metrics(&self) -> Option<crate::api::speech::TranscriptMetrics> {
        self.metrics
    }
}

impl Shown for Transcript {
    fn text(&self) -> String {
        self.text.clone()
    }
    fn words(&self) -> Vec<WordTimestamp> {
        self.words.clone()
    }
    fn metrics(&self) -> Option<crate::api::speech::TranscriptMetrics> {
        self.metrics
    }
}

impl Shown for AlignResult {
    fn text(&self) -> String {
        self.text.clone()
    }
    fn words(&self) -> Vec<WordTimestamp> {
        self.words.clone()
    }
    fn metrics(&self) -> Option<crate::api::speech::TranscriptMetrics> {
        self.metrics
    }
}

/// The Transcribe page's state.
#[must_use]
pub fn asr() -> Signal<AsrState> {
    global()
}

/// The microphone while it records.
#[derive(Debug, Default)]
struct Microphone(Rc<RefCell<Option<Recorder>>>);

/// Plays the audio at hand, or pauses it while it plays, or plays on from
/// where a pause left it: the player's button.
pub fn toggle_play() {
    if playback::is_current(PLAYER_ID) {
        playback::toggle(PLAYER_ID, "");
        return;
    }
    play_from(0.0);
}

/// The clip the audio at hand plays as.
pub const PLAYER_ID: &str = "asr-audio";

/// Plays the audio at hand from `seconds` (`0`: the start), through the same
/// player as the clips; a word press seeks to it.
pub fn play_from(seconds: f64) {
    let Some(audio) = asr().with(|state| state.audio.clone()) else {
        return;
    };
    runner::root_spawn(async move {
        let path = temp_audio_path(&audio).await;
        let Some(path) = path else {
            asr().update(|state| {
                state.error = Some("The audio could not be kept to play.".to_owned());
            });
            return;
        };
        let url = format!("file://{}", path.display());
        playback::play(PLAYER_ID, &url, Some(seconds * 1000.0));
    });
}

/// The audio as a temporary file (written once per audio), the player's input.
async fn temp_audio_path(audio: &PickedAudio) -> Option<std::path::PathBuf> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    audio.name.hash(&mut hasher);
    audio.bytes.len().hash(&mut hasher);
    let extension = std::path::Path::new(&audio.name)
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let path = std::env::temp_dir().join(format!("tensa-asr-{:016x}.{extension}", hasher.finish()));
    if tokio::fs::try_exists(&path).await.unwrap_or(false) {
        return Some(path);
    }
    tokio::fs::write(&path, &audio.bytes).await.ok()?;
    Some(path)
}

/// Reads the server's history of transcriptions.
pub async fn load_history() {
    match api::speech::history("asr", 40).await {
        Ok(items) => asr().update(|state| state.history = items),
        Err(error) => log::debug!("asr history: {error}"),
    }
}

/// Reads the history again, as the web Studio's Refresh does.
pub fn refresh_history() {
    runner::root_spawn(async move { load_history().await });
}

/// Opens on the page: reads the history.
pub fn load() {
    refresh_history();
}

/// Picks an audio file to transcribe.
pub fn pick_audio() {
    runner::root_spawn(async move {
        let filter = FileFilter::new("Audio", ["wav", "mp3", "m4a", "flac", "ogg", "webm"]);
        let picked = pick_paths(nsh_core::file_dialog::OpenDialog::files().filter(filter)).await;
        let Some(path) = picked
            .unwrap_or_else(|error| {
                log::warn!("pick audio: {error}");
                None
            })
            .and_then(|paths| paths.into_iter().next())
        else {
            return;
        };
        take_audio(path).await;
    });
}

/// Takes the audio file at `path` as the one to transcribe: picked in the
/// file dialog, or dropped on the page.
pub fn drop_audio(path: std::path::PathBuf) {
    runner::root_spawn(async move { take_audio(path).await });
}

async fn take_audio(path: std::path::PathBuf) {
    let name = path.file_name().map_or_else(
        || "audio.wav".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let bytes = read(path).await.unwrap_or_default();
    // Off the engine thread: a file's peaks are read sample by sample.
    let peaks_of = bytes.clone();
    let waveform = super::off_thread(move || Ok::<Vec<f32>, String>(waveform_of(&peaks_of)))
        .await
        .unwrap_or_default();
    asr().update(|state| {
        state.audio = Some(PickedAudio { name, bytes });
        state.waveform = waveform;
        clear_results(state);
    });
}

/// Lets the audio go, with what was read of it.
pub fn clear_audio() {
    asr().update(|state| {
        state.audio = None;
        clear_results(state);
    });
}

/// Forgets the mode's result, as a new run of it begins.
fn clear_mode_result(state: &mut AsrState, mode: AsrMode) {
    match mode {
        AsrMode::Dual => state.dual_result = None,
        AsrMode::Transcribe => state.transcript = None,
        AsrMode::Align => state.align_result = None,
    }
    state.raw_results.forget(mode);
}

fn clear_results(state: &mut AsrState) {
    state.transcript = None;
    state.dual_result = None;
    state.align_result = None;
    state.raw_results = RawResults::default();
    state.copied = false;
    state.error = None;
}

/// How long a step of the meter is. The meter eases toward each chunk's
/// loudness at this pace (the web's bar eases under a CSS transition); a
/// faster tick re-renders the recording booth's controls faster than the
/// macOS host settles their native views, as its test showed.
pub const METER_FRAME: std::time::Duration = std::time::Duration::from_millis(50);

/// How much of the way to the chunk's loudness the meter goes each step
/// (about the web bar's 75 ms transition).
pub const METER_EASE: f32 = 0.5;

/// How high the meter stands for a chunk of RMS `rms`: the web Studio's
/// `min(1, rms × 3.5)`, so a voice at a normal level shows.
#[must_use]
pub fn meter_level(rms: f32) -> f32 {
    (rms * 3.5).min(1.0)
}

/// Starts recording the microphone; the meter follows it.
pub fn start_recording() {
    if asr().with(|state| state.recording) {
        return;
    }
    runner::root_spawn(async move {
        let opened = super::off_thread(Recorder::start).await;
        match opened {
            Ok(recorder) => {
                global::<Microphone>().with(|microphone| microphone.0.replace(Some(recorder)));
                asr().update(|state| {
                    state.recording = true;
                    state.level = 0.0;
                    state.peak = 0.0;
                    state.elapsed_ms = 0;
                    state.waveform.clear();
                    state.error = None;
                });
                // The meter eases toward each chunk's loudness step by step, as
                // the web's bar eases under its CSS transition; the waveform
                // takes a point a step, as before.
                let mut smoothed = 0.0_f32;
                loop {
                    timer(METER_FRAME).await;
                    let live =
                        global::<Microphone>().with(|microphone| {
                            microphone.0.borrow().as_ref().map(|recorder| {
                                (recorder.level(), recorder.peak(), recorder.elapsed())
                            })
                        });
                    let Some((rms, peak, elapsed)) = live else {
                        break;
                    };
                    smoothed += (meter_level(rms) - smoothed) * METER_EASE;
                    asr().update(|state| {
                        state.level = smoothed;
                        state.peak = state.peak.max(peak);
                        state.elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
                        state.waveform.push(meter_level(rms));
                        if state.waveform.len() > 240 {
                            state.waveform.remove(0);
                        }
                    });
                }
                asr().update(|state| state.recording = false);
            }
            Err(error) => asr().update(|state| state.error = Some(error)),
        }
    });
}

/// Stops the recording and transcribes it.
pub fn stop_recording() {
    let Some(recorder) = global::<Microphone>().with(|microphone| microphone.0.borrow_mut().take())
    else {
        asr().update(|state| state.recording = false);
        return;
    };
    runner::root_spawn(async move {
        let stopped = super::off_thread(move || recorder.stop()).await;
        match stopped {
            Ok(recording) => {
                let name = format!(
                    "tensa-studio-recording-{}.wav",
                    crate::api::dto::make_id("")
                );
                let bytes = recording.wav();
                asr().update(|state| {
                    state.waveform = recording.peaks(WAVEFORM_BARS);
                    state.audio = Some(PickedAudio { name, bytes });
                });
                let _ = transcribe();
            }
            Err(error) => asr().update(|state| {
                state.recording = false;
                state.error = Some(error);
            }),
        }
    });
}

/// What is said when placing a script that has none, as the web Studio says
/// it (and the run is not sent).
pub const EMPTY_SCRIPT: &str = "Please enter a reference script for 10ms forced alignment.";

/// Transcribes the audio at hand in the mode chosen. `false` when there is
/// nothing to transcribe, a transcription runs already, or placing a script
/// has none (said as an error).
#[must_use]
pub fn transcribe() -> bool {
    if asr()
        .with(|state| !state.busy && state.mode == AsrMode::Align && state.script.trim().is_empty())
    {
        asr().update(|state| state.error = Some(EMPTY_SCRIPT.to_owned()));
        return false;
    }
    let prepared = asr().with(|state| {
        if state.busy {
            return None;
        }
        state.audio.as_ref().map(|audio| {
            (
                audio.clone(),
                (!state.language.trim().is_empty()).then(|| state.language.trim().to_owned()),
                state.mode,
                state.style,
                state.script.trim().to_owned(),
            )
        })
    });
    let Some((audio, language, mode, style, script)) = prepared else {
        return false;
    };
    asr().update(|state| {
        state.busy = true;
        // Only the mode's own result goes: the web Studio keeps a dual read
        // had before, and shows it again when the mode returns to it.
        clear_mode_result(state, mode);
        state.copied = false;
        state.error = None;
    });
    runner::root_spawn(async move {
        let outcome = match mode {
            AsrMode::Dual => {
                api::speech::transcribe_dual(&audio.name, &audio.bytes, language.as_deref())
                    .await
                    .map(Outcome::Dual)
            }
            AsrMode::Transcribe => {
                api::speech::transcribe(&audio.name, &audio.bytes, language.as_deref(), style)
                    .await
                    .map(Outcome::Single)
            }
            AsrMode::Align => {
                api::speech::align(&audio.name, &audio.bytes, &script, language.as_deref())
                    .await
                    .map(Outcome::Align)
            }
        };
        asr().update(|state| state.busy = false);
        match outcome {
            Ok(Outcome::Single(served)) => {
                asr().update(|state| {
                    state.transcript = Some(served.result);
                    state.raw_results.keep(AsrMode::Transcribe, served.raw);
                });
                load_history().await;
            }
            Ok(Outcome::Dual(served)) => {
                asr().update(|state| {
                    state.dual_result = Some(served.result);
                    state.raw_results.keep(AsrMode::Dual, served.raw);
                });
                load_history().await;
            }
            Ok(Outcome::Align(served)) => {
                asr().update(|state| {
                    state.align_result = Some(served.result);
                    state.raw_results.keep(AsrMode::Align, served.raw);
                });
                load_history().await;
            }
            Err(error) => asr().update(|state| state.error = Some(error.to_string())),
        }
    });
    true
}

/// A result and the server's JSON of it.
enum Outcome {
    Single(api::speech::Served<Transcript>),
    Dual(api::speech::Served<DualTranscript>),
    Align(api::speech::Served<AlignResult>),
}

/// Loads a history entry's result back into the page.
pub fn load_history_item(id: &str) {
    let id = id.to_owned();
    runner::root_spawn(async move {
        match api::speech::artifact(&id).await {
            Ok(bytes) => match parse_history_payload(&bytes) {
                Some(outcome) => asr().update(|state| {
                    clear_results(state);
                    match outcome {
                        Outcome::Single(served) => {
                            state.mode = AsrMode::Transcribe;
                            state.transcript = Some(served.result);
                            state.raw_results.keep(AsrMode::Transcribe, served.raw);
                        }
                        Outcome::Dual(served) => {
                            state.mode = AsrMode::Dual;
                            state.dual_result = Some(served.result);
                            state.raw_results.keep(AsrMode::Dual, served.raw);
                        }
                        Outcome::Align(served) => {
                            state.mode = AsrMode::Align;
                            state.align_result = Some(served.result);
                            state.raw_results.keep(AsrMode::Align, served.raw);
                        }
                    }
                }),
                None => asr().update(|state| {
                    state.error = Some("The history entry holds no transcription.".to_owned());
                }),
            },
            Err(error) => asr().update(|state| state.error = Some(error.to_string())),
        }
    });
}

/// Reads a history artifact: `{"kind":"dual","result": …}`, `{"kind":"align",
/// "result": …}`, or the transcription itself. The JSON kept for the export
/// is the `result`, as the web Studio's is.
fn parse_history_payload(bytes: &[u8]) -> Option<Outcome> {
    let value: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let kind = value.get("kind").and_then(serde_json::Value::as_str);
    let result = value.get("result").cloned();
    match kind {
        Some("dual") => result
            .and_then(|raw| {
                serde_json::from_value::<DualTranscript>(raw.clone())
                    .ok()
                    .map(|result| api::speech::Served { result, raw })
            })
            .map(Outcome::Dual),
        Some("align") => result
            .and_then(|raw| {
                serde_json::from_value::<AlignResult>(raw.clone())
                    .ok()
                    .map(|result| api::speech::Served { result, raw })
            })
            .map(Outcome::Align),
        _ => serde_json::from_value::<Transcript>(value.clone())
            .ok()
            .map(|result| Outcome::Single(api::speech::Served { result, raw: value })),
    }
}

/// Deletes a history entry on the server, and from the list.
pub fn delete_history_item(id: &str) {
    let id = id.to_owned();
    runner::root_spawn(async move {
        match api::speech::delete_artifact(&id).await {
            Ok(()) => load_history().await,
            Err(error) => asr().update(|state| state.error = Some(error.to_string())),
        }
    });
}

/// The words of the result the mode shows: what was said, or the script's
/// on the audio, with their times.
#[must_use]
pub fn active_words(state: &AsrState) -> Vec<WordTimestamp> {
    state.shown().map_or_else(Vec::new, Shown::words)
}

/// `hh:mm:ss,mmm` (SRT) or `hh:mm:ss.mmm` (`WebVTT`) of a time in seconds.
fn subtitle_time(seconds: f64, vtt: bool) -> String {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    // a non-negative time in milliseconds, small against u64
    let millis = (seconds.max(0.0) * 1000.0).floor() as u64;
    let (hours, minutes, secs, ms) = (
        millis / 3_600_000,
        (millis / 60_000) % 60,
        (millis / 1000) % 60,
        millis % 1000,
    );
    format!(
        "{hours:02}:{minutes:02}:{secs:02}{}{ms:03}",
        if vtt { "." } else { "," }
    )
}

/// Whether the words run in CJK: no spaces are put between them.
fn is_cjk(words: &[WordTimestamp]) -> bool {
    words.iter().any(|word| {
        word.text
            .chars()
            .any(|c| matches!(c as u32, 0x3040..=0x30ff | 0x3400..=0x9fff))
    })
}

/// The words as subtitles: blocks of 8 words (16 for CJK) timed from their
/// first start to their last end; SRT, or `WebVTT` when `vtt`. The web
/// Studio's exports.
#[must_use]
pub fn subtitles(words: &[WordTimestamp], vtt: bool) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if vtt {
        out.push_str("WEBVTT\n\n");
    }
    if words.is_empty() {
        return out;
    }
    let no_space = is_cjk(words);
    let group = if no_space { 16 } else { 8 };
    let mut blocks = Vec::new();
    for (index, slice) in words.chunks(group).enumerate() {
        let start = slice.first().map_or(0.0, |word| word.start);
        let end = slice.last().map_or(start, |word| word.end);
        let line = slice
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(if no_space { "" } else { " " });
        let mut block = String::new();
        if !vtt {
            let _ = writeln!(block, "{}", index + 1);
        }
        let _ = writeln!(
            block,
            "{} --> {}",
            subtitle_time(start, vtt),
            subtitle_time(end, vtt)
        );
        let _ = write!(block, "{line}");
        blocks.push(block);
    }
    out.push_str(&blocks.join("\n\n"));
    out.push('\n');
    out
}

/// Saves the words as subtitles where the user chooses: `SRT`, or `VTT` when
/// `vtt`.
pub fn save_subtitles(vtt: bool) {
    let words = asr().with(active_words);
    let content = subtitles(&words, vtt);
    let name = asr().with(|state| {
        state
            .audio
            .as_ref()
            .and_then(|audio| {
                std::path::Path::new(&audio.name)
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "transcript".to_owned())
    });
    save_text(
        content,
        &format!("{name}.{}", if vtt { "vtt" } else { "srt" }),
        if vtt { "VTT" } else { "SRT" },
        if vtt { "vtt" } else { "srt" },
        vtt,
    );
}

/// Saves the plain text where the user chooses.
pub fn save_transcript() {
    let Some(content) = asr().with(AsrState::result_text) else {
        return;
    };
    let name = asr().with(|state| {
        state
            .audio
            .as_ref()
            .and_then(|audio| {
                std::path::Path::new(&audio.name)
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "transcript".to_owned())
    });
    save_text(content, &format!("{name}.txt"), "Text", "txt", false);
}

/// Writes `content` where the user chooses, as `kind` files with `extension`.
fn save_text(
    content: String,
    file_name: &str,
    kind: &'static str,
    extension: &'static str,
    vtt: bool,
) {
    let file_name = file_name.to_owned();
    let extension = extension.to_owned();
    runner::root_spawn(async move {
        let dialog = SaveDialog::new()
            .file_name(file_name)
            .filter(FileFilter::new(kind, [extension.as_str()]))
            .title(if vtt {
                "Save the subtitles"
            } else {
                "Save the transcript"
            });
        let Some(path) = pick_save_path(dialog).await.unwrap_or_else(|error| {
            log::warn!("asr save: {error}");
            None
        }) else {
            return;
        };
        if let Err(error) = tokio::fs::write(path, content).await {
            asr().update(|state| state.error = Some(error.to_string()));
        }
    });
}

/// Saves the result as the server gave it, pretty-printed, where the user
/// chooses, as the web Studio's JSON does: the server's own JSON, with what
/// this client does not read kept.
pub fn save_json() {
    let Some(json) = json_export() else {
        return;
    };
    let name = asr().with(|state| {
        state
            .audio
            .as_ref()
            .and_then(|audio| {
                std::path::Path::new(&audio.name)
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "transcript".to_owned())
    });
    save_text(json, &format!("{name}.json"), "JSON", "json", false);
}

/// The mode's result as the server gave it, pretty-printed, for the JSON
/// export; nothing when the mode has no result.
#[must_use]
pub fn json_export() -> Option<String> {
    json_of(
        asr()
            .with(|state| {
                state
                    .has_result()
                    .then(|| state.raw_results.of(state.mode).cloned())
            })
            .flatten()
            .as_ref(),
    )
}

/// `raw` pretty-printed for the export; nothing without it.
#[must_use]
pub fn json_of(raw: Option<&serde_json::Value>) -> Option<String> {
    serde_json::to_string_pretty(raw?).ok()
}

/// How long "Copied" stays, as the web Studio's does.
pub const COPIED_FOR: std::time::Duration = std::time::Duration::from_millis(1800);

/// Copies the result's text to the clipboard; "Copied" shows for a moment.
pub fn copy_result() {
    let Some(text) = asr().with(AsrState::result_text) else {
        return;
    };
    runner::root_spawn(async move {
        let _ = set_clipboard_text(text).await;
        asr().update(|state| state.copied = true);
        timer(COPIED_FOR).await;
        asr().update(|state| state.copied = false);
    });
}

async fn read(path: std::path::PathBuf) -> Result<Vec<u8>, String> {
    tokio::fs::read(path)
        .await
        .map_err(|error| format!("could not read the audio: {error}"))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn json_export_of(state: &AsrState) -> String {
        json_of(state.raw_results.of(state.mode)).unwrap_or_default()
    }

    #[test]
    fn test_should_write_srt_and_vtt_subtitles_as_the_web_studio_does() {
        let words: Vec<WordTimestamp> = (0..9)
            .map(|i| WordTimestamp {
                text: format!("w{i}"),
                start: f64::from(i),
                end: f64::from(i) + 0.5,
            })
            .collect();
        let srt = subtitles(&words, false);
        assert!(srt.starts_with(
            "1\n00:00:00,000 --> 00:00:07,500\nw0 w1 w2 w3 w4 w5 w6 w7\n\n2\n00:00:08,000 --> \
             00:00:08,500\nw8\n"
        ));
        let vtt = subtitles(&words, true);
        assert!(
            vtt.starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:07.500\nw0 w1 w2 w3 w4 w5 w6 w7")
        );
        let cjk: Vec<WordTimestamp> = ["你", "好", "世", "界"]
            .into_iter()
            .enumerate()
            .map(|(i, text)| {
                let start = f64::from(u32::try_from(i).unwrap());
                WordTimestamp {
                    text: text.to_owned(),
                    start,
                    end: start + 1.0,
                }
            })
            .collect();
        assert!(subtitles(&cjk, false).contains("\n你好世界\n"));
        assert_eq!(subtitles(&[], true), "WEBVTT\n\n");
    }

    #[test]
    fn test_should_read_each_kind_of_history_payload() {
        let dual =
            parse_history_payload(br#"{"kind":"dual","result":{"verbatim":"um hi","clean":"hi"}}"#);
        assert!(matches!(dual, Some(Outcome::Dual(read)) if read.result.clean == "hi"));
        let align = parse_history_payload(
            br#"{"kind":"align","result":{"text":"hi","words":[{"text":"hi","start":0.0,"end":0.2}]}}"#,
        );
        assert!(matches!(align, Some(Outcome::Align(read)) if read.result.words.len() == 1));
        let single =
            parse_history_payload(br#"{"kind":"transcribe","text":"hi there","words":[]}"#);
        assert!(matches!(single, Some(Outcome::Single(read)) if read.result.text == "hi there"));
        assert!(parse_history_payload(b"not json").is_none());
    }

    #[test]
    fn test_should_name_the_text_a_copy_takes() {
        let state = AsrState {
            dual_result: Some(DualTranscript {
                verbatim: "um hi".to_owned(),
                clean: "hi".to_owned(),
                ..DualTranscript::default()
            }),
            ..AsrState::default()
        };
        assert_eq!(state.result_text().as_deref(), Some("hi"));
        assert!(state.has_result());
        let state = AsrState {
            align_result: Some(AlignResult {
                text: "placed".to_owned(),
                ..AlignResult::default()
            }),
            ..AsrState::default()
        };
        // In the dual mode the placed script is not what is shown.
        assert_eq!(state.result_text(), None);
        let state = AsrState {
            mode: AsrMode::Align,
            ..state
        };
        assert_eq!(state.result_text().as_deref(), Some("placed"));
        assert!(state.has_result());
        assert!(AsrState::default().result_text().is_none());
    }

    #[test]
    fn test_should_show_the_result_of_the_mode_only() {
        let dual = DualTranscript {
            clean: "hi".to_owned(),
            words: vec![WordTimestamp {
                text: "hi".to_owned(),
                start: 0.0,
                end: 0.1,
            }],
            metrics: Some(crate::api::speech::TranscriptMetrics {
                realtime_factor: Some(50.0),
                ..crate::api::speech::TranscriptMetrics::default()
            }),
            ..DualTranscript::default()
        };
        let transcript = Transcript {
            text: "said".to_owned(),
            language: None,
            duration: None,
            words: Vec::new(),
            metrics: None,
        };
        let mut state = AsrState {
            dual_result: Some(dual),
            transcript: Some(transcript),
            raw_results: RawResults {
                dual: Some(serde_json::json!({"kind": "dual"})),
                ..RawResults::default()
            },
            ..AsrState::default()
        };
        // Dual first: the dual read is what is shown, exported and copied.
        assert_eq!(state.mode, AsrMode::Dual);
        assert_eq!(state.result_text().as_deref(), Some("hi"));
        assert_eq!(active_words(&state).len(), 1);
        assert_eq!(state.metrics().and_then(|m| m.realtime_factor), Some(50.0));
        assert_eq!(json_export_of(&state), "{\n  \"kind\": \"dual\"\n}");
        // Switched to transcribe: the transcript, and nothing of the dual
        // read, though it is still had.
        state.mode = AsrMode::Transcribe;
        assert_eq!(state.result_text().as_deref(), Some("said"));
        assert_eq!(active_words(&state), Vec::<WordTimestamp>::new());
        assert_eq!(state.metrics(), None);
        // Align: no result placed, so nothing is shown.
        state.mode = AsrMode::Align;
        assert!(!state.has_result());
        assert_eq!(state.result_text(), None);
        assert_eq!(active_words(&state), Vec::<WordTimestamp>::new());
    }

    #[test]
    fn test_should_draw_a_picked_file_from_its_peaks_or_the_fallback_wave() {
        let quiet = waveform_of(b"RIFFfake");
        assert_eq!(quiet.len(), WAVEFORM_BARS);
        assert!((quiet[0] - 0.25).abs() < 1e-6, "{quiet:?}");
        assert!(quiet.iter().all(|bar| *bar > 0.24 && *bar < 0.66));
        let recording = crate::audio::recorder::Recording {
            // Quiet, then loud: the first bars low, the last at full height.
            samples: (0..18_000_u32)
                .map(|i| if i < 9_000 { 0.05 } else { 1.0 })
                .collect(),
            sample_rate: 16_000,
            channels: 1,
        };
        let bars = waveform_of(&recording.wav());
        assert_eq!(bars.len(), WAVEFORM_BARS);
        assert_eq!(bars.last(), Some(&1.0));
        assert!(bars[0] < 0.05);
        // The same bars from the samples as from the WAV they are written
        // to, within a 16-bit sample's rounding.
        for (from_samples, from_wav) in recording.peaks(WAVEFORM_BARS).iter().zip(&bars) {
            assert!(
                (from_samples - from_wav).abs() < 1e-4,
                "{from_samples} vs {from_wav}"
            );
        }
        assert_eq!(size_label(0), "1 KB");
        assert_eq!(size_label(12_288), "12 KB");
        assert!((meter_level(0.2) - 0.7).abs() < 1e-6);
        assert_eq!(meter_level(0.9), 1.0);
    }

    #[test]
    fn test_should_keep_the_servers_json_of_a_history_entry_for_the_export() {
        let payload =
            br#"{"kind":"dual","result":{"verbatim":"um hi","clean":"hi","unmodelled":[1,2]}}"#;
        let Some(Outcome::Dual(served)) = parse_history_payload(payload) else {
            panic!("a dual entry");
        };
        assert_eq!(served.result.clean, "hi");
        assert_eq!(served.raw["unmodelled"][1], 2);
        assert!(served.raw.get("kind").is_none());
        let Some(Outcome::Single(served)) =
            parse_history_payload(br#"{"kind":"transcribe","text":"hi","language":"en"}"#)
        else {
            panic!("a transcript entry");
        };
        assert_eq!(served.raw["language"], "en");
    }
}
