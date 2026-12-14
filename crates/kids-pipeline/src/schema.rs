//! Strongly-typed storyboard schemas with JSON Schema generation for `qwen4` + `llguidance`.

use std::path::PathBuf;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;

use crate::{KidsPipelineError, Result};

/// Target kids content category determining pacing, audio mix, and visual strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum ContentCategory {
    /// Calm, low-stimulation warm bedtime story (5-10 min, gentle narrator + lullaby BGM + loops).
    BedtimeStory,
    /// 2D storybook micro-animation with recurring characters and expressive multi-voice dialogue.
    PictureBook,
    /// High-repetition rhythmic nursery rhyme with audio-first karaoke word highlighting.
    NurseryRhyme,
}

/// 2.5D Ken Burns camera motion applied to still 2D storybook illustrations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum KenBurnsMotion {
    /// Slow smooth zoom into the scene center.
    #[default]
    ZoomIn,
    /// Slow smooth pull-back revealing the full illustration.
    ZoomOut,
    /// Gentle horizontal pan from right to left.
    PanLeft,
    /// Gentle horizontal pan from left to right.
    PanRight,
    /// Stationary frame (for calm bedtime endings).
    Static,
}

/// Rendering mode for an individual storyboard scene.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum SceneRenderMode {
    /// Pure-Rust 2.5D Ken Burns motion on a high-res illustration (zero GPU cost).
    #[default]
    KenBurns,
    /// LTX-2.5 I2V seamless loop (`first_frame == last_frame`) tiled across the scene duration.
    LtxI2vLoop,
    /// LTX-2.5 standard first-frame Image-to-Video clip.
    LtxI2v,
    /// LTX-2.5 Text-to-Video clip.
    LtxT2v,
}

/// TTS backend selected for a character or narrator voice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum TtsEngine {
    /// VoxCPM2 48 kHz streaming TTS with natural-language `--instruct` voice design.
    #[default]
    VoxCpm,
    /// IndexTTS-2.5 expressive voice cloning with 8-class emotion control.
    IndexTts,
}

/// Character or narrator voice profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(rename_all = "camelCase")]
pub struct CharacterVoice {
    /// Character name referenced in dialogue cues (e.g. `"Narrator"`, `"Pip"`).
    #[validate(length(min = 1, max = 64))]
    pub name: String,
    /// Preferred TTS model family.
    #[serde(default)]
    pub tts_engine: TtsEngine,
    /// Natural-language voice style instruction for VoxCPM2 (e.g. `"warm gentle bedtime host"`).
    #[serde(default)]
    #[validate(length(max = 256))]
    pub voice_instruct: Option<String>,
    /// Optional reference WAV path for zero-shot voice cloning (VoxCPM2 / IndexTTS-2.5).
    #[serde(default)]
    #[schemars(skip)]
    pub ref_audio_path: Option<PathBuf>,
    /// Optional default IndexTTS emotion tag (e.g. `"happy:0.6"`).
    #[serde(default)]
    #[validate(length(max = 64))]
    pub default_emotion: Option<String>,
}

/// Single character dialogue line within a scene.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(rename_all = "camelCase")]
pub struct DialogueCue {
    /// Speaker name matching a [`CharacterVoice::name`].
    #[validate(length(min = 1, max = 64))]
    pub speaker: String,
    /// Spoken text line.
    #[validate(length(min = 1, max = 1024))]
    pub text: String,
    /// Optional per-line emotion override (e.g. `"excited:0.7"` or `"calm:0.8"`).
    #[serde(default)]
    #[validate(length(max = 64))]
    pub emotion: Option<String>,
    /// Silence pause inserted after this line in milliseconds.
    #[serde(default = "default_pause_ms")]
    #[validate(range(min = 0, max = 10_000))]
    pub pause_after_ms: u32,
}

const fn default_pause_ms() -> u32 {
    450
}

/// One storyboard scene combining visual direction, motion mode, and spoken lines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(rename_all = "camelCase")]
pub struct SceneSpec {
    /// Short unique scene identifier (e.g. `"scene_01"`).
    #[validate(length(min = 1, max = 64))]
    pub scene_id: String,
    /// Brief scene title.
    #[validate(length(min = 1, max = 128))]
    pub title: String,
    /// Visual art-direction prompt for keyframe / LTX generation.
    #[validate(length(min = 1, max = 2048))]
    pub visual_prompt: String,
    /// Target scene duration in seconds (expanded automatically if spoken audio is longer).
    #[validate(range(min = 1.0, max = 120.0))]
    pub duration_secs: f32,
    /// 2.5D Ken Burns camera motion when rendered from a still keyframe.
    #[serde(default)]
    pub motion: KenBurnsMotion,
    /// Visual rendering strategy for this scene.
    #[serde(default)]
    pub render_mode: SceneRenderMode,
    /// Optional pre-existing keyframe PNG/JPEG path (relative to assets dir or absolute).
    #[serde(default)]
    #[schemars(skip)]
    pub keyframe_path: Option<PathBuf>,
    /// Optional narrator voiceover text for this scene.
    #[serde(default)]
    #[validate(length(max = 2048))]
    pub narration: Option<String>,
    /// Optional multi-character dialogue cues.
    #[serde(default)]
    #[validate(length(max = 32))]
    pub dialogues: Vec<DialogueCue>,
}

/// Word-level timing cue produced by `cohere-asr --align-text` (10 ms precision).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct WordTiming {
    /// Word text token.
    pub word: String,
    /// Start time in seconds relative to episode start.
    pub start_secs: f32,
    /// End time in seconds relative to episode start.
    pub end_secs: f32,
}

/// Subtitle or karaoke display cue with optional word-level highlight timings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleCue {
    /// Full display line text.
    pub text: String,
    /// Cue start time in seconds.
    pub start_secs: f32,
    /// Cue end time in seconds.
    pub end_secs: f32,
    /// Optional word-level timings for karaoke highlighting.
    #[serde(default)]
    pub words: Vec<WordTiming>,
}

/// Complete validated episode storyboard generated by `qwen4` or authored manually.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Validate)]
#[serde(rename_all = "camelCase")]
pub struct EpisodeStoryboard {
    /// Episode title.
    #[validate(length(min = 1, max = 160))]
    pub title: String,
    /// Kids content category.
    pub category: ContentCategory,
    /// BCP-47 language tag (e.g. `"en"`, `"es"`, `"zh"`).
    #[serde(default = "default_language")]
    #[validate(length(min = 2, max = 16))]
    pub language: String,
    /// Target age bracket description (e.g. `"2-5"`).
    #[serde(default = "default_age_range")]
    #[validate(length(min = 1, max = 32))]
    pub target_age: String,
    /// ACE-Music style prompt for BGM or nursery rhyme song.
    #[validate(length(min = 1, max = 512))]
    pub music_prompt: String,
    /// Optional structured lyrics (used for [`ContentCategory::NurseryRhyme`]).
    #[serde(default)]
    #[validate(length(max = 4096))]
    pub lyrics: Option<String>,
    /// Optional target BPM for ACE-Music (e.g. `65` for lullaby, `112` for nursery rhyme).
    #[serde(default)]
    #[validate(range(min = 40, max = 200))]
    pub bpm: Option<u16>,
    /// Character and narrator voice profiles.
    #[serde(default)]
    #[validate(length(max = 16))]
    pub characters: Vec<CharacterVoice>,
    /// Ordered storyboard scenes (`1..=64`).
    #[validate(length(min = 1, max = 64))]
    pub scenes: Vec<SceneSpec>,
}

fn default_language() -> String {
    "en".to_owned()
}

fn default_age_range() -> String {
    "2-5".to_owned()
}

impl EpisodeStoryboard {
    /// Generates the JSON Schema value suitable for `qwen4` `llguidance` structured output.
    #[must_use]
    pub fn json_schema() -> serde_json::Value {
        serde_json::to_value(schemars::schema_for!(Self)).unwrap_or(serde_json::Value::Null)
    }

    /// Validates this storyboard and all nested scenes/characters.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Validation`] if any constraint is violated.
    pub fn validate_all(&self) -> Result<()> {
        self.validate()
            .map_err(|e| KidsPipelineError::Validation(e.to_string()))?;
        for ch in &self.characters {
            ch.validate().map_err(|e| {
                KidsPipelineError::Validation(format!("character '{}': {e}", ch.name))
            })?;
        }
        for sc in &self.scenes {
            sc.validate().map_err(|e| {
                KidsPipelineError::Validation(format!("scene '{}': {e}", sc.scene_id))
            })?;
            for d in &sc.dialogues {
                d.validate().map_err(|e| {
                    KidsPipelineError::Validation(format!(
                        "scene '{}' dialogue '{}': {e}",
                        sc.scene_id, d.speaker
                    ))
                })?;
            }
        }
        Ok(())
    }

    /// Total planned duration across all scenes in seconds.
    #[must_use]
    pub fn total_duration_secs(&self) -> f32 {
        self.scenes.iter().map(|s| s.duration_secs).sum()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn storyboard_schema_and_validation_work() {
        let schema = EpisodeStoryboard::json_schema();
        assert!(schema.is_object());
        assert!(schema.get("properties").is_some());

        let sb = EpisodeStoryboard {
            title: "Little Bear's Starry Night".to_owned(),
            category: ContentCategory::BedtimeStory,
            language: "en".to_owned(),
            target_age: "2-5".to_owned(),
            music_prompt: "soft music box lullaby, warm piano, 64 bpm".to_owned(),
            lyrics: None,
            bpm: Some(64),
            characters: vec![CharacterVoice {
                name: "Narrator".to_owned(),
                tts_engine: TtsEngine::VoxCpm,
                voice_instruct: Some("gentle warm bedtime storyteller".to_owned()),
                ref_audio_path: None,
                default_emotion: None,
            }],
            scenes: vec![SceneSpec {
                scene_id: "s01".to_owned(),
                title: "Moonrise".to_owned(),
                visual_prompt: "watercolor picture book, cozy sleepy bear under glowing stars"
                    .to_owned(),
                duration_secs: 6.0,
                motion: KenBurnsMotion::ZoomIn,
                render_mode: SceneRenderMode::LtxI2vLoop,
                keyframe_path: None,
                narration: Some("Goodnight, little bear. The silver moon is smiling.".to_owned()),
                dialogues: vec![],
            }],
        };
        sb.validate_all().unwrap();
        assert!((sb.total_duration_secs() - 6.0).abs() < 1e-6);
    }
}
