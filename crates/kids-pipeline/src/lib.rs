//! Pure-Rust kids animated content production pipeline for `tensa`.
//!
//! Orchestrates `qwen4` (JSON Schema storyboarding), `voxcpm` & `index-tts` (multi-character
//! expressive narration), `ace-music` (nursery rhymes & lullaby BGM), `cohere-asr` (10 ms
//! karaoke word alignment), and `ltx` (I2V & seamless loop animation) with pure-Rust 48 kHz
//! audio ducking/mastering, 2.5D Ken Burns rendering, subtitle burn-in, and MP4 muxing.
#![forbid(unsafe_code)]

pub mod audio;
pub mod error;
pub mod orchestrator;
pub mod schema;
pub mod video;

pub use audio::{
    MixConfig, StereoAudio, TARGET_SAMPLE_RATE, concat_clips_with_pauses,
    decode_wav_bytes_48k_stereo, mix_with_ducking, read_wav_48k_stereo, write_wav_16bit,
};
pub use error::{KidsPipelineError, Result};
pub use orchestrator::{
    RenderOptions, RenderSummary, StoryboardPrompt, TensaClient, render_episode_offline,
    render_episode_with_clips,
};
pub use schema::{
    CharacterVoice, ContentCategory, DialogueCue, EpisodeStoryboard, KenBurnsMotion,
    SceneRenderMode, SceneSpec, SubtitleCue, TtsEngine, WordTiming,
};
pub use video::{
    RgbFrame, StreamingMp4Writer, burn_subtitle_bar, crossfade_frames, decode_mp4_to_frames,
    render_ken_burns_frame, write_srt,
};
