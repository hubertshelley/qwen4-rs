//! CLI handlers for `tensa kids` (pure-Rust kids animated content production pipeline).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Subcommand;
use tensa_kids::{
    ContentCategory, EpisodeStoryboard, MixConfig, RenderOptions, StereoAudio, StoryboardPrompt,
    TARGET_SAMPLE_RATE, TensaClient, mix_with_ducking, read_wav_48k_stereo, render_episode_offline,
    write_wav_16bit,
};

/// Subcommands under `tensa kids`.
#[derive(Debug, Subcommand)]
pub enum KidsCommand {
    /// Generate a schema-validated kids episode storyboard JSON using `qwen4` + `llguidance`.
    Storyboard {
        /// Episode topic or moral (e.g. `"A sleepy little bear counting stars"`).
        topic: String,
        /// Content category: `bedtime`, `picture-book`, or `nursery-rhyme`.
        #[arg(long, default_value = "bedtime")]
        category: String,
        /// BCP-47 language code (e.g. `en`, `es`, `zh`).
        #[arg(long, default_value = "en")]
        language: String,
        /// Target age range (e.g. `2-5`).
        #[arg(long, default_value = "2-5")]
        age: String,
        /// Number of scenes to generate (`2..=24`).
        #[arg(long, default_value_t = 6)]
        scenes: usize,
        /// Optional LLM model ID override.
        #[arg(long, short)]
        model: Option<String>,
        /// Output storyboard JSON path.
        #[arg(long, short, default_value = "storyboard.json")]
        output: PathBuf,
    },
    /// Render a storyboard JSON into an MP4 + `.srt` + mastered 48 kHz WAV.
    Render {
        /// Input storyboard JSON file path.
        storyboard: PathBuf,
        /// Optional assets directory containing keyframe images or voice reference WAVs.
        #[arg(long)]
        assets_dir: Option<PathBuf>,
        /// Render offline without calling `tensa serve` (uses local voice/BGM WAVs or silence).
        #[arg(long)]
        offline: bool,
        /// Optional pre-recorded voice WAV path (used with `--offline`).
        #[arg(long)]
        voice_wav: Option<PathBuf>,
        /// Optional pre-recorded BGM WAV path (used with `--offline`).
        #[arg(long)]
        bgm_wav: Option<PathBuf>,
        /// Output video width in pixels (even).
        #[arg(long, default_value_t = 1280)]
        width: usize,
        /// Output video height in pixels (even).
        #[arg(long, default_value_t = 720)]
        height: usize,
        /// Output frame rate in Hz.
        #[arg(long, default_value_t = 24.0)]
        fps: f32,
        /// Disable subtitle / karaoke burn-in (still writes `.srt`).
        #[arg(long)]
        no_burn_subtitles: bool,
        /// Output MP4 file path.
        #[arg(long, short, default_value = "episode.mp4")]
        output: PathBuf,
    },
    /// Mix a voice WAV and optional BGM WAV with automatic voice-triggered ducking and -16 dBFS
    /// mastering.
    Mix {
        /// Foreground voice/narration WAV path.
        voice: PathBuf,
        /// Optional background music WAV path.
        #[arg(long)]
        bgm: Option<PathBuf>,
        /// Output mastered 48 kHz stereo WAV path.
        #[arg(long, short, default_value = "mastered.wav")]
        output: PathBuf,
    },
}

fn parse_category(raw: &str) -> Result<ContentCategory> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bedtime" | "bedtime-story" | "bedtime_story" => Ok(ContentCategory::BedtimeStory),
        "picture-book" | "picture_book" | "picturebook" | "storybook" => {
            Ok(ContentCategory::PictureBook)
        }
        "nursery-rhyme" | "nursery_rhyme" | "nursery" | "song" => Ok(ContentCategory::NurseryRhyme),
        other => bail!(
            "unknown category '{other}' (expected 'bedtime', 'picture-book', or 'nursery-rhyme')"
        ),
    }
}

/// Dispatches `tensa kids <subcommand>`.
pub async fn run_kids(base_url: String, cmd: KidsCommand) -> Result<()> {
    match cmd {
        KidsCommand::Storyboard {
            topic,
            category,
            language,
            age,
            scenes,
            model,
            output,
        } => {
            let cat = parse_category(&category)?;
            let client = TensaClient::new(&base_url)?;
            let sb = client
                .generate_storyboard(&StoryboardPrompt {
                    topic,
                    category: cat,
                    language,
                    target_age: age,
                    num_scenes: scenes.clamp(1, 64),
                    model,
                })
                .await
                .context("failed to generate storyboard via tensa serve")?;
            let json = serde_json::to_string_pretty(&sb)?;
            tokio::fs::write(&output, json)
                .await
                .with_context(|| format!("failed writing {}", output.display()))?;
            tracing::info!(
                path = %output.display(),
                scenes = sb.scenes.len(),
                title = %sb.title,
                "wrote kids storyboard"
            );
            Ok(())
        }
        KidsCommand::Render {
            storyboard,
            assets_dir,
            offline,
            voice_wav,
            bgm_wav,
            width,
            height,
            fps,
            no_burn_subtitles,
            output,
        } => {
            let raw = tokio::fs::read_to_string(&storyboard)
                .await
                .with_context(|| format!("failed reading {}", storyboard.display()))?;
            let sb: EpisodeStoryboard = serde_json::from_str(&raw)
                .with_context(|| format!("invalid storyboard JSON in {}", storyboard.display()))?;
            let opts = RenderOptions {
                width,
                height,
                fps,
                crossfade_secs: 0.5,
                burn_subtitles: !no_burn_subtitles,
                assets_dir,
            };
            let mix_cfg = MixConfig::default();

            let summary = if offline {
                let voice = match voice_wav {
                    Some(ref p) => read_wav_48k_stereo(p)?,
                    None => StereoAudio::silence(sb.total_duration_secs(), TARGET_SAMPLE_RATE),
                };
                let bgm = match bgm_wav {
                    Some(ref p) => Some(read_wav_48k_stereo(p)?),
                    None => None,
                };
                render_episode_offline(&sb, &voice, bgm.as_ref(), &[], &opts, &mix_cfg, &output)?
            } else {
                let client = TensaClient::new(&base_url)?;
                client.render_episode(&sb, &opts, &mix_cfg, &output).await?
            };

            tracing::info!(
                mp4 = %summary.mp4_path.display(),
                srt = %summary.srt_path.display(),
                duration_secs = summary.duration_secs,
                frames = summary.total_frames,
                "rendered kids episode"
            );
            Ok(())
        }
        KidsCommand::Mix { voice, bgm, output } => {
            let voice_audio = read_wav_48k_stereo(&voice)?;
            let bgm_audio = match bgm {
                Some(ref p) => Some(read_wav_48k_stereo(p)?),
                None => None,
            };
            let dur = voice_audio.duration_secs();
            let mixed =
                mix_with_ducking(&voice_audio, bgm_audio.as_ref(), dur, &MixConfig::default());
            write_wav_16bit(&output, &mixed)?;
            tracing::info!(
                output = %output.display(),
                duration_secs = mixed.duration_secs(),
                rms_dbfs = mixed.rms_dbfs(),
                "mixed audio"
            );
            Ok(())
        }
    }
}
