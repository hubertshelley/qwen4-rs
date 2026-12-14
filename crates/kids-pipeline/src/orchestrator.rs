//! Stage-Batch orchestrator connecting `qwen4`, `voxcpm`, `index-tts`, `ace-music`,
//! `cohere-asr`, and `ltx` (I2V / loop) over `tensa serve` into a complete pure-Rust episode
//! renderer, plus an offline local assembler for re-dubbing and deterministic testing.

#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::{
    KidsPipelineError, Result,
    audio::{
        MixConfig, StereoAudio, TARGET_SAMPLE_RATE, concat_clips_with_pauses,
        decode_wav_bytes_48k_stereo, mix_with_ducking, write_wav_16bit,
    },
    schema::{
        CharacterVoice, ContentCategory, EpisodeStoryboard, SubtitleCue, TtsEngine, WordTiming,
    },
    video::{
        RgbFrame, StreamingMp4Writer, burn_subtitle_bar, crossfade_frames, render_ken_burns_frame,
        write_srt,
    },
};

/// Output geometry and rendering options for a kids episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderOptions {
    /// Output video width in pixels (even, e.g. `1280` or `1920`).
    pub width: usize,
    /// Output video height in pixels (even, e.g. `720` or `1080`).
    pub height: usize,
    /// Output frame rate in Hz (default `24.0`).
    pub fps: f32,
    /// Crossfade transition duration between scenes in seconds (default `0.5`).
    pub crossfade_secs: f32,
    /// Burn kid-friendly subtitles / karaoke highlight directly onto video frames.
    pub burn_subtitles: bool,
    /// Optional directory containing pre-generated keyframe images or voice reference WAVs.
    pub assets_dir: Option<PathBuf>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: 24.0,
            crossfade_secs: 0.5,
            burn_subtitles: true,
            assets_dir: None,
        }
    }
}

/// Summary returned after rendering an episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderSummary {
    /// Final MP4 file path.
    pub mp4_path: PathBuf,
    /// Exported `.srt` subtitle sidecar path.
    pub srt_path: PathBuf,
    /// Mastered 48 kHz stereo WAV path.
    pub audio_wav_path: PathBuf,
    /// Total rendered duration in seconds.
    pub duration_secs: f32,
    /// Total rendered video frames.
    pub total_frames: usize,
    /// Number of scenes assembled.
    pub num_scenes: usize,
}

/// Request parameters for generating an [`EpisodeStoryboard`] via `qwen4`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoryboardPrompt {
    /// Topic or moral of the episode (e.g. `"A sleepy little bear counting stars"`).
    pub topic: String,
    /// Target category (`bedtimeStory`, `pictureBook`, or `nurseryRhyme`).
    pub category: ContentCategory,
    /// Target language BCP-47 code (e.g. `"en"`, `"es"`, `"zh"`).
    pub language: String,
    /// Target age bracket (e.g. `"2-5"`).
    pub target_age: String,
    /// Desired number of scenes (`2..=24`).
    pub num_scenes: usize,
    /// Optional LLM model ID override.
    pub model: Option<String>,
}

/// HTTP client for orchestrating a running `tensa serve` instance.
#[derive(Debug, Clone)]
pub struct TensaClient {
    base_url: String,
    http: reqwest::Client,
}

impl TensaClient {
    /// Creates a new [`TensaClient`] targeting `base_url` (e.g. `http://127.0.0.1:8420`).
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Validation`] if `base_url` is not a valid `http`/`https` URL.
    pub fn new(base_url: &str) -> Result<Self> {
        let parsed = Url::parse(base_url)
            .map_err(|e| KidsPipelineError::Validation(format!("invalid tensa URL: {e}")))?;
        if parsed.scheme() != "http" && parsed.scheme() != "https" {
            return Err(KidsPipelineError::Validation(
                "tensa URL must use http or https scheme".to_owned(),
            ));
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()
            .map_err(|e| KidsPipelineError::Api(format!("failed building HTTP client: {e}")))?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_owned(),
            http,
        })
    }

    /// Generates a schema-validated [`EpisodeStoryboard`] using `qwen4` + `llguidance`.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Api`] or [`KidsPipelineError::Validation`] on failure.
    pub async fn generate_storyboard(&self, req: &StoryboardPrompt) -> Result<EpisodeStoryboard> {
        let system_prompt = "You are an award-winning preschool children's animation writer and \
                             director. Create warm, age-appropriate, gentle, joyful, 100% \
                             original storyboards suitable for ages 2-6 with clear visual \
                             picture-book descriptions.";
        let user_prompt = format!(
            "Create a {:?} episode storyboard in language '{}' for ages {} about: '{}'. Include \
             exactly {} scenes. For bedtime stories use calm pacing and 60-70 BPM lullaby music. \
             For nursery rhymes include catchy rhythmic lyrics and 105-120 BPM cheerful music.",
            req.category, req.language, req.target_age, req.topic, req.num_scenes
        );
        let payload = serde_json::json!({
            "model": req.model.as_deref().unwrap_or("qwen4-35b-a3b"),
            "temperature": 0.7,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "episode_storyboard",
                    "strict": true,
                    "schema": EpisodeStoryboard::json_schema()
                }
            }
        });

        let url = format!("{}/v1/chat/completions", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("qwen4 request failed: {e}")))?;
        let status = resp.status();
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("invalid qwen4 response JSON: {e}")))?;
        if !status.is_success() {
            return Err(KidsPipelineError::Api(format!(
                "qwen4 returned {status}: {body}"
            )));
        }
        let content = body
            .pointer("/choices/0/message/content")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                KidsPipelineError::Api("missing choices[0].message.content".to_owned())
            })?;
        let storyboard: EpisodeStoryboard = serde_json::from_str(content)?;
        storyboard.validate_all()?;
        Ok(storyboard)
    }

    /// Synthesizes speech using either `voxcpm` or `index-tts` via `POST /v1/audio/speech`.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Api`] or [`KidsPipelineError::Audio`] on failure.
    pub async fn synthesize_speech(
        &self,
        text: &str,
        voice: Option<&CharacterVoice>,
        emotion_override: Option<&str>,
    ) -> Result<StereoAudio> {
        let engine = voice.map_or(TtsEngine::VoxCpm, |v| v.tts_engine);
        let model = match engine {
            TtsEngine::VoxCpm => "voxcpm2-8bit",
            TtsEngine::IndexTts => "indextts-2.5",
        };
        let mut payload = serde_json::json!({
            "model": model,
            "input": text,
            "response_format": "wav",
        });
        if let Some(obj) = payload.as_object_mut() {
            if let Some(instruct) = voice.and_then(|v| v.voice_instruct.as_deref()) {
                obj.insert(
                    "instruct".to_owned(),
                    serde_json::Value::String(instruct.to_owned()),
                );
            }
            if let Some(emo) =
                emotion_override.or_else(|| voice.and_then(|v| v.default_emotion.as_deref()))
            {
                obj.insert(
                    "emotion".to_owned(),
                    serde_json::Value::String(emo.to_owned()),
                );
            }
        }

        let url = format!("{}/v1/audio/speech", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("TTS request failed: {e}")))?;
        let status = resp.status();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("TTS body read failed: {e}")))?;
        if !status.is_success() {
            return Err(KidsPipelineError::Api(format!(
                "TTS returned {status}: {}",
                String::from_utf8_lossy(&bytes)
            )));
        }
        decode_wav_bytes_48k_stereo(&bytes)
    }

    /// Generates 48 kHz stereo music or a full nursery rhyme via `ACE-Music-V1-Flash`.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Api`] or [`KidsPipelineError::Audio`] on failure.
    pub async fn generate_music(
        &self,
        prompt: &str,
        lyrics: Option<&str>,
        duration_secs: f32,
        bpm: Option<u16>,
    ) -> Result<StereoAudio> {
        let mut payload = serde_json::json!({
            "prompt": prompt,
            "duration": duration_secs.clamp(5.0, 240.0),
        });
        if let Some(obj) = payload.as_object_mut() {
            if let Some(l) = lyrics {
                obj.insert("lyrics".to_owned(), serde_json::Value::String(l.to_owned()));
            }
            if let Some(b) = bpm {
                obj.insert("bpm".to_owned(), serde_json::json!(b));
            }
        }
        let url = format!("{}/v1/music/generations", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("music request failed: {e}")))?;
        let status = resp.status();
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("music response JSON error: {e}")))?;
        if !status.is_success() {
            return Err(KidsPipelineError::Api(format!(
                "music returned {status}: {body}"
            )));
        }
        let job_id = body
            .get("id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| KidsPipelineError::Api("missing music job id".to_owned()))?;
        let bytes = self.poll_job_and_download_bytes(job_id).await?;
        decode_wav_bytes_48k_stereo(&bytes)
    }

    /// Runs `cohere-asr` forced alignment (`align_text`) to produce 10 ms word-level karaoke
    /// timings for `audio`.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Api`] or [`KidsPipelineError::Audio`] on failure.
    pub async fn align_words(
        &self,
        audio: &StereoAudio,
        transcript: &str,
    ) -> Result<Vec<WordTiming>> {
        let tmp_dir = std::env::temp_dir();
        let tmp_wav = tmp_dir.join(format!("tensa_kids_align_{}.wav", std::process::id()));
        write_wav_16bit(&tmp_wav, audio)?;
        let wav_bytes = tokio::fs::read(&tmp_wav).await?;
        let _ = tokio::fs::remove_file(&tmp_wav).await;

        let form = reqwest::multipart::Form::new()
            .part(
                "file",
                reqwest::multipart::Part::bytes(wav_bytes)
                    .file_name("audio.wav")
                    .mime_str("audio/wav")
                    .map_err(|e| KidsPipelineError::Api(e.to_string()))?,
            )
            .text("align_text", transcript.to_owned())
            .text("response_format", "verbose_json");

        let url = format!("{}/v1/audio/transcriptions", self.base_url);
        let resp = self
            .http
            .post(&url)
            .multipart(form)
            .send()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("ASR align request failed: {e}")))?;
        let status = resp.status();
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("ASR align JSON error: {e}")))?;
        if !status.is_success() {
            return Err(KidsPipelineError::Api(format!(
                "ASR returned {status}: {body}"
            )));
        }

        let mut words = Vec::new();
        if let Some(arr) = body.get("words").and_then(serde_json::Value::as_array) {
            for w in arr {
                if let (Some(word), Some(start), Some(end)) = (
                    w.get("word").and_then(serde_json::Value::as_str),
                    w.get("start").and_then(serde_json::Value::as_f64),
                    w.get("end").and_then(serde_json::Value::as_f64),
                ) {
                    #[allow(clippy::cast_possible_truncation)]
                    words.push(WordTiming {
                        word: word.to_owned(),
                        start_secs: start as f32,
                        end_secs: end as f32,
                    });
                }
            }
        }
        Ok(words)
    }

    /// Generates an LTX-2.5 clip (T2V, I2V, or seamless first==last loop) via
    /// `/v1/videos/generations`.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Api`] or [`KidsPipelineError::Io`] on failure.
    pub async fn generate_ltx_clip(
        &self,
        prompt: &str,
        first_frame_png: Option<&[u8]>,
        loop_image: bool,
        num_frames: usize,
        fps: f32,
        output_mp4: &Path,
    ) -> Result<()> {
        let mut payload = serde_json::json!({
            "prompt": prompt,
            "quality": "balanced",
            "numFrames": num_frames,
            "frameRate": fps,
            "enableAudio": false,
        });
        if let (Some(obj), Some(img_bytes)) = (payload.as_object_mut(), first_frame_png) {
            let b64 = base64::engine::general_purpose::STANDARD.encode(img_bytes);
            obj.insert("image".to_owned(), serde_json::Value::String(b64));
            if loop_image {
                obj.insert("loopImage".to_owned(), serde_json::Value::Bool(true));
            }
        }

        let url = format!("{}/v1/videos/generations", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("video request failed: {e}")))?;
        let status = resp.status();
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("video response JSON error: {e}")))?;
        if !status.is_success() {
            return Err(KidsPipelineError::Api(format!(
                "video returned {status}: {body}"
            )));
        }
        let job_id = body
            .get("id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| KidsPipelineError::Api("missing video job id".to_owned()))?;
        let bytes = self.poll_job_and_download_bytes(job_id).await?;
        tokio::fs::write(output_mp4, &bytes).await?;
        Ok(())
    }

    /// Generates a 2D storybook keyframe PNG via `POST /v1/images/generations` (FLUX.1-schnell +
    /// optional runtime LoRA adapters).
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Api`] or [`KidsPipelineError::Io`] on failure.
    pub async fn generate_image(
        &self,
        prompt: &str,
        width: usize,
        height: usize,
        seed: u64,
        loras: &[(PathBuf, f32)],
        output_png: &Path,
    ) -> Result<()> {
        let lora_json: Vec<serde_json::Value> = loras
            .iter()
            .map(|(p, s)| serde_json::json!({ "path": p, "scale": s }))
            .collect();
        let payload = serde_json::json!({
            "prompt": prompt,
            "size": format!("{width}x{height}"),
            "steps": 4,
            "seed": seed,
            "loras": lora_json,
            "responseFormat": "b64_json",
        });
        let url = format!("{}/v1/images/generations", self.base_url);
        let resp = self
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("image request failed: {e}")))?;
        let status = resp.status();
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| KidsPipelineError::Api(format!("image response JSON error: {e}")))?;
        if !status.is_success() {
            return Err(KidsPipelineError::Api(format!(
                "image returned {status}: {body}"
            )));
        }
        let b64 = body
            .pointer("/data/0/b64_json")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| KidsPipelineError::Api("missing data[0].b64_json".to_owned()))?;
        let png = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| KidsPipelineError::Api(format!("invalid base64 PNG: {e}")))?;
        tokio::fs::write(output_png, &png).await?;
        Ok(())
    }

    async fn poll_job_and_download_bytes(&self, job_id: &str) -> Result<Vec<u8>> {
        let job_url = format!("{}/v1/jobs/{job_id}", self.base_url);
        loop {
            let resp = self
                .http
                .get(&job_url)
                .send()
                .await
                .map_err(|e| KidsPipelineError::Api(format!("job poll failed: {e}")))?;
            let body: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| KidsPipelineError::Api(format!("job JSON parse failed: {e}")))?;
            let state = body
                .get("state")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown");
            match state {
                "completed" | "succeeded" => {
                    let artifact_id = body
                        .get("artifactId")
                        .or_else(|| body.get("artifact_id"))
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            KidsPipelineError::Api(format!("job {job_id} missing artifactId"))
                        })?;
                    let art_url = format!("{}/v1/artifacts/{artifact_id}", self.base_url);
                    let art_resp = self.http.get(&art_url).send().await.map_err(|e| {
                        KidsPipelineError::Api(format!("artifact download failed: {e}"))
                    })?;
                    let bytes = art_resp.bytes().await.map_err(|e| {
                        KidsPipelineError::Api(format!("artifact body read failed: {e}"))
                    })?;
                    return Ok(bytes.to_vec());
                }
                "failed" | "cancelled" => {
                    let err = body
                        .get("error")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("job failed");
                    return Err(KidsPipelineError::Api(format!("job {job_id}: {err}")));
                }
                _ => tokio::time::sleep(Duration::from_millis(500)).await,
            }
        }
    }

    /// Runs the full Stage-Batch episode render against `tensa serve`:
    /// 1. Stage 1 (Audio): Synthesizes all narration/dialogue lines (`voxcpm`/`index-tts`) +
    ///    generates BGM/song (`ace-music`) + runs 10 ms forced alignment (`cohere-asr`).
    /// 2. Stage 2 (Assembly): Mixes 48 kHz stereo audio with ducking, renders 2.5D Ken Burns +
    ///    karaoke/storybook subtitles + crossfades, exports `.srt`, and muxes final MP4.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError`] if validation, API calls, or muxing fail.
    pub async fn render_episode(
        &self,
        storyboard: &EpisodeStoryboard,
        opts: &RenderOptions,
        mix_cfg: &MixConfig,
        output_mp4: &Path,
    ) -> Result<RenderSummary> {
        storyboard.validate_all()?;

        let mut voice_clips: Vec<(StereoAudio, u32)> = Vec::new();
        let mut cue_texts: Vec<String> = Vec::new();
        let mut scene_voice_durations = vec![0.0_f32; storyboard.scenes.len()];

        for (s_idx, scene) in storyboard.scenes.iter().enumerate() {
            if let Some(ref narr) = scene.narration
                && !narr.trim().is_empty()
            {
                let narrator = storyboard.characters.first();
                let clip = self.synthesize_speech(narr, narrator, None).await?;
                scene_voice_durations[s_idx] += clip.duration_secs() + 0.5;
                voice_clips.push((clip, 500));
                cue_texts.push(narr.trim().to_owned());
            }
            for dlg in &scene.dialogues {
                let ch = storyboard
                    .characters
                    .iter()
                    .find(|c| c.name.eq_ignore_ascii_case(&dlg.speaker));
                let clip = self
                    .synthesize_speech(&dlg.text, ch, dlg.emotion.as_deref())
                    .await?;
                scene_voice_durations[s_idx] +=
                    clip.duration_secs() + (dlg.pause_after_ms as f32 / 1000.0);
                voice_clips.push((clip, dlg.pause_after_ms));
                cue_texts.push(dlg.text.trim().to_owned());
            }
        }

        let (voice_track, spans) = concat_clips_with_pauses(&voice_clips, TARGET_SAMPLE_RATE);
        let planned_secs: f32 = storyboard
            .scenes
            .iter()
            .enumerate()
            .map(|(i, s)| s.duration_secs.max(scene_voice_durations[i]))
            .sum();

        let bgm = self
            .generate_music(
                &storyboard.music_prompt,
                storyboard.lyrics.as_deref(),
                planned_secs.min(180.0),
                storyboard.bpm,
            )
            .await?;

        let mut cues = Vec::with_capacity(cue_texts.len());
        for (i, text) in cue_texts.iter().enumerate() {
            let (start_secs, end_secs) = spans[i];
            let words = self
                .align_words(&voice_clips[i].0, text)
                .await
                .unwrap_or_default()
                .into_iter()
                .map(|mut w| {
                    w.start_secs += start_secs;
                    w.end_secs += start_secs;
                    w
                })
                .collect();
            cues.push(SubtitleCue {
                text: text.clone(),
                start_secs,
                end_secs,
                words,
            });
        }

        render_episode_offline(
            storyboard,
            &voice_track,
            Some(&bgm),
            &cues,
            opts,
            mix_cfg,
            output_mp4,
        )
    }
}

/// Pure-Rust offline episode assembler (no network or GPU required):
/// mixes `voice` + optional `bgm` with ducking and loudness normalization, renders 2.5D Ken Burns
/// scenes with crossfade transitions and optional karaoke/storybook subtitle burn-in, exports
/// `.srt` and mastered `.wav`, and muxes the final MP4.
///
/// # Errors
/// Returns [`KidsPipelineError`] on validation, image loading, audio writing, or muxing failure.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn render_episode_offline(
    storyboard: &EpisodeStoryboard,
    voice: &StereoAudio,
    bgm: Option<&StereoAudio>,
    cues: &[SubtitleCue],
    opts: &RenderOptions,
    mix_cfg: &MixConfig,
    output_mp4: &Path,
) -> Result<RenderSummary> {
    storyboard.validate_all()?;
    if opts.width == 0
        || opts.height == 0
        || !opts.width.is_multiple_of(2)
        || !opts.height.is_multiple_of(2)
    {
        return Err(KidsPipelineError::Validation(
            "render width and height must be positive even integers".to_owned(),
        ));
    }
    if !(1.0..=60.0).contains(&opts.fps) {
        return Err(KidsPipelineError::Validation(
            "fps must be within 1.0..=60.0".to_owned(),
        ));
    }

    if let Some(parent) = output_mp4.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let total_duration = storyboard
        .total_duration_secs()
        .max(voice.duration_secs())
        .max(1.0);
    let mastered = mix_with_ducking(voice, bgm, total_duration, mix_cfg);

    let audio_wav_path = output_mp4.with_extension("wav");
    write_wav_16bit(&audio_wav_path, &mastered)?;

    let srt_path = output_mp4.with_extension("srt");
    write_srt(cues, &srt_path)?;

    // Load or synthesize per-scene base keyframe images.
    let mut scene_images = Vec::with_capacity(storyboard.scenes.len());
    for (idx, scene) in storyboard.scenes.iter().enumerate() {
        let img = if let Some(ref rel) = scene.keyframe_path {
            let full = if rel.is_absolute() {
                rel.clone()
            } else if let Some(ref dir) = opts.assets_dir {
                dir.join(rel)
            } else {
                rel.clone()
            };
            RgbFrame::load_from_path(&full)?
        } else {
            RgbFrame::storybook_gradient(opts.width, opts.height, idx)
        };
        scene_images.push(img);
    }

    let mut muxer = StreamingMp4Writer::start(
        output_mp4,
        opts.width,
        opts.height,
        opts.fps,
        Some(&mastered),
    )?;

    let xfade_len = (opts.crossfade_secs.max(0.0) * opts.fps).round() as usize;
    let mut total_frames = 0usize;
    let mut prev_tail: Option<RgbFrame> = None;

    for (s_idx, scene) in storyboard.scenes.iter().enumerate() {
        let n_frames = ((scene.duration_secs * opts.fps).round() as usize).max(1);
        for f in 0..n_frames {
            let progress = if n_frames <= 1 {
                0.0
            } else {
                f as f32 / (n_frames - 1) as f32
            };
            let mut frame = render_ken_burns_frame(
                &scene_images[s_idx],
                opts.width,
                opts.height,
                progress,
                scene.motion,
            );

            if f < xfade_len
                && let Some(ref prev) = prev_tail
            {
                let alpha = (f + 1) as f32 / (xfade_len + 1) as f32;
                frame = crossfade_frames(prev, &frame, alpha);
            }

            let time_secs = total_frames as f32 / opts.fps;
            if opts.burn_subtitles {
                for cue in cues {
                    if time_secs >= cue.start_secs && time_secs <= cue.end_secs {
                        burn_subtitle_bar(&mut frame, cue, time_secs);
                        break;
                    }
                }
            }

            muxer.write_frame(&frame)?;
            if f + 1 == n_frames {
                prev_tail = Some(frame);
            }
            total_frames += 1;
        }
    }

    muxer.finish()?;

    Ok(RenderSummary {
        mp4_path: output_mp4.to_path_buf(),
        srt_path,
        audio_wav_path,
        duration_secs: total_frames as f32 / opts.fps,
        total_frames,
        num_scenes: storyboard.scenes.len(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::schema::{KenBurnsMotion, SceneRenderMode, SceneSpec};

    #[test]
    fn offline_render_produces_valid_mp4_wav_and_srt() {
        // Skip MP4 assertion only if ffmpeg is not installed in the test environment.
        let has_ffmpeg = std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_ok_and(|o| o.status.success());
        if !has_ffmpeg {
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let mp4 = dir.path().join("bedtime_test.mp4");
        let storyboard = EpisodeStoryboard {
            title: "Starry Bear".to_owned(),
            category: ContentCategory::BedtimeStory,
            language: "en".to_owned(),
            target_age: "2-5".to_owned(),
            music_prompt: "soft lullaby".to_owned(),
            lyrics: None,
            bpm: Some(64),
            characters: vec![],
            scenes: vec![
                SceneSpec {
                    scene_id: "s1".to_owned(),
                    title: "Moon".to_owned(),
                    visual_prompt: "cozy moon".to_owned(),
                    duration_secs: 1.0,
                    motion: KenBurnsMotion::ZoomIn,
                    render_mode: SceneRenderMode::KenBurns,
                    keyframe_path: None,
                    narration: Some("Goodnight moon.".to_owned()),
                    dialogues: vec![],
                },
                SceneSpec {
                    scene_id: "s2".to_owned(),
                    title: "Stars".to_owned(),
                    visual_prompt: "twinkling stars".to_owned(),
                    duration_secs: 1.0,
                    motion: KenBurnsMotion::PanRight,
                    render_mode: SceneRenderMode::KenBurns,
                    keyframe_path: None,
                    narration: Some("Sweet dreams.".to_owned()),
                    dialogues: vec![],
                },
            ],
        };

        let voice = StereoAudio::silence(2.0, TARGET_SAMPLE_RATE);
        let cues = vec![SubtitleCue {
            text: "GOODNIGHT MOON".to_owned(),
            start_secs: 0.0,
            end_secs: 1.0,
            words: vec![WordTiming {
                word: "GOODNIGHT".to_owned(),
                start_secs: 0.0,
                end_secs: 0.5,
            }],
        }];
        let opts = RenderOptions {
            width: 320,
            height: 180,
            fps: 12.0,
            crossfade_secs: 0.25,
            burn_subtitles: true,
            assets_dir: None,
        };
        let summary = render_episode_offline(
            &storyboard,
            &voice,
            None,
            &cues,
            &opts,
            &MixConfig::default(),
            &mp4,
        )
        .unwrap();

        assert_eq!(summary.total_frames, 24);
        assert_eq!(summary.num_scenes, 2);
        assert!(summary.mp4_path.exists());
        assert!(summary.srt_path.exists());
        assert!(summary.audio_wav_path.exists());
        assert!(std::fs::metadata(&summary.mp4_path).unwrap().len() > 1024);
    }
}
