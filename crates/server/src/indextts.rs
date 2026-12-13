//! On-demand IndexTTS-2.5 expressive TTS loader, director script execution (`[[emo=...]]`),
//! and `.itts_voice` profile management backed by [`tensa_runtime::ModelManager`]
//! (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{any::Any, path::PathBuf, sync::Arc, time::Instant};

use index_tts_rs_core::{
    CfmParams, DurationFactor, EmoAlpha, EngineConfig, IndexTtsEngine, Language, SampleRate,
    SamplingParams, SpeakerSource, SynthesisRequest, SynthesisText, Temperature, TopK, VoiceId,
    VoiceStore, config::EmotionVector, dsp::encode_wav_i16_bytes, models::CoreMetal,
    voice::default_voices_dir,
};
use index_tts_rs_director::{plan_utterances, prepend_silence};
use serde::Serialize;
use tensa_core::Backend;
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};

/// Resident IndexTTS-2.5 synthesis engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle explicitly stops the dedicated `index-tts-metal-worker` OS thread and
/// reclaims all Metal weight buffers and KV-cache state inside an Objective-C autorelease pool.
#[derive(Debug)]
pub struct LoadedIndexTts {
    engine: IndexTtsEngine,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedIndexTts {
    /// Starts IndexTTS-2.5 bound to the shared daemon [`tensa_metal::MetalContext`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if Metal sharing or model initialization fails.
    pub fn spawn_on(
        backend: Arc<tensa_metal::MetalContext>,
        model_id: String,
        model_dir: PathBuf,
        voices_dir: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        CoreMetal::init_shared_context(Arc::clone(&backend)).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to bind shared MetalContext for IndexTTS: {err}"),
            }
        })?;
        let before = backend.current_allocated_bytes() as u64;
        let cfg = EngineConfig::builder()
            .model_dir(Some(model_dir))
            .voices_dir(voices_dir)
            .build();
        let engine = IndexTtsEngine::start(cfg).map_err(|err| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason: err.to_string(),
        })?;
        let after = backend.current_allocated_bytes() as u64;
        let delta = after.saturating_sub(before);
        let memory_bytes = delta.max(estimated_floor_bytes);
        Ok(Self {
            engine,
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Tts],
        })
    }

    /// Clones the thread-safe [`IndexTtsEngine`] handle.
    #[must_use]
    pub fn engine(&self) -> IndexTtsEngine {
        self.engine.clone()
    }

    /// Registered model identifier.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}

impl Drop for LoadedIndexTts {
    fn drop(&mut self) {
        let _ = self.engine.stop();
        tracing::info!(
            model_id = %self.model_id,
            "IndexTTS-2.5 worker stopped and reclaimed Metal GPU memory"
        );
    }
}

impl LoadedModel for LoadedIndexTts {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for IndexTTS-2.5 sharing a single [`tensa_metal::MetalContext`].
#[derive(Debug)]
pub struct IndexTtsLoader {
    backend: Arc<tensa_metal::MetalContext>,
    model_dir: PathBuf,
    voices_dir: Option<PathBuf>,
}

impl IndexTtsLoader {
    /// Creates a new on-demand IndexTTS-2.5 loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa_metal::MetalContext>,
        model_dir: PathBuf,
        voices_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            voices_dir,
        }
    }
}

impl ModelLoader for IndexTtsLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedIndexTts::spawn_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.voices_dir.clone(),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Normalized synthesis parameters forwarded from `/v1/audio/speech` to IndexTTS-2.5.
#[derive(Debug)]
pub struct IndexTtsSynthParams<'a> {
    /// Text or `[[emo=...]]` director script to synthesize.
    pub text: &'a str,
    /// Optional `.itts_voice` profile identifier.
    pub voice: Option<&'a str>,
    /// Optional raw reference WAV bytes for zero-shot cloning.
    pub ref_wav: Option<&'a [u8]>,
    /// Optional raw emotion reference WAV bytes.
    pub emo_wav: Option<&'a [u8]>,
    /// Optional 8-class emotion vector `[happy, angry, sad, afraid, disgusted, melancholic,
    /// surprised, calm]`.
    pub emo_vector: Option<[f32; 8]>,
    /// Optional emotion blending alpha (`0.0..=2.0`, default `1.0`).
    pub emo_alpha: Option<f32>,
    /// Speaking rate multiplier (`0.5..=2.0`, default `1.0`).
    pub speed: f32,
    /// Optional GPT sampling temperature (`0.05..=2.0`).
    pub temperature: Option<f32>,
    /// Optional GPT top-k (`0..=8194`, default `3`).
    pub top_k: Option<u32>,
    /// Optional language tag (`"zh"` or `"en"`).
    pub language: Option<&'a str>,
    /// Output format (`"wav"` or `"pcm"`).
    pub format: &'a str,
}

/// Result of one IndexTTS-2.5 synthesis call ready for HTTP response emission.
#[derive(Debug)]
pub struct IndexTtsSynthOutcome {
    /// MIME content type (`"audio/wav"` or `"audio/pcm"`).
    pub content_type: &'static str,
    /// Encoded audio payload bytes.
    pub payload: Vec<u8>,
    /// File extension (`"wav"` or `"pcm"`).
    pub ext: &'static str,
    /// Output PCM sample rate in Hz.
    pub sample_rate: u32,
    /// Generated audio duration in milliseconds.
    pub duration_ms: u64,
    /// Synthesis wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
}

/// Serializable `.itts_voice` summary exposed by `GET /v1/audio/voices`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexTtsVoiceDto {
    /// Voice identifier (without `.itts_voice` suffix).
    pub id: String,
    /// Human-readable file path on disk.
    pub path: String,
    /// File size in bytes.
    pub size_bytes: u64,
}

/// Lists all saved `.itts_voice` profiles in the default IndexTTS voice directory.
pub async fn list_indextts_voices() -> Vec<IndexTtsVoiceDto> {
    let dir = default_voices_dir();
    let Ok(store) = VoiceStore::new(dir) else {
        return Vec::new();
    };
    let Ok(entries) = store.list() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let size_bytes = tokio::fs::metadata(&entry.path)
            .await
            .map_or(0, |m| m.len());
        out.push(IndexTtsVoiceDto {
            id: entry.voice_id.as_str().to_owned(),
            path: entry.path.display().to_string(),
            size_bytes,
        });
    }
    out
}

/// Runs expressive synthesis on `engine`, supporting `.itts_voice` profiles, inline reference WAV
/// cloning, 8-class emotion vectors, and `[[emo=...]]`/`[[pause=...]]`/`[[speed=...]]` director
/// scripts.
///
/// # Errors
/// Returns a human-readable validation or synthesis error string.
pub async fn synthesize_indextts(
    engine: &IndexTtsEngine,
    params: IndexTtsSynthParams<'_>,
) -> Result<IndexTtsSynthOutcome, String> {
    let started = Instant::now();
    let _temp_ref_guard: Option<tempfile::NamedTempFile>;
    let _temp_emo_guard: Option<tempfile::NamedTempFile>;

    let speaker = if let Some(wav_bytes) = params.ref_wav {
        let mut tmp = tempfile::Builder::new()
            .prefix("tensa-itts-ref-")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| format!("failed to create temp ref wav: {e}"))?;
        std::io::Write::write_all(&mut tmp, wav_bytes)
            .map_err(|e| format!("failed to write temp ref wav: {e}"))?;
        let path = tmp.path().to_path_buf();
        _temp_ref_guard = Some(tmp);
        SpeakerSource::ReferenceAudio(path)
    } else if let Some(voice_name) = params.voice.map(str::trim).filter(|s| !s.is_empty()) {
        _temp_ref_guard = None;
        let vid = VoiceId::new(voice_name).map_err(|e| format!("invalid IndexTTS voice: {e}"))?;
        SpeakerSource::VoiceId(vid)
    } else {
        _temp_ref_guard = None;
        let voices = engine
            .voice_store()
            .list()
            .map_err(|e| format!("failed to list IndexTTS voices: {e}"))?;
        let first = voices.into_iter().next().ok_or_else(|| {
            "IndexTTS-2.5 requires a saved `.itts_voice` profile (`voice`) or `ref_audio_base64` \
             reference WAV"
                .to_owned()
        })?;
        let vid = VoiceId::new(first.voice_id)
            .map_err(|e| format!("invalid default IndexTTS voice: {e}"))?;
        SpeakerSource::VoiceId(vid)
    };

    let emo_audio_path = if let Some(wav_bytes) = params.emo_wav {
        let mut tmp = tempfile::Builder::new()
            .prefix("tensa-itts-emo-")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| format!("failed to create temp emo wav: {e}"))?;
        std::io::Write::write_all(&mut tmp, wav_bytes)
            .map_err(|e| format!("failed to write temp emo wav: {e}"))?;
        let path = tmp.path().to_path_buf();
        _temp_emo_guard = Some(tmp);
        Some(path)
    } else {
        _temp_emo_guard = None;
        None
    };

    let language = match params
        .language
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("en" | "english") => Language::En,
        Some("zh" | "chinese" | "zh-cn") => Language::Zh,
        _ => infer_language(params.text),
    };

    let duration_factor = DurationFactor::new(params.speed.recip())
        .map_err(|e| format!("invalid speed for IndexTTS: {e}"))?;
    let cfm = CfmParams::builder()
        .duration_factor(duration_factor)
        .build();

    let mut sampling = SamplingParams::default();
    if let Some(t) = params.temperature {
        sampling.temperature = Temperature::new(t).map_err(|e| e.to_string())?;
    }
    if let Some(k) = params.top_k {
        sampling.top_k = TopK::new(k).map_err(|e| e.to_string())?;
    }

    let emo_vector = match params.emo_vector {
        Some(arr) => Some(EmotionVector::new(arr).map_err(|e| e.to_string())?),
        None => None,
    };
    let emo_alpha = match params.emo_alpha {
        Some(a) => EmoAlpha::new(a).map_err(|e| e.to_string())?,
        None => EmoAlpha::default(),
    };

    let synth_text = SynthesisText::new(params.text).map_err(|e| e.to_string())?;
    let base_req = SynthesisRequest::builder()
        .text(synth_text)
        .speaker(speaker)
        .language(language)
        .sampling(sampling)
        .cfm(cfm)
        .emo_audio_path(emo_audio_path)
        .emo_alpha(emo_alpha)
        .emo_vector(emo_vector)
        .sample_rate(SampleRate::Native)
        .build();

    let sample_rate = base_req.sample_rate.hz();
    let mut pcm_i16: Vec<i16> = Vec::new();

    if params.text.contains("[[") {
        let plan =
            plan_utterances(&base_req, 500).map_err(|e| format!("invalid director script: {e}"))?;
        for part in plan.utterances {
            let mut res = engine
                .synthesize(part.request)
                .await
                .map_err(|e| e.to_string())?;
            prepend_silence(&mut res.pcm_i16, sample_rate, part.pause_before_ms)
                .map_err(|e| format!("failed to insert director silence: {e}"))?;
            pcm_i16.extend_from_slice(&res.pcm_i16);
        }
    } else {
        let res = engine
            .synthesize(base_req)
            .await
            .map_err(|e| e.to_string())?;
        pcm_i16 = res.pcm_i16;
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let duration_ms = ((pcm_i16.len() as f64 / f64::from(sample_rate)) * 1000.0).round() as u64;
    let elapsed_ms = started.elapsed().as_millis() as u64;

    if params.format == "pcm" {
        let mut payload = Vec::with_capacity(pcm_i16.len().saturating_mul(2));
        for sample in pcm_i16 {
            payload.extend_from_slice(&sample.to_le_bytes());
        }
        Ok(IndexTtsSynthOutcome {
            content_type: "audio/pcm",
            payload,
            ext: "pcm",
            sample_rate,
            duration_ms,
            elapsed_ms,
        })
    } else {
        let payload = encode_wav_i16_bytes(&pcm_i16, sample_rate)
            .map_err(|e| format!("failed to encode IndexTTS WAV: {e}"))?;
        Ok(IndexTtsSynthOutcome {
            content_type: "audio/wav",
            payload,
            ext: "wav",
            sample_rate,
            duration_ms,
            elapsed_ms,
        })
    }
}

fn infer_language(text: &str) -> Language {
    let has_cjk = text
        .chars()
        .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c));
    if has_cjk { Language::Zh } else { Language::En }
}
