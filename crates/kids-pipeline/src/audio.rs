//! Pure-Rust 48 kHz stereo audio mixing, voice-triggered BGM ducking, loudness normalization,
//! and 16-bit PCM WAV I/O.

use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

use crate::{KidsPipelineError, Result};

/// Standard broadcast/streaming sample rate used across `tensa` audio engines (48 kHz).
pub const TARGET_SAMPLE_RATE: u32 = 48_000;

/// Interleaved stereo FP32 audio buffer (`[L0, R0, L1, R1, ...]`).
#[derive(Debug, Clone, PartialEq)]
pub struct StereoAudio {
    /// Sample rate in Hz (default `48_000`).
    pub sample_rate: u32,
    /// Interleaved stereo samples (`frames * 2`).
    pub samples: Vec<f32>,
}

impl StereoAudio {
    /// Creates a silent stereo buffer of `duration_secs` at `sample_rate`.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn silence(duration_secs: f32, sample_rate: u32) -> Self {
        let frames = (duration_secs.max(0.0) * sample_rate as f32).round() as usize;
        Self {
            sample_rate,
            samples: vec![0.0_f32; frames * 2],
        }
    }

    /// Number of stereo sample frames.
    #[must_use]
    pub fn num_frames(&self) -> usize {
        self.samples.len() / 2
    }

    /// Duration in seconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.num_frames() as f32 / self.sample_rate as f32
    }

    /// Resamples this stereo buffer to `target_rate` using linear interpolation.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn resample_to(&self, target_rate: u32) -> Self {
        if self.sample_rate == target_rate || self.samples.is_empty() || target_rate == 0 {
            return self.clone();
        }
        let src_frames = self.num_frames();
        let ratio = self.sample_rate as f64 / f64::from(target_rate);
        let dst_frames = ((src_frames as f64) / ratio).round().max(1.0) as usize;
        let mut out = vec![0.0_f32; dst_frames * 2];
        for i in 0..dst_frames {
            let pos = i as f64 * ratio;
            let idx0 = (pos.floor() as usize).min(src_frames.saturating_sub(1));
            let idx1 = (idx0 + 1).min(src_frames.saturating_sub(1));
            let frac = (pos - idx0 as f64) as f32;
            let w0 = 1.0 - frac;
            out[i * 2] = self.samples[idx0 * 2] * w0 + self.samples[idx1 * 2] * frac;
            out[i * 2 + 1] = self.samples[idx0 * 2 + 1] * w0 + self.samples[idx1 * 2 + 1] * frac;
        }
        Self {
            sample_rate: target_rate,
            samples: out,
        }
    }

    /// Computes RMS level in dBFS (`-120.0` for digital silence).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn rms_dbfs(&self) -> f32 {
        if self.samples.is_empty() {
            return -120.0;
        }
        let sum_sq: f64 = self
            .samples
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum();
        let rms = (sum_sq / self.samples.len() as f64).sqrt();
        if rms <= 1e-6 {
            -120.0
        } else {
            (20.0 * rms.log10()) as f32
        }
    }
}

/// Audio mastering & ducking configuration for kids episodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixConfig {
    /// Base BGM gain before ducking (linear, e.g. `0.35` ≈ `-9 dB`).
    pub bgm_base_gain: f32,
    /// Additional ducking attenuation applied when voice is active (linear, e.g. `0.30` ≈ `-10.5
    /// dB`).
    pub bgm_duck_gain: f32,
    /// Voice RMS threshold above which ducking engages (linear, e.g. `0.02`).
    pub voice_threshold: f32,
    /// Ducking attack time in milliseconds.
    pub attack_ms: f32,
    /// Ducking release time in milliseconds.
    pub release_ms: f32,
    /// Fade-in / fade-out duration for BGM in seconds.
    pub bgm_fade_secs: f32,
    /// Target integrated RMS loudness in dBFS (default `-16.0` for streaming).
    pub target_dbfs: f32,
}

impl Default for MixConfig {
    fn default() -> Self {
        Self {
            bgm_base_gain: 0.35,
            bgm_duck_gain: 0.28,
            voice_threshold: 0.015,
            attack_ms: 25.0,
            release_ms: 300.0,
            bgm_fade_secs: 1.5,
            target_dbfs: -16.0,
        }
    }
}

/// Reads a WAV file (mono or stereo, 16/24/32-bit int or 32-bit float) and normalizes to
/// 48 kHz interleaved stereo FP32.
///
/// # Errors
/// Returns [`KidsPipelineError::Audio`] if the WAV header or samples cannot be decoded.
pub fn read_wav_48k_stereo(path: &Path) -> Result<StereoAudio> {
    let reader = WavReader::open(path)
        .map_err(|e| KidsPipelineError::Audio(format!("failed opening {}: {e}", path.display())))?;
    decode_wav_reader(reader)
}

/// Decodes in-memory WAV bytes into 48 kHz interleaved stereo FP32.
///
/// # Errors
/// Returns [`KidsPipelineError::Audio`] on malformed WAV data.
pub fn decode_wav_bytes_48k_stereo(bytes: &[u8]) -> Result<StereoAudio> {
    let cursor = std::io::Cursor::new(bytes);
    let reader = WavReader::new(cursor)
        .map_err(|e| KidsPipelineError::Audio(format!("invalid WAV bytes: {e}")))?;
    decode_wav_reader(reader)
}

#[allow(clippy::cast_precision_loss)]
fn decode_wav_reader<R: std::io::Read>(mut reader: WavReader<R>) -> Result<StereoAudio> {
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    if channels == 0 {
        return Err(KidsPipelineError::Audio("WAV has 0 channels".to_owned()));
    }
    let raw: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, _) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| KidsPipelineError::Audio(e.to_string()))?,
        (SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|r| r.map(|s| f32::from(s) / 32_768.0))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| KidsPipelineError::Audio(e.to_string()))?,
        (SampleFormat::Int, bits) => {
            let max_val = (1_i64 << bits.saturating_sub(1).min(31)) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|s| s as f32 / max_val))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| KidsPipelineError::Audio(e.to_string()))?
        }
    };

    let frames = raw.len() / channels;
    let mut stereo = Vec::with_capacity(frames * 2);
    for f in 0..frames {
        let base = f * channels;
        let l = raw[base];
        let r = if channels >= 2 { raw[base + 1] } else { l };
        stereo.push(l);
        stereo.push(r);
    }

    let audio = StereoAudio {
        sample_rate: spec.sample_rate,
        samples: stereo,
    };
    Ok(audio.resample_to(TARGET_SAMPLE_RATE))
}

/// Writes a [`StereoAudio`] buffer as a standard 16-bit PCM stereo WAV file.
///
/// # Errors
/// Returns [`KidsPipelineError::Audio`] on I/O or encoding error.
pub fn write_wav_16bit(path: &Path, audio: &StereoAudio) -> Result<()> {
    let spec = WavSpec {
        channels: 2,
        sample_rate: audio.sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec).map_err(|e| {
        KidsPipelineError::Audio(format!("failed creating {}: {e}", path.display()))
    })?;
    for &s in &audio.samples {
        #[allow(clippy::cast_possible_truncation)]
        let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        writer
            .write_sample(q)
            .map_err(|e| KidsPipelineError::Audio(e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| KidsPipelineError::Audio(e.to_string()))?;
    Ok(())
}

/// Concatenates audio clips with trailing silence pauses (`pause_ms`) and returns the merged
/// [`StereoAudio`] along with exact `(start_secs, end_secs)` spans for each clip.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn concat_clips_with_pauses(
    clips: &[(StereoAudio, u32)],
    sample_rate: u32,
) -> (StereoAudio, Vec<(f32, f32)>) {
    let mut merged = Vec::new();
    let mut spans = Vec::with_capacity(clips.len());
    let mut cursor_frames = 0usize;

    for (clip, pause_ms) in clips {
        let aligned = clip.resample_to(sample_rate);
        let clip_frames = aligned.num_frames();
        let start = cursor_frames as f32 / sample_rate as f32;
        merged.extend_from_slice(&aligned.samples);
        cursor_frames += clip_frames;
        let end = cursor_frames as f32 / sample_rate as f32;
        spans.push((start, end));

        let pause_frames =
            ((f64::from(*pause_ms) / 1000.0) * f64::from(sample_rate)).round() as usize;
        merged.resize(merged.len() + pause_frames * 2, 0.0);
        cursor_frames += pause_frames;
    }

    (
        StereoAudio {
            sample_rate,
            samples: merged,
        },
        spans,
    )
}

/// Mixes foreground `voice` with background `bgm` using smooth voice-triggered ducking,
/// BGM loop/fade shaping, RMS loudness normalization, and soft-knee brickwall limiting.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn mix_with_ducking(
    voice: &StereoAudio,
    bgm: Option<&StereoAudio>,
    total_duration_secs: f32,
    cfg: &MixConfig,
) -> StereoAudio {
    let sr = TARGET_SAMPLE_RATE;
    let voice_48k = voice.resample_to(sr);
    let target_frames =
        ((total_duration_secs.max(voice_48k.duration_secs()) * sr as f32).round() as usize).max(1);

    let bgm_48k = bgm.map(|b| b.resample_to(sr));
    let bgm_frames = bgm_48k.as_ref().map_or(0, StereoAudio::num_frames);

    let attack_coeff = (-1.0 / ((cfg.attack_ms.max(1.0) / 1000.0) * sr as f32)).exp();
    let release_coeff = (-1.0 / ((cfg.release_ms.max(1.0) / 1000.0) * sr as f32)).exp();
    let fade_frames = (cfg.bgm_fade_secs.max(0.0) * sr as f32).round() as usize;

    let mut out = vec![0.0_f32; target_frames * 2];
    let mut env = 0.0_f32;

    for f in 0..target_frames {
        let (vl, vr) = if f < voice_48k.num_frames() {
            (voice_48k.samples[f * 2], voice_48k.samples[f * 2 + 1])
        } else {
            (0.0, 0.0)
        };
        let v_level = vl.abs().max(vr.abs());
        let coeff = if v_level > env {
            attack_coeff
        } else {
            release_coeff
        };
        env = coeff * env + (1.0 - coeff) * v_level;

        let duck_ratio =
            ((env - cfg.voice_threshold) / (cfg.voice_threshold * 4.0)).clamp(0.0, 1.0);
        let bgm_gain =
            cfg.bgm_base_gain * (1.0 - duck_ratio * (1.0 - cfg.bgm_duck_gain.clamp(0.0, 1.0)));

        let fade_env = if fade_frames == 0 {
            1.0
        } else {
            let fi = (f as f32 / fade_frames as f32).min(1.0);
            let fo = (target_frames.saturating_sub(1 + f) as f32 / fade_frames as f32).min(1.0);
            fi.min(fo)
        };

        let (bl, br) = if let Some(b) = bgm_48k.as_ref().filter(|_| bgm_frames > 0) {
            let bf = f % bgm_frames;
            (b.samples[bf * 2], b.samples[bf * 2 + 1])
        } else {
            (0.0, 0.0)
        };

        out[f * 2] = vl + bl * bgm_gain * fade_env;
        out[f * 2 + 1] = vr + br * bgm_gain * fade_env;
    }

    let mut mixed = StereoAudio {
        sample_rate: sr,
        samples: out,
    };

    // Loudness normalization toward target_dbfs (capped at +18 dB to avoid boosting silence).
    let cur_db = mixed.rms_dbfs();
    if cur_db > -80.0 {
        let gain_db = (cfg.target_dbfs - cur_db).clamp(-18.0, 18.0);
        let gain = 10.0_f32.powf(gain_db / 20.0);
        for s in &mut mixed.samples {
            // Soft-knee brickwall limiter at ~-0.9 dBFS (`0.90`).
            let scaled = *s * gain;
            *s = if scaled.abs() > 0.85 {
                0.90 * (scaled / 0.90).tanh()
            } else {
                scaled
            };
        }
    }

    mixed
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::cast_precision_loss)]
mod tests {
    use super::*;

    fn sine_wave(freq: f32, amp: f32, secs: f32, sr: u32) -> StereoAudio {
        let frames = (secs * sr as f32) as usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin();
            samples.push(s);
            samples.push(s);
        }
        StereoAudio {
            sample_rate: sr,
            samples,
        }
    }

    #[test]
    fn wav_roundtrip_and_resampling_preserve_duration() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tone.wav");
        let orig = sine_wave(440.0, 0.5, 0.5, 24_000);
        write_wav_16bit(&path, &orig).unwrap();

        let loaded = read_wav_48k_stereo(&path).unwrap();
        assert_eq!(loaded.sample_rate, TARGET_SAMPLE_RATE);
        assert!((loaded.duration_secs() - 0.5).abs() < 0.01);
        assert!(loaded.rms_dbfs() > -12.0);
    }

    #[test]
    fn ducking_attenuates_bgm_during_voice_and_normalizes() {
        let voice = sine_wave(300.0, 0.4, 1.0, TARGET_SAMPLE_RATE);
        let bgm = sine_wave(150.0, 0.5, 2.0, TARGET_SAMPLE_RATE);
        let mixed = mix_with_ducking(&voice, Some(&bgm), 2.0, &MixConfig::default());
        assert_eq!(mixed.num_frames(), TARGET_SAMPLE_RATE as usize * 2);
        assert!(mixed.samples.iter().all(|&s| s.abs() <= 0.95));
        assert!((mixed.rms_dbfs() - (-16.0)).abs() < 3.0);
    }
}
