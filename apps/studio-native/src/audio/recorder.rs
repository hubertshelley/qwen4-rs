//! The microphone, through `cpal`: a recording runs on a thread of its own
//! (the input stream stays with it, as `CoreAudio` wants), its level is read
//! from any thread while it runs, and stopping it gives the samples, as a
//! WAV for the transcriber. The default input device at its default format;
//! nothing here is tuned, as a transcription need not be.

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use cpal::{
    FromSample, Sample, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

/// What a recording gathered: interleaved samples at the device's rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Recording {
    /// The samples, interleaved by channel, in -1..1.
    pub samples: Vec<f32>,
    /// The device's sample rate.
    pub sample_rate: u32,
    /// How many channels the device gave.
    pub channels: u16,
}

impl Recording {
    /// How long the recording is.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // a sample count as a float of seconds
    pub fn duration(&self) -> Duration {
        let frames = f64::from(self.channels.max(1));
        // A rate of 0 (a file that says so) would divide by nothing.
        Duration::from_secs_f64(
            self.samples.len() as f64 / frames / f64::from(self.sample_rate.max(1)),
        )
    }

    /// The samples mixed down to one channel.
    #[must_use]
    pub fn mono(&self) -> Vec<f32> {
        let channels = self.channels.max(1);
        self.samples
            .chunks_exact(usize::from(channels))
            .map(|frame| frame.iter().sum::<f32>() / f32::from(channels))
            .collect()
    }

    /// The recording as 16-bit PCM WAV, mono at the device's rate: the
    /// 44-byte header a WAV starts with, then the samples. Written by hand,
    /// as the server's transcriber takes exactly this and nothing else is
    /// needed of the format.
    #[must_use]
    pub fn wav(&self) -> Vec<u8> {
        let mono = self.mono();
        let data_len = u32::try_from(mono.len() * 2).unwrap_or(u32::MAX);
        let mut wav = Vec::with_capacity(44 + mono.len() * 2);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&self.sample_rate.to_le_bytes());
        wav.extend_from_slice(&(self.sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.extend(mono.iter().flat_map(|sample| {
            let scaled = sample.clamp(-1.0, 1.0) * f32::from(i16::MAX);
            #[allow(clippy::cast_possible_truncation)]
            // a rounded sample in -1..1 scaled to i16 fits
            {
                (scaled.round() as i16).to_le_bytes()
            }
        }));
        wav
    }

    /// The loudness of `windows` equal parts of the recording, 0..1 each, for
    /// a waveform.
    #[must_use]
    pub fn levels(&self, windows: usize) -> Vec<f32> {
        let mono = self.mono();
        if mono.is_empty() || windows == 0 {
            return vec![0.0; windows];
        }
        let size = (mono.len() / windows).max(1);
        mono.chunks(size).take(windows).map(rms).collect()
    }

    /// The peaks of `bars` equal parts of the recording, the loudest 1, as
    /// the web Studio's waveform draws a file: the same bars a picked file
    /// gets through [`super::wav::peaks`].
    #[must_use]
    pub fn peaks(&self, bars: usize) -> Vec<f32> {
        super::wav::peaks(&self.mono(), bars)
    }
}

/// The root mean square of `samples`, as 0..1.
#[must_use]
#[allow(clippy::cast_precision_loss)] // a sample count as a float
pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let energy: f32 = samples.iter().map(|sample| sample * sample).sum();
    (energy / samples.len() as f32).sqrt().clamp(0.0, 1.0)
}

/// The sample peak of `samples`: the largest `|v|`, 0..1 — what the web
/// Studio's recorder latches its CLIP on (at [`CLIP_LEVEL`]), where the RMS
/// of even a full-scale tone stays near 0.7.
#[must_use]
pub fn sample_peak(samples: &[f32]) -> f32 {
    samples
        .iter()
        .fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
        .clamp(0.0, 1.0)
}

/// How loud a take must get, by its sample peak, to clip, as the web
/// Studio's recorder says (`MicRecorder.tsx`).
pub const CLIP_LEVEL: f32 = 0.92;

/// The loudness of a chunk and its sample peak, both 0..1, as the recorder
/// reports them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ChunkLevel {
    /// The chunk's RMS.
    pub rms: f32,
    /// The chunk's sample peak.
    pub peak: f32,
}

impl ChunkLevel {
    /// Measures `samples`.
    #[must_use]
    pub fn of(samples: &[f32]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let (energy, peak) = samples
            .iter()
            .fold((0.0_f32, 0.0_f32), |(energy, peak), sample| {
                (energy + sample * sample, peak.max(sample.abs()))
            });
        #[allow(clippy::cast_precision_loss)] // a sample count as a float
        {
            Self {
                rms: (energy / samples.len() as f32).sqrt().clamp(0.0, 1.0),
                peak: peak.clamp(0.0, 1.0),
            }
        }
    }
}

/// A recording in progress: stop it with [`Recorder::stop`], which gives the
/// samples.
#[derive(Debug)]
pub struct Recorder {
    stop: Option<mpsc::Sender<()>>,
    result: mpsc::Receiver<Result<Recording, String>>,
    level: Arc<AtomicU32>,
    peak: Arc<AtomicU32>,
    started: Instant,
}

impl Recorder {
    /// Opens the default input device and records until stopped. Blocks for
    /// the device to open; call it off the engine thread.
    ///
    /// # Errors
    ///
    /// When there is no input device, when it cannot be opened (the system
    /// refused the microphone), or when its format is not one of the
    /// integers or floats the samples are read as.
    pub fn start() -> Result<Self, String> {
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let (result_tx, result_rx) = mpsc::channel::<Result<Recording, String>>();
        let level = Arc::new(AtomicU32::new(0));
        let peak = Arc::new(AtomicU32::new(0));
        let thread_level = level.clone();
        let thread_peak = peak.clone();
        std::thread::Builder::new()
            .name("tensa-studio-microphone".to_owned())
            .spawn(move || run(&stop_rx, &ready_tx, &result_tx, &thread_level, &thread_peak))
            .map_err(|error| format!("could not start the recording thread: {error}"))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                stop: Some(stop_tx),
                result: result_rx,
                level,
                peak,
                started: Instant::now(),
            }),
            Ok(Err(error)) => Err(error),
            Err(_) => Err("the recording thread ended before it began".to_owned()),
        }
    }

    /// How loud the microphone's last chunk is (its RMS), 0..1.
    #[must_use]
    pub fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }

    /// The sample peak of the microphone's last chunk, 0..1: what latches
    /// a clip at [`CLIP_LEVEL`].
    #[must_use]
    pub fn peak(&self) -> f32 {
        f32::from_bits(self.peak.load(Ordering::Relaxed))
    }

    /// How long the recording has run.
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Stops the recording and gives the samples. Blocks for the input to
    /// close; call it off the engine thread.
    ///
    /// # Errors
    ///
    /// When the input failed while recording.
    pub fn stop(mut self) -> Result<Recording, String> {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        self.result
            .recv()
            .unwrap_or_else(|_| Err("the recording thread ended".to_owned()))
    }
}

type Answer<T> = mpsc::Sender<Result<T, String>>;

/// The recording thread: opens the input, streams into a buffer until told
/// to stop, then hands the buffer back.
fn run(
    stop: &mpsc::Receiver<()>,
    ready: &Answer<()>,
    result: &Answer<Recording>,
    level: &Arc<AtomicU32>,
    peak: &Arc<AtomicU32>,
) {
    let samples = Arc::new(Mutex::new(Vec::new()));
    let (stream, config) = match open_input(&samples, level, peak) {
        Ok(opened) => opened,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    if let Err(error) = stream.play() {
        drop(stream);
        let _ = ready.send(Err(format!("could not start the microphone: {error}")));
        return;
    }
    let _ = ready.send(Ok(()));
    // Until stopped: the stream keeps filling the buffer.
    let _ = stop.recv();
    drop(stream);
    let recording = Recording {
        samples: samples.lock().map_or_default(|samples| samples.clone()),
        sample_rate: config.sample_rate,
        channels: config.channels,
    };
    let _ = result.send(Ok(recording));
}

/// Opens the default input at its default configuration.
fn open_input(
    samples: &Arc<Mutex<Vec<f32>>>,
    level: &Arc<AtomicU32>,
    peak: &Arc<AtomicU32>,
) -> Result<(cpal::Stream, cpal::StreamConfig), String> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| "no microphone: this machine has no input device".to_owned())?;
    let supported = device
        .default_input_config()
        .map_err(|error| format!("could not open the microphone: {error}"))?;
    let config: cpal::StreamConfig = supported.into();
    let stream = match supported.sample_format() {
        cpal::SampleFormat::I8 => stream_of::<i8>(&device, config, samples, level, peak),
        cpal::SampleFormat::I16 => stream_of::<i16>(&device, config, samples, level, peak),
        cpal::SampleFormat::I32 => stream_of::<i32>(&device, config, samples, level, peak),
        cpal::SampleFormat::F32 => stream_of::<f32>(&device, config, samples, level, peak),
        other => {
            return Err(format!(
                "the microphone's format ({other:?}) is not one this app reads"
            ));
        }
    }
    .map_err(|error| format!("could not open the microphone: {error}"))?;
    Ok((stream, config))
}

/// Keeps every sample and the chunk's loudness: its RMS for the meter, its
/// sample peak for the clip.
fn capture(
    data: &[f32],
    samples: &Arc<Mutex<Vec<f32>>>,
    level: &Arc<AtomicU32>,
    peak: &Arc<AtomicU32>,
) {
    if let Ok(mut buffer) = samples.lock() {
        buffer.extend_from_slice(data);
    }
    let measured = ChunkLevel::of(data);
    level.store(measured.rms.to_bits(), Ordering::Relaxed);
    peak.store(measured.peak.to_bits(), Ordering::Relaxed);
}

/// An input stream reading the device's `T` samples as floats.
fn stream_of<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    samples: &Arc<Mutex<Vec<f32>>>,
    level: &Arc<AtomicU32>,
    peak: &Arc<AtomicU32>,
) -> Result<cpal::Stream, cpal::Error>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let samples = Arc::clone(samples);
    let level = Arc::clone(level);
    let peak = Arc::clone(peak);
    device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let converted: Vec<f32> = data.iter().copied().map(f32::from_sample).collect();
            capture(&converted, &samples, &level, &peak);
        },
        move |error| log::warn!("microphone: {error}"),
        None,
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::io::Cursor;

    use super::*;

    #[test]
    fn test_should_measure_loudness_and_mix_down() {
        assert_eq!(rms(&[]), 0.0);
        assert!((rms(&[0.5, -0.5]) - 0.5).abs() < 1e-6);
        let stereo = Recording {
            samples: vec![1.0, -1.0, 0.5, 0.5, 0.0, 0.0],
            sample_rate: 16_000,
            channels: 2,
        };
        assert_eq!(stereo.mono(), vec![0.0, 0.5, 0.0]);
        assert_eq!(stereo.levels(3), vec![0.0, 0.5, 0.0]);
    }

    #[test]
    fn test_should_latch_a_clip_on_the_sample_peak_not_the_rms() {
        // A full-scale tone: its RMS stays under the clip level, its peak
        // does not.
        #[allow(clippy::cast_precision_loss)] // a sample index as a phase, no precision needed
        let tone: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.1).sin()).collect();
        let level = ChunkLevel::of(&tone);
        assert!(level.rms < CLIP_LEVEL, "{level:?}");
        assert!(level.peak >= CLIP_LEVEL, "{level:?}");
        assert_eq!(sample_peak(&tone), level.peak);
        // A quiet take never clips; a near-full sample does.
        let quiet = ChunkLevel::of(&[0.1, -0.2, 0.3]);
        assert!(quiet.peak < CLIP_LEVEL);
        let hot = ChunkLevel::of(&[0.0, 0.0, 0.95]);
        assert_eq!(hot.rms, rms(&[0.0, 0.0, 0.95]));
        assert!(hot.peak >= CLIP_LEVEL);
        assert_eq!(ChunkLevel::of(&[]), ChunkLevel::default());
    }

    #[test]
    fn test_should_write_a_mono_16_bit_wav_the_transcriber_takes() {
        let recording = Recording {
            samples: vec![0.0, 0.5, -0.5, 1.0],
            sample_rate: 8_000,
            channels: 1,
        };
        let wav = recording.wav();
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, 8_000);
        assert_eq!(reader.spec().bits_per_sample, 16);
        assert_eq!(reader.duration(), 4);
    }
}
