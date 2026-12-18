//! The microphone as a stream: the device's samples, mixed to mono and
//! resampled to the rate the Realtime agent hears (24 kHz), in chunks of a
//! fixed size, with how loud each was.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, Ordering},
    mpsc,
};

use cpal::{
    FromSample, Sample, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

use super::{output::resample, recorder::rms};

/// The sample rate the Realtime wire format carries.
pub const WIRE_RATE: u32 = 24_000;
/// Samples per chunk sent: 2048 at 24 kHz is 85 ms, as the web Studio sends.
pub const CHUNK: usize = 2048;

/// A microphone streaming [`CHUNK`]-sample chunks; stop it with
/// [`MicStream::stop`].
#[derive(Debug)]
pub struct MicStream {
    stop: Option<mpsc::Sender<()>>,
    /// The chunks as they are made, mono at [`WIRE_RATE`].
    pub chunks: tokio::sync::mpsc::Receiver<Vec<f32>>,
    level: Arc<AtomicU32>,
}

impl MicStream {
    /// Opens the default input device and streams until stopped. Blocks for
    /// the device to open; call it off the engine thread.
    ///
    /// # Errors
    ///
    /// When there is no input device, when it cannot be opened (the system
    /// refused the microphone), or when its format is not one this app reads.
    pub fn start() -> Result<Self, String> {
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let (chunk_tx, chunk_rx) = tokio::sync::mpsc::channel::<Vec<f32>>(32);
        let chunk_tx = Arc::new(chunk_tx);
        let level = Arc::new(AtomicU32::new(0));
        let thread_level = level.clone();
        std::thread::Builder::new()
            .name("tensa-studio-mic-stream".to_owned())
            .spawn(move || run(&stop_rx, &ready_tx, &chunk_tx, &thread_level))
            .map_err(|error| format!("could not start the microphone thread: {error}"))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                stop: Some(stop_tx),
                chunks: chunk_rx,
                level,
            }),
            Ok(Err(error)) => Err(error),
            Err(_) => Err("the microphone thread ended before it began".to_owned()),
        }
    }

    /// A microphone that hears nothing and sends nothing: what a headless
    /// run gives a call in the device's place (it never opens an input, so
    /// it never asks for the microphone).
    #[must_use]
    pub fn silent() -> Self {
        // The sender ends at once: the stream's reader sees a closed stream,
        // and the call goes on without it.
        let (_tx, rx) = tokio::sync::mpsc::channel::<Vec<f32>>(1);
        Self {
            stop: None,
            chunks: rx,
            level: Arc::new(AtomicU32::new(0)),
        }
    }

    /// How loud the microphone is right now, 0..1.
    #[must_use]
    pub fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }

    /// Stops the stream and closes the input.
    pub fn stop(mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }
}

type Answer = mpsc::Sender<Result<(), String>>;

/// The microphone thread: opens the input, resamples what it hears into
/// chunks, and hands them to the caller until told to stop.
fn run(
    stop: &mpsc::Receiver<()>,
    ready: &Answer,
    chunks: &tokio::sync::mpsc::Sender<Vec<f32>>,
    level: &Arc<AtomicU32>,
) {
    let shared = Arc::new(Mutex::new(Shared::default()));
    let (stream, config) = match open_input(&shared, level) {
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
    // Until stopped: the stream keeps making chunks; this thread drains them.
    let mut previous = 0.0_f32;
    let mut pending: Vec<f32> = Vec::new();
    loop {
        let taken = {
            let Ok(mut shared) = shared.lock() else {
                break;
            };
            std::mem::take(&mut shared.pending)
        };
        let resampled = resample(&taken, config.sample_rate, WIRE_RATE, &mut previous);
        pending.extend(resampled);
        while pending.len() >= CHUNK {
            let rest = pending.split_off(CHUNK);
            let chunk = std::mem::replace(&mut pending, rest);
            // A slow reader drops a chunk rather than holding the device.
            let _ = chunks.try_send(chunk);
        }
        if stop
            .recv_timeout(std::time::Duration::from_millis(2))
            .is_ok()
        {
            break;
        }
    }
    drop(stream);
}

/// What the device's callback fills and the thread drains.
#[derive(Debug, Default)]
struct Shared {
    pending: Vec<f32>,
}

/// Opens the default input at its default configuration.
///
/// The web Studio asks the browser for `echoCancellation: true` and
/// `noiseSuppression: true` (which matter for barge-in: the caller's voice
/// over the speaker's tail). cpal 0.18 cannot express either on any platform:
/// [`cpal::StreamConfig`] is `channels`, `sample_rate` and `buffer_size`
/// alone, [`cpal::traits::DeviceTrait`] has no processing setters, and its
/// macOS backend does not expose the `VoiceProcessingIO` audio unit (which
/// is what would supply AEC and NS). So the device's input is taken as it
/// comes; the turn detector hears the raw microphone.
fn open_input(
    shared: &Arc<Mutex<Shared>>,
    level: &Arc<AtomicU32>,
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
        cpal::SampleFormat::I8 => stream_of::<i8>(&device, config, shared, level),
        cpal::SampleFormat::I16 => stream_of::<i16>(&device, config, shared, level),
        cpal::SampleFormat::I32 => stream_of::<i32>(&device, config, shared, level),
        cpal::SampleFormat::F32 => stream_of::<f32>(&device, config, shared, level),
        other => {
            return Err(format!(
                "the microphone's format ({other:?}) is not one this app reads"
            ));
        }
    }
    .map_err(|error| format!("could not open the microphone: {error}"))?;
    Ok((stream, config))
}

/// Mixes a frame to mono and hands it to the thread.
fn capture(data: &[f32], channels: u16, shared: &Arc<Mutex<Shared>>, level: &Arc<AtomicU32>) {
    let channels = usize::from(channels.max(1));
    #[allow(clippy::cast_precision_loss)] // a channel count, at most a handful
    let channels_f = channels as f32;
    let mono: Vec<f32> = data
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels_f)
        .collect();
    level.store(rms(&mono).to_bits(), Ordering::Relaxed);
    if let Ok(mut shared) = shared.lock() {
        shared.pending.extend(mono);
    }
}

/// An input stream reading the device's `T` samples as floats.
fn stream_of<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    shared: &Arc<Mutex<Shared>>,
    level: &Arc<AtomicU32>,
) -> Result<cpal::Stream, cpal::Error>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let shared = Arc::clone(shared);
    let level = Arc::clone(level);
    let channels = config.channels;
    device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let converted: Vec<f32> = data.iter().copied().map(f32::from_sample).collect();
            capture(&converted, channels, &shared, &level);
        },
        move |error| log::warn!("microphone: {error}"),
        None,
    )
}
