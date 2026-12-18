//! Playing raw PCM as it arrives (the streaming synthesis): a thread of its
//! own holds the output stream (as `CoreAudio` wants), samples go to it
//! through a channel, and the device drains a queue until it is empty.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};

use cpal::{
    FromSample, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

/// What the speaker thread is told to do next.
#[derive(Debug)]
enum Command {
    /// Queue these samples.
    Push(Vec<f32>),
    /// Drop everything queued (a barge-in).
    Clear,
}

/// A speaker opened at the device's own format, ready for mono samples.
#[derive(Debug)]
pub struct PcmPlayer {
    tx: mpsc::Sender<Command>,
}

impl PcmPlayer {
    /// Opens the default speaker for PCM at `source_rate` (mono); blocks for
    /// the device to open, so call it off the engine thread.
    ///
    /// # Errors
    ///
    /// When there is no output device, when it cannot be opened, or when its
    /// format is not one of the sample types this app writes.
    pub fn start(source_rate: u32) -> Result<Self, String> {
        let (tx, rx) = mpsc::channel::<Command>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        std::thread::Builder::new()
            .name("tensa-studio-speaker".to_owned())
            .spawn(move || run(&rx, source_rate, &ready_tx))
            .map_err(|error| format!("could not start the speaker thread: {error}"))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self { tx }),
            Ok(Err(error)) => Err(error),
            Err(_) => Err("the speaker thread ended before it began".to_owned()),
        }
    }

    /// A speaker that plays nothing: what a headless run gives a call in
    /// the device's place (it never opens an output).
    #[must_use]
    pub fn muted() -> Self {
        let (tx, rx) = mpsc::channel::<Command>();
        drop(rx);
        Self { tx }
    }

    /// Queues `pcm` (mono signed 16-bit little-endian at the source rate).
    pub fn push(&self, pcm: &[u8]) {
        let samples: Vec<f32> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32_768.0)
            .collect();
        if !samples.is_empty() {
            // A closed thread means the speaker failed: the synthesis task
            // hears of it from the stream, not from here.
            let _ = self.tx.send(Command::Push(samples));
        }
    }

    /// Drops everything queued that has not played yet.
    pub fn clear(&self) {
        let _ = self.tx.send(Command::Clear);
    }
}

/// The speaker thread: opens the output, plays what comes, and leaves when
/// the sender is dropped and the queue has drained.
fn run(rx: &mpsc::Receiver<Command>, source_rate: u32, ready: &mpsc::Sender<Result<(), String>>) {
    let queue: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::new()));
    let (stream, device_rate) = match open_output(&queue) {
        Ok(opened) => opened,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    if let Err(error) = stream.play() {
        let _ = ready.send(Err(format!("could not start the speaker: {error}")));
        return;
    }
    let _ = ready.send(Ok(()));
    let mut previous = 0.0_f32;
    while let Ok(command) = rx.recv() {
        let samples = match command {
            Command::Clear => {
                if let Ok(mut queue) = queue.lock() {
                    queue.clear();
                }
                previous = 0.0;
                continue;
            }
            Command::Push(samples) => samples,
        };
        let converted = resample(&samples, source_rate, device_rate, &mut previous);
        if let Ok(mut queue) = queue.lock() {
            queue.extend(converted);
        }
    }
    // Let what was queued play out before the stream closes.
    loop {
        let remaining = queue.lock().map_or(0, |queue| queue.len());
        if remaining == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    drop(stream);
}

/// Opens the default output at its default configuration.
fn open_output(queue: &Arc<Mutex<VecDeque<f32>>>) -> Result<(cpal::Stream, u32), String> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "no speaker: this machine has no output device".to_owned())?;
    let supported = device
        .default_output_config()
        .map_err(|error| format!("could not open the speaker: {error}"))?;
    let device_rate = supported.sample_rate();
    let config: cpal::StreamConfig = supported.into();
    let channels = config.channels;
    let stream = match supported.sample_format() {
        cpal::SampleFormat::I16 => stream_of::<i16>(&device, config, queue, channels),
        cpal::SampleFormat::I32 => stream_of::<i32>(&device, config, queue, channels),
        cpal::SampleFormat::F32 => stream_of::<f32>(&device, config, queue, channels),
        other => {
            return Err(format!(
                "the speaker's format ({other:?}) is not one this app writes"
            ));
        }
    }
    .map_err(|error| format!("could not open the speaker: {error}"))?;
    Ok((stream, device_rate))
}

/// An output stream writing the queue's mono samples to the device's `T`.
fn stream_of<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    queue: &Arc<Mutex<VecDeque<f32>>>,
    channels: u16,
) -> Result<cpal::Stream, cpal::Error>
where
    T: SizedSample + FromSample<f32>,
{
    let queue = Arc::clone(queue);
    let channels = usize::from(channels.max(1));
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            let mut queue = queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for frame in data.chunks_mut(channels) {
                let sample = queue.pop_front().unwrap_or(0.0);
                let converted = T::from_sample(sample);
                for out in frame {
                    *out = converted;
                }
            }
        },
        move |error| log::warn!("speaker: {error}"),
        None,
    )
}

/// `samples` at `from` hertz as samples at `to` hertz, linearly; `previous`
/// carries the last sample across chunks so the joins stay smooth.
/// Resamples mono samples linearly from `from` Hz to `to` Hz, carrying the
/// last sample over for the next call's first interpolation.
pub(crate) fn resample(samples: &[f32], from: u32, to: u32, previous: &mut f32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    if from == to || from == 0 || to == 0 {
        *previous = samples.last().copied().unwrap_or(*previous);
        return samples.to_vec();
    }
    let step = f64::from(from) / f64::from(to);
    let mut out = Vec::with_capacity(resampled_len(samples.len(), step));
    let mut at = 0.0_f64;
    while at < f64::from(u32::try_from(samples.len()).unwrap_or(u32::MAX)) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // a sample position: a whole count below the length
        let index = at as usize;
        #[allow(clippy::cast_possible_truncation)] // a 0..1 fraction
        let fraction = (at - f64::from(u32::try_from(index).unwrap_or(u32::MAX))) as f32;
        let before = if index == 0 {
            *previous
        } else {
            samples[index - 1]
        };
        let after = samples.get(index).copied().unwrap_or(before);
        out.push(before + (after - before) * fraction);
        at += step;
    }
    *previous = samples.last().copied().unwrap_or(*previous);
    out
}

/// How many samples a run of `len` at `step` (input per output) becomes.
fn resampled_len(len: usize, step: f64) -> usize {
    #[allow(clippy::cast_precision_loss)] // a run of samples: small against f64
    let end = len as f64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a whole count
    {
        (end / step).ceil() as usize + 1
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::cast_precision_loss)]

    use super::*;

    #[test]
    fn test_should_keep_samples_at_the_same_rate() {
        let mut previous = 0.0;
        let out = resample(&[0.5, -0.5, 0.25], 48_000, 48_000, &mut previous);
        assert_eq!(out, vec![0.5, -0.5, 0.25]);
        assert_eq!(previous, 0.25);
    }

    #[test]
    fn test_should_resample_half_the_rate_to_twice_the_samples() {
        let mut previous = 0.0;
        let input: Vec<f32> = (0..100).map(|index| index as f32 / 100.0).collect();
        let out = resample(&input, 24_000, 48_000, &mut previous);
        assert!(out.len().abs_diff(200) <= 2, "got {} samples", out.len());
        assert!(out.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    #[test]
    fn test_should_drop_half_the_samples_from_twice_the_rate() {
        let mut previous = 0.0;
        let input: Vec<f32> = (0..100).map(|index| index as f32 / 100.0).collect();
        let out = resample(&input, 48_000, 24_000, &mut previous);
        assert!(out.len().abs_diff(50) <= 2, "got {} samples", out.len());
    }
}
