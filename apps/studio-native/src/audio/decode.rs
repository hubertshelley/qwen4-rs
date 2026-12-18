//! Decoding an audio file to mono 16-bit WAV, as the web Studio's browser
//! does for a reference clip (`decodeAudioFileToWav`): whatever the format
//! (mp3, m4a, flac, ogg, wav), the clip is read with `symphonia`, its
//! channels are mixed down to one by averaging, and the result is written at
//! the file's own rate. The server then reads a WAV and nothing else.

use std::{io::Cursor, time::Duration};

use symphonia::core::{
    audio::AudioBufferRef,
    codecs::DecoderOptions,
    errors::Error as SymphoniaError,
    formats::FormatOptions,
    io::{MediaSourceStream, MediaSourceStreamOptions},
    meta::MetadataOptions,
    probe::Hint,
};

/// An ISO base media file's edit list, as a browser plays it: the frames of
/// the first entry's media time (an encoder's priming) are dropped, and the
/// clip ends after the entry's segment duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct EditList {
    /// The frames to drop from the start.
    trim_start: u64,
    /// How many frames to keep, when the entry says.
    keep: Option<u64>,
}

/// Reads the first `elst` entry of the file's first track, in media time
/// base units; `None` when the bytes are not an ISO base media file or have
/// no edit list. Symphonia reads these atoms but keeps them private, and
/// does not trim the priming itself.
fn mp4_edit_list(bytes: &[u8]) -> Option<EditList> {
    let elst = child(
        child(child(child(bytes, b"moov")?, b"trak")?, b"edts")?,
        b"elst",
    )?;
    let version = *elst.first()?;
    let entries = be_u32(elst.get(4..8)?)?;
    if entries == 0 {
        return None;
    }
    let (segment_duration, media_time) = if version == 1 {
        (
            be_u64(elst.get(8..16)?)?,
            i64::from_be_bytes(elst.get(16..24)?.try_into().ok()?),
        )
    } else {
        (
            u64::from(be_u32(elst.get(8..12)?)?),
            i64::from(i32::from_be_bytes(elst.get(12..16)?.try_into().ok()?)),
        )
    };
    Some(EditList {
        trim_start: media_time.max(0).cast_unsigned(),
        keep: (segment_duration > 0).then_some(segment_duration),
    })
}

/// The body of the first child atom of `kind` in the container `bytes`;
/// `None` when there is none, or a header runs past the end.
fn child<'a>(bytes: &'a [u8], kind: &[u8]) -> Option<&'a [u8]> {
    let mut rest = bytes;
    while rest.len() >= 8 {
        let size = be_u32(rest.get(0..4)?)?;
        let (header, size) = if size == 1 {
            (16, be_u64(rest.get(8..16)?)?)
        } else if size == 0 {
            (8, u64::try_from(rest.len()).ok()?)
        } else {
            (8, u64::from(size))
        };
        let end = usize::try_from(size).ok()?;
        let body = rest.get(header..end)?;
        if &rest[4..8] == kind {
            return Some(body);
        }
        rest = rest.get(end..)?;
    }
    None
}

/// A big-endian `u32` at the start of `bytes`.
fn be_u32(bytes: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.try_into().ok()?))
}

/// A big-endian `u64` at the start of `bytes`.
fn be_u64(bytes: &[u8]) -> Option<u64> {
    Some(u64::from_be_bytes(bytes.try_into().ok()?))
}

/// Whether the stream ended: symphonia says so as an unexpected end of
/// file on its source.
fn is_end(error: &SymphoniaError) -> bool {
    matches!(error, SymphoniaError::IoError(io) if io.kind() == std::io::ErrorKind::UnexpectedEof)
}

/// The most a reference clip may hold, in bytes: the server's limit on a
/// voice prompt (`MAX_VOICE_PROMPT_BYTES`).
pub const MAX_INPUT_BYTES: usize = 20 * 1024 * 1024;

/// The longest a reference clip may run.
pub const MAX_DURATION: Duration = Duration::from_mins(10);

/// Why a clip could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    /// The file is larger than [`MAX_INPUT_BYTES`].
    #[error("the file is too large ({size} bytes; at most {MAX_INPUT_BYTES} are taken)")]
    TooLarge {
        /// How many bytes the file holds.
        size: usize,
    },
    /// No reader knows the format.
    #[error("not a readable audio file ({0})")]
    Unsupported(String),
    /// The file could not be read or its stream failed midway.
    #[error("the audio could not be read ({0})")]
    Read(String),
    /// A sample is not a whole number of channels.
    #[error("the audio has no channels")]
    NoChannels,
    /// The file says nothing of its rate.
    #[error("the audio says no sample rate")]
    NoSampleRate,
    /// Longer than [`MAX_DURATION`].
    #[error("the clip is longer than ten minutes")]
    TooLong,
    /// Nothing decoded: an empty file, or one no codec could make sense of.
    #[error("no audio could be decoded from it")]
    Empty,
}

/// A clip decoded: the WAV, and what it says of itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decoded {
    /// Mono 16-bit PCM WAV, at [`Decoded::sample_rate`].
    pub wav: Vec<u8>,
    /// How many samples a second holds, as the source had it.
    pub sample_rate: u32,
    /// How long the clip is.
    pub duration: Duration,
}

/// Decodes the audio file in `bytes` (copied once, as the reader owns its
/// source) to mono 16-bit WAV at the source's own
/// rate. `extension_hint` (the file's extension, without the dot) helps the
/// probe when the bytes do not say their format at once.
///
/// # Errors
///
/// When the file is over [`MAX_INPUT_BYTES`], its format is none symphonia
/// reads, the stream fails, it runs over [`MAX_DURATION`], or nothing decodes
/// from it.
pub fn to_wav(bytes: &[u8], extension_hint: Option<&str>) -> Result<Decoded, DecodeError> {
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(DecodeError::TooLarge { size: bytes.len() });
    }
    let source = MediaSourceStream::new(
        Box::new(Cursor::new(bytes.to_vec())),
        MediaSourceStreamOptions::default(),
    );
    let mut hint = Hint::new();
    if let Some(extension) = extension_hint {
        hint.with_extension(extension);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            source,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|error| DecodeError::Unsupported(error.to_string()))?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| DecodeError::Unsupported("no audio track".to_owned()))?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|error| DecodeError::Unsupported(error.to_string()))?;
    let mut samples: Vec<f32> = Vec::new();
    let mut sample_rate = 0_u32;
    // Symphonia does not trim an encoder's priming from an ISO base media
    // file: the edit list is read here, and applied once the rate is known.
    let edit = mp4_edit_list(bytes);
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(error) if is_end(&error) => break,
            Err(error) => return Err(DecodeError::Read(error.to_string())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let trim_start = packet.trim_start();
        let trim_end = packet.trim_end();
        let buffer = match decoder.decode(&packet) {
            Ok(buffer) => buffer,
            // A packet that does not decode is skipped, as symphonia's own
            // examples do; the rest of the clip still plays.
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(error) if is_end(&error) => break,
            Err(error) => return Err(DecodeError::Read(error.to_string())),
        };
        sample_rate = buffer.spec().rate;
        let channels = buffer.spec().channels.count();
        if channels == 0 {
            return Err(DecodeError::NoChannels);
        }
        if sample_rate == 0 {
            return Err(DecodeError::NoSampleRate);
        }
        mix_down(&buffer, channels, trim_start, trim_end, &mut samples);
        let frames = u64::try_from(samples.len()).unwrap_or(u64::MAX);
        if frames > MAX_DURATION.as_secs() * u64::from(sample_rate) {
            return Err(DecodeError::TooLong);
        }
    }
    if let Some(edit) = edit {
        let start = usize::try_from(edit.trim_start).unwrap_or(usize::MAX);
        samples.drain(..start.min(samples.len()));
        if let Some(keep) = edit.keep {
            let keep = usize::try_from(keep).unwrap_or(usize::MAX);
            samples.truncate(keep);
        }
    }
    if samples.is_empty() {
        return Err(DecodeError::Empty);
    }
    #[allow(clippy::cast_precision_loss)] // a frame count as a float of seconds
    let duration = Duration::from_secs_f64(samples.len() as f64 / f64::from(sample_rate));
    Ok(Decoded {
        wav: mono_wav(&samples, sample_rate),
        sample_rate,
        duration,
    })
}

/// Appends the frames of `decoded`, each averaged over its `channels`, to
/// `out` as -1..1 floats, less the `trim_start` and `trim_end` frames the
/// demuxer asks to drop.
fn mix_down(
    decoded: &AudioBufferRef,
    channels: usize,
    trim_start: u32,
    trim_end: u32,
    out: &mut Vec<f32>,
) {
    let mut floats = decoded.make_equivalent::<f32>();
    decoded.convert(&mut floats);
    let frames = decoded.frames();
    let start = (trim_start as usize).min(frames);
    let end = frames.saturating_sub(trim_end as usize).max(start);
    let planes = floats.planes();
    out.reserve(end - start);
    for frame in start..end {
        #[allow(clippy::cast_precision_loss)] // a channel count, at most a handful
        let mono = (0..channels)
            .map(|ch| planes.planes()[ch][frame])
            .sum::<f32>()
            / channels as f32;
        out.push(mono);
    }
}

/// `samples` (-1..1) as a 44-byte-header, 16-bit PCM, mono WAV at `rate`.
/// A full swing is 32768 either way, so a 16-bit source comes back bit for
/// bit: +1 clamps to 32767 and -1 stays -32768.
#[must_use]
pub fn mono_wav(samples: &[f32], rate: u32) -> Vec<u8> {
    let data_len = u32::try_from(samples.len() * 2).unwrap_or(u32::MAX);
    let mut wav = Vec::with_capacity(44 + samples.len() * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36_u32.saturating_add(data_len)).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate.saturating_mul(2)).to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        let scaled = sample.clamp(-1.0, 1.0) * 32_768.0;
        let quantized = scaled.round().clamp(-32_768.0, 32_767.0);
        #[allow(clippy::cast_possible_truncation)] // a value clamped to i16's range
        let value = quantized as i16;
        wav.extend_from_slice(&value.to_le_bytes());
    }
    wav
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    #![allow(
        clippy::disallowed_types,
        clippy::disallowed_methods,
        reason = "a unit test converts a fixture before the engine, which the async process and \
                  file system need"
    )]

    use std::{io::Cursor, path::Path, process::Command};

    use super::*;

    /// A mono 16-bit WAV of `secs` of a `hz` tone at `rate`, and its samples.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a test tone's phase and its sample"
    )]
    fn tone(secs: f64, hz: f64, rate: u32) -> (Vec<u8>, Vec<i16>) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        let frames = (secs * f64::from(rate)) as usize;
        let samples: Vec<i16> = (0..frames)
            .map(|i| {
                let phase = i as f64 * hz / f64::from(rate);
                (f64::from(i16::MAX) * (phase * std::f64::consts::TAU).sin()) as i16
            })
            .collect();
        {
            let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for sample in &samples {
                writer.write_sample(*sample).unwrap();
            }
            writer.finalize().unwrap();
        }
        (cursor.into_inner(), samples)
    }

    /// The loudest frequency of `samples` at `rate`, by a coarse DFT.
    #[allow(clippy::cast_precision_loss)] // a spectrum over a test's samples
    fn dominant_hz(samples: &[f32], rate: u32) -> f64 {
        let n = samples.len();
        let mut best = (0.0_f64, 0.0_f64);
        for bin in 1..n / 2 {
            let hz = bin as f64 * f64::from(rate) / n as f64;
            if hz < 50.0 || hz > 2_000.0 {
                continue;
            }
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (i, sample) in samples.iter().enumerate() {
                let angle = std::f64::consts::TAU * bin as f64 * i as f64 / n as f64;
                re += f64::from(*sample) * angle.cos();
                im -= f64::from(*sample) * angle.sin();
            }
            let power = re * re + im * im;
            if power > best.1 {
                best = (hz, power);
            }
        }
        best.0
    }

    /// Reads `wav` as 16-bit samples with hound.
    #[allow(clippy::cast_lossless, reason = "a test reads hound's u32 rate")]
    fn read_samples(wav: &[u8]) -> (hound::WavSpec, Vec<i16>) {
        let mut reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
        let spec = reader.spec();
        let samples = reader.samples::<i16>().map(Result::unwrap).collect();
        (spec, samples)
    }

    #[test]
    fn test_should_round_trip_a_mono_wav_byte_for_byte() {
        let (wav, _) = tone(0.25, 440.0, 16_000);
        let decoded = to_wav(&wav, Some("wav")).unwrap();
        assert_eq!(decoded.wav, wav);
        assert_eq!(decoded.sample_rate, 16_000);
        assert_eq!(decoded.duration, Duration::from_millis(250));
    }

    #[test]
    fn test_should_mix_a_stereo_wav_to_the_average() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 24_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for frame in [
                [16_384_i16, -16_384],
                [8_192, 8_192],
                [0, 0],
                [16_384, 16_384],
            ] {
                writer.write_sample(frame[0]).unwrap();
                writer.write_sample(frame[1]).unwrap();
            }
            writer.finalize().unwrap();
        }
        let decoded = to_wav(&cursor.into_inner(), Some("wav")).unwrap();
        assert_eq!(decoded.sample_rate, 24_000);
        let (spec, samples) = read_samples(&decoded.wav);
        assert_eq!(spec.channels, 1);
        assert_eq!(samples, vec![0, 8_192, 0, 16_384]);
    }

    #[test]
    fn test_should_refuse_what_is_not_audio() {
        let error = to_wav(b"not audio at all, just bytes", None).unwrap_err();
        assert!(matches!(error, DecodeError::Unsupported(_)), "{error:?}");
        let error = to_wav(&[], Some("wav")).unwrap_err();
        assert!(
            matches!(
                error,
                DecodeError::Unsupported(_) | DecodeError::Empty | DecodeError::Read(_)
            ),
            "{error:?}"
        );
        // A hinted format with nothing in it is as unreadable as the rest.
        let error = to_wav(b"ID3", Some("mp3")).unwrap_err();
        assert!(
            matches!(
                error,
                DecodeError::Unsupported(_) | DecodeError::Empty | DecodeError::Read(_)
            ),
            "{error:?}"
        );
    }

    #[test]
    fn test_should_refuse_an_oversized_file() {
        let bytes = vec![0_u8; MAX_INPUT_BYTES + 1];
        let error = to_wav(&bytes, None).unwrap_err();
        assert_eq!(error, DecodeError::TooLarge { size: bytes.len() });
    }

    #[test]
    #[allow(clippy::cast_lossless, reason = "a test's frame count from a u32 rate")]
    fn test_should_refuse_a_clip_longer_than_ten_minutes() {
        // 601 s of silence at 8 kHz is 4.8 MB, under the byte limit.
        let rate = 8_000_u32;
        let frames = 601 * rate as usize;
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for _ in 0..frames {
                writer.write_sample(0_i16).unwrap();
            }
            writer.finalize().unwrap();
        }
        let error = to_wav(&cursor.into_inner(), Some("wav")).unwrap_err();
        assert_eq!(error, DecodeError::TooLong);
    }

    /// Converts `input` to an AAC `.m4a` with macOS's `afconvert`; `None`
    /// when it is absent or fails.
    fn afconvert_to_m4a(input: &Path, output: &Path) -> Option<()> {
        let status = Command::new("/usr/bin/afconvert")
            .args(["-f", "m4af", "-d", "aac"])
            .arg(input)
            .arg(output)
            .status()
            .ok()?;
        status.success().then_some(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_should_decode_an_aac_m4a_as_the_web_browser_does() {
        let dir = std::env::temp_dir().join(format!("tensa-decode-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("tone.wav");
        let output = dir.join("tone.m4a");
        let (wav, _) = tone(0.5, 440.0, 48_000);
        std::fs::write(&input, &wav).unwrap();
        if afconvert_to_m4a(&input, &output).is_none() {
            eprintln!("skipping: afconvert is absent or failed");
            return;
        }
        let m4a = std::fs::read(&output).unwrap();
        let decoded = to_wav(&m4a, Some("m4a")).unwrap();
        assert_eq!(decoded.sample_rate, 48_000);
        // afconvert declares no edit list, so the AAC encoder's priming and
        // padding (2112 + 512 frames at 48 kHz: 55 ms) stay in the clip, as
        // they do for any reader of this file. A file with an edit list is
        // trimmed to what it says.
        assert!(
            decoded.duration.abs_diff(Duration::from_millis(500)) <= Duration::from_millis(100),
            "{:?}",
            decoded.duration
        );
        let (_, samples) = read_samples(&decoded.wav);
        #[allow(clippy::cast_precision_loss)] // samples as -1..1 floats
        let floats: Vec<f32> = samples
            .iter()
            .map(|sample| f32::from(*sample) / 32_768.0)
            .collect();
        let dominant = dominant_hz(&floats, decoded.sample_rate);
        assert!((dominant - 440.0).abs() < 20.0, "{dominant} Hz");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A big-endian `u32`.
    fn be(value: u32) -> [u8; 4] {
        value.to_be_bytes()
    }

    /// An atom of `kind` wrapping `body`.
    fn atom(kind: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&be(u32::try_from(8 + body.len()).unwrap()));
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    /// The atoms of a container: each one's type and body, whole.
    fn atoms(bytes: &[u8]) -> Vec<(&[u8], &[u8])> {
        let mut rest = bytes;
        let mut out = Vec::new();
        while rest.len() >= 8 {
            let size = u32::from_be_bytes(rest[0..4].try_into().unwrap()) as usize;
            out.push((&rest[4..8], &rest[8..size]));
            rest = &rest[size..];
        }
        out
    }

    /// The containers a chunk offset table may sit under.
    const CONTAINERS: [&[u8]; 5] = [b"moov", b"trak", b"mdia", b"minf", b"stbl"];

    /// The body of the atom `kind` with `added` added to every 32-bit chunk
    /// offset under it, as the data moves when the file grows before it.
    fn chunks_moved(kind: &[u8], body: &[u8], added: u32) -> Vec<u8> {
        if *kind == *b"stco" {
            let mut out = body.to_vec();
            let count = u32::from_be_bytes(out[4..8].try_into().unwrap());
            for i in 0..count as usize {
                let at = 8 + i * 4;
                let offset = u32::from_be_bytes(out[at..at + 4].try_into().unwrap());
                out[at..at + 4].copy_from_slice(&(offset + added).to_be_bytes());
            }
            return out;
        }
        if !CONTAINERS.contains(&kind) {
            return body.to_vec();
        }
        let mut out = Vec::new();
        for (kind, body) in atoms(body) {
            out.extend_from_slice(&atom(kind, &chunks_moved(kind, body, added)));
        }
        out
    }

    /// `m4a` with its first track given an edit list of one entry: the
    /// media starts `media_time` frames in and runs `segment_duration`
    /// frames, as an encoder that records its priming writes. The containers
    /// grow and the data's chunk offsets move with them (the `moov` comes
    /// before the `mdat` in afconvert's file).
    fn with_edit_list(m4a: &[u8], media_time: u32, segment_duration: u32) -> Vec<u8> {
        let mut elst = Vec::new();
        elst.extend_from_slice(&[0; 4]);
        elst.extend_from_slice(&be(1));
        elst.extend_from_slice(&be(segment_duration));
        elst.extend_from_slice(&be(media_time));
        elst.extend_from_slice(&be(0x0001_0000));
        let edts = atom(b"edts", &atom(b"elst", &elst));
        let added = u32::try_from(edts.len()).unwrap();

        let mut out = Vec::with_capacity(m4a.len() + edts.len());
        let mut placed = false;
        for (kind, body) in atoms(m4a) {
            if *kind == *b"moov" {
                let mut moov = Vec::new();
                for (kind, body) in atoms(body) {
                    let placed_here = *kind == *b"trak" && !placed;
                    if placed_here {
                        placed = true;
                        let mut trak = chunks_moved(kind, body, added);
                        // The edit list follows the media, as the file format
                        // orders it.
                        trak.extend_from_slice(&edts);
                        moov.extend_from_slice(&atom(kind, &trak));
                    } else {
                        moov.extend_from_slice(&atom(kind, body));
                    }
                }
                out.extend_from_slice(&atom(b"moov", &moov));
            } else {
                out.extend_from_slice(&atom(kind, body));
            }
        }
        out
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_should_trim_an_m4a_to_its_edit_list() {
        let dir = std::env::temp_dir().join(format!("tensa-decode-elst-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("tone.wav");
        let output = dir.join("tone.m4a");
        let (wav, _) = tone(0.5, 440.0, 48_000);
        std::fs::write(&input, &wav).unwrap();
        if afconvert_to_m4a(&input, &output).is_none() {
            eprintln!("skipping: afconvert is absent or failed");
            return;
        }
        let m4a = std::fs::read(&output).unwrap();
        // afconvert's file: 26624 frames of media, 24000 of tone after 2112
        // of priming. The same file, with that said in an edit list.
        let edited = with_edit_list(&m4a, 2_112, 24_000);
        let decoded = to_wav(&edited, Some("m4a")).unwrap();
        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.duration, Duration::from_millis(500));
        let (spec, samples) = read_samples(&decoded.wav);
        assert_eq!(spec.sample_rate, 48_000);
        assert_eq!(samples.len(), 24_000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::cast_lossless, reason = "a test reads hound's u32 rate")]
    fn test_should_write_the_header_the_transcriber_takes() {
        let wav = mono_wav(&[0.0, 0.5, -0.5, 1.0], 8_000);
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let (spec, samples) = read_samples(&wav);
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, 8_000);
        assert_eq!(samples, vec![0, 16_384, -16_384, 32_767]);
    }
}
