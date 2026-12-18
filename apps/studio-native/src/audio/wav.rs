//! Reading a WAV: the samples of a PCM or float file, and the peaks a
//! waveform draws from them.

/// A WAV read: mono samples at `sample_rate`.
#[derive(Debug, Clone, PartialEq)]
pub struct Wav {
    /// The samples, mixed down to one channel, each -1..1.
    pub samples: Vec<f32>,
    /// How many samples a second holds.
    pub sample_rate: u32,
}

/// How a WAV's samples are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Encoding {
    /// Whole numbers of 16, 24 or 32 bits, two's complement.
    Pcm(u16),
    /// 32-bit IEEE floats.
    Float32,
}

impl Encoding {
    /// The bytes one sample takes.
    fn width(self) -> usize {
        match self {
            Self::Pcm(bits) => usize::from(bits / 8),
            Self::Float32 => 4,
        }
    }

    /// One sample's value, -1..1.
    fn sample(self, bytes: &[u8]) -> f32 {
        match self {
            Self::Pcm(16) => f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32_768.0,
            Self::Pcm(24) => {
                let raw =
                    u32::from(bytes[0]) | (u32::from(bytes[1]) << 8) | (u32::from(bytes[2]) << 16);
                let signed = raw.cast_signed();
                let signed = if raw & 0x80_0000 == 0 {
                    signed
                } else {
                    signed - (1 << 24)
                };
                // A 24-bit integer is exact in an f32's 24-bit mantissa.
                #[allow(clippy::cast_precision_loss, reason = "24 bits fit f32 exactly")]
                {
                    (signed as f32) / 8_388_608.0
                }
            }
            Self::Pcm(32) => {
                // The last bits of a 32-bit integer are beyond an f32: fine
                // for a waveform's peaks and for playing.
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "peaks and playback need no 32-bit precision"
                )]
                {
                    (i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32)
                        / 2_147_483_648.0
                }
            }
            Self::Float32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            Self::Pcm(_) => 0.0,
        }
    }
}

/// Reads a WAV (RIFF): 16, 24 or 32-bit PCM or 32-bit float, plain or
/// extensible, mixing its channels down to one — the formats the server's
/// mastering (24-bit) and the voice clips (16-bit) come in.
///
/// # Errors
///
/// When the bytes are not a RIFF/WAVE file, its format is none of those, or
/// a chunk runs past the end of the file.
pub fn read_wav(bytes: &[u8]) -> Result<Wav, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file: no RIFF/WAVE header".to_owned());
    }
    let mut at = 12;
    let mut format: Option<(u16, u32, Encoding)> = None;
    let mut data: Option<&[u8]> = None;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]])
            as usize;
        let body_at = at + 8;
        let Some(body) = bytes.get(body_at..body_at.saturating_add(size)) else {
            return Err(format!("the {id:?} chunk runs past the end of the file"));
        };
        match id {
            b"fmt " if body.len() >= 16 => {
                let kind = u16::from_le_bytes([body[0], body[1]]);
                let channels = u16::from_le_bytes([body[2], body[3]]);
                let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                if rate == 0 {
                    return Err("unsupported WAV: a sample rate of 0".to_owned());
                }
                let bits = u16::from_le_bytes([body[14], body[15]]);
                // Extensible: the real format is the subformat's first two bytes.
                let kind = if kind == 0xFF_FE && body.len() >= 26 {
                    u16::from_le_bytes([body[24], body[25]])
                } else {
                    kind
                };
                let encoding = match (kind, bits) {
                    (1, 16 | 24 | 32) => Encoding::Pcm(bits),
                    (3, 32) => Encoding::Float32,
                    _ => return Err(format!("unsupported WAV: format {kind}, {bits} bits")),
                };
                format = Some((channels.max(1), rate, encoding));
            }
            b"data" => data = Some(body),
            _ => {}
        }
        at = body_at + size + (size & 1);
    }
    let Some((channels, sample_rate, encoding)) = format else {
        return Err("no fmt chunk: the WAV says nothing of its format".to_owned());
    };
    let Some(data) = data else {
        return Err("no data chunk: the WAV holds no samples".to_owned());
    };
    let channels = usize::from(channels);
    let width = encoding.width();
    let frames = data.len() / (width * channels);
    let mut samples = Vec::with_capacity(frames);
    for frame in data.chunks_exact(width * channels) {
        let sum: f32 = (0..channels)
            .map(|channel| encoding.sample(&frame[channel * width..channel * width + width]))
            .sum();
        #[allow(clippy::cast_precision_loss)] // a channel count, at most a handful
        let mono = sum / channels as f32;
        samples.push(mono);
    }
    Ok(Wav {
        samples,
        sample_rate,
    })
}

/// The peak of each of `bars` equal parts of `samples`, scaled so the
/// loudest bar is 1; a flat line of 0.08 without samples, as the web Studio's
/// player shows before it has decoded a thing.
#[must_use]
pub fn peaks(samples: &[f32], bars: usize) -> Vec<f32> {
    if bars == 0 {
        return Vec::new();
    }
    if samples.is_empty() {
        return vec![0.08; bars];
    }
    let size = samples.len().div_ceil(bars);
    let mut out: Vec<f32> = samples
        .chunks(size)
        .take(bars)
        .map(|window| {
            window
                .iter()
                .fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
        })
        .collect();
    out.resize(bars, 0.0);
    let loudest = out.iter().fold(0.0_f32, |loudest, peak| loudest.max(*peak));
    if loudest > 0.0 {
        for peak in &mut out {
            *peak /= loudest;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_read_a_24_bit_wav_as_the_mastering_writes_it() {
        // One channel, 24 kHz, 24-bit PCM: +0.5, -1, 0.
        let data: [u8; 9] = [0x00, 0x00, 0x40, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00];
        let mut body = Vec::new();
        body.extend_from_slice(b"WAVE");
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&16_u32.to_le_bytes());
        body.extend_from_slice(&1_u16.to_le_bytes());
        body.extend_from_slice(&1_u16.to_le_bytes());
        body.extend_from_slice(&24_000_u32.to_le_bytes());
        body.extend_from_slice(&(24_000_u32 * 3).to_le_bytes());
        body.extend_from_slice(&3_u16.to_le_bytes());
        body.extend_from_slice(&24_u16.to_le_bytes());
        body.extend_from_slice(b"data");
        body.extend_from_slice(&u32::try_from(data.len()).unwrap().to_le_bytes());
        body.extend_from_slice(&data);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(&body);
        let wav = read_wav(&bytes).unwrap();
        assert_eq!(wav.sample_rate, 24_000);
        assert_eq!(wav.samples.len(), 3);
        assert!((wav.samples[0] - 0.5).abs() < 1e-6, "{:?}", wav.samples);
        assert!((wav.samples[1] + 1.0).abs() < 1e-6, "{:?}", wav.samples);
        assert!(wav.samples[2].abs() < 1e-6, "{:?}", wav.samples);
    }

    /// A 16-bit PCM WAV header for `channels` channels at `rate`.
    fn wav_header(channels: u16, rate: u32, data_bytes: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&u32::try_from(36 + data_bytes).unwrap().to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        bytes.extend_from_slice(&(channels * 2).to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&u32::try_from(data_bytes).unwrap().to_le_bytes());
        bytes
    }

    #[test]
    fn test_should_read_a_mono_and_a_stereo_wav() {
        let mut bytes = wav_header(1, 24_000, 8);
        for sample in [0_i16, 16_384, -16_384, 32_767] {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        let wav = read_wav(&bytes).unwrap();
        assert_eq!(wav.sample_rate, 24_000);
        assert_eq!(wav.samples.len(), 4);
        assert!((wav.samples[1] - 0.5).abs() < 1e-3);
        assert!((wav.samples[3] - 0.999_97).abs() < 1e-3);

        // Four frames of two 16-bit samples: 16 bytes of data.
        let mut bytes = wav_header(2, 48_000, 16);
        for frame in [
            [16_384_i16, -16_384],
            [8_192, 8_192],
            [0, 0],
            [16_384, 16_384],
        ] {
            for sample in frame {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
        let wav = read_wav(&bytes).unwrap();
        assert_eq!(wav.samples.len(), 4);
        assert_eq!(wav.samples[0], 0.0);
        assert!((wav.samples[1] - 0.25).abs() < 1e-3);
        assert!((wav.samples[3] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn test_should_refuse_what_is_not_a_16_bit_wav() {
        assert!(read_wav(b"").is_err());
        assert!(read_wav(b"RIFFxxxxWAVE").is_err());
        let truncated = wav_header(1, 8_000, 100);
        assert!(read_wav(&truncated).is_err());
        let mut eight_bit = wav_header(1, 8_000, 4);
        eight_bit[34] = 8;
        assert!(read_wav(&eight_bit).is_err());
    }

    #[test]
    fn test_should_draw_the_loudest_bar_at_full_height() {
        assert!(peaks(&[], 5).iter().all(|peak| (*peak - 0.08).abs() < 1e-6));
        assert!(peaks(&[0.0; 100], 4).iter().all(|peak| *peak == 0.0));
        let bars = peaks(
            &(0..2_000)
                .map(|i| if i == 1_500 { 1.0 } else { 0.25 })
                .collect::<Vec<_>>(),
            4,
        );
        assert_eq!(bars.len(), 4);
        assert_eq!(bars[3], 1.0);
        assert!((bars[0] - 0.25).abs() < 1e-6);
    }
}
