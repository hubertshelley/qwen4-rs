//! Pure-Rust 2.5D Ken Burns renderer, crossfade transitions, word-level Karaoke / Storybook
//! subtitle burn-in, SRT sidecar export, and streaming hardware-accelerated MP4 muxer.

#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs::File,
    io::Write as _,
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
};

use crate::{
    KidsPipelineError, Result,
    audio::{StereoAudio, write_wav_16bit},
    schema::{KenBurnsMotion, SubtitleCue},
};

/// Packed RGB24 video frame `[height, width, 3]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Packed RGB24 pixel bytes (`height * width * 3`).
    pub rgb24: Vec<u8>,
}

impl RgbFrame {
    /// Creates a solid-color RGB24 frame.
    #[must_use]
    pub fn solid(width: usize, height: usize, color: [u8; 3]) -> Self {
        let mut rgb24 = Vec::with_capacity(width * height * 3);
        for _ in 0..(width * height) {
            rgb24.extend_from_slice(&color);
        }
        Self {
            width,
            height,
            rgb24,
        }
    }

    /// Loads any PNG/JPEG/WebP image from disk into an [`RgbFrame`].
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Video`] if the image cannot be opened or decoded.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let img = image::open(path).map_err(|e| {
            KidsPipelineError::Video(format!("failed loading image {}: {e}", path.display()))
        })?;
        let rgb = img.to_rgb8();
        let (w, h) = rgb.dimensions();
        Ok(Self {
            width: w as usize,
            height: h as usize,
            rgb24: rgb.into_raw(),
        })
    }

    /// Generates a warm starry storybook placeholder illustration (used when no keyframe image
    /// was provided, e.g. for offline dry-runs or audio-first previews).
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn storybook_gradient(width: usize, height: usize, scene_index: usize) -> Self {
        let palettes: [([f32; 3], [f32; 3]); 4] = [
            ([24.0, 32.0, 72.0], [76.0, 58.0, 122.0]),
            ([32.0, 54.0, 88.0], [116.0, 84.0, 134.0]),
            ([28.0, 46.0, 68.0], [148.0, 108.0, 88.0]),
            ([42.0, 34.0, 84.0], [92.0, 76.0, 146.0]),
        ];
        let (top, bot) = palettes[scene_index % palettes.len()];
        let mut rgb24 = vec![0u8; width * height * 3];
        for y in 0..height {
            let ty = y as f32 / height.max(1) as f32;
            let r = (top[0] * (1.0 - ty) + bot[0] * ty).clamp(0.0, 255.0) as u8;
            let g = (top[1] * (1.0 - ty) + bot[1] * ty).clamp(0.0, 255.0) as u8;
            let b = (top[2] * (1.0 - ty) + bot[2] * ty).clamp(0.0, 255.0) as u8;
            for x in 0..width {
                let idx = (y * width + x) * 3;
                rgb24[idx] = r;
                rgb24[idx + 1] = g;
                rgb24[idx + 2] = b;
            }
        }
        Self {
            width,
            height,
            rgb24,
        }
    }
}

/// Renders one 2.5D Ken Burns frame from `src` at normalized progress `t in [0.0, 1.0]`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn render_ken_burns_frame(
    src: &RgbFrame,
    out_w: usize,
    out_h: usize,
    progress: f32,
    motion: KenBurnsMotion,
) -> RgbFrame {
    let t = progress.clamp(0.0, 1.0);
    // Smoothstep ease-in-out curve for calm kid-friendly motion.
    let e = t * t * (3.0 - 2.0 * t);

    let (zoom, pan_x, pan_y) = match motion {
        KenBurnsMotion::ZoomIn => (1.0 + 0.12 * e, 0.0, 0.0),
        KenBurnsMotion::ZoomOut => (1.12 - 0.12 * e, 0.0, 0.0),
        KenBurnsMotion::PanLeft => (1.10, 0.04 * (1.0 - 2.0 * e), 0.0),
        KenBurnsMotion::PanRight => (1.10, -0.04 * (1.0 - 2.0 * e), 0.0),
        KenBurnsMotion::Static => (1.0, 0.0, 0.0),
    };

    let src_w = src.width.max(1) as f32;
    let src_h = src.height.max(1) as f32;
    let out_wf = out_w.max(1) as f32;
    let out_hf = out_h.max(1) as f32;

    // Cover-fit crop so aspect ratio never stretches.
    let scale = (out_wf / src_w).max(out_hf / src_h) * zoom;
    let vis_w = out_wf / scale;
    let vis_h = out_hf / scale;
    let cx = src_w * (0.5 + pan_x);
    let cy = src_h * (0.5 + pan_y);
    let x0_base = (cx - vis_w * 0.5).clamp(0.0, (src_w - vis_w).max(0.0));
    let y0_base = (cy - vis_h * 0.5).clamp(0.0, (src_h - vis_h).max(0.0));

    let max_x = src.width.saturating_sub(1);
    let max_y = src.height.saturating_sub(1);
    let mut out = vec![0u8; out_w * out_h * 3];

    for oy in 0..out_h {
        let sy = (y0_base + (oy as f32 + 0.5) * (vis_h / out_hf) - 0.5).clamp(0.0, max_y as f32);
        let iy0 = sy.floor() as usize;
        let iy1 = (iy0 + 1).min(max_y);
        let fy = sy - iy0 as f32;
        let wy0 = 1.0 - fy;

        for ox in 0..out_w {
            let sx =
                (x0_base + (ox as f32 + 0.5) * (vis_w / out_wf) - 0.5).clamp(0.0, max_x as f32);
            let ix0 = sx.floor() as usize;
            let ix1 = (ix0 + 1).min(max_x);
            let fx = sx - ix0 as f32;
            let wx0 = 1.0 - fx;

            let i00 = (iy0 * src.width + ix0) * 3;
            let i10 = (iy0 * src.width + ix1) * 3;
            let i01 = (iy1 * src.width + ix0) * 3;
            let i11 = (iy1 * src.width + ix1) * 3;
            let dst = (oy * out_w + ox) * 3;

            for c in 0..3 {
                let top = f32::from(src.rgb24[i00 + c]) * wx0 + f32::from(src.rgb24[i10 + c]) * fx;
                let bot = f32::from(src.rgb24[i01 + c]) * wx0 + f32::from(src.rgb24[i11 + c]) * fx;
                out[dst + c] = (top * wy0 + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbFrame {
        width: out_w,
        height: out_h,
        rgb24: out,
    }
}

/// Linearly crossfades two same-sized frames (`alpha = 0.0 -> a`, `alpha = 1.0 -> b`).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn crossfade_frames(a: &RgbFrame, b: &RgbFrame, alpha: f32) -> RgbFrame {
    let t = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    let len = a.rgb24.len().min(b.rgb24.len());
    let mut rgb24 = vec![0u8; len];
    for i in 0..len {
        rgb24[i] = (f32::from(a.rgb24[i]) * inv + f32::from(b.rgb24[i]) * t)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    RgbFrame {
        width: a.width,
        height: a.height,
        rgb24,
    }
}

/// Burns a high-contrast kid-friendly subtitle / karaoke bar onto the bottom of `frame`.
/// When `cue.words` is populated (e.g. from `cohere-asr --align-text`), the active word at
/// `time_secs` is highlighted in warm gold (`#FFD54F`).
pub fn burn_subtitle_bar(frame: &mut RgbFrame, cue: &SubtitleCue, time_secs: f32) {
    if time_secs < cue.start_secs || time_secs > cue.end_secs || cue.text.trim().is_empty() {
        return;
    }
    let scale = (frame.width / 320).clamp(2, 5);
    let glyph_w = 6 * scale;
    let glyph_h = 8 * scale;
    let bar_h = glyph_h + scale * 8;
    let bar_y0 = frame.height.saturating_sub(bar_h + scale * 4);
    let bar_y1 = (bar_y0 + bar_h).min(frame.height);

    // Draw semi-transparent dark backdrop bar for crisp readability.
    for y in bar_y0..bar_y1 {
        for x in (frame.width / 16)..(frame.width - frame.width / 16) {
            let idx = (y * frame.width + x) * 3;
            for c in 0..3 {
                frame.rgb24[idx + c] =
                    u8::try_from(u16::from(frame.rgb24[idx + c]) * 35 / 100).unwrap_or(0);
            }
        }
    }

    // Build word segments with active-word highlight flag.
    let segments: Vec<(String, bool)> = if cue.words.is_empty() {
        vec![(cue.text.trim().to_owned(), false)]
    } else {
        cue.words
            .iter()
            .map(|w| {
                let active = time_secs >= w.start_secs && time_secs <= w.end_secs;
                (w.word.clone(), active)
            })
            .collect()
    };

    let full_chars: usize = segments
        .iter()
        .enumerate()
        .map(|(i, (w, _))| w.chars().count() + usize::from(i > 0))
        .sum();
    let max_chars = (frame.width * 7 / 8) / glyph_w.max(1);
    let draw_chars = full_chars.min(max_chars);
    let total_w = draw_chars * glyph_w;
    let mut cursor_x = frame.width.saturating_sub(total_w) / 2;
    let text_y = bar_y0 + (bar_h.saturating_sub(glyph_h)) / 2;

    let mut drawn = 0usize;
    for (idx, (word, active)) in segments.iter().enumerate() {
        if idx > 0 && drawn < draw_chars {
            cursor_x += glyph_w;
            drawn += 1;
        }
        let color = if *active {
            [255u8, 213u8, 79u8] // Warm karaoke gold
        } else {
            [255u8, 255u8, 255u8]
        };
        for ch in word.chars() {
            if drawn >= draw_chars {
                break;
            }
            draw_glyph_5x7(frame, ch, cursor_x, text_y, scale, color);
            cursor_x += glyph_w;
            drawn += 1;
        }
    }
}

/// Exports subtitle cues to a standard `.srt` file for streaming platform ingestion.
///
/// # Errors
/// Returns [`KidsPipelineError::Io`] on write failure.
pub fn write_srt(cues: &[SubtitleCue], path: &Path) -> Result<()> {
    let mut f = File::create(path)?;
    for (i, cue) in cues.iter().enumerate() {
        writeln!(f, "{}", i + 1)?;
        writeln!(
            f,
            "{} --> {}",
            format_srt_ts(cue.start_secs),
            format_srt_ts(cue.end_secs)
        )?;
        writeln!(f, "{}\n", cue.text.trim())?;
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_srt_ts(secs: f32) -> String {
    let total_ms = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let m = (total_s / 60) % 60;
    let h = total_s / 3600;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

/// Streaming hardware-accelerated MP4 writer piping RGB24 frames + 48 kHz stereo WAV to `ffmpeg`.
pub struct StreamingMp4Writer {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    wav_tmp: Option<PathBuf>,
}

impl std::fmt::Debug for StreamingMp4Writer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingMp4Writer")
            .field("active", &self.child.is_some())
            .finish()
    }
}

impl StreamingMp4Writer {
    /// Starts an `ffmpeg` MP4 muxer (`h264_videotoolbox` on macOS, `libx264` fallback elsewhere).
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Muxer`] or [`KidsPipelineError::Audio`] on spawn/WAV failure.
    pub fn start(
        output_mp4: &Path,
        width: usize,
        height: usize,
        fps: f32,
        audio: Option<&StereoAudio>,
    ) -> Result<Self> {
        let wav_tmp = audio
            .map(|a| -> Result<PathBuf> {
                let p = output_mp4.with_extension("mix.tmp.wav");
                write_wav_16bit(&p, a)?;
                Ok(p)
            })
            .transpose()?;

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &format!("{fps:.3}"),
            "-i",
            "pipe:0",
        ]);
        if let Some(ref wav) = wav_tmp {
            cmd.arg("-i").arg(wav);
        }
        if cfg!(target_os = "macos") {
            cmd.args(["-c:v", "h264_videotoolbox", "-b:v", "6M"]);
        } else {
            cmd.args(["-c:v", "libx264", "-preset", "medium", "-crf", "18"]);
        }
        cmd.args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"]);
        if wav_tmp.is_some() {
            cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
        }
        cmd.arg(output_mp4)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| KidsPipelineError::Muxer(format!("failed spawning ffmpeg: {e}")))?;
        let stdin = child.stdin.take();
        Ok(Self {
            child: Some(child),
            stdin,
            wav_tmp,
        })
    }

    /// Writes one [`RgbFrame`] to the MP4 stream.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Muxer`] if writing to the encoder pipe fails.
    pub fn write_frame(&mut self, frame: &RgbFrame) -> Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| KidsPipelineError::Muxer("ffmpeg stdin closed".to_owned()))?;
        stdin
            .write_all(&frame.rgb24)
            .map_err(|e| KidsPipelineError::Muxer(format!("ffmpeg write error: {e}")))
    }

    /// Finalizes the MP4 file and cleans up any temporary WAV file.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Muxer`] if `ffmpeg` exits non-zero.
    pub fn finish(mut self) -> Result<()> {
        drop(self.stdin.take());
        let child = self
            .child
            .take()
            .ok_or_else(|| KidsPipelineError::Muxer("ffmpeg already finished".to_owned()))?;
        let out = child
            .wait_with_output()
            .map_err(|e| KidsPipelineError::Muxer(format!("ffmpeg wait error: {e}")))?;
        if let Some(wav) = self.wav_tmp.take() {
            let _ = std::fs::remove_file(wav);
        }
        if !out.status.success() {
            return Err(KidsPipelineError::Muxer(format!(
                "ffmpeg failed: {}",
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        Ok(())
    }
}

impl Drop for StreamingMp4Writer {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(wav) = self.wav_tmp.take() {
            let _ = std::fs::remove_file(wav);
        }
    }
}

/// Minimal embedded 5×7 ASCII bitmap font (uppercase/digits/punctuation) so subtitle burn-in
/// has zero system font dependencies on headless Linux CUDA servers.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        _ => [0x00; 7],
    }
}

fn draw_glyph_5x7(
    frame: &mut RgbFrame,
    ch: char,
    x0: usize,
    y0: usize,
    scale: usize,
    color: [u8; 3],
) {
    let rows = glyph_5x7(ch);
    for (ry, &bits) in rows.iter().enumerate() {
        for rx in 0..5 {
            if (bits & (1 << (4 - rx))) != 0 {
                for dy in 0..scale {
                    let py = y0 + ry * scale + dy;
                    if py >= frame.height {
                        continue;
                    }
                    for dx in 0..scale {
                        let px = x0 + rx * scale + dx;
                        if px >= frame.width {
                            continue;
                        }
                        let idx = (py * frame.width + px) * 3;
                        frame.rgb24[idx] = color[0];
                        frame.rgb24[idx + 1] = color[1];
                        frame.rgb24[idx + 2] = color[2];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::schema::WordTiming;

    #[test]
    fn ken_burns_and_karaoke_subtitle_render_cleanly() {
        let src = RgbFrame::storybook_gradient(640, 360, 0);
        let mut f = render_ken_burns_frame(&src, 320, 180, 0.5, KenBurnsMotion::ZoomIn);
        assert_eq!(f.rgb24.len(), 320 * 180 * 3);

        let cue = SubtitleCue {
            text: "TWINKLE STAR".to_owned(),
            start_secs: 0.0,
            end_secs: 2.0,
            words: vec![
                WordTiming {
                    word: "TWINKLE".to_owned(),
                    start_secs: 0.0,
                    end_secs: 1.0,
                },
                WordTiming {
                    word: "STAR".to_owned(),
                    start_secs: 1.0,
                    end_secs: 2.0,
                },
            ],
        };
        burn_subtitle_bar(&mut f, &cue, 0.5);
        // Active word should paint warm gold pixels [255, 213, 79].
        let has_gold = f.rgb24.as_chunks::<3>().0.contains(&[255, 213, 79]);
        assert!(has_gold);
    }

    #[test]
    fn srt_writer_formats_timestamps() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("episode.srt");
        write_srt(
            &[SubtitleCue {
                text: "Goodnight little bear.".to_owned(),
                start_secs: 1.25,
                end_secs: 4.5,
                words: vec![],
            }],
            &path,
        )
        .unwrap();
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.contains("00:00:01,250 --> 00:00:04,500"));
        assert!(content.contains("Goodnight little bear."));
    }
}
