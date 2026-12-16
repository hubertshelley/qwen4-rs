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

    /// Generates a warm starry storybook illustration with glowing moon/sun, layered rolling
    /// hills, twinkling stars, and gently drifting golden fireflies animated at `time_secs`.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn storybook_scene(
        width: usize,
        height: usize,
        scene_index: usize,
        time_secs: f32,
    ) -> Self {
        type ScenePalette = ([f32; 3], [f32; 3], [f32; 3], [f32; 3]);
        let palettes: [ScenePalette; 6] = [
            // Starry indigo night + deep pine hills + pale gold moon
            (
                [18.0, 24.0, 58.0],
                [56.0, 48.0, 102.0],
                [22.0, 34.0, 56.0],
                [255.0, 238.0, 178.0],
            ),
            // Twilight lavender + plum hills + warm silver moon
            (
                [26.0, 36.0, 74.0],
                [98.0, 68.0, 118.0],
                [36.0, 32.0, 66.0],
                [255.0, 244.0, 204.0],
            ),
            // Cozy dusk + forest teal hills + amber glow
            (
                [20.0, 42.0, 66.0],
                [132.0, 92.0, 96.0],
                [24.0, 44.0, 48.0],
                [255.0, 224.0, 152.0],
            ),
            // Midnight aurora + indigo hills + soft cream moon
            (
                [14.0, 28.0, 54.0],
                [48.0, 86.0, 106.0],
                [18.0, 36.0, 52.0],
                [248.0, 242.0, 210.0],
            ),
            // Dreamy violet + velvet hills + warm moon
            (
                [34.0, 26.0, 72.0],
                [88.0, 66.0, 132.0],
                [28.0, 24.0, 58.0],
                [255.0, 234.0, 184.0],
            ),
            // Gentle dawn + sage hills + golden sunrise
            (
                [38.0, 54.0, 96.0],
                [168.0, 124.0, 116.0],
                [36.0, 58.0, 54.0],
                [255.0, 218.0, 140.0],
            ),
        ];
        let (top, bot, hill_col, moon_col) = palettes[scene_index % palettes.len()];
        let wf = width.max(1) as f32;
        let hf = height.max(1) as f32;

        // Moon / celestial body center with gentle vertical drift.
        let moon_x = wf * (0.22 + 0.56 * (((scene_index * 37) % 100) as f32 / 100.0));
        let moon_y = hf * (0.24 + 0.03 * (time_secs * 0.4).sin());
        let moon_r = hf * 0.075;
        let halo_r = moon_r * 3.6;

        let mut rgb24 = vec![0u8; width * height * 3];

        // 1. Sky gradient + radial moon halo + layered rolling hills.
        for y in 0..height {
            let yf = y as f32;
            let ty = yf / hf;
            let sky_r = top[0] * (1.0 - ty) + bot[0] * ty;
            let sky_g = top[1] * (1.0 - ty) + bot[1] * ty;
            let sky_b = top[2] * (1.0 - ty) + bot[2] * ty;

            for x in 0..width {
                let xf = x as f32;
                let nx = xf / wf;

                // Two overlapping gentle hill silhouettes.
                let phase = scene_index as f32 * 1.1;
                let h_back = hf
                    * (0.68
                        + 0.055 * (nx * 4.2 + phase).sin()
                        + 0.03 * (nx * 8.5 - phase * 0.5).cos());
                let h_front = hf
                    * (0.78
                        + 0.045 * (nx * 3.4 - phase * 0.8 + 1.2).sin()
                        + 0.02 * (nx * 6.8 + phase).cos());

                let (mut r, mut g, mut b) = if yf >= h_front {
                    (hill_col[0] * 0.68, hill_col[1] * 0.68, hill_col[2] * 0.68)
                } else if yf >= h_back {
                    (hill_col[0], hill_col[1], hill_col[2])
                } else {
                    // Sky + moon disc & soft radial glow.
                    let dx = xf - moon_x;
                    let dy = yf - moon_y;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let mut sr = sky_r;
                    let mut sg = sky_g;
                    let mut sb = sky_b;
                    if dist < halo_r {
                        let glow = (1.0 - dist / halo_r).powi(2) * 0.42;
                        sr += (moon_col[0] - sr) * glow;
                        sg += (moon_col[1] - sg) * glow;
                        sb += (moon_col[2] - sb) * glow;
                    }
                    if dist < moon_r {
                        let edge = ((moon_r - dist) / 2.5).clamp(0.0, 1.0);
                        sr += (moon_col[0] - sr) * edge;
                        sg += (moon_col[1] - sg) * edge;
                        sb += (moon_col[2] - sb) * edge;
                    }
                    (sr, sg, sb)
                };

                // Subtle warm vignette at edges.
                let vx = (nx - 0.5) * 2.0;
                let vy = (ty - 0.5) * 2.0;
                let vig = 1.0 - 0.16 * (vx * vx + vy * vy).min(1.0);
                r *= vig;
                g *= vig;
                b *= vig;

                let idx = (y * width + x) * 3;
                rgb24[idx] = r.clamp(0.0, 255.0) as u8;
                rgb24[idx + 1] = g.clamp(0.0, 255.0) as u8;
                rgb24[idx + 2] = b.clamp(0.0, 255.0) as u8;
            }
        }

        let mut frame = Self {
            width,
            height,
            rgb24,
        };

        // 2. Twinkling stars in upper sky.
        let mut seed =
            (scene_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
        for s in 0..42u32 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let sx = ((seed >> 33) as usize) % width.max(1);
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let sy = ((seed >> 33) as usize) % ((height * 58 / 100).max(1));
            let twinkle =
                0.45 + 0.55 * (time_secs * (1.2 + (s % 5) as f32 * 0.35) + s as f32).sin();
            let rad = if s % 7 == 0 { 2usize } else { 1usize };
            paint_soft_dot(&mut frame, sx, sy, rad, [255, 248, 215], twinkle * 0.85);
        }

        // 3. Drifting golden fireflies over the hills.
        for f in 0..10u32 {
            let phase = f as f32 * 1.7 + scene_index as f32 * 0.9;
            let fx = (wf
                * (0.1 + 0.8 * ((0.5 + 0.45 * (time_secs * 0.18 + phase).sin()).clamp(0.0, 1.0))))
                as usize;
            let fy = (hf * (0.58 + 0.24 * (0.5 + 0.5 * (time_secs * 0.31 + phase * 1.3).cos())))
                as usize;
            let pulse = 0.35 + 0.65 * (0.5 + 0.5 * (time_secs * 1.8 + phase).sin());
            paint_soft_dot(&mut frame, fx, fy, 4, [255, 226, 120], pulse * 0.75);
        }

        frame
    }

    /// Generates a warm starry storybook placeholder illustration at `time_secs = 0.0`.
    #[must_use]
    pub fn storybook_gradient(width: usize, height: usize, scene_index: usize) -> Self {
        Self::storybook_scene(width, height, scene_index, 0.0)
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn paint_soft_dot(
    frame: &mut RgbFrame,
    cx: usize,
    cy: usize,
    radius: usize,
    color: [u8; 3],
    alpha: f32,
) {
    let r_i = radius as isize;
    let rf = (radius as f32).max(1.0);
    for dy in -r_i..=r_i {
        let py = cy as isize + dy;
        if py < 0 || py >= frame.height as isize {
            continue;
        }
        for dx in -r_i..=r_i {
            let px = cx as isize + dx;
            if px < 0 || px >= frame.width as isize {
                continue;
            }
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if d > rf {
                continue;
            }
            let w = (1.0 - d / (rf + 0.5)) * alpha.clamp(0.0, 1.0);
            let idx = (py as usize * frame.width + px as usize) * 3;
            for c in 0..3 {
                let bg = f32::from(frame.rgb24[idx + c]);
                let fg = f32::from(color[c]);
                frame.rgb24[idx + c] = (bg + (fg - bg) * w).clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Decodes an MP4 clip (e.g. from LTX-2.5 I2V / loop) into exact RGB24 [`RgbFrame`]s scaled to
/// `(width, height)` at `fps` via `ffmpeg`.
///
/// # Errors
/// Returns [`KidsPipelineError::Muxer`] if `ffmpeg` fails or outputs invalid frame byte counts.
pub fn decode_mp4_to_frames(
    mp4_path: &Path,
    width: usize,
    height: usize,
    fps: f32,
) -> Result<Vec<RgbFrame>> {
    let out = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-i"])
        .arg(mp4_path)
        .args([
            "-vf",
            &format!("scale={width}:{height}:flags=lanczos,fps={fps:.3}"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| KidsPipelineError::Muxer(format!("failed spawning ffmpeg decoder: {e}")))?;

    if !out.status.success() {
        return Err(KidsPipelineError::Muxer(format!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let frame_bytes = width * height * 3;
    if frame_bytes == 0 || out.stdout.len() < frame_bytes {
        return Err(KidsPipelineError::Muxer(
            "decoded MP4 produced zero frames".to_owned(),
        ));
    }
    let n = out.stdout.len() / frame_bytes;
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let slice = out.stdout[i * frame_bytes..(i + 1) * frame_bytes].to_vec();
        frames.push(RgbFrame {
            width,
            height,
            rgb24: slice,
        });
    }
    Ok(frames)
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
