//! Safe streaming wrapper around Apple macOS `AudioToolbox.framework` `AUNewTimePitch`
//! (`kAudioUnitSubType_NewTimePitch`) and `AUVarispeed` (`kAudioUnitSubType_Varispeed`).
//!
//! This is the exact same Apple Pro Audio engine powering iMovie, Final Cut Pro, and QuickTime's
//! **Preserve Pitch** feature — combining identity phase-locked phase vocoding, group-delay
//! transient preservation, and formant-preserving pitch shifting in offline high-quality mode.
//!
//! All `unsafe` C FFI calls to CoreAudio are strictly isolated inside this crate behind a safe,
//! RAII, `Send` Rust API (`AuTimePitch`) so downstream crates remain `#![forbid(unsafe_code)]`.

#![cfg(target_os = "macos")]

mod output;

use std::{
    collections::VecDeque,
    ffi::c_void,
    fmt,
    mem::size_of,
    ptr::{self, NonNull},
};

use objc2_audio_toolbox::{
    AURenderCallbackStruct, AudioComponentDescription, AudioComponentFindNext,
    AudioComponentInstance, AudioComponentInstanceDispose, AudioComponentInstanceNew, AudioUnit,
    AudioUnitGetProperty, AudioUnitInitialize, AudioUnitRender, AudioUnitRenderActionFlags,
    AudioUnitSetParameter, AudioUnitSetProperty, AudioUnitUninitialize,
    kAudioUnitManufacturer_Apple, kAudioUnitProperty_Latency,
    kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitProperty_OfflineRender,
    kAudioUnitProperty_SetRenderCallback, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Global,
    kAudioUnitScope_Input, kAudioUnitScope_Output, kAudioUnitSubType_NewTimePitch,
    kAudioUnitSubType_Varispeed, kAudioUnitType_FormatConverter,
    kNewTimePitchParam_EnableSpectralCoherence, kNewTimePitchParam_EnableTransientPreservation,
    kNewTimePitchParam_Pitch, kNewTimePitchParam_Rate, kNewTimePitchParam_Smoothness,
    kVarispeedParam_PlaybackRate,
};
use objc2_core_audio_types::{
    AudioBuffer, AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp, AudioTimeStampFlags,
    SMPTETime, kAudioFormatFlagIsFloat, kAudioFormatFlagIsNonInterleaved, kAudioFormatFlagIsPacked,
    kAudioFormatLinearPCM,
};
pub use output::AuDefaultOutput;
use thiserror::Error;

/// Minimum allowed playback speed multiplier.
pub const MIN_SPEED: f32 = 0.5;
/// Maximum allowed playback speed multiplier.
pub const MAX_SPEED: f32 = 2.0;
/// Minimum allowed pitch shift in semitones.
pub const MIN_PITCH_SEMITONES: f32 = -6.0;
/// Maximum allowed pitch shift in semitones.
pub const MAX_PITCH_SEMITONES: f32 = 6.0;

const MAX_FRAMES_PER_SLICE: u32 = 4096;
const STREAM_RENDER_SLICE: u32 = 1024;

/// Errors returned by [`AuTimePitch`].
#[derive(Debug, Error)]
pub enum AuTimePitchError {
    /// Invalid speed, pitch, or sample rate argument.
    #[error("invalid time-pitch parameter: {0}")]
    InvalidParameter(String),

    /// Requested Apple AudioToolbox component could not be found.
    #[error("macOS AudioToolbox component not found: {0}")]
    ComponentNotFound(&'static str),

    /// Underlying CoreAudio / AudioToolbox call returned a non-zero `OSStatus`.
    #[error("AudioToolbox {op} failed with OSStatus {status}")]
    OsStatus {
        /// CoreAudio function name.
        op: &'static str,
        /// Signed 32-bit `OSStatus` error code.
        status: i32,
    },
}

#[inline]
pub(crate) fn check_status(op: &'static str, status: i32) -> Result<(), AuTimePitchError> {
    if status == 0 {
        Ok(())
    } else {
        Err(AuTimePitchError::OsStatus { op, status })
    }
}

/// Heap-pinned FIFO fed by [`AuTimePitch::push`] and consumed synchronously by the AudioUnit's
/// `AURenderCallback` during [`AudioUnitRender`].
#[derive(Default)]
struct CallbackState {
    fifo: VecDeque<f32>,
    flushing: bool,
    underruns: usize,
}

/// CoreAudio pull callback invoked synchronously on the thread calling [`AudioUnitRender`].
///
/// # Safety
/// - `in_ref_con` must be a valid pointer to a live `CallbackState` created via `Box::into_raw`,
///   with no other active Rust references while `AudioUnitRender` is executing.
/// - `io_data` must be either null or a valid `AudioBufferList` owned by CoreAudio for the call.
unsafe extern "C-unwind" fn pull_input_callback(
    in_ref_con: NonNull<c_void>,
    _io_action_flags: NonNull<AudioUnitRenderActionFlags>,
    _in_time_stamp: NonNull<AudioTimeStamp>,
    _in_bus_number: u32,
    in_number_frames: u32,
    io_data: *mut AudioBufferList,
) -> i32 {
    if io_data.is_null() {
        return -50; // paramErr
    }
    // SAFETY: `in_ref_con` is the pinned `Box<CallbackState>` owned by `AuTimePitch`.
    // No other `&mut CallbackState` exists while `AudioUnitRender` is running synchronously.
    let state = unsafe { &mut *(in_ref_con.as_ptr().cast::<CallbackState>()) };
    // SAFETY: `io_data` is non-null and points to a valid `AudioBufferList` provided by CoreAudio.
    let abl = unsafe { &mut *io_data };
    if abl.mNumberBuffers == 0 {
        return -50;
    }

    let buf = &mut abl.mBuffers[0];
    let frames = in_number_frames as usize;
    let needed_bytes = match frames.checked_mul(size_of::<f32>()) {
        Some(n) => n,
        None => return -50,
    };
    if buf.mData.is_null() || (buf.mDataByteSize as usize) < needed_bytes {
        return -50;
    }

    // SAFETY: `buf.mData` is non-null and has at least `frames * size_of::<f32>()` writable bytes
    // aligned for mono 32-bit float PCM (CoreAudio aligns audio buffers to 16 bytes).
    let dst = unsafe { std::slice::from_raw_parts_mut(buf.mData.cast::<f32>(), frames) };
    let avail = state.fifo.len();
    let take = avail.min(frames);

    for slot in dst.iter_mut().take(take) {
        *slot = state.fifo.pop_front().unwrap_or(0.0);
    }
    if take < frames {
        dst[take..].fill(0.0);
        if !state.flushing {
            state.underruns += 1;
        }
    }
    buf.mDataByteSize = needed_bytes as u32;
    0
}

/// Safe streaming interface to Apple macOS `AUNewTimePitch` (iMovie Preserve Pitch) and
/// `AUVarispeed`.
///
/// Feed arbitrary-sized 48 kHz (or any sample rate) mono `f32` PCM chunks via [`Self::push`] and
/// call [`Self::finish`] at end-of-utterance to flush the exact latency-compensated tail.
pub struct AuTimePitch {
    unit: AudioUnit,
    initialized: bool,
    cb_state: NonNull<CallbackState>,
    sample_rate: u32,
    speed: f64,
    preserve_pitch: bool,
    pitch_semitones: f32,
    passthrough: bool,
    /// Leading latency frames reported by `kAudioUnitProperty_Latency` to skip on initial output.
    latency_to_skip: usize,
    /// Input sample reserve kept in FIFO during streaming `push()` to prevent mid-speech
    /// underruns.
    stream_reserve: usize,
    total_input_frames: usize,
    total_emitted_frames: usize,
    render_sample_time: f64,
    scratch: Vec<f32>,
}

// SAFETY: `AuTimePitch` owns its `AudioComponentInstance` and heap-pinned `CallbackState`
// exclusively; all mutating methods require `&mut self` and execute synchronously on the caller's
// thread (offline AudioUnit render mode). Moving ownership across threads is safe.
unsafe impl Send for AuTimePitch {}

impl fmt::Debug for AuTimePitch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuTimePitch")
            .field("sample_rate", &self.sample_rate)
            .field("speed", &self.speed)
            .field("preserve_pitch", &self.preserve_pitch)
            .field("pitch_semitones", &self.pitch_semitones)
            .field("passthrough", &self.passthrough)
            .field("total_input_frames", &self.total_input_frames)
            .field("total_emitted_frames", &self.total_emitted_frames)
            .finish_non_exhaustive()
    }
}

impl AuTimePitch {
    /// Create a new macOS `AUNewTimePitch` (when `preserve_pitch == true`) or `AUVarispeed`
    /// (when `preserve_pitch == false`) streaming processor.
    pub fn new(
        sample_rate: u32,
        speed: f32,
        preserve_pitch: bool,
        pitch_semitones: f32,
    ) -> Result<Self, AuTimePitchError> {
        if sample_rate == 0 {
            return Err(AuTimePitchError::InvalidParameter(
                "sample_rate must be > 0".into(),
            ));
        }
        if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
            return Err(AuTimePitchError::InvalidParameter(format!(
                "speed must be finite and in {MIN_SPEED}..={MAX_SPEED}, got {speed}"
            )));
        }
        if !pitch_semitones.is_finite()
            || !(MIN_PITCH_SEMITONES..=MAX_PITCH_SEMITONES).contains(&pitch_semitones)
        {
            return Err(AuTimePitchError::InvalidParameter(format!(
                "pitch_semitones must be finite and in \
                 {MIN_PITCH_SEMITONES}..={MAX_PITCH_SEMITONES}, got {pitch_semitones}"
            )));
        }

        let passthrough = (speed - 1.0).abs() < 1e-3 && pitch_semitones.abs() < 1e-3;
        let subtype = if preserve_pitch {
            kAudioUnitSubType_NewTimePitch
        } else {
            kAudioUnitSubType_Varispeed
        };

        let mut desc = AudioComponentDescription {
            componentType: kAudioUnitType_FormatConverter,
            componentSubType: subtype,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0,
        };

        // SAFETY: `desc` is a valid initialized stack struct; null `in_component` starts search.
        let comp = unsafe { AudioComponentFindNext(ptr::null_mut(), NonNull::from(&mut desc)) };
        if comp.is_null() {
            return Err(AuTimePitchError::ComponentNotFound(if preserve_pitch {
                "AUNewTimePitch"
            } else {
                "AUVarispeed"
            }));
        }

        let mut instance: AudioComponentInstance = ptr::null_mut();
        // SAFETY: `comp` is non-null (checked above); `instance` is a valid out-pointer.
        let status = unsafe { AudioComponentInstanceNew(comp, NonNull::from(&mut instance)) };
        check_status("AudioComponentInstanceNew", status)?;
        if instance.is_null() {
            return Err(AuTimePitchError::ComponentNotFound(
                "AudioComponentInstanceNew returned null",
            ));
        }

        let cb_raw = Box::into_raw(Box::new(CallbackState::default()));
        let cb_state = match NonNull::new(cb_raw) {
            Some(p) => p,
            None => {
                // SAFETY: `instance` was created by `AudioComponentInstanceNew` and not yet
                // disposed.
                unsafe {
                    let _ = AudioComponentInstanceDispose(instance);
                }
                return Err(AuTimePitchError::InvalidParameter(
                    "failed to allocate callback state".into(),
                ));
            }
        };

        // Construct `Self` immediately so `Drop` guarantees cleanup on any subsequent error!
        let mut this = Self {
            unit: instance,
            initialized: false,
            cb_state,
            sample_rate,
            speed: f64::from(speed),
            preserve_pitch,
            pitch_semitones,
            passthrough,
            latency_to_skip: 0,
            stream_reserve: 8192,
            total_input_frames: 0,
            total_emitted_frames: 0,
            render_sample_time: 0.0,
            scratch: vec![0.0; STREAM_RENDER_SLICE as usize],
        };

        this.configure()?;
        Ok(this)
    }

    fn configure(&mut self) -> Result<(), AuTimePitchError> {
        let asbd = AudioStreamBasicDescription {
            mSampleRate: f64::from(self.sample_rate),
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat
                | kAudioFormatFlagIsPacked
                | kAudioFormatFlagIsNonInterleaved,
            mBytesPerPacket: size_of::<f32>() as u32,
            mFramesPerPacket: 1,
            mBytesPerFrame: size_of::<f32>() as u32,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 32,
            mReserved: 0,
        };

        // Configure mono f32 stream format on BOTH input and output scopes (required by Apple).
        self.set_property(
            kAudioUnitProperty_StreamFormat,
            kAudioUnitScope_Input,
            0,
            &asbd,
        )?;
        self.set_property(
            kAudioUnitProperty_StreamFormat,
            kAudioUnitScope_Output,
            0,
            &asbd,
        )?;

        // Maximum slice size and offline high-quality render mode (supported by AUNewTimePitch).
        self.set_property(
            kAudioUnitProperty_MaximumFramesPerSlice,
            kAudioUnitScope_Global,
            0,
            &MAX_FRAMES_PER_SLICE,
        )?;
        if self.preserve_pitch {
            let offline: u32 = 1;
            self.set_property(
                kAudioUnitProperty_OfflineRender,
                kAudioUnitScope_Global,
                0,
                &offline,
            )?;
        }

        // Register pull input callback pointing to our heap-pinned `CallbackState`.
        let cb_struct = AURenderCallbackStruct {
            inputProc: Some(pull_input_callback),
            inputProcRefCon: self.cb_state.as_ptr().cast::<c_void>(),
        };
        self.set_property(
            kAudioUnitProperty_SetRenderCallback,
            kAudioUnitScope_Input,
            0,
            &cb_struct,
        )?;

        // Initialize the AudioUnit before setting parameters and querying latency.
        // SAFETY: `self.unit` is a valid, uninitialized AudioUnit instance.
        check_status("AudioUnitInitialize", unsafe {
            AudioUnitInitialize(self.unit)
        })?;
        self.initialized = true;

        if self.preserve_pitch {
            // Exact iMovie / Final Cut Pro `AUNewTimePitch` configuration:
            // Peak locking (spectral coherence) ON + group-delay transient preservation ON.
            self.set_param(kNewTimePitchParam_Rate, self.speed as f32)?;
            self.set_param(kNewTimePitchParam_Pitch, self.pitch_semitones * 100.0)?;
            self.set_param(kNewTimePitchParam_Smoothness, 12.0)?;
            self.set_param(kNewTimePitchParam_EnableSpectralCoherence, 1.0)?;
            self.set_param(kNewTimePitchParam_EnableTransientPreservation, 1.0)?;
        } else {
            // In `AUVarispeed`, `PlaybackRate` and `PlaybackCents` alias the same underlying
            // varispeed ratio, so combine `speed` and `pitch_semitones` into a single rate.
            let combined_rate = self.speed * 2.0_f64.powf(f64::from(self.pitch_semitones) / 12.0);
            self.speed = combined_rate;
            self.set_param(kVarispeedParam_PlaybackRate, combined_rate as f32)?;
        }

        // Query internal lookahead latency so we trim leading priming silence accurately.
        let mut latency_secs = 0.0_f64;
        let mut size = size_of::<f64>() as u32;
        // SAFETY: `self.unit` is initialized; `latency_secs` and `size` are valid stack pointers.
        let lat_status = unsafe {
            AudioUnitGetProperty(
                self.unit,
                kAudioUnitProperty_Latency,
                kAudioUnitScope_Global,
                0,
                NonNull::from(&mut latency_secs).cast::<c_void>(),
                NonNull::from(&mut size),
            )
        };
        let latency_frames = if lat_status == 0 && latency_secs.is_finite() && latency_secs > 0.0 {
            (latency_secs * f64::from(self.sample_rate)).round() as usize
        } else {
            0
        };
        self.latency_to_skip = latency_frames;
        // Keep a comfortable lookahead reserve in the FIFO during streaming `push()` so
        // `AUNewTimePitch` never pulls zeros mid-utterance.
        let lookahead_in = ((latency_frames as f64) * self.speed).ceil() as usize;
        self.stream_reserve = (lookahead_in + 4096).max(8192);

        Ok(())
    }

    fn set_property<T>(
        &mut self,
        id: u32,
        scope: u32,
        element: u32,
        value: &T,
    ) -> Result<(), AuTimePitchError> {
        // SAFETY: `self.unit` is a valid AudioUnit; `value` is a live reference of `size_of::<T>()`
        // bytes copied synchronously by CoreAudio.
        let status = unsafe {
            AudioUnitSetProperty(
                self.unit,
                id,
                scope,
                element,
                ptr::from_ref(value).cast::<c_void>(),
                size_of::<T>() as u32,
            )
        };
        check_status("AudioUnitSetProperty", status)
    }

    fn set_param(&mut self, id: u32, value: f32) -> Result<(), AuTimePitchError> {
        // SAFETY: `self.unit` is a valid initialized AudioUnit.
        let status =
            unsafe { AudioUnitSetParameter(self.unit, id, kAudioUnitScope_Global, 0, value, 0) };
        check_status("AudioUnitSetParameter", status)
    }

    /// Returns `true` when `speed == 1.0` and `pitch_semitones == 0.0` (no DSP required).
    #[must_use]
    pub fn is_passthrough(&self) -> bool {
        self.passthrough
    }

    /// Feed a chunk of mono `f32` PCM samples and return all seamlessly processed output frames
    /// ready now.
    pub fn push(&mut self, chunk: &[f32]) -> Result<Vec<f32>, AuTimePitchError> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        if self.passthrough {
            return Ok(chunk.to_vec());
        }

        // Scoped borrow of `cb_state` ends BEFORE `render_slice()` invokes `AudioUnitRender`.
        let mut avail = {
            // SAFETY: `self.cb_state` is owned by `self` and no render call is active right now.
            let state = unsafe { self.cb_state.as_mut() };
            state.fifo.extend(chunk.iter().copied());
            state.fifo.len()
        };
        self.total_input_frames += chunk.len();

        let mut out = Vec::new();
        while avail > self.stream_reserve {
            let excess_in = avail - self.stream_reserve;
            let max_out = ((excess_in as f64) / self.speed).floor() as u32;
            if max_out < 512 {
                break;
            }
            let frames = max_out.min(STREAM_RENDER_SLICE);
            self.render_slice(frames, &mut out)?;
            // SAFETY: `AudioUnitRender` has returned; safe to read FIFO length.
            avail = unsafe { self.cb_state.as_ref().fifo.len() };
        }
        Ok(out)
    }

    /// Flush all buffered samples cleanly at end-of-utterance, matching exact expected output
    /// duration (`total_input_frames / speed`) without trailing silence.
    pub fn finish(&mut self) -> Result<Vec<f32>, AuTimePitchError> {
        if self.passthrough || self.total_input_frames == 0 {
            return Ok(Vec::new());
        }

        {
            // SAFETY: `self.cb_state` is owned by `self` and no render call is active right now.
            let state = unsafe { self.cb_state.as_mut() };
            state.flushing = true;
        }

        let target_total = ((self.total_input_frames as f64) / self.speed).round() as usize;
        let mut out = Vec::new();
        while self.total_emitted_frames < target_total {
            let remaining = target_total - self.total_emitted_frames;
            // Always pull enough to finish draining any remaining `latency_to_skip` plus tail.
            let pull = (remaining + self.latency_to_skip).min(STREAM_RENDER_SLICE as usize) as u32;
            self.render_slice(pull.max(1), &mut out)?;
        }

        let overshoot = self.total_emitted_frames.saturating_sub(target_total);
        if overshoot > 0 && overshoot <= out.len() {
            out.truncate(out.len() - overshoot);
            self.total_emitted_frames -= overshoot;
        }
        Ok(out)
    }

    fn render_slice(&mut self, frames: u32, out: &mut Vec<f32>) -> Result<(), AuTimePitchError> {
        let n = frames as usize;
        if self.scratch.len() < n {
            self.scratch.resize(n, 0.0);
        }
        self.scratch[..n].fill(0.0);

        let mut flags = AudioUnitRenderActionFlags(0);
        let mut ts = AudioTimeStamp {
            mSampleTime: self.render_sample_time,
            mHostTime: 0,
            mRateScalar: 0.0,
            mWordClockTime: 0,
            mSMPTETime: SMPTETime {
                mSubframes: 0,
                mSubframeDivisor: 0,
                mCounter: 0,
                mType: objc2_core_audio_types::SMPTETimeType::Type24,
                mFlags: objc2_core_audio_types::SMPTETimeFlags(0),
                mHours: 0,
                mMinutes: 0,
                mSeconds: 0,
                mFrames: 0,
            },
            mFlags: AudioTimeStampFlags::SampleTimeValid,
            mReserved: 0,
        };

        let mut abl = AudioBufferList {
            mNumberBuffers: 1,
            mBuffers: [AudioBuffer {
                mNumberChannels: 1,
                mDataByteSize: (n * size_of::<f32>()) as u32,
                mData: self.scratch.as_mut_ptr().cast::<c_void>(),
            }],
        };

        // SAFETY: `self.unit` is initialized; `flags`, `ts`, and `abl` are valid stack structs,
        // and `self.scratch` has at least `n` writable `f32` elements for the entire call.
        // No Rust reference to `self.cb_state` is held during this call.
        let status = unsafe {
            AudioUnitRender(
                self.unit,
                &mut flags,
                NonNull::from(&mut ts),
                0,
                frames,
                NonNull::from(&mut abl),
            )
        };
        check_status("AudioUnitRender", status)?;
        self.render_sample_time += f64::from(frames);

        // Trim leading priming silence equal to reported `kAudioUnitProperty_Latency`.
        let skip = self.latency_to_skip.min(n);
        self.latency_to_skip -= skip;
        if skip < n {
            let valid = &self.scratch[skip..n];
            out.reserve(valid.len());
            for &s in valid {
                out.push(s.clamp(-1.0, 1.0));
            }
            self.total_emitted_frames += valid.len();
        }
        Ok(())
    }
}

impl Drop for AuTimePitch {
    fn drop(&mut self) {
        if self.initialized {
            // SAFETY: `self.unit` was successfully initialized by `AudioUnitInitialize`.
            unsafe {
                let _ = AudioUnitUninitialize(self.unit);
            }
        }
        // SAFETY: `self.unit` was created by `AudioComponentInstanceNew` and is disposed exactly
        // once here, BEFORE freeing `self.cb_state`.
        unsafe {
            let _ = AudioComponentInstanceDispose(self.unit);
        }
        // SAFETY: `self.cb_state` was created via `Box::into_raw` and the AudioUnit referencing it
        // has already been disposed above.
        unsafe {
            let _ = Box::from_raw(self.cb_state.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate_sine_hz(samples: &[f32], sample_rate: u32) -> f32 {
        let start = samples.len() / 4;
        let end = samples.len() * 3 / 4;
        let slice = &samples[start..end];
        let mut crossings = 0usize;
        for w in slice.windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        (crossings as f32) * (sample_rate as f32) / (slice.len() as f32)
    }

    #[test]
    fn test_should_preserve_pitch_with_apple_aunewtimepitch_streaming() {
        let sr = 48_000u32;
        let f0 = 220.0_f32;
        let input: Vec<f32> = (0..(sr * 2))
            .map(|i| (2.0 * std::f32::consts::PI * f0 * (i as f32) / (sr as f32)).sin() * 0.5)
            .collect();

        // 1. Preserve Pitch ON, 1.2x, 0 st -> F0 stays ~220 Hz, exact 1.2x duration, zero clicks
        let mut tp = AuTimePitch::new(sr, 1.2, true, 0.0).expect("AUNewTimePitch init");
        let mut out = Vec::new();
        for c in input.chunks(12_800) {
            out.extend(tp.push(c).expect("push ok"));
        }
        out.extend(tp.finish().expect("finish ok"));

        let expected_len = (input.len() as f64 / 1.2).round() as usize;
        assert_eq!(out.len(), expected_len);
        let hz = estimate_sine_hz(&out, sr);
        assert!(
            (hz - f0).abs() < 4.0,
            "AUNewTimePitch preserve_pitch=true should keep F0 ~{f0} Hz, got {hz}"
        );

        let max_d2 = out[2000..out.len() - 2000]
            .windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_d2 < 0.02,
            "unexpected click in AUNewTimePitch: max_d2={max_d2}"
        );

        // SAFETY: `tp` is idle after `finish()`; reading `underruns` verifies zero mid-stream
        // FIFO starvation during `push()`.
        let underruns = unsafe { tp.cb_state.as_ref().underruns };
        assert_eq!(underruns, 0, "mid-stream FIFO underruns must be zero");
    }

    #[test]
    fn test_should_shift_pitch_and_varispeed_accurately() {
        let sr = 48_000u32;
        let f0 = 220.0_f32;
        let input: Vec<f32> = (0..(sr * 2))
            .map(|i| (2.0 * std::f32::consts::PI * f0 * (i as f32) / (sr as f32)).sin() * 0.5)
            .collect();

        // 1. Preserve Pitch ON + -2 semitones at 1.2x -> F0 ~196 Hz
        let mut tp_down = AuTimePitch::new(sr, 1.2, true, -2.0).expect("init -2st");
        let mut out_down = tp_down.push(&input).expect("push");
        out_down.extend(tp_down.finish().expect("finish"));
        let expected_hz = f0 * 2.0_f32.powf(-2.0 / 12.0);
        let hz_down = estimate_sine_hz(&out_down, sr);
        assert!(
            (hz_down - expected_hz).abs() < 5.0,
            "expected ~{expected_hz} Hz, got {hz_down}"
        );

        // 2. Preserve Pitch OFF (AUVarispeed) at 1.2x -> F0 ~264 Hz
        let mut tp_var = AuTimePitch::new(sr, 1.2, false, 0.0).expect("init varispeed");
        let mut out_var = tp_var.push(&input).expect("push");
        out_var.extend(tp_var.finish().expect("finish"));
        let hz_var = estimate_sine_hz(&out_var, sr);
        assert!(
            (hz_var - f0 * 1.2).abs() < 5.0,
            "AUVarispeed should raise F0 to ~{} Hz, got {hz_var}",
            f0 * 1.2
        );

        // 3. Invalid params rejected
        assert!(AuTimePitch::new(sr, 0.1, true, 0.0).is_err());
        assert!(AuTimePitch::new(sr, 1.0, true, 9.0).is_err());
        assert!(AuTimePitch::new(0, 1.0, true, 0.0).is_err());
    }
}
