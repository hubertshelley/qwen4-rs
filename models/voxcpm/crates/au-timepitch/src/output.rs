//! Safe real-time streaming audio playback via Apple macOS `AudioToolbox.framework`
//! `kAudioUnitSubType_DefaultOutput` (available since macOS 10.6 — zero `cpal` / macOS 14.2+
//! CoreAudio process-tap symbol dependencies).

#![cfg(target_os = "macos")]

use std::{
    collections::VecDeque,
    ffi::c_void,
    fmt,
    mem::size_of,
    ptr::{self, NonNull},
    sync::Mutex,
};

use objc2_audio_toolbox::{
    AURenderCallbackStruct, AudioComponentDescription, AudioComponentFindNext,
    AudioComponentInstance, AudioComponentInstanceDispose, AudioComponentInstanceNew,
    AudioOutputUnitStart, AudioOutputUnitStop, AudioUnit, AudioUnitInitialize,
    AudioUnitSetProperty, AudioUnitUninitialize, kAudioUnitManufacturer_Apple,
    kAudioUnitProperty_SetRenderCallback, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input,
    kAudioUnitSubType_DefaultOutput, kAudioUnitType_Output,
};
use objc2_core_audio_types::{
    AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp, kAudioFormatFlagIsFloat,
    kAudioFormatFlagIsNonInterleaved, kAudioFormatFlagIsPacked, kAudioFormatLinearPCM,
};

use crate::{AuTimePitchError, check_status};

struct OutputCallbackState {
    queue: Mutex<VecDeque<f32>>,
}

/// CoreAudio real-time pull callback invoked by the system `DefaultOutput` AudioUnit.
///
/// # Safety
/// - `in_ref_con` must point to a live `OutputCallbackState` owned by `AuDefaultOutput`.
/// - `io_data` must be either null or a valid `AudioBufferList` supplied by CoreAudio.
unsafe extern "C-unwind" fn output_render_callback(
    in_ref_con: NonNull<c_void>,
    _io_action_flags: NonNull<objc2_audio_toolbox::AudioUnitRenderActionFlags>,
    _in_time_stamp: NonNull<AudioTimeStamp>,
    _in_bus_number: u32,
    in_number_frames: u32,
    io_data: *mut AudioBufferList,
) -> i32 {
    if io_data.is_null() {
        return -50;
    }
    // SAFETY: `in_ref_con` points to the heap-pinned `OutputCallbackState` owned by
    // `AuDefaultOutput`, which stops and disposes the AudioUnit before freeing it.
    let state = unsafe { &*(in_ref_con.as_ptr().cast::<OutputCallbackState>()) };
    // SAFETY: `io_data` is non-null and points to a valid `AudioBufferList` from CoreAudio.
    let abl = unsafe { &mut *io_data };
    if abl.mNumberBuffers == 0 {
        return -50;
    }

    let frames = in_number_frames as usize;
    let needed_bytes = match frames.checked_mul(size_of::<f32>()) {
        Some(n) => n,
        None => return -50,
    };

    let buf = &mut abl.mBuffers[0];
    if buf.mData.is_null() || (buf.mDataByteSize as usize) < needed_bytes {
        return -50;
    }

    // SAFETY: `buf.mData` is non-null and has at least `frames` writable `f32` samples.
    let dst = unsafe { std::slice::from_raw_parts_mut(buf.mData.cast::<f32>(), frames) };
    if let Ok(mut guard) = state.queue.lock() {
        let take = guard.len().min(frames);
        for slot in dst.iter_mut().take(take) {
            *slot = guard.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
        }
        if take < frames {
            dst[take..].fill(0.0);
        }
    } else {
        dst.fill(0.0);
    }
    buf.mDataByteSize = needed_bytes as u32;
    0
}

/// Safe streaming mono `f32` PCM player backed by macOS `AudioToolbox` `DefaultOutput` AudioUnit.
///
/// CoreAudio natively handles hardware sample-rate conversion and mono-to-stereo routing for any
/// active output device (built-in speakers, AirPods, USB DAC, etc.) on macOS 10.6 through 27+.
pub struct AuDefaultOutput {
    unit: AudioUnit,
    initialized: bool,
    started: bool,
    cb_state: NonNull<OutputCallbackState>,
    sample_rate: u32,
}

// SAFETY: `AuDefaultOutput` owns the `AudioUnit` exclusively and synchronizes sample queue access
// with `Mutex<VecDeque<f32>>`. Moving ownership across threads is safe.
unsafe impl Send for AuDefaultOutput {}

impl fmt::Debug for AuDefaultOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuDefaultOutput")
            .field("sample_rate", &self.sample_rate)
            .field("started", &self.started)
            .field("queued_samples", &self.queued_samples())
            .finish_non_exhaustive()
    }
}

impl AuDefaultOutput {
    /// Opens and starts the default macOS audio output device accepting mono `f32` PCM at
    /// `sample_rate` Hz.
    ///
    /// # Errors
    /// Returns [`AuTimePitchError`] if `sample_rate == 0` or CoreAudio setup fails.
    pub fn open(sample_rate: u32) -> Result<Self, AuTimePitchError> {
        if sample_rate == 0 {
            return Err(AuTimePitchError::InvalidParameter(
                "sample_rate must be > 0".into(),
            ));
        }

        let mut desc = AudioComponentDescription {
            componentType: kAudioUnitType_Output,
            componentSubType: kAudioUnitSubType_DefaultOutput,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0,
        };

        // SAFETY: `desc` is a valid stack struct; null `in_component` starts the search.
        let comp = unsafe { AudioComponentFindNext(ptr::null_mut(), NonNull::from(&mut desc)) };
        if comp.is_null() {
            return Err(AuTimePitchError::ComponentNotFound("DefaultOutput"));
        }

        let mut instance: AudioComponentInstance = ptr::null_mut();
        // SAFETY: `comp` is non-null (verified above); `instance` is a valid out-pointer.
        let status = unsafe { AudioComponentInstanceNew(comp, NonNull::from(&mut instance)) };
        check_status("AudioComponentInstanceNew", status)?;
        if instance.is_null() {
            return Err(AuTimePitchError::ComponentNotFound(
                "AudioComponentInstanceNew returned null",
            ));
        }

        let cb_raw = Box::into_raw(Box::new(OutputCallbackState {
            queue: Mutex::new(VecDeque::with_capacity(96_000)),
        }));
        let cb_state = match NonNull::new(cb_raw) {
            Some(p) => p,
            None => {
                // SAFETY: `instance` was created by `AudioComponentInstanceNew` and not disposed.
                unsafe {
                    let _ = AudioComponentInstanceDispose(instance);
                }
                return Err(AuTimePitchError::InvalidParameter(
                    "failed to allocate output callback state".into(),
                ));
            }
        };

        let mut this = Self {
            unit: instance,
            initialized: false,
            started: false,
            cb_state,
            sample_rate,
        };

        let asbd = AudioStreamBasicDescription {
            mSampleRate: f64::from(sample_rate),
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

        // SAFETY: `this.unit` is a valid AudioUnit; `asbd` is a live value copied by CoreAudio.
        let fmt_status = unsafe {
            AudioUnitSetProperty(
                this.unit,
                kAudioUnitProperty_StreamFormat,
                kAudioUnitScope_Input,
                0,
                ptr::from_ref(&asbd).cast::<c_void>(),
                size_of::<AudioStreamBasicDescription>() as u32,
            )
        };
        check_status("AudioUnitSetProperty(StreamFormat)", fmt_status)?;

        let cb_struct = AURenderCallbackStruct {
            inputProc: Some(output_render_callback),
            inputProcRefCon: this.cb_state.as_ptr().cast::<c_void>(),
        };
        // SAFETY: `this.unit` is valid; `cb_struct` points to `this.cb_state` which outlives unit.
        let cb_status = unsafe {
            AudioUnitSetProperty(
                this.unit,
                kAudioUnitProperty_SetRenderCallback,
                kAudioUnitScope_Input,
                0,
                ptr::from_ref(&cb_struct).cast::<c_void>(),
                size_of::<AURenderCallbackStruct>() as u32,
            )
        };
        check_status("AudioUnitSetProperty(SetRenderCallback)", cb_status)?;

        // SAFETY: `this.unit` is valid and configured.
        check_status("AudioUnitInitialize", unsafe {
            AudioUnitInitialize(this.unit)
        })?;
        this.initialized = true;

        // SAFETY: `this.unit` is initialized.
        check_status("AudioOutputUnitStart", unsafe {
            AudioOutputUnitStart(this.unit)
        })?;
        this.started = true;

        Ok(this)
    }

    /// Configured input PCM sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Enqueues mono `f32` PCM samples for real-time playback.
    ///
    /// # Errors
    /// Returns [`AuTimePitchError::InvalidParameter`] if the internal queue mutex was poisoned.
    pub fn push(&self, samples: &[f32]) -> Result<(), AuTimePitchError> {
        if samples.is_empty() {
            return Ok(());
        }
        // SAFETY: `self.cb_state` is owned by `self` and lives until `Drop`.
        let state = unsafe { self.cb_state.as_ref() };
        let mut guard = state.queue.lock().map_err(|_| {
            AuTimePitchError::InvalidParameter("audio output queue lock poisoned".into())
        })?;
        guard.extend(samples.iter().copied());
        Ok(())
    }

    /// Number of queued samples not yet pulled by the hardware render callback.
    #[must_use]
    pub fn queued_samples(&self) -> usize {
        // SAFETY: `self.cb_state` is owned by `self` and lives until `Drop`.
        let state = unsafe { self.cb_state.as_ref() };
        state.queue.lock().map(|q| q.len()).unwrap_or(0)
    }
}

impl Drop for AuDefaultOutput {
    fn drop(&mut self) {
        if self.started {
            // SAFETY: `self.unit` was started by `AudioOutputUnitStart`; stopping ensures CoreAudio
            // no longer invokes `output_render_callback` before we free `cb_state`.
            unsafe {
                let _ = AudioOutputUnitStop(self.unit);
            }
        }
        if self.initialized {
            // SAFETY: `self.unit` was initialized by `AudioUnitInitialize`.
            unsafe {
                let _ = AudioUnitUninitialize(self.unit);
            }
        }
        // SAFETY: `self.unit` was created by `AudioComponentInstanceNew`.
        unsafe {
            let _ = AudioComponentInstanceDispose(self.unit);
        }
        // SAFETY: `self.cb_state` was allocated via `Box::into_raw` and the AudioUnit referencing
        // it has been stopped and disposed above.
        unsafe {
            let _ = Box::from_raw(self.cb_state.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_reject_zero_sample_rate_for_default_output() {
        assert!(matches!(
            AuDefaultOutput::open(0),
            Err(AuTimePitchError::InvalidParameter(_))
        ));
    }
}
