//! Cross-platform streaming time-stretch & pitch-shift processor for VoxCPM2.
//!
//! Uses Apple `AudioToolbox.framework` (`AUNewTimePitch` / `AUVarispeed`) on macOS and a portable
//! pure-Rust streaming resampler on non-macOS hosts (such as Linux CUDA servers).

#[cfg(not(target_os = "macos"))]
mod fallback;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
mod output;

#[cfg(not(target_os = "macos"))]
pub use fallback::AuTimePitch;
#[cfg(target_os = "macos")]
pub use macos::AuTimePitch;
#[cfg(target_os = "macos")]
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

#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn check_status(op: &'static str, status: i32) -> Result<(), AuTimePitchError> {
    if status == 0 {
        Ok(())
    } else {
        Err(AuTimePitchError::OsStatus { op, status })
    }
}
