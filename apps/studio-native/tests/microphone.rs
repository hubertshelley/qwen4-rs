//! The microphone on the machine the test runs on: an ignored test that records
//! a second from the default input and checks what came back. Run it with
//! `cargo nextest run --test microphone --run-ignored only` (macOS asks for the
//! microphone's permission the first time). CI skips it: a headless runner has
//! no microphone.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use tensa_studio_native::audio::recorder::{Recorder, rms};

#[test]
#[ignore = "needs a microphone and its permission"]
fn test_should_record_a_second_from_the_default_microphone() {
    let recorder = Recorder::start().expect("the default microphone opens");
    std::thread::sleep(Duration::from_millis(1000));
    let level = recorder.level();
    let elapsed = recorder.elapsed();
    let recording = recorder.stop().expect("the recording stops cleanly");
    let duration = recording.duration();
    println!(
        "recorded {:.2} s at {} Hz, {} channel(s): {} samples, rms {:.4}; the level was \
         {level:.4} after {:.2} s",
        duration.as_secs_f64(),
        recording.sample_rate,
        recording.channels,
        recording.samples.len(),
        rms(&recording.mono()),
        elapsed.as_secs_f64(),
    );
    assert!(
        duration >= Duration::from_millis(500),
        "a one-second recording lasted {duration:?}"
    );
    assert_ne!(recording.samples.len(), 0);
    // The WAV the transcriber takes: a header and the samples, longer than empty.
    let wav = recording.wav();
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(wav.len(), 44 + recording.mono().len() * 2);
}
