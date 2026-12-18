//! A `multipart/form-data` body, as the transcription endpoints take it:
//! a few fields and a file, with a boundary of our own. Written by hand, as
//! the platform's `fetch` takes the body as bytes and the content type
//! complete.

use std::io::Write as _;

/// A body being built.
#[derive(Debug)]
pub struct Multipart {
    boundary: String,
    body: Vec<u8>,
}

impl Default for Multipart {
    fn default() -> Self {
        Self::new()
    }
}

impl Multipart {
    /// An empty body with a boundary nobody else is likely to use.
    #[must_use]
    pub fn new() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed);
        let time = crate::api::dto::unix_millis();
        Self {
            boundary: format!("tensa-studio-{time:x}-{count:x}"),
            body: Vec::new(),
        }
    }

    /// A text field.
    #[must_use]
    pub fn field(mut self, name: &str, value: &str) -> Self {
        let _ = write!(
            self.body,
            "--{}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n",
            self.boundary
        );
        self
    }

    /// A file field.
    #[must_use]
    pub fn file(mut self, name: &str, file_name: &str, content_type: &str, bytes: &[u8]) -> Self {
        let _ = write!(
            self.body,
            "--{}\r\nContent-Disposition: form-data; name=\"{name}\"; \
             filename=\"{file_name}\"\r\nContent-Type: {content_type}\r\n\r\n",
            self.boundary
        );
        self.body.extend_from_slice(bytes);
        self.body.extend_from_slice(b"\r\n");
        self
    }

    /// The body, and the `Content-Type` to send it with.
    #[must_use]
    pub fn finish(mut self) -> (String, Vec<u8>) {
        let _ = write!(self.body, "--{}--\r\n", self.boundary);
        (
            format!("multipart/form-data; boundary={}", self.boundary),
            self.body,
        )
    }
}

/// The content type of an audio file by its extension, as a form gives it.
#[must_use]
pub fn audio_content_type(file_name: &str) -> &'static str {
    let extension = file_name
        .rsplit_once('.')
        .map_or_else(String::new, |(_, extension)| extension.to_ascii_lowercase());
    match extension.as_str() {
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "m4a" | "mp4" | "aac" => "audio/mp4",
        "flac" => "audio/flac",
        "ogg" | "oga" => "audio/ogg",
        "webm" => "audio/webm",
        "opus" => "audio/opus",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_write_fields_and_a_file_between_boundaries() {
        let (content_type, body) = Multipart::new()
            .field("language", "en")
            .file("file", "clip.wav", "audio/wav", b"RIFF")
            .finish();
        assert!(content_type.starts_with("multipart/form-data; boundary=tensa-studio-"));
        let boundary = content_type.rsplit('=').next().unwrap();
        let text = String::from_utf8(body).unwrap();
        assert!(text.starts_with(&format!("--{boundary}\r\n")));
        assert!(text.contains("name=\"language\"\r\n\r\nen\r\n"));
        assert!(text.contains(
            "name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n"
        ));
        assert!(text.ends_with(&format!("--{boundary}--\r\n")));
    }

    #[test]
    fn test_should_name_the_content_type_of_an_audio_file() {
        assert_eq!(audio_content_type("a.WAV"), "audio/wav");
        assert_eq!(audio_content_type("a.m4a"), "audio/mp4");
        assert_eq!(audio_content_type("a.unknown"), "application/octet-stream");
    }
}
