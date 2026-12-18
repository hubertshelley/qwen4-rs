//! Fetching a URL to a local file, once: the platform players (`AVPlayer` and
//! its kin) ask for byte ranges when streaming a remote source, and the tensa
//! server answers every artifact request with the whole body, which macOS's
//! player then fails to load ("Operation Stopped"). A clip is downloaded to
//! the temporary directory and played as a file from there.

use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

use nsh_core::prelude::HttpRequest;

use super::client::{self, ApiError, ApiResult};
use crate::store;

/// How many times each URL was told to be [`bust`]ed: a URL fetched after
/// its bust is kept under a new name, so what it gives now is had, not what
/// it gave the first time.
static BUSTS: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();

/// The busts so far, made on first use.
fn busts() -> &'static Mutex<HashMap<String, u64>> {
    BUSTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Forgets what `url` gave before: the next [`cached`] of it fetches it
/// again. For an artifact that is written anew under the same path (a
/// dataset clip's take, re-recorded), as the web Studio's `?v=` does.
pub fn bust(url: &str) {
    if let Ok(mut busts) = busts().lock() {
        let count = busts.entry(url.to_owned()).or_default();
        *count = count.saturating_add(1);
    }
}

/// The cache key of `url`: its hash, and its busts after the first.
fn key_of(url: &str) -> String {
    let busts = busts()
        .lock()
        .map_or(0, |busts| busts.get(url).copied().unwrap_or(0));
    format!("tensa-clip-{:016x}{busts:x}", hash(url))
}

/// The temporary file `url` is kept in, the first time fetched; its type
/// (the extension the player reads) comes from the response's.
///
/// # Errors
///
/// As [`client::health`]: no response, an error status, or a file that cannot
/// be written.
pub async fn cached(url: &str) -> ApiResult<PathBuf> {
    let dir = std::env::temp_dir();
    let key = key_of(url);
    if let Some(found) = existing(&dir, &key).await {
        return Ok(found);
    }
    let request = HttpRequest::new("GET", url);
    let request = store::auth_headers()
        .into_iter()
        .fold(request, |request, (name, value)| {
            request.header(name, value)
        });
    let response = client::send(request).await?;
    let extension = extension_for(response.header("content-type"));
    let path = dir.join(format!("{key}.{extension}"));
    tokio::fs::write(&path, &response.body)
        .await
        .map_err(|error| ApiError::Network(format!("could not keep the clip: {error}")))?;
    Ok(path)
}

fn hash(url: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    url.hash(&mut hasher);
    hasher.finish()
}

/// The cached file for `key`, whatever extension the first fetch gave it.
async fn existing(dir: &Path, key: &str) -> Option<PathBuf> {
    let prefix = format!("{key}.");
    let mut entries = tokio::fs::read_dir(dir).await.ok()?;
    while let Ok(Some(entry)) = entries.next_entry().await {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with(&prefix) {
            return Some(entry.path());
        }
    }
    None
}

fn extension_for(content_type: Option<&str>) -> &'static str {
    let kind = content_type.unwrap_or_default().to_ascii_lowercase();
    if kind.contains("wav") {
        "wav"
    } else if kind.contains("mpeg") || kind.contains("mp3") {
        "mp3"
    } else if kind.contains("mp4") {
        "mp4"
    } else if kind.contains("m4a") || kind.contains("aac") {
        "m4a"
    } else if kind.contains("svg") {
        "svg"
    } else {
        "bin"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_read_the_extension_of_a_clip() {
        assert_eq!(extension_for(Some("audio/wav")), "wav");
        assert_eq!(extension_for(Some("video/mp4")), "mp4");
        assert_eq!(extension_for(Some("audio/mpeg")), "mp3");
        assert_eq!(extension_for(None), "bin");
        assert_eq!(extension_for(Some("image/svg+xml")), "svg");
    }

    #[test]
    fn test_should_name_a_clip_file_from_its_url() {
        let a = hash("http://127.0.0.1:8420/v1/artifacts/abc");
        let b = hash("http://127.0.0.1:8420/v1/artifacts/abc");
        let c = hash("http://127.0.0.1:8420/v1/artifacts/xyz");
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn test_should_key_a_busted_clip_apart_from_its_earlier_take() {
        let url = "http://127.0.0.1:8420/v1/audio/datasets/d/clips/k/audio";
        let first = key_of(url);
        assert_eq!(first, key_of(url));
        bust(url);
        let again = key_of(url);
        assert_ne!(first, again);
        assert_eq!(again, key_of(url), "one bust, one new key");
        bust(url);
        assert_ne!(again, key_of(url));
        // Another clip keeps its own key.
        assert_ne!(key_of("http://127.0.0.1:8420/other"), again);
    }
}
