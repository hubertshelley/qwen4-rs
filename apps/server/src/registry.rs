//! Local runtime endpoint registry (`clade:DES-417`).
//!
//! Atomically writes `<endpoints_dir>/qwen4-<pid>.json` once the Metal inference actor is ready
//! and the TCP listener has bound (including ephemeral fallback ports), removing the file on
//! graceful shutdown so desktop apps (such as Sona) can attach without duplicating 20+ GiB model
//! weights in unified memory.

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tokio::fs;
use tracing::warn;

/// Default owner tag when `LOCAL_AI_MANAGED_BY` is unset.
const DEFAULT_MANAGED_BY: &str = "external";

/// JSON record written into the shared local runtime endpoint directory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EndpointRecord {
    /// Protocol schema version (`1`).
    pub schema_version: u32,
    /// Service identifier (`"qwen4"`).
    pub service: String,
    /// OS process ID.
    pub pid: u32,
    /// Reachable loopback base URL (e.g. `http://127.0.0.1:8080`).
    pub url: String,
    /// Loaded model directory name or primary alias.
    pub model: String,
    /// Runtime variant / hardware tag.
    pub variant: String,
    /// Advertised endpoint capabilities.
    pub capabilities: Vec<String>,
    /// Owner tag (`"external"` for user-launched, `"sona"` for managed sidecar).
    pub managed_by: String,
    /// Unix epoch seconds when the server became ready.
    pub started_at_unix_s: u64,
}

/// RAII guard that removes the registered endpoint JSON file on server shutdown.
#[derive(Debug)]
pub struct EndpointRegistryGuard {
    path: PathBuf,
}

impl EndpointRegistryGuard {
    /// Resolves the shared endpoints directory (`LOCAL_AI_ENDPOINTS_DIR` override or macOS
    /// `~/Library/Application Support/local-ai/endpoints`).
    #[must_use]
    pub fn default_dir() -> PathBuf {
        if let Ok(override_dir) = std::env::var("LOCAL_AI_ENDPOINTS_DIR") {
            let trimmed = override_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("local-ai")
            .join("endpoints")
    }

    /// Atomically registers `bound_addr` in [`Self::default_dir()`].
    ///
    /// # Errors
    /// Returns an I/O error if the directory cannot be created or the file cannot be written.
    pub async fn register(
        bound_addr: SocketAddr,
        model: impl Into<String>,
        variant: impl Into<String>,
        has_llguidance: bool,
    ) -> std::io::Result<Self> {
        Self::register_in(
            &Self::default_dir(),
            bound_addr,
            model,
            variant,
            has_llguidance,
        )
        .await
    }

    /// Atomically registers `bound_addr` inside an explicit directory (primarily for tests).
    ///
    /// # Errors
    /// Returns an I/O error if the directory cannot be created or the file cannot be written.
    pub async fn register_in(
        dir: &Path,
        bound_addr: SocketAddr,
        model: impl Into<String>,
        variant: impl Into<String>,
        has_llguidance: bool,
    ) -> std::io::Result<Self> {
        fs::create_dir_all(dir).await?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).await;
        }

        let pid = std::process::id();
        let host = if bound_addr.ip().is_unspecified() {
            "127.0.0.1".to_owned()
        } else {
            bound_addr.ip().to_string()
        };
        let managed_by = std::env::var("LOCAL_AI_MANAGED_BY")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_MANAGED_BY.to_owned());

        let started_at_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let mut capabilities = vec![
            "chat".to_owned(),
            "anthropic".to_owned(),
            "state_snapshot".to_owned(),
            "state_fork".to_owned(),
        ];
        if has_llguidance {
            capabilities.push("llguidance".to_owned());
        }

        let record = EndpointRecord {
            schema_version: 1,
            service: "qwen4".to_owned(),
            pid,
            url: format!("http://{host}:{}", bound_addr.port()),
            model: model.into(),
            variant: variant.into(),
            capabilities,
            managed_by,
            started_at_unix_s,
        };

        let path = dir.join(format!("qwen4-{pid}.json"));
        let tmp_path = dir.join(format!(".qwen4-{pid}.json.tmp"));
        let payload = serde_json::to_vec_pretty(&record).map_err(std::io::Error::other)?;
        fs::write(&tmp_path, payload).await?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600)).await;
        }
        fs::rename(&tmp_path, &path).await?;
        Ok(Self { path })
    }

    /// Path to the active registration file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for EndpointRegistryGuard {
    // `Drop` is synchronous and runs once during graceful server shutdown.
    #[allow(clippy::disallowed_methods)]
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_file(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            warn!(path = %self.path.display(), %err, "failed to remove qwen4 endpoint registry file");
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_should_write_and_cleanup_qwen4_endpoint_record() {
        let dir =
            std::env::temp_dir().join(format!("qwen4-registry-test-{}", uuid::Uuid::new_v4()));
        let addr: SocketAddr = "127.0.0.1:51432".parse().expect("valid addr");
        let path = {
            let guard =
                EndpointRegistryGuard::register_in(&dir, addr, "Qwen4-35B-A3B", "fast", true)
                    .await
                    .expect("register succeeds");
            let raw = fs::read_to_string(guard.path()).await.expect("read record");
            let rec: EndpointRecord = serde_json::from_str(&raw).expect("parse record");
            assert_eq!(rec.schema_version, 1);
            assert_eq!(rec.service, "qwen4");
            assert_eq!(rec.url, "http://127.0.0.1:51432");
            assert_eq!(rec.model, "Qwen4-35B-A3B");
            assert!(rec.capabilities.iter().any(|c| c == "state_fork"));
            assert!(rec.capabilities.iter().any(|c| c == "llguidance"));
            guard.path().to_path_buf()
        };
        assert!(!path.exists(), "guard drop should remove registry file");
        let _ = fs::remove_dir_all(&dir).await;
    }
}
