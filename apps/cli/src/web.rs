//! Embedded React Chat UI (`apps/web/dist`) served directly from the single `qwen4` binary.
//!
//! When `apps/web/dist/index.html` is present at compile time (`qwen4_embedded_web`), all built
//! static assets are bundled via `rust-embed` with zero runtime filesystem dependency.

use axum::Router;
#[cfg(not(any(qwen4_embedded_web_local, qwen4_embedded_web)))]
use rust_embed as _;

// `rust_embed`'s debug-mode `impl RustEmbed` calls `std::fs::symlink_metadata`;
// release builds embed all bytes directly into the binary with zero filesystem I/O.
#[cfg(any(qwen4_embedded_web_local, qwen4_embedded_web))]
#[allow(clippy::disallowed_methods)]
mod embedded {
    use std::path::{Component, Path};

    use axum::{
        Router,
        body::Body,
        http::{HeaderValue, StatusCode, Uri, header},
        response::{IntoResponse, Response},
        routing::get,
    };
    use rust_embed::Embed;

    #[cfg(qwen4_embedded_web_local)]
    #[derive(Embed)]
    #[folder = "web-dist"]
    struct WebAssets;

    #[cfg(all(not(qwen4_embedded_web_local), qwen4_embedded_web))]
    #[derive(Embed)]
    #[folder = "../studio/dist"]
    struct WebAssets;

    /// Returns an Axum fallback [`Router`] serving the embedded React chat UI.
    pub fn router() -> Option<Router> {
        WebAssets::get("index.html")?;
        Some(Router::new().fallback(get(serve_embedded)))
    }

    /// Strict relative-path validator blocking traversal (`..`), NUL, backslashes, and
    /// percent-encoded escapes before passing paths to `rust_embed` (which reads from disk in
    /// debug builds).
    fn is_safe_asset_path(path: &str) -> bool {
        if path.is_empty()
            || path.len() > 256
            || path.contains('\0')
            || path.contains('\\')
            || path.contains('%')
            || path.starts_with('/')
        {
            return false;
        }
        Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    }

    async fn serve_embedded(uri: Uri) -> Response {
        let trimmed = uri.path().trim_start_matches('/');
        let path = if trimmed.is_empty() {
            "index.html"
        } else {
            trimmed
        };
        if !is_safe_asset_path(path) {
            return StatusCode::BAD_REQUEST.into_response();
        }

        if let Some(asset) = WebAssets::get(path) {
            return asset_response(path, asset.data.into_owned());
        }

        // SPA fallback for client-side routes; never return HTML for missing hashed assets.
        if !path.starts_with("assets/")
            && let Some(index) = WebAssets::get("index.html")
        {
            return asset_response("index.html", index.data.into_owned());
        }

        StatusCode::NOT_FOUND.into_response()
    }

    fn asset_response(path: &str, bytes: Vec<u8>) -> Response {
        let mime = mime_guess::from_path(path).first_or_octet_stream();
        let cache = if path.starts_with("assets/") {
            "public, max-age=31536000, immutable"
        } else {
            "no-cache"
        };
        let mut resp = Response::new(Body::from(bytes));
        if let Ok(ct) = HeaderValue::from_str(mime.as_ref()) {
            resp.headers_mut().insert(header::CONTENT_TYPE, ct);
        }
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
        resp
    }
}

/// Builds the embedded web UI fallback router when `apps/web/dist` was bundled at compile time.
#[must_use]
pub fn embedded_web_router() -> Option<Router> {
    #[cfg(any(qwen4_embedded_web_local, qwen4_embedded_web))]
    {
        embedded::router()
    }
    #[cfg(not(any(qwen4_embedded_web_local, qwen4_embedded_web)))]
    {
        None
    }
}
