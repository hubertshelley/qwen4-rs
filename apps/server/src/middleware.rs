//! HTTP authentication middleware and structured JSON error responses.

use axum::{
    Json,
    extract::Request,
    http::{HeaderMap, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use serde_json::json;

use crate::AppState;

/// Structured API error convertible directly into an HTTP JSON error response.
#[derive(Debug)]
pub struct ApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Machine-readable error type.
    pub kind: &'static str,
    /// Safe human-readable message.
    pub message: String,
}

impl ApiError {
    /// `400 Bad Request`.
    #[must_use]
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: msg.into(),
        }
    }

    /// `401 Unauthorized`.
    #[must_use]
    pub fn unauthorized(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            kind: "authentication_error",
            message: msg.into(),
        }
    }

    /// `403 Forbidden`.
    #[must_use]
    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            kind: "permission_error",
            message: msg.into(),
        }
    }

    /// `404 Not Found`.
    #[must_use]
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: msg.into(),
        }
    }

    /// `429 Too Many Requests` / server overloaded.
    #[must_use]
    pub fn overloaded(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "overloaded_error",
            message: msg.into(),
        }
    }

    /// `500 Internal Server Error`.
    #[must_use]
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "internal_error",
            message: msg.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "type": "error",
            "error": {
                "type": self.kind,
                "message": self.message,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

/// Extracts Bearer token from `Authorization: Bearer <key>` or Anthropic's `x-api-key` header.
fn extract_api_key(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        && let Some(token) = auth.strip_prefix("Bearer ")
    {
        return Some(token.trim());
    }
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
}

/// Axum middleware enforcing constant-time Bearer / `x-api-key` verification when configured.
pub async fn auth_middleware(
    axum::extract::State(state): axum::extract::State<AppState>,
    req: Request,
    next: Next,
) -> std::result::Result<Response, ApiError> {
    let cfg = state.config.load();
    let provided = extract_api_key(req.headers());
    if !cfg.verify_api_key(provided) {
        return Err(ApiError::unauthorized("invalid or missing API key"));
    }
    Ok(next.run(req).await)
}

/// Extracts the bare host portion of an HTTP `Host` header (stripping optional `:port` while
/// preserving bracketed IPv6 literals such as `[::1]:8080`).
fn parse_host_without_port(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(end) = rest.find(']')
    {
        return &rest[..end];
    }
    match trimmed.rsplit_once(':') {
        Some((host, port)) if !host.contains(':') && port.bytes().all(|b| b.is_ascii_digit()) => {
            host
        }
        _ => trimmed,
    }
}

/// Returns `true` when `host` is a local loopback hostname (`localhost`, `127.0.0.1`, `::1`).
fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

/// Axum middleware blocking browser DNS-rebinding attacks against unauthenticated loopback
/// listeners (`clade:REV-57` H5).
///
/// When the server is bound to loopback without an `api_key`, any request carrying a `Host`
/// header whose hostname is not `localhost`, `127.0.0.1`, or `::1` is rejected with `403`.
pub async fn host_validation_middleware(
    axum::extract::State(state): axum::extract::State<AppState>,
    req: Request,
    next: Next,
) -> std::result::Result<Response, ApiError> {
    let cfg = state.config.load();
    if cfg.api_key.is_none()
        && cfg.listen_addr.ip().is_loopback()
        && let Some(raw_host) = req.headers().get(header::HOST)
    {
        let Ok(host_str) = raw_host.to_str() else {
            return Err(ApiError::forbidden("invalid Host header"));
        };
        let host = parse_host_without_port(host_str);
        if !is_loopback_host(host) {
            return Err(ApiError::forbidden(
                "disallowed Host header for loopback listener",
            ));
        }
    }
    Ok(next.run(req).await)
}
