//! HTTP endpoints for SQLite-backed Web Studio conversation & settings persistence:
//! - `GET    /v1/conversations`
//! - `PUT    /v1/conversations/{id}`
//! - `DELETE /v1/conversations/{id}`
//! - `GET    /v1/studio/settings`
//! - `PUT    /v1/studio/settings`

use axum::{
    Json,
    extract::{Path, State},
};
use serde_json::{Value, json};

use crate::qwen4::{
    AppState,
    middleware::ApiError,
    store::{MAX_MESSAGES_JSON_BYTES, MAX_SETTINGS_JSON_BYTES, StoredConversation},
};

const MAX_TITLE_BYTES: usize = 512;
const MAX_MODEL_BYTES: usize = 128;

fn validate_conv_id(id: &str) -> Result<(), ApiError> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(ApiError::bad_request(
            "conversation id must match ^[A-Za-z0-9_-]{1,64}$",
        ));
    }
    Ok(())
}

/// `GET /v1/conversations` — lists saved conversations ordered by most recent update.
pub async fn list_conversations(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let Some(ref store) = state.store else {
        return Ok(Json(json!({ "conversations": [], "persistent": false })));
    };
    let conversations = store
        .list_conversations()
        .await
        .map_err(|err| ApiError::internal(format!("failed loading conversations: {err}")))?;
    Ok(Json(json!({
        "conversations": conversations,
        "persistent": true,
    })))
}

/// `PUT /v1/conversations/{id}` — atomically inserts or updates a conversation in SQLite.
pub async fn upsert_conversation(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(mut conv): Json<StoredConversation>,
) -> Result<Json<Value>, ApiError> {
    validate_conv_id(&id)?;
    if conv.id != id {
        conv.id = id;
    }
    if conv.title.len() > MAX_TITLE_BYTES {
        return Err(ApiError::bad_request(format!(
            "title exceeds maximum length of {MAX_TITLE_BYTES} bytes"
        )));
    }
    if conv.model.is_empty() || conv.model.len() > MAX_MODEL_BYTES {
        return Err(ApiError::bad_request(format!(
            "model must be 1..={MAX_MODEL_BYTES} bytes"
        )));
    }
    if !matches!(conv.api_mode.as_str(), "anthropic" | "chat" | "responses") {
        return Err(ApiError::bad_request(
            "apiMode must be one of: anthropic, chat, responses",
        ));
    }
    let approx_bytes = serde_json::to_vec(&conv.messages)
        .map(|b| b.len())
        .unwrap_or(MAX_MESSAGES_JSON_BYTES + 1);
    if approx_bytes > MAX_MESSAGES_JSON_BYTES {
        return Err(ApiError::bad_request(format!(
            "conversation messages exceed maximum size of {MAX_MESSAGES_JSON_BYTES} bytes"
        )));
    }

    let Some(ref store) = state.store else {
        return Ok(Json(json!({ "ok": true, "persistent": false })));
    };
    store
        .upsert_conversation(conv)
        .await
        .map_err(|err| ApiError::internal(format!("failed saving conversation: {err}")))?;
    Ok(Json(json!({ "ok": true, "persistent": true })))
}

/// `DELETE /v1/conversations/{id}` — deletes a conversation from SQLite.
pub async fn delete_conversation(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    validate_conv_id(&id)?;
    let Some(ref store) = state.store else {
        return Ok(Json(json!({ "deleted": false, "persistent": false })));
    };
    let deleted = store
        .delete_conversation(id)
        .await
        .map_err(|err| ApiError::internal(format!("failed deleting conversation: {err}")))?;
    Ok(Json(json!({ "deleted": deleted, "persistent": true })))
}

/// `GET /v1/studio/settings` — returns persisted non-secret Web Studio settings.
pub async fn get_studio_settings(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let Some(ref store) = state.store else {
        return Ok(Json(json!({ "settings": null, "persistent": false })));
    };
    let settings = store
        .get_settings()
        .await
        .map_err(|err| ApiError::internal(format!("failed loading studio settings: {err}")))?;
    Ok(Json(json!({ "settings": settings, "persistent": true })))
}

/// `PUT /v1/studio/settings` — saves non-secret Web Studio settings (strips `apiKey`).
pub async fn put_studio_settings(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    if !body.is_object() {
        return Err(ApiError::bad_request(
            "settings payload must be a JSON object",
        ));
    }
    let approx_bytes = serde_json::to_vec(&body)
        .map(|b| b.len())
        .unwrap_or(MAX_SETTINGS_JSON_BYTES + 1);
    if approx_bytes > MAX_SETTINGS_JSON_BYTES {
        return Err(ApiError::bad_request(format!(
            "settings payload exceeds {MAX_SETTINGS_JSON_BYTES} bytes"
        )));
    }
    let Some(ref store) = state.store else {
        return Ok(Json(json!({ "ok": true, "persistent": false })));
    };
    store
        .put_settings(body)
        .await
        .map_err(|err| ApiError::internal(format!("failed saving studio settings: {err}")))?;
    Ok(Json(json!({ "ok": true, "persistent": true })))
}
