//! Request/response calls to the server, through NSH's `fetch` (the
//! platform's network stack; a test's `StubNetwork` answers them). Each call
//! is awaited in a task on the engine thread and ends with it. Every error is
//! one of three kinds: no response, an error status, or a body that is not
//! what the endpoint promises.

use nsh_core::prelude::{HttpRequest, HttpResponse, fetch};
use serde::{Serialize, de::DeserializeOwned};

use super::dto::{
    ChatSettings, Conversation, ConversationsResponse, CreateUserRequest, ForkResponse, Health,
    JobRecord, JobsResponse, LoadModelRequest, ModelAliasInfo, ModelSnapshot, ModelsResponse,
    RuntimeModelsResponse, RuntimeStatus, SettingsResponse, StateHandle, StateListResponse,
    StudioUser, UnloadModelRequest, UpdateUserRequest, UserResponse, UsersResponse,
};
use crate::store;

/// Why a call failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ApiError {
    /// No response: the server is down, or the app may not reach it.
    #[error("network: {0}")]
    Network(String),
    /// The server answered with an error status.
    #[error("HTTP {status}: {body}")]
    Http {
        /// The status code.
        status: u16,
        /// The body, cut to a sane length.
        body: String,
    },
    /// The body is not what the endpoint promises.
    #[error("could not read the response: {0}")]
    Decode(String),
    /// The request's body could not be written.
    #[error("could not write the request: {0}")]
    Encode(String),
}

/// The result of a call.
pub type ApiResult<T> = Result<T, ApiError>;

pub(crate) fn request(method: &str, path: &str) -> HttpRequest {
    let mut request = HttpRequest::new(method, store::url(path));
    for (name, value) in store::auth_headers() {
        request = request.header(name, value);
    }
    request
}

pub(crate) async fn send(request: HttpRequest) -> ApiResult<HttpResponse> {
    let response = fetch(request).await.map_err(ApiError::Network)?;
    if response.ok() {
        return Ok(response);
    }
    let body: String = response.text().chars().take(500).collect();
    Err(ApiError::Http {
        status: response.status(),
        body,
    })
}

pub(crate) fn decode<T: DeserializeOwned>(response: &HttpResponse) -> ApiResult<T> {
    serde_json::from_slice(&response.body).map_err(|error| ApiError::Decode(error.to_string()))
}

pub(crate) async fn get<T: DeserializeOwned>(path: &str) -> ApiResult<T> {
    decode(&send(request("GET", path)).await?)
}

/// `GET path`'s body as it is (a file).
///
/// # Errors
///
/// [`ApiError::Network`] or [`ApiError::Http`].
pub(crate) async fn bytes(path: &str) -> ApiResult<Vec<u8>> {
    Ok(send(request("GET", path)).await?.body)
}

pub(crate) async fn write<T: DeserializeOwned>(
    method: &str,
    path: &str,
    body: &str,
) -> ApiResult<T> {
    decode(&send(request(method, path).body(body)).await?)
}

async fn write_ok(method: &str, path: &str, body: &str) -> ApiResult<()> {
    write::<serde_json::Value>(method, path, body)
        .await
        .map(|_| ())
}

pub(crate) fn json<T: Serialize>(body: &T) -> ApiResult<String> {
    serde_json::to_string(body).map_err(|error| ApiError::Encode(error.to_string()))
}

/// `GET /health`.
///
/// # Errors
///
/// [`ApiError::Network`], [`ApiError::Http`] or [`ApiError::Decode`].
pub async fn health() -> ApiResult<Health> {
    get("/health").await
}

/// `GET /v1/models`: the aliases a request may name.
///
/// # Errors
///
/// As [`health`].
pub async fn models() -> ApiResult<Vec<ModelAliasInfo>> {
    get::<ModelsResponse>("/v1/models")
        .await
        .map(|response| response.data)
}

/// `GET /v1/conversations`: the user's conversations, and whether the server
/// keeps them.
///
/// # Errors
///
/// As [`health`].
pub async fn conversations() -> ApiResult<ConversationsResponse> {
    get("/v1/conversations").await
}

/// `PUT /v1/conversations/{id}`: saves `conversation` for the active user.
///
/// # Errors
///
/// As [`health`], and [`ApiError::Encode`] when it cannot be written.
pub async fn save_conversation(conversation: &Conversation) -> ApiResult<()> {
    let body = json(conversation)?;
    write_ok(
        "PUT",
        &format!("/v1/conversations/{}", conversation.id),
        &body,
    )
    .await
}

/// `DELETE /v1/conversations/{id}`.
///
/// # Errors
///
/// As [`health`].
pub async fn delete_conversation(id: &str) -> ApiResult<()> {
    write_ok("DELETE", &format!("/v1/conversations/{id}"), "").await
}

/// `GET /v1/users`.
///
/// # Errors
///
/// As [`health`].
pub async fn users() -> ApiResult<Vec<StudioUser>> {
    get::<UsersResponse>("/v1/users")
        .await
        .map(|response| response.users)
}

/// `POST /v1/users`.
///
/// # Errors
///
/// As [`health`] and [`save_conversation`].
pub async fn create_user(create: &CreateUserRequest) -> ApiResult<StudioUser> {
    let body = json(create)?;
    write::<UserResponse>("POST", "/v1/users", &body)
        .await
        .map(|response| response.user)
}

/// `PATCH /v1/users/{id}`.
///
/// # Errors
///
/// As [`create_user`].
pub async fn update_user(id: &str, update: &UpdateUserRequest) -> ApiResult<StudioUser> {
    let body = json(update)?;
    write::<UserResponse>("PATCH", &format!("/v1/users/{id}"), &body)
        .await
        .map(|response| response.user)
}

/// `DELETE /v1/users/{id}`.
///
/// # Errors
///
/// As [`health`].
pub async fn delete_user(id: &str) -> ApiResult<()> {
    write_ok("DELETE", &format!("/v1/users/{id}"), "").await
}

/// `GET /v1/studio/settings`: the active user's settings, once saved.
///
/// # Errors
///
/// As [`health`].
pub async fn settings() -> ApiResult<Option<ChatSettings>> {
    get::<SettingsResponse>("/v1/studio/settings")
        .await
        .map(|response| response.settings)
}

/// `PUT /v1/studio/settings`: saves the settings but the key.
///
/// # Errors
///
/// As [`save_conversation`].
pub async fn save_settings(settings: &ChatSettings) -> ApiResult<()> {
    let body = json(settings)?;
    write_ok("PUT", "/v1/studio/settings", &body).await
}

/// `GET /v1/jobs`.
///
/// # Errors
///
/// As [`health`].
pub async fn jobs() -> ApiResult<Vec<JobRecord>> {
    get::<JobsResponse>("/v1/jobs")
        .await
        .map(|response| response.jobs)
}

/// A call whose answer is only its status (`204 No Content`, or a body the
/// caller does not read).
///
/// # Errors
///
/// As [`health`].
pub(crate) async fn send_ok(method: &str, path: &str, body: &str) -> ApiResult<()> {
    send(request(method, path).body(body)).await.map(|_| ())
}

/// `GET /v1/jobs/{id}`: one job, as it stands.
///
/// # Errors
///
/// As [`health`].
pub async fn job(id: &str) -> ApiResult<JobRecord> {
    get(&format!("/v1/jobs/{}", super::encode_path(id))).await
}

/// `POST /v1/jobs/{id}/cancel`.
///
/// # Errors
///
/// As [`health`].
pub async fn cancel_job(id: &str) -> ApiResult<()> {
    write_ok("POST", &format!("/v1/jobs/{id}/cancel"), "").await
}

/// `POST /v1/runtime/models/load`. The load itself is reported by the runtime
/// events, not by this call.
///
/// # Errors
///
/// As [`save_conversation`].
pub async fn load_model(load: &LoadModelRequest) -> ApiResult<()> {
    let body = json(load)?;
    write_ok("POST", "/v1/runtime/models/load", &body).await
}

/// `POST /v1/runtime/models/unload`.
///
/// # Errors
///
/// As [`save_conversation`].
pub async fn unload_model(unload: &UnloadModelRequest) -> ApiResult<()> {
    let body = json(unload)?;
    write_ok("POST", "/v1/runtime/models/unload", &body).await
}

/// `POST /v1/state/fork`: forks a saved state; gives the new state's id.
///
/// # Errors
///
/// As [`save_conversation`], and [`ApiError::Decode`] when the server names
/// no forked state.
pub async fn fork_state(state_id: &str) -> ApiResult<String> {
    let body = json(&serde_json::json!({ "state_id": state_id, "count": 1 }))?;
    let response = write::<ForkResponse>("POST", "/v1/state/fork", &body).await?;
    response.forked_state_ids.into_iter().next().ok_or_else(|| {
        ApiError::Decode("Fork response did not include a forked state ID".to_owned())
    })
}

/// `GET /v1/state`: how many states the server keeps.
///
/// # Errors
///
/// As [`health`].
pub async fn state_count() -> ApiResult<usize> {
    get::<StateListResponse>("/v1/state")
        .await
        .map(|response| response.list().len())
}

/// `GET /v1/state`: the saved states, with their sizes.
///
/// # Errors
///
/// As [`health`].
pub async fn states() -> ApiResult<Vec<StateHandle>> {
    get::<StateListResponse>("/v1/state")
        .await
        .map(StateListResponse::list)
}

/// `DELETE /v1/state/{id}`: frees a saved state.
///
/// # Errors
///
/// As [`health`].
pub async fn delete_state(id: &str) -> ApiResult<()> {
    write_ok(
        "DELETE",
        &format!("/v1/state/{}", super::encode_path(id)),
        "",
    )
    .await
}

/// `GET /v1/runtime/status`.
///
/// # Errors
///
/// As [`health`].
pub async fn runtime_status() -> ApiResult<RuntimeStatus> {
    get("/v1/runtime/status").await
}

/// `GET /v1/runtime/models`.
///
/// # Errors
///
/// As [`health`].
pub async fn runtime_models() -> ApiResult<Vec<ModelSnapshot>> {
    get::<RuntimeModelsResponse>("/v1/runtime/models")
        .await
        .map(|response| response.models)
}
