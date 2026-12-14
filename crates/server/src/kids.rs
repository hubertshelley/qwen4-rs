//! HTTP endpoints for the pure-Rust Kids Animated Content Studio (`/v1/kids/schema`,
//! `/v1/kids/render`) backed by `tensa-kids`, [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`].
#![forbid(unsafe_code)]

use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use tensa_kids::{
    EpisodeStoryboard, MixConfig, RenderOptions, StereoAudio, SubtitleCue, TARGET_SAMPLE_RATE,
    TensaClient, render_episode_offline,
};
use tensa_runtime::{JobState, ModelCapability};

use crate::{TensaServerState, routes::api_error};

/// Builds the `/v1` kids content studio sub-router (`/kids/schema`, `/kids/render`).
pub fn build_kids_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/kids/schema", get(handle_kids_schema))
        .route("/kids/render", post(handle_kids_render))
        .with_state(state)
}

async fn handle_kids_schema() -> impl IntoResponse {
    Json(EpisodeStoryboard::json_schema())
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct KidsRenderApiRequest {
    storyboard: EpisodeStoryboard,
    #[serde(default = "default_width")]
    width: usize,
    #[serde(default = "default_height")]
    height: usize,
    #[serde(default = "default_fps")]
    fps: f32,
    #[serde(default = "default_true")]
    burn_subtitles: bool,
    /// When `true` (default), renders offline with Ken Burns + subtitle burn-in without
    /// requiring remote TTS/Music calls; when `false`, orchestrates live models via `serverUrl`.
    #[serde(default = "default_true")]
    offline: bool,
    #[serde(default)]
    server_url: Option<String>,
}

const fn default_width() -> usize {
    1280
}

const fn default_height() -> usize {
    720
}

const fn default_fps() -> f32 {
    24.0
}

const fn default_true() -> bool {
    true
}

/// `POST /v1/kids/render` — submits an async kids episode render job and persists the resulting
/// MP4 into [`tensa_runtime::ArtifactStore`].
async fn handle_kids_render(
    State(state): State<TensaServerState>,
    Json(req): Json<KidsRenderApiRequest>,
) -> Response {
    if let Err(err) = req.storyboard.validate_all() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_storyboard",
            err.to_string(),
        );
    }
    if !(160..=1920).contains(&req.width)
        || !req.width.is_multiple_of(2)
        || !(120..=1080).contains(&req.height)
        || !req.height.is_multiple_of(2)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_dimensions",
            "`width` (160..=1920) and `height` (120..=1080) must be even integers",
        );
    }
    if !(1.0..=60.0).contains(&req.fps) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_fps",
            "`fps` must be within 1.0..=60.0",
        );
    }

    let (record, cancel_token) = state.jobs.create(ModelCapability::Video, "tensa-kids");
    let job_id = record.id.clone();
    let title: String = req.storyboard.title.chars().take(120).collect();

    let bg_state = state.clone();
    let bg_job_id = job_id.clone();

    tokio::spawn(async move {
        if cancel_token.is_cancelled() {
            return;
        }
        let _ = bg_state.jobs.update_progress(
            &bg_job_id,
            JobState::Running,
            0.15,
            format!("rendering kids episode '{}'", req.storyboard.title),
        );

        let opts = RenderOptions {
            width: req.width,
            height: req.height,
            fps: req.fps,
            crossfade_secs: 0.4,
            burn_subtitles: req.burn_subtitles,
            assets_dir: None,
        };
        let mix_cfg = MixConfig::default();

        let tmp_dir = match tempfile::tempdir() {
            Ok(d) => d,
            Err(err) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                return;
            }
        };
        let mp4_path = tmp_dir.path().join("episode.mp4");

        let render_res = if req.offline {
            let sb = req.storyboard.clone();
            let mp4_out = mp4_path.clone();
            tokio::task::spawn_blocking(move || {
                // Build scene-aligned subtitle cues from narration/dialogues for offline preview.
                let mut cues = Vec::new();
                let mut t = 0.0_f32;
                for scene in &sb.scenes {
                    if let Some(ref narr) = scene.narration
                        && !narr.trim().is_empty()
                    {
                        cues.push(SubtitleCue {
                            text: narr.trim().to_owned(),
                            start_secs: t,
                            end_secs: t + scene.duration_secs,
                            words: Vec::new(),
                        });
                    }
                    t += scene.duration_secs;
                }
                let voice = StereoAudio::silence(sb.total_duration_secs(), TARGET_SAMPLE_RATE);
                render_episode_offline(&sb, &voice, None, &cues, &opts, &mix_cfg, &mp4_out)
            })
            .await
            .map_err(|e| format!("render task panicked: {e}"))
            .and_then(|r| r.map_err(|e| e.to_string()))
        } else {
            let url = req.server_url.as_deref().unwrap_or("http://127.0.0.1:8420");
            match TensaClient::new(url) {
                Ok(client) => client
                    .render_episode(&req.storyboard, &opts, &mix_cfg, &mp4_path)
                    .await
                    .map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            }
        };

        if cancel_token.is_cancelled() {
            return;
        }

        match render_res {
            Ok(summary) => {
                let _ = bg_state.jobs.update_progress(
                    &bg_job_id,
                    JobState::Running,
                    0.90,
                    "storing rendered MP4 artifact".to_owned(),
                );
                match tokio::fs::read(&summary.mp4_path).await {
                    Ok(bytes) => {
                        match bg_state
                            .artifacts
                            .put_bytes_with_metadata(
                                ModelCapability::Video,
                                "tensa-kids",
                                "video/mp4",
                                "mp4",
                                &title,
                                &bytes,
                                Some(serde_json::json!({
                                    "durationSecs": summary.duration_secs,
                                    "totalFrames": summary.total_frames,
                                    "numScenes": summary.num_scenes,
                                })),
                            )
                            .await
                        {
                            Ok(art) => {
                                let _ = bg_state.jobs.complete(&bg_job_id, Some(art.id));
                            }
                            Err(err) => {
                                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                            }
                        }
                    }
                    Err(err) => {
                        let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                    }
                }
            }
            Err(err) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err);
            }
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "id": job_id,
            "state": "queued",
        })),
    )
        .into_response()
}
