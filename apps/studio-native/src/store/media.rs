//! The long work the Media pages start: jobs the server runs (music, video)
//! followed through their event streams, and the tasks that
//! must outlive the page branch that started them.

use std::{cell::RefCell, future::Future, pin::Pin, rc::Rc};

use nsh_core::{
    file_dialog::{FileFilter, SaveDialog},
    prelude::*,
};
use tokio::sync::mpsc;

use crate::api::{self, dto::JobRecord, encode_path, sse::StreamRequest};

type Task = Pin<Box<dyn Future<Output = ()>>>;

/// Where [`root_spawn`] hands a task to the runner [`start`] started.
#[derive(Default)]
struct Tasks(Rc<RefCell<Option<mpsc::UnboundedSender<Task>>>>);

/// Runs `task` owned by the root: a page branch disposed meanwhile (a button
/// swapped for another, a page left) does not take it with it. A task started
/// without the runner is owned by the branch that started it.
pub fn root_spawn(task: impl Future<Output = ()> + 'static) {
    let mut task = Some(Box::pin(task) as Task);
    let handed_over = global::<Tasks>().with(|tasks| {
        let sender = tasks.0.borrow();
        let Some(tx) = sender.as_ref() else {
            return false;
        };
        let Some(pending) = task.take() else {
            return false;
        };
        match tx.send(pending) {
            Ok(()) => true,
            Err(error) => {
                task = Some(error.0);
                false
            }
        }
    });
    if handed_over {
        return;
    }
    if let Some(pending) = task {
        drop(spawn(pending));
    }
}

/// The runner for the tasks [`root_spawn`] hands over; lives as long as the
/// root.
#[must_use]
pub fn start() -> Spawned<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<Task>();
    global::<Tasks>().with(|tasks| tasks.0.replace(Some(tx)));
    spawn(async move {
        while let Some(task) = rx.recv().await {
            drop(spawn(task));
        }
    })
}

/// What a page says when a job's stream broke and the job could not be read
/// back either, as the web Studio's does.
pub const STREAM_LOST: &str = "Lost connection to job event stream";

/// Follows `job_id` until it ends (completed, failed or cancelled): the
/// server's events while they come, a plain read when the stream stops early,
/// the stream opened again after a pause. `sink` hears each record reported.
pub fn follow(job_id: &str, sink: impl Fn(JobRecord) + 'static) {
    follow_reporting(job_id, sink, |error| log::debug!("job stream: {error}"));
}

/// [`follow`] that also tells `on_error` when the stream broke and the job
/// could not be read back either ([`STREAM_LOST`]); it goes on trying, and a
/// later success says nothing of it.
pub fn follow_reporting(
    job_id: &str,
    sink: impl Fn(JobRecord) + 'static,
    on_error: impl Fn(String) + 'static,
) {
    let job_id = job_id.to_owned();
    root_spawn(async move { watch(&job_id, sink, &on_error).await });
}

async fn watch(job_id: &str, sink: impl Fn(JobRecord), on_error: &dyn Fn(String)) {
    let mut pause = super::Pause::default();
    loop {
        let request = StreamRequest::get(
            super::url(&format!("/v1/jobs/{}/events", encode_path(job_id))),
            super::stream_headers(),
        );
        let mut events = api::event_source().open(request);
        while let Some(item) = events.recv().await {
            match item {
                Ok(event) if event.event.as_deref() == Some("job") => {
                    match serde_json::from_str::<JobRecord>(&event.data) {
                        Ok(job) => {
                            let terminal = job.state.is_terminal();
                            sink(job);
                            if terminal {
                                return;
                            }
                        }
                        Err(error) => log::debug!("job {job_id} event: {error}"),
                    }
                }
                Ok(_) => {}
                Err(error) => {
                    log::debug!("job {job_id} stream: {error}");
                    break;
                }
            }
        }
        // The stream ended before the job did: read it once, then open the
        // stream again; when the server cannot be reached for it either, the
        // page hears of it (an error status is the server's answer, as on the
        // web, and says nothing).
        match api::client::job(job_id).await {
            Ok(job) => {
                let terminal = job.state.is_terminal();
                sink(job);
                if terminal {
                    return;
                }
            }
            Err(error @ api::client::ApiError::Network(_)) => {
                log::debug!("job {job_id} read-back: {error}");
                on_error(STREAM_LOST.to_owned());
            }
            Err(error) => log::debug!("job {job_id} read-back: {error}"),
        }
        timer(pause.next()).await;
    }
}

/// A file name's worth of a title: letters and digits, everything else a
/// dash, runs of dashes one, none at the ends.
#[must_use]
pub fn sanitize(title: &str) -> String {
    let mut name = String::new();
    for c in title.chars().take(40) {
        if c.is_ascii_alphanumeric() {
            name.push(c);
        } else if !name.ends_with('-') {
            name.push('-');
        }
    }
    name.trim_matches('-').to_owned()
}

/// Saves the artifact `artifact_id` where the user chooses, under `file_name`,
/// as the kind of file `kind` (`MP4`) with the extension `extension`; what
/// went wrong goes to `on_error`.
pub fn save_artifact(
    artifact_id: &str,
    file_name: &str,
    kind: &'static str,
    extension: &'static str,
    on_error: impl Fn(String) + 'static,
) {
    let artifact_id = artifact_id.to_owned();
    let file_name = file_name.to_owned();
    root_spawn(async move {
        let dialog = SaveDialog::new()
            .file_name(file_name)
            .filter(FileFilter::new(kind, [extension]))
            .title("Save the file");
        let Some(path) = pick_save_path(dialog).await.unwrap_or_else(|error| {
            log::warn!("save: {error}");
            None
        }) else {
            return;
        };
        match api::speech::artifact(&artifact_id).await {
            Ok(bytes) => {
                if let Err(error) = tokio::fs::write(path, bytes).await {
                    on_error(error.to_string());
                }
            }
            Err(error) => on_error(error.to_string()),
        }
    });
}

/// Saves what `path` on the server serves where the user chooses, under
/// `file_name`, as the kind of file `kind` with the extension `extension`.
pub fn save_url(
    path: &str,
    file_name: &str,
    kind: &'static str,
    extension: &'static str,
    on_error: impl Fn(String) + 'static,
) {
    let path = path.to_owned();
    let file_name = file_name.to_owned();
    root_spawn(async move {
        let dialog = SaveDialog::new()
            .file_name(file_name)
            .filter(FileFilter::new(kind, [extension]))
            .title("Save the file");
        let Some(path_out) = pick_save_path(dialog).await.unwrap_or_else(|error| {
            log::warn!("save: {error}");
            None
        }) else {
            return;
        };
        match api::client::bytes(&path).await {
            Ok(bytes) => {
                if let Err(error) = tokio::fs::write(path_out, bytes).await {
                    on_error(error.to_string());
                }
            }
            Err(error) => on_error(error.to_string()),
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_name_a_file_after_its_title() {
        assert_eq!(sanitize("Hello, world! (v2)"), "Hello-world-v2");
        assert_eq!(sanitize("   "), "");
        assert_eq!(sanitize("--already--dashed--"), "already-dashed");
    }
}
