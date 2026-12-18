//! Playing a clip: one at a time, through NSH's `AudioPlayer`, with its state
//! and progress on signals the pages draw. Pausing stops the player; playing
//! again starts the clip over (or from where it was), as the server streams
//! the artifact and the player keeps nothing.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::{Duration, Instant},
};

use nsh_core::{
    audio::{AudioEvent, PlayerSettings},
    prelude::*,
};
use tokio::sync::mpsc;

/// Where the player is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlaybackState {
    /// Nothing playing.
    #[default]
    Idle,
    /// Opening the clip.
    Loading,
    /// Playing.
    Playing,
    /// Paused where it was; it plays on from there.
    Paused,
    /// Played to the end.
    Ended,
    /// The clip could not be played.
    Failed,
}

impl PlaybackState {
    /// The word the page shows.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            PlaybackState::Idle | PlaybackState::Ended => "",
            PlaybackState::Loading => "loading…",
            PlaybackState::Playing => "playing",
            PlaybackState::Paused => "paused",
            PlaybackState::Failed => "failed",
        }
    }
}

/// What the player is doing, for the pages.
#[derive(Debug, Clone, Copy)]
pub struct PlaybackView {
    /// The clip playing, by id.
    pub id: Signal<Option<String>>,
    /// Where it is.
    pub state: Signal<PlaybackState>,
    /// How far in, in milliseconds.
    pub position_ms: Signal<f64>,
    /// How long the clip is, in milliseconds, once known.
    pub duration_ms: Signal<Option<f64>>,
    /// Why it failed, when it did.
    pub error: Signal<Option<String>>,
}

#[derive(Default)]
struct View(Rc<RefCell<Option<PlaybackView>>>);

#[derive(Default)]
struct NowPlaying(Rc<RefCell<Option<Spawned<()>>>>);

/// The remote load at hand, by a number every new load and every stop
/// raises: a fetch that comes back to find another number was asked for
/// its clip after a stop or another press, and plays nothing.
#[derive(Default)]
struct LoadTicket(Rc<Cell<u64>>);

fn bump_ticket() -> u64 {
    global::<LoadTicket>().with(|ticket| {
        let next = ticket.0.get().wrapping_add(1);
        ticket.0.set(next);
        next
    })
}

fn ticket_now() -> u64 {
    global::<LoadTicket>().with(|ticket| ticket.0.get())
}

/// A player the root's runner watches, as [`play`] hands it over.
struct Started {
    player: AudioPlayer,
    view: PlaybackView,
    id: String,
    control: mpsc::UnboundedReceiver<Control>,
}

/// How often the hand walks on between the player's reports: a frame.
const FRAME: Duration = Duration::from_millis(16);

/// What [`pause`] and [`resume`] tell the watching task to do with its player.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Control {
    /// Pause it where it is.
    Pause,
    /// Play on from where it is.
    Resume,
}

/// The player at hand: the way to reach the task that holds it, to pause
/// and resume it.
#[derive(Debug)]
struct AtHand {
    control: mpsc::UnboundedSender<Control>,
}

#[derive(Default)]
struct Current(Rc<RefCell<Option<AtHand>>>);

/// Where [`play`] hands a started player to the runner [`start_player`]
/// started.
#[derive(Default)]
struct Players(Rc<RefCell<Option<mpsc::UnboundedSender<Started>>>>);

/// The player's state, made on first use. Its signals belong to whoever
/// calls this first: the root does, so they live as long as the surface and a
/// page disposed and made again can keep reading them.
#[must_use]
pub fn view() -> PlaybackView {
    global::<View>().with(|view| {
        *view.0.borrow_mut().get_or_insert_with(|| PlaybackView {
            id: signal(None),
            state: signal(PlaybackState::Idle),
            position_ms: signal(0.0),
            duration_ms: signal(None),
            error: signal(None),
        })
    })
}

/// Watches the players the pages start, for as long as the root lives. A
/// player's task belongs to the root, not to the task that generated the clip
/// (which ends once the clip is listed, and would take the player with it).
/// The task ends with the owner that started it.
#[must_use]
pub fn start_player() -> Spawned<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<Started>();
    global::<Players>().with(|players| players.0.replace(Some(tx)));
    spawn(async move {
        while let Some(started) = rx.recv().await {
            let task = spawn(async move { watch(started).await });
            global::<NowPlaying>().with(|now| now.0.borrow_mut().replace(task));
        }
    })
}

/// Plays `url` as the clip `id`, from `from_ms` when given; what played
/// before stops.
pub fn play(id: &str, url: &str, from_ms: Option<f64>) {
    stop();
    // A remote clip is fetched to a file first: the platform player needs a
    // server that answers byte ranges, and the tensa server sends the whole
    // body to every artifact request. A file plays as it is.
    if url.starts_with("http://") || url.starts_with("https://") {
        let loading = view();
        loading.id.set(Some(id.to_owned()));
        loading.state.set(PlaybackState::Loading);
        loading.error.set(None);
        loading.position_ms.set(0.0);
        loading.duration_ms.set(None);
        let id = id.to_owned();
        let url = url.to_owned();
        let ticket = bump_ticket();
        crate::store::media::root_spawn(async move {
            // Stopped, or another clip asked for, while this one loaded.
            let still_asked = || ticket == ticket_now();
            match crate::api::download::cached(&url).await {
                Ok(path) if still_asked() => {
                    play(&id, &format!("file://{}", path.display()), from_ms);
                }
                Ok(_) => {}
                Err(error) => {
                    log::warn!("audio {id}: {error}");
                    if still_asked() {
                        loading.state.set(PlaybackState::Failed);
                        loading.error.set(Some(error.to_string()));
                    }
                }
            }
        });
        return;
    }
    let view = view();
    let player = audio_player(url, PlayerSettings::default());
    if let Some(from_ms) = from_ms.filter(|ms| *ms > 0.0) {
        player.seek(Duration::from_secs_f64(from_ms / 1000.0));
    }
    player.play();
    view.id.set(Some(id.to_owned()));
    view.state.set(PlaybackState::Loading);
    view.error.set(None);
    view.position_ms.set(0.0);
    view.duration_ms.set(None);
    let (control_tx, control_rx) = mpsc::unbounded_channel::<Control>();
    let mut started = Some(Started {
        player,
        view,
        id: id.to_owned(),
        control: control_rx,
    });
    global::<Current>().with(|current| {
        current.0.replace(Some(AtHand {
            control: control_tx,
        }))
    });
    let handed_over = global::<Players>().with(|players| {
        let sender = players.0.borrow();
        match (sender.as_ref(), started.take()) {
            (Some(tx), Some(started)) => tx.send(started).is_ok(),
            _ => false,
        }
    });
    if handed_over {
        return;
    }
    // No runner (a test that did not start one): watch the player from here.
    let task = spawn(async move {
        if let Some(started) = started {
            watch(started).await;
        }
    });
    global::<NowPlaying>().with(|now| now.0.borrow_mut().replace(task));
}

/// Follows a player's events into the view, and does what [`pause`],
/// [`resume`] and a pending seek ask of it, until it ends or fails.
async fn watch(started: Started) {
    let Started {
        mut player,
        view,
        id,
        mut control,
    } = started;
    // Where the player said it was, and when: between its reports (the
    // platform's every `PROGRESS_INTERVAL`, a quarter second) the hand
    // walks on by the clock, as the web's player follows `currentTime` frame
    // by frame; each report sets it right.
    let mut reported: Option<(Instant, f64)> = None;
    loop {
        tokio::select! {
            event = player.next() => {
                if !follow(&player, &view, &id, event) {
                    break;
                }
                reported = (view.state.get_untracked() == PlaybackState::Playing)
                    .then(|| (Instant::now(), view.position_ms.get_untracked()));
            }
            () = timer(FRAME), if reported.is_some() => {
                if let Some((at, position)) = reported
                    && view.state.get_untracked() == PlaybackState::Playing
                {
                    let walked = position + at.elapsed().as_secs_f64() * 1000.0;
                    // Not past the end: the report of the end says where
                    // the hand rests.
                    if view.duration_ms.get_untracked().is_none_or(|end| walked <= end) {
                        view.position_ms.set(walked);
                    }
                }
            }
            Some(asked) = control.recv() => match asked {
                Control::Pause => {
                    player.pause();
                    reported = None;
                }
                Control::Resume => player.play(),
            },
        }
    }
    // Nothing is at hand any more: a pause or resume finds nothing to ask.
    global::<Current>().with(|current| current.0.borrow_mut().take());
}

/// Puts `event` of the player `id` into `view`, and jumps to where a seek
/// asked once the length is known; `false` once nothing more comes of the
/// player (it ended or failed).
fn follow(player: &AudioPlayer, view: &PlaybackView, id: &str, event: Option<AudioEvent>) -> bool {
    match event {
        Some(AudioEvent::Loaded { duration, .. }) => {
            view.duration_ms.set(Some(duration.as_secs_f64() * 1000.0));
            jump_if_asked(player, view, id);
            true
        }
        Some(AudioEvent::Load { duration }) => {
            view.duration_ms
                .set(duration.map(|duration| duration.as_secs_f64() * 1000.0));
            jump_if_asked(player, view, id);
            true
        }
        Some(AudioEvent::Progress {
            position,
            duration: Some(duration),
        }) => {
            view.position_ms.set(position.as_secs_f64() * 1000.0);
            view.duration_ms.set(Some(duration.as_secs_f64() * 1000.0));
            true
        }
        Some(AudioEvent::Progress {
            position,
            duration: None,
        }) => {
            view.position_ms.set(position.as_secs_f64() * 1000.0);
            true
        }
        Some(AudioEvent::Playing) => {
            view.state.set(PlaybackState::Playing);
            true
        }
        Some(AudioEvent::Paused) => {
            // Where it was, kept: a resume plays on from there.
            view.state.set(PlaybackState::Paused);
            true
        }
        Some(AudioEvent::Ended) => {
            view.state.set(PlaybackState::Ended);
            // At the end, not back at the start: the bar stays full.
            view.position_ms
                .set(view.duration_ms.get_untracked().unwrap_or(0.0));
            false
        }
        Some(AudioEvent::Failed { error, message }) => {
            log::warn!("audio {id}: {error:?}: {message}");
            view.state.set(PlaybackState::Failed);
            view.error.set(Some(message));
            false
        }
        None => false,
        // Buffering, or an event a newer runtime adds, this one does not know.
        Some(AudioEvent::Buffer { .. } | _) => true,
    }
}

/// Jumps to where [`crate::ui::playback::seek_to`] asked of the clip `id`
/// before its length was known, once that is.
fn jump_if_asked(player: &AudioPlayer, view: &PlaybackView, id: &str) {
    let duration_ms = view.duration_ms.get_untracked().unwrap_or(0.0);
    if duration_ms <= 0.0 {
        return;
    }
    if let Some(from_ms) = crate::ui::playback::take_pending_seek(id, duration_ms) {
        player.seek(Duration::from_secs_f64(from_ms / 1000.0));
    }
}

/// Plays `url` as the clip `id`, pauses it when it is the one playing, and
/// plays on from where a pause left it; a clip that ended starts over.
pub fn toggle(id: &str, url: &str) {
    if !is_current(id) {
        play(id, url, None);
        return;
    }
    match view().state.get_untracked() {
        // Loading counts as playing, as the pages draw it: a press pauses.
        PlaybackState::Playing | PlaybackState::Loading => pause(),
        PlaybackState::Paused => resume(),
        PlaybackState::Idle | PlaybackState::Ended | PlaybackState::Failed => {
            stop();
            play(id, url, None);
        }
    }
}

/// Whether `id` is the clip at hand (playing, loading or paused).
#[must_use]
pub fn is_current(id: &str) -> bool {
    view().id.with(|current| current.as_deref() == Some(id))
}

/// Pauses the clip playing, keeping where it is: [`resume`] plays on from
/// there. Nothing when nothing plays.
pub fn pause() {
    let asked = global::<Current>().with(|current| {
        current
            .0
            .borrow()
            .as_ref()
            .map(|at_hand| at_hand.control.send(Control::Pause).is_ok())
    });
    if asked == Some(false) {
        stop();
    }
}

/// Plays on from where [`pause`] left the clip at hand. Nothing when nothing
/// is paused.
pub fn resume() {
    let asked = global::<Current>().with(|current| {
        current
            .0
            .borrow()
            .as_ref()
            .map(|at_hand| at_hand.control.send(Control::Resume).is_ok())
    });
    if asked == Some(false) {
        stop();
    }
}

/// Stops what plays or is paused: the player is freed and its place lost.
pub fn stop() {
    bump_ticket();
    global::<Current>().with(|current| current.0.borrow_mut().take());
    if let Some(task) = global::<NowPlaying>().with(|now| now.0.borrow_mut().take()) {
        task.cancel();
    }
    let view = view();
    view.id.set(None);
    view.state.set(PlaybackState::Idle);
    view.position_ms.set(0.0);
}

/// The state the view shows for `clip`: playing, paused, or nothing.
#[must_use]
pub fn state_of(view: &PlaybackView, clip: &str) -> PlaybackState {
    if view.id.with(|id| id.as_deref() == Some(clip)) {
        view.state.get_untracked()
    } else {
        PlaybackState::Idle
    }
}
