//! The Decide page's state: the shared state (text and images), the questions,
//! and the decider's last answer, as the web Studio's Decide page keeps them.

use std::path::PathBuf;

use nsh_core::{
    file_dialog::{FileFilter, OpenDialog},
    prelude::*,
};
use serde_json::Value;

use crate::{
    api,
    api::{
        decide::{DecideRequest, DecideResponse, DecisionAnswer, QuestionKind},
        dto::{ModelSnapshot, ModelState, make_id},
    },
    store::{self, media as runner, refresh_runtime},
};

/// The state the page starts with, as the web's does.
pub const DEFAULT_STATE: &str = "Customer ticket #84729: Hi team, my company's automated payouts \
                                 have been failing with HTTP 502 since Tuesday morning. We have \
                                 140 contractors waiting on invoices and our finance director is \
                                 escalating to legal if this isn't resolved before 5pm today.";

/// A question as it is drafted: its name, kind, instructions and options.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftQuestion {
    /// Tells the questions apart while edited.
    pub id: String,
    /// The name the answer comes under.
    pub name: String,
    /// What it asks for.
    pub kind: QuestionKind,
    /// What the decider is told.
    pub instructions: String,
    /// The options, one a line, for a choice or a score.
    pub options: String,
}

impl DraftQuestion {
    /// A new question of `kind`, numbered `index`, as the page adds it.
    #[must_use]
    pub fn new(kind: QuestionKind, index: usize) -> Self {
        Self {
            id: make_id("q"),
            name: format!("{}_{index}", kind.word()),
            kind,
            instructions: kind.instructions().to_owned(),
            options: kind.options().to_owned(),
        }
    }

    /// The questions the page starts with, as the web's.
    #[must_use]
    pub fn defaults() -> Vec<Self> {
        vec![
            Self {
                id: "q1".to_owned(),
                name: "route".to_owned(),
                kind: QuestionKind::Choice,
                instructions: "Which team should handle this ticket?".to_owned(),
                options: "billing: payouts, invoices, ledger\nsales: pricing and enterprise \
                          deals\nsecurity: account compromise\nsupport: general inquiries"
                    .to_owned(),
            },
            Self {
                id: "q2".to_owned(),
                name: "urgent".to_owned(),
                kind: QuestionKind::Noul,
                instructions: "Does this ticket require urgent same-day escalation?".to_owned(),
                options: String::new(),
            },
            Self {
                id: "q3".to_owned(),
                name: "frustration".to_owned(),
                kind: QuestionKind::Score,
                instructions: "How frustrated is the customer?".to_owned(),
                options: "calm\nannoyed\nangry\nfurious".to_owned(),
            },
        ]
    }
}

/// An image attached to the state, as the request takes it.
#[derive(Debug, Clone, PartialEq)]
pub struct DecideImage {
    /// Tells the images apart.
    pub id: String,
    /// Its file's name.
    pub name: String,
    /// `data:<type>;base64,…`.
    pub data_url: String,
}

/// The Decide page.
#[derive(Debug, Clone, PartialEq)]
pub struct DecideState {
    /// The decider chosen, or none for the first the server lists.
    pub model: String,
    /// The state's text, which the request sends as JSON when it reads as it.
    pub state_text: String,
    /// The images attached to the state.
    pub images: Vec<DecideImage>,
    /// The questions.
    pub questions: Vec<DraftQuestion>,
    /// Whether the decider is running.
    pub running: bool,
    /// Why the last run failed.
    pub error: Option<String>,
    /// The last answer.
    pub result: Option<DecideResponse>,
}

impl Default for DecideState {
    fn default() -> Self {
        Self {
            model: String::new(),
            state_text: DEFAULT_STATE.to_owned(),
            images: Vec::new(),
            questions: DraftQuestion::defaults(),
            running: false,
            error: None,
            result: None,
        }
    }
}

/// The Decide page's state.
#[must_use]
pub fn decide() -> Signal<DecideState> {
    global()
}

/// The deciders the server has, as its runtime lists them: the models of the
/// decider's family, or with the `decide` capability, each with its state.
#[must_use]
pub fn deciders() -> Vec<(String, ModelState)> {
    store::runtime().with(|runtime| {
        runtime
            .models
            .iter()
            .filter(|model| is_decider(model))
            .map(|model| (model.descriptor.id.clone(), model.state))
            .collect()
    })
}

/// The family of the Strands Decider models, as the web Studio knows them.
const DECIDER_FAMILY: &str = "strands-decider";

/// Whether `model` is a decider: of the decider's family, or with the
/// `decide` capability.
#[must_use]
fn is_decider(model: &ModelSnapshot) -> bool {
    model.descriptor.family == DECIDER_FAMILY
        || model.descriptor.capabilities.iter().any(|c| c == "decide")
}

/// The decider a run asks: the chosen one, else the first listed, else the
/// web Studio's default.
#[must_use]
pub fn active_model() -> String {
    let chosen = decide().with(|state| state.model.clone());
    if !chosen.is_empty() {
        return chosen;
    }
    deciders()
        .into_iter()
        .next()
        .map_or_else(|| api::decide::DEFAULT_MODEL.to_owned(), |(id, _)| id)
}

fn update(change: impl FnOnce(&mut DecideState) + 'static) {
    decide().update(|state| change(state));
}

/// Chooses a decider by id.
pub fn set_model(id: &str) {
    let id = id.to_owned();
    update(move |state| state.model = id);
}

/// Sets the state's text.
pub fn set_state_text(text: String) {
    update(move |state| state.state_text = text);
}

/// Asks for image files to attach to the state.
pub fn pick_images() {
    runner::root_spawn(async move {
        let filter = FileFilter::new("Images", ["png", "jpg", "jpeg", "webp", "gif"]);
        let picked = pick_paths(OpenDialog::files().multiple(true).filter(filter)).await;
        let Some(paths) = picked.unwrap_or_else(|error| {
            log::warn!("decide images: {error}");
            None
        }) else {
            return;
        };
        for path in paths {
            attach(path).await;
        }
    });
}

/// Attaches the image at `path` to the state, as a data URL.
async fn attach(path: PathBuf) {
    let Some(bytes) = tokio::fs::read(&path).await.ok() else {
        return;
    };
    let name = path.file_name().map_or_else(
        || "image".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let mime = match path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("jpg" | "jpeg") => "image/jpeg",
        _ => return,
    };
    let data_url = format!("data:{mime};base64,{}", api::speech::base64(&bytes));
    update(move |state| {
        state.images.push(DecideImage {
            id: make_id("img"),
            name,
            data_url,
        });
    });
}

/// Drops an attached image.
pub fn remove_image(id: &str) {
    let id = id.to_owned();
    update(move |state| state.images.retain(|image| image.id != id));
}

/// Adds a question of `kind`, numbered after the ones there are.
pub fn add_question(kind: QuestionKind) {
    let index = decide().with(|state| state.questions.len()) + 1;
    let question = DraftQuestion::new(kind, index);
    update(move |state| state.questions.push(question));
}

/// Removes a question.
pub fn remove_question(id: &str) {
    let id = id.to_owned();
    update(move |state| state.questions.retain(|question| question.id != id));
}

/// Names a question.
pub fn set_question_name(id: &str, name: String) {
    let id = id.to_owned();
    update(move |state| {
        if let Some(question) = state.questions.iter_mut().find(|q| q.id == id) {
            question.name = name;
        }
    });
}

/// Changes what a question asks for.
pub fn set_question_kind(id: &str, kind: QuestionKind) {
    let id = id.to_owned();
    update(move |state| {
        if let Some(question) = state.questions.iter_mut().find(|q| q.id == id) {
            question.kind = kind;
        }
    });
}

/// Sets a question's instructions.
pub fn set_question_instructions(id: &str, instructions: String) {
    let id = id.to_owned();
    update(move |state| {
        if let Some(question) = state.questions.iter_mut().find(|q| q.id == id) {
            question.instructions = instructions;
        }
    });
}

/// Sets a question's options, one a line.
pub fn set_question_options(id: &str, options: String) {
    let id = id.to_owned();
    update(move |state| {
        if let Some(question) = state.questions.iter_mut().find(|q| q.id == id) {
            question.options = options;
        }
    });
}

/// The state as the request takes it: the text, or the JSON it reads as.
#[must_use]
pub fn parsed_state(text: &str) -> Value {
    let trimmed = text.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(text.to_owned()))
    } else {
        Value::String(text.to_owned())
    }
}

/// The request a run sends, built from the page as it stands, for the decider
/// `model`.
#[must_use]
pub fn request_for(state: &DecideState, model: String) -> DecideRequest {
    let mut questions = serde_json::Map::new();
    for question in &state.questions {
        let key = if question.name.trim().is_empty() {
            question.id.clone()
        } else {
            question.name.trim().to_owned()
        };
        questions.insert(
            key,
            question
                .kind
                .spec(&question.instructions, &question.options),
        );
    }
    DecideRequest {
        model: Some(model),
        state: parsed_state(&state.state_text),
        images: state
            .images
            .iter()
            .map(|image| image.data_url.clone())
            .collect(),
        questions,
    }
}

/// The request a run sends for the decider the page chose.
#[must_use]
pub fn request_of(state: &DecideState) -> DecideRequest {
    request_for(state, active_model())
}

/// The answers in the page's question order, each read as the kind it says
/// it is; a question the answer does not name comes last, by name.
#[must_use]
pub fn answers_in_order(result: &DecideResponse) -> Vec<(String, DecisionAnswer)> {
    let mut answers = result.answers();
    let names = decide().with(|state| {
        state
            .questions
            .iter()
            .map(|question| {
                if question.name.trim().is_empty() {
                    question.id.clone()
                } else {
                    question.name.trim().to_owned()
                }
            })
            .collect::<Vec<_>>()
    });
    answers.sort_by(|a, b| {
        let position = |name: &str| names.iter().position(|known| known == name);
        match (position(&a.0), position(&b.0)) {
            (Some(a), Some(b)) => a.cmp(&b),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.0.cmp(&b.0),
        }
    });
    answers
}

/// Whether there is something to ask.
#[must_use]
pub fn can_run() -> bool {
    decide().with(|state| !state.running && !state.questions.is_empty())
}

/// Asks the decider: one pass over the state and the questions.
#[must_use]
pub fn run() -> bool {
    let request = decide()
        .with(|state| (!state.running && !state.questions.is_empty()).then(|| request_of(state)));
    let Some(request) = request else {
        return false;
    };
    update(|state| {
        state.running = true;
        state.error = None;
    });
    runner::root_spawn(async move {
        let outcome = api::decide::run(&request).await;
        update(move |state| {
            state.running = false;
            match outcome {
                Ok(result) => state.result = Some(result),
                Err(error) => state.error = Some(error.to_string()),
            }
        });
        // The decider may have loaded: the runtime says so.
        refresh_runtime();
    });
    true
}

/// Reads the state the page drafts, for the request's tests.
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn test_should_build_the_request_from_the_page() {
        let state = DecideState::default();
        let request = request_for(
            &DecideState {
                state_text: "{\"ticket\": 1}".to_owned(),
                ..state
            },
            "strands-decider-12b".to_owned(),
        );
        assert_eq!(request.model.as_deref(), Some("strands-decider-12b"));
        assert_eq!(request.state, json!({"ticket": 1}));
        assert_eq!(request.questions.len(), 3);
        assert_eq!(request.questions["route"]["type"], "choice");
        assert_eq!(
            request.questions["urgent"],
            QuestionKind::Noul.spec("Does this ticket require urgent same-day escalation?", "")
        );
        assert_eq!(
            request.questions["frustration"]["criteria"],
            json!(["calm", "annoyed", "angry", "furious"])
        );
        assert_eq!(
            parsed_state("not json"),
            Value::String("not json".to_owned())
        );
        assert_eq!(parsed_state("{broken"), Value::String("{broken".to_owned()));
        let added = DraftQuestion::new(QuestionKind::Score, 4);
        assert_eq!(added.name, "score_4");
        assert_eq!(added.options, "low\nmedium\nhigh");
    }

    #[test]
    fn test_should_list_a_decider_by_its_family_or_its_capability() {
        let model = |json: &str| serde_json::from_str::<ModelSnapshot>(json).unwrap();
        let by_family = model(
            r#"{"descriptor":{"id":"strands-decider-12b","family":"strands-decider","capabilities":["chat"]},"state":"unloaded","allocatedBytes":0,"activeLeases":0,"pinned":false}"#,
        );
        let by_capability = model(
            r#"{"descriptor":{"id":"gemma-decide","family":"gemma","capabilities":["decide","chat"]},"state":"ready","allocatedBytes":0,"activeLeases":0,"pinned":false}"#,
        );
        let chat = model(
            r#"{"descriptor":{"id":"qwen4-35b-a3b","family":"qwen4","capabilities":["chat"]},"state":"ready","allocatedBytes":0,"activeLeases":0,"pinned":false}"#,
        );
        assert!(is_decider(&by_family));
        assert!(is_decider(&by_capability));
        assert!(!is_decider(&chat));
    }
}
