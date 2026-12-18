//! Strands Decider v2: one pass of the Gemma 4 System-1 decider over a state
//! and several questions (`POST /v1/decide`), as the web Studio's Decide page
//! asks it.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::api::client::{self, ApiResult};

/// The model the web Studio asks when the server has none in its list.
pub const DEFAULT_MODEL: &str = "strands-decider-e2b";

/// What a question asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionKind {
    /// A yes/no (`noul`).
    Noul,
    /// One of the named options.
    Choice,
    /// A place on an ordered rubric.
    Score,
}

impl QuestionKind {
    /// Every kind, as the page's add buttons list them.
    pub const ALL: [QuestionKind; 3] = [
        QuestionKind::Choice,
        QuestionKind::Noul,
        QuestionKind::Score,
    ];

    /// The word the request and the page use.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            QuestionKind::Noul => "noul",
            QuestionKind::Choice => "choice",
            QuestionKind::Score => "score",
        }
    }

    /// The question's text as the page adds it.
    #[must_use]
    pub fn instructions(self) -> &'static str {
        match self {
            QuestionKind::Noul => "Does the statement hold for this state?",
            QuestionKind::Choice => "Select the best category.",
            QuestionKind::Score => "Rate the severity.",
        }
    }

    /// The options the page starts the question with, one a line.
    #[must_use]
    pub fn options(self) -> &'static str {
        match self {
            QuestionKind::Noul => "",
            QuestionKind::Choice => "option_a: description A\noption_b: description B",
            QuestionKind::Score => "low\nmedium\nhigh",
        }
    }

    /// What the options box says when empty.
    #[must_use]
    pub fn placeholder(self) -> &'static str {
        match self {
            QuestionKind::Noul => "",
            QuestionKind::Choice => "One option per line (name: optional description)",
            QuestionKind::Score => "One ordered rubric level per line (lowest first)",
        }
    }

    /// The question as the request takes it: a choice's lines are
    /// `name: description` (or a bare name), a score's lines its levels.
    #[must_use]
    pub fn spec(self, instructions: &str, options: &str) -> Value {
        match self {
            QuestionKind::Noul => json!({ "type": "noul", "instructions": instructions }),
            QuestionKind::Choice => {
                let criteria: serde_json::Map<String, Value> = options
                    .lines()
                    .map(str::trim)
                    .filter(|line| !line.is_empty())
                    .map(|line| match line.find(':') {
                        Some(at) if at > 0 => {
                            (line[..at].trim().to_owned(), json!(line[at + 1..].trim()))
                        }
                        _ => (line.to_owned(), Value::Null),
                    })
                    .collect();
                json!({ "type": "choice", "instructions": instructions, "criteria": criteria })
            }
            QuestionKind::Score => json!({
                "type": "score",
                "instructions": instructions,
                "criteria": options.lines().map(str::trim).filter(|line| !line.is_empty()).collect::<Vec<_>>(),
            }),
        }
    }
}

/// `POST /v1/decide`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DecideRequest {
    /// The decider, when the server has more than one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The state: text, or JSON when the text reads as it.
    pub state: Value,
    /// The images attached to the state, as data URLs.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// The questions by name.
    pub questions: serde_json::Map<String, Value>,
}

/// One answer, as the decider gives it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DecisionAnswer {
    /// A yes/no: the probability that it holds.
    Noul {
        /// P(true).
        noul: f64,
    },
    /// The chosen option, with every option's probability.
    Choice {
        /// The option's name.
        choice: String,
        /// Each option's probability.
        probabilities: serde_json::Map<String, Value>,
        /// The chosen one's probability.
        confidence: f64,
    },
    /// A place on the rubric, with each level's probability and legend.
    Score {
        /// The expected place, in levels from 0.
        score: f64,
        /// What each level is called.
        legend: serde_json::Map<String, Value>,
        /// Each level's probability.
        probabilities: serde_json::Map<String, Value>,
        /// The top level's probability.
        confidence: f64,
    },
}

impl DecisionAnswer {
    /// The kind's word, for the page's badge.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            DecisionAnswer::Noul { .. } => "noul",
            DecisionAnswer::Choice { .. } => "choice",
            DecisionAnswer::Score { .. } => "score",
        }
    }

    /// The one line the web Studio sums an answer up in.
    #[must_use]
    pub fn summary(&self) -> String {
        match self {
            DecisionAnswer::Noul { noul } => format!("P(true) = {:.1}%", noul * 100.0),
            DecisionAnswer::Choice {
                choice, confidence, ..
            } => format!("{choice} · conf {:.1}%", confidence * 100.0),
            DecisionAnswer::Score {
                score, confidence, ..
            } => format!("score {score:.2} · conf {:.1}%", confidence * 100.0),
        }
    }

    /// Each option's probability, largest first, with its legend when there
    /// is one.
    #[must_use]
    pub fn probabilities(&self) -> Vec<(String, f64, Option<String>)> {
        let (probabilities, legend) = match self {
            DecisionAnswer::Noul { .. } => return Vec::new(),
            DecisionAnswer::Choice { probabilities, .. } => (probabilities, None),
            DecisionAnswer::Score {
                probabilities,
                legend,
                ..
            } => (probabilities, Some(legend)),
        };
        let mut rows: Vec<(String, f64, Option<String>)> = probabilities
            .iter()
            .map(|(name, value)| {
                let probability = value.as_f64().unwrap_or(0.0);
                let described = legend
                    .and_then(|legend| legend.get(name))
                    .and_then(Value::as_str);
                (name.clone(), probability, described.map(str::to_owned))
            })
            .collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        rows
    }
}

/// What one pass cost.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct DecideUsage {
    /// The state's tokens.
    pub state_tokens: u64,
    /// The questions' tokens.
    pub question_tokens: u64,
    /// Both.
    pub total_tokens: u64,
    /// How long it took.
    pub latency_ms: f64,
    /// Whether the state's prefix KV was reused from an earlier request
    /// (the server skipped the state's prefill and any vision pass); absent
    /// when it was not.
    #[serde(default)]
    pub state_cache_hit: bool,
}

/// `POST /v1/decide`'s answer.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct DecideResponse {
    /// The decider that answered.
    pub model: String,
    /// The answers by question name.
    pub answers: serde_json::Map<String, Value>,
    /// What it cost.
    pub usage: DecideUsage,
}

impl DecideResponse {
    /// The answers, each read as the kind it says it is.
    #[must_use]
    pub fn answers(&self) -> Vec<(String, DecisionAnswer)> {
        self.answers
            .iter()
            .filter_map(|(name, value)| {
                serde_json::from_value::<DecisionAnswer>(value.clone())
                    .ok()
                    .map(|answer| (name.clone(), answer))
            })
            .collect()
    }
}

/// Asks the decider: one pass over `request`'s state and questions.
///
/// # Errors
///
/// [`client::ApiError`] when the server refuses or cannot answer.
pub async fn run(request: &DecideRequest) -> ApiResult<DecideResponse> {
    let body = client::json(request)?;
    client::write("POST", "/v1/decide", &body).await
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_read_whether_the_states_prefix_came_from_the_cache() {
        let hit: DecideUsage = serde_json::from_str(
            r#"{"state_tokens":10,"question_tokens":5,"total_tokens":15,"latency_ms":1.5,"state_cache_hit":true}"#,
        )
        .unwrap();
        assert!(hit.state_cache_hit);
        // Absent, as the server sends it when the state was prefilled: not a hit.
        let miss: DecideUsage = serde_json::from_str(
            r#"{"state_tokens":10,"question_tokens":5,"total_tokens":15,"latency_ms":1.5}"#,
        )
        .unwrap();
        assert!(!miss.state_cache_hit);
    }

    #[test]
    fn test_should_write_the_questions_as_the_web_does() {
        let choice = QuestionKind::Choice.spec(
            "Which team?",
            "billing: payouts, invoices\nsales\n\nsecurity: account compromise",
        );
        assert_eq!(choice["type"], "choice");
        let criteria = choice["criteria"].as_object().unwrap();
        assert_eq!(criteria.len(), 3);
        assert_eq!(criteria["billing"], "payouts, invoices");
        assert_eq!(criteria["sales"], Value::Null);
        let score = QuestionKind::Score.spec("How bad?", "calm\n\nangry\n");
        assert_eq!(score["criteria"], json!(["calm", "angry"]));
        assert_eq!(QuestionKind::Noul.spec("Urgent?", "")["type"], "noul");
    }

    #[test]
    fn test_should_read_an_answer() {
        let response: DecideResponse = serde_json::from_value(json!({
            "model": "strands-decider-e2b",
            "answers": {
                "route": { "type": "choice", "choice": "billing", "probabilities": { "billing": 0.9, "sales": 0.1 }, "confidence": 0.9 },
                "urgent": { "type": "noul", "noul": 0.75 },
                "frustration": { "type": "score", "score": 1.5, "legend": { "0": "calm", "1": "annoyed" }, "probabilities": { "0": 0.25, "1": 0.75 }, "confidence": 0.75 }
            },
            "usage": { "state_tokens": 10, "question_tokens": 20, "total_tokens": 30, "latency_ms": 12.5 }
        }))
        .unwrap();
        let answers = response.answers();
        assert_eq!(answers.len(), 3);
        let by_name = |name: &str| {
            answers
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, answer)| answer)
                .unwrap()
        };
        assert_eq!(by_name("route").summary(), "billing · conf 90.0%");
        assert_eq!(by_name("urgent").summary(), "P(true) = 75.0%");
        let rows = by_name("frustration").probabilities();
        assert_eq!(rows[0].0, "1");
        assert_eq!(rows[0].1, 0.75);
        assert_eq!(rows[0].2.as_deref(), Some("annoyed"));
    }
}
