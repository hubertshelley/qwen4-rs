//! System-One request & response schema compatible with `strands-labs/strands-decider`
//! (`clade:RFC-135`).

use std::fmt;

use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{self, MapAccess, Visitor},
    ser::SerializeMap,
};
use serde_json::Value;

use crate::{
    codes::MAX_CODES,
    error::{Result, StrandsDeciderError},
};

/// Default description for `noul` `"false"` option when omitted by caller.
pub const NOUL_DEFAULT_FALSE: &str = "the statement does not hold for this state";
/// Default description for `noul` `"true"` option when omitted by caller.
pub const NOUL_DEFAULT_TRUE: &str = "the statement holds for this state";

/// Insertion-order-preserving JSON object wrapper (`Vec<(String, V)>`).
///
/// Preserves exact option and question ordering from incoming JSON so answer codes `A, B, C...`
/// match `strands-decider` 1:1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderedMap<V>(pub Vec<(String, V)>);

impl<V> Default for OrderedMap<V> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<V> OrderedMap<V> {
    /// Creates an empty ordered map.
    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Inserts or appends a key-value pair.
    pub fn push(&mut self, key: impl Into<String>, value: V) {
        self.0.push((key.into(), value));
    }

    /// Returns the number of entries.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterates `(key, value)` in insertion order.
    pub fn iter(&self) -> std::slice::Iter<'_, (String, V)> {
        self.0.iter()
    }
}

impl<V: Serialize> Serialize for OrderedMap<V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

impl<'de, V: Deserialize<'de>> Deserialize<'de> for OrderedMap<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct OrderedMapVisitor<V>(std::marker::PhantomData<V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for OrderedMapVisitor<V> {
            type Value = OrderedMap<V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object preserving key order")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut access: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut entries = Vec::with_capacity(access.size_hint().unwrap_or(0));
                while let Some((k, v)) = access.next_entry::<String, V>()? {
                    entries.push((k, v));
                }
                Ok(OrderedMap(entries))
            }
        }

        deserializer.deserialize_map(OrderedMapVisitor(std::marker::PhantomData))
    }
}

/// Question type in Strands Decider v2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionKind {
    /// Binary true/false probability (`false` = A, `true` = B).
    Noul,
    /// Categorical selection among 2..=255 named options.
    Choice,
    /// Ordered rubric rating among 2..=10 levels (`"0"` .. `"L-1"`).
    Score,
}

impl QuestionKind {
    /// Wire string identifier (`"noul"`, `"choice"`, `"score"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

/// Raw question specification accepted in a [`DecideRequest`].
///
/// Mirrors `strands_decider.core.request`: `type` may be omitted and is inferred from `criteria`
/// (`None` or `{false/true}` -> `noul`, any other object -> `choice`, array -> `score`).
#[derive(Debug, Clone, Serialize)]
pub struct QuestionSpec {
    /// Optional explicit type (`noul`, `choice`, or `score`).
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<QuestionKind>,
    /// Instructions string or structured JSON content.
    pub instructions: Value,
    /// Optional criteria: object for `noul`/`choice`, array of strings for `score`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub criteria: Option<CriteriaValue>,
}

/// Criteria payload preserving exact JSON key order for objects.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum CriteriaValue {
    /// Object mapping option name -> optional description/rubric.
    Map(OrderedMap<Option<Value>>),
    /// Ordered list of score rubric strings (`2..=10`).
    List(Vec<String>),
}

impl<'de> Deserialize<'de> for CriteriaValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct CriteriaVisitor;

        impl<'de> Visitor<'de> for CriteriaVisitor {
            type Value = CriteriaValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object of option criteria or a JSON array of score rubrics")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut access: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut entries = Vec::with_capacity(access.size_hint().unwrap_or(0));
                while let Some((k, v)) = access.next_entry::<String, Option<Value>>()? {
                    entries.push((k, v));
                }
                Ok(CriteriaValue::Map(OrderedMap(entries)))
            }

            fn visit_seq<A: de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut list = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element::<String>()? {
                    list.push(item);
                }
                Ok(CriteriaValue::List(list))
            }
        }

        deserializer.deserialize_any(CriteriaVisitor)
    }
}

impl<'de> Deserialize<'de> for QuestionSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Helper {
            #[serde(rename = "type")]
            kind: Option<QuestionKind>,
            instructions: Value,
            criteria: Option<CriteriaValue>,
        }
        let h = Helper::deserialize(deserializer)?;
        Ok(Self {
            kind: h.kind,
            instructions: h.instructions,
            criteria: h.criteria,
        })
    }
}

/// Normalised question ready for `strands-chat` prompt rendering.
#[derive(Debug, Clone)]
pub struct NormalisedQuestion {
    /// Question type (`noul`, `choice`, or `score`).
    pub kind: QuestionKind,
    /// Rendered instruction content.
    pub instructions: Value,
    /// Ordered option labels (`["false", "true"]` for `noul`, `"0".."L-1"` for `score`).
    pub options: Vec<String>,
    /// Optional descriptions aligned 1:1 with `options`.
    pub criteria: Vec<Option<Value>>,
}

impl QuestionSpec {
    /// Convenience constructor for a `noul` (yes/no) question.
    #[must_use]
    pub fn noul(instructions: impl Into<String>) -> Self {
        Self {
            kind: Some(QuestionKind::Noul),
            instructions: Value::String(instructions.into()),
            criteria: None,
        }
    }

    /// Convenience constructor for a `choice` question.
    #[must_use]
    pub fn choice(
        instructions: impl Into<String>,
        options: impl IntoIterator<Item = (String, Option<String>)>,
    ) -> Self {
        let mut map = OrderedMap::new();
        for (k, v) in options {
            map.push(k, v.map(Value::String));
        }
        Self {
            kind: Some(QuestionKind::Choice),
            instructions: Value::String(instructions.into()),
            criteria: Some(CriteriaValue::Map(map)),
        }
    }

    /// Convenience constructor for a `score` question (`2..=10` ordered levels, lowest first).
    #[must_use]
    pub fn score(instructions: impl Into<String>, levels: Vec<String>) -> Self {
        Self {
            kind: Some(QuestionKind::Score),
            instructions: Value::String(instructions.into()),
            criteria: Some(CriteriaValue::List(levels)),
        }
    }

    /// Resolves implicit type inference and validates option count bounds.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::InvalidRequest`] on schema mismatch or out-of-range options.
    pub fn normalise(&self, name: &str) -> Result<NormalisedQuestion> {
        let inferred_kind = match self.kind {
            Some(k) => k,
            None => match &self.criteria {
                None => QuestionKind::Noul,
                Some(CriteriaValue::Map(m))
                    if m.iter().all(|(k, _)| k == "false" || k == "true") =>
                {
                    QuestionKind::Noul
                }
                Some(CriteriaValue::Map(_)) => QuestionKind::Choice,
                Some(CriteriaValue::List(_)) => QuestionKind::Score,
            },
        };

        match inferred_kind {
            QuestionKind::Noul => {
                let mut false_desc = Some(Value::String(NOUL_DEFAULT_FALSE.to_owned()));
                let mut true_desc = Some(Value::String(NOUL_DEFAULT_TRUE.to_owned()));
                if let Some(crit) = &self.criteria {
                    let CriteriaValue::Map(m) = crit else {
                        return Err(StrandsDeciderError::InvalidRequest(format!(
                            "question `{name}` (noul): criteria must be an object with keys \
                             `false`/`true`"
                        )));
                    };
                    for (k, v) in m.iter() {
                        match k.as_str() {
                            "false" => false_desc = v.clone(),
                            "true" => true_desc = v.clone(),
                            other => {
                                return Err(StrandsDeciderError::InvalidRequest(format!(
                                    "question `{name}` (noul): unexpected criteria key `{other}`"
                                )));
                            }
                        }
                    }
                }
                Ok(NormalisedQuestion {
                    kind: QuestionKind::Noul,
                    instructions: self.instructions.clone(),
                    options: vec!["false".to_owned(), "true".to_owned()],
                    criteria: vec![false_desc, true_desc],
                })
            }
            QuestionKind::Choice => {
                let Some(CriteriaValue::Map(m)) = &self.criteria else {
                    return Err(StrandsDeciderError::InvalidRequest(format!(
                        "question `{name}` (choice): criteria must be an object of \
                         2..={MAX_CODES} options"
                    )));
                };
                if m.len() < 2 || m.len() > MAX_CODES {
                    return Err(StrandsDeciderError::InvalidRequest(format!(
                        "question `{name}` (choice): expected 2..={MAX_CODES} options, got {}",
                        m.len()
                    )));
                }
                let mut options = Vec::with_capacity(m.len());
                let mut criteria = Vec::with_capacity(m.len());
                for (k, v) in m.iter() {
                    options.push(k.clone());
                    criteria.push(v.clone());
                }
                Ok(NormalisedQuestion {
                    kind: QuestionKind::Choice,
                    instructions: self.instructions.clone(),
                    options,
                    criteria,
                })
            }
            QuestionKind::Score => {
                let Some(CriteriaValue::List(levels)) = &self.criteria else {
                    return Err(StrandsDeciderError::InvalidRequest(format!(
                        "question `{name}` (score): criteria must be an array of 2..=10 rubric \
                         strings"
                    )));
                };
                if levels.len() < 2 || levels.len() > 10 {
                    return Err(StrandsDeciderError::InvalidRequest(format!(
                        "question `{name}` (score): expected 2..=10 levels, got {}",
                        levels.len()
                    )));
                }
                let options = (0..levels.len()).map(|i| i.to_string()).collect();
                let criteria = levels
                    .iter()
                    .map(|s| Some(Value::String(s.clone())))
                    .collect();
                Ok(NormalisedQuestion {
                    kind: QuestionKind::Score,
                    instructions: self.instructions.clone(),
                    options,
                    criteria,
                })
            }
        }
    }
}

/// System-One decision request (`POST /v1/decide`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecideRequest {
    /// State text or structured JSON evaluated by all questions.
    #[serde(default = "default_empty_string")]
    pub state: Value,
    /// Named questions (`>= 1`) evaluated over `state` in insertion order.
    pub questions: OrderedMap<QuestionSpec>,
    /// Optional model ID override.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional images (Phase 2; rejected cleanly in Phase 1).
    #[serde(default)]
    pub images: Vec<String>,
}

fn default_empty_string() -> Value {
    Value::String(String::new())
}

/// Structured answer for a single question (matching `strands-decider` System-One schema).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DecisionAnswer {
    /// Binary `noul` probability (`P(true)` rounded to 4 decimals).
    Noul {
        /// Calibrated probability that the statement holds (`0.0..=1.0`).
        noul: f64,
    },
    /// Categorical `choice` answer with per-option probabilities and normalized confidence.
    Choice {
        /// Winning option name.
        choice: String,
        /// Per-option calibrated probabilities in request order.
        probabilities: OrderedMap<f64>,
        /// Normalized confidence `(N * p_max - 1) / (N - 1)`.
        confidence: f64,
    },
    /// Ordered `score` answer with expected value, rubric legend, distribution, and confidence.
    Score {
        /// Expected score `sum(i * p_i)`.
        score: f64,
        /// Level index -> rubric text mapping.
        legend: OrderedMap<String>,
        /// Level index -> probability distribution.
        probabilities: OrderedMap<f64>,
        /// Concentration confidence `(sigma_max - sigma) / (sigma_max - sigma_floor)`.
        confidence: f64,
    },
}

/// Token & timing diagnostics returned alongside decision answers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecideUsage {
    /// State prefix token count (encoded once).
    pub state_tokens: usize,
    /// Sum of question suffix tokens across all questions.
    pub question_tokens: usize,
    /// Total tokens processed (`state_tokens + question_tokens`).
    pub total_tokens: usize,
    /// End-to-end forward + readout latency in milliseconds.
    pub latency_ms: f64,
    /// Whether the state prefix KV cache (`0..first_kv_shared_layer`) was reused from a prior
    /// request (skipping state prefill and any Vision Tower pass).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub state_cache_hit: bool,
}

/// Complete response from [`crate::StrandsDeciderModel::decide`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecideResponse {
    /// Model identifier.
    pub model: String,
    /// Question name -> structured decision answer in request order.
    pub answers: OrderedMap<DecisionAnswer>,
    /// Token and latency accounting.
    pub usage: DecideUsage,
}
