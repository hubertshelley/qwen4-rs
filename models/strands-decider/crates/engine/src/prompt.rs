//! `strands-chat` prompt renderer matching `strands_decider.core.prompt` (`clade:RFC-135`).
//!
//! Control tokens (`<bos>`, `<|turn>`, `<turn|>`) are injected directly by ID, while every text
//! span is tokenized with special-token matching disabled so caller text containing `<turn|>` or
//! `<bos>` can never forge control tokens.

use serde_json::Value;
use tokenizers::Tokenizer;

use crate::{
    codes::{
        BOS_TOKEN_ID, CODES, IMAGE_CLOSE_TOKEN_ID, IMAGE_OPEN_TOKEN_ID, IMAGE_SOFT_TOKEN_ID,
        TURN_CLOSE_TOKEN_ID, TURN_OPEN_TOKEN_ID,
    },
    error::{Result, StrandsDeciderError},
    request::{DecideRequest, QuestionKind},
    vision::{PreparedImage, decode_and_prepare_image},
};

/// Default Gemma 4 image patch edge (`16` px).
const GEMMA4_PATCH_SIZE: usize = 16;
/// Default Gemma 4 vision pooling kernel (`3x3` patches per soft token).
const GEMMA4_POOLING_KERNEL_SIZE: usize = 3;
/// Default Gemma 4 maximum soft tokens per image (`280`).
const GEMMA4_MAX_SOFT_TOKENS: usize = 280;

/// One rendered question ready for GPU evaluation over the shared state prefix.
#[derive(Debug, Clone)]
pub struct RenderedQuestion {
    /// Question name from the request map.
    pub name: String,
    /// Normalized question kind (`noul`, `choice`, or `score`).
    pub kind: QuestionKind,
    /// Question suffix token IDs (appended after `state_ids`).
    pub question_ids: Vec<u32>,
    /// Assigned answer codes (`CODES[0..options.len()]`).
    pub codes: Vec<&'static str>,
    /// Option names in request order.
    pub options: Vec<String>,
    /// Rendered option descriptions aligned 1:1 with `options`.
    pub descriptions: Vec<String>,
}

/// Complete tokenized request sharing a single `state_ids` prefix across all questions.
#[derive(Debug, Clone)]
pub struct RenderedRequest {
    /// Shared state prefix token IDs (`<bos><|turn>user\n<state>\n...\n</state>\n`).
    pub state_ids: Vec<u32>,
    /// Decoded & patchified images aligned to `<|image|>` placeholder spans inside `state_ids`.
    pub images: Vec<PreparedImage>,
    /// Ordered rendered questions.
    pub questions: Vec<RenderedQuestion>,
}

impl RenderedRequest {
    /// Total tokens encoded when sharing `state_ids` once across all questions.
    #[must_use]
    pub fn input_tokens(&self) -> usize {
        self.state_ids.len()
            + self
                .questions
                .iter()
                .map(|q| q.question_ids.len())
                .sum::<usize>()
    }
}

enum Part {
    Control(u32),
    Text(String),
}

/// Renders a JSON content value exactly as `strands_decider.core.prompt.render_content`:
/// strings are trimmed; arrays/objects are pretty-printed with 2-space indent; `null` -> `""`.
#[must_use]
pub fn render_content(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(s) => s.trim().to_owned(),
        other => serde_json::to_string_pretty(other).unwrap_or_default(),
    }
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn option_line(code: &str, name: &str, description: &str) -> String {
    let name = collapse_whitespace(name);
    let description = collapse_whitespace(description);
    let mut line = format!("{code}.");
    if !name.is_empty() {
        line.push(' ');
        line.push_str(&name);
    }
    if !description.is_empty() {
        line.push_str(" \u{2014} ");
        line.push_str(&description);
    }
    line.push('\n');
    line
}

const fn kind_header(kind: QuestionKind) -> &'static str {
    match kind {
        QuestionKind::Noul => "Decide whether the statement is true of the state.",
        QuestionKind::Choice => "Select exactly one option.",
        QuestionKind::Score => "Rate the state against the ordered levels below (lowest first).",
    }
}

fn encode_parts(tokenizer: &Tokenizer, parts: &[Part]) -> Result<Vec<u32>> {
    let mut ids = Vec::with_capacity(parts.len() * 8);
    let mut text_run = String::new();
    let flush = |text_run: &mut String, ids: &mut Vec<u32>| -> Result<()> {
        if !text_run.is_empty() {
            let enc = tokenizer
                .encode(text_run.as_str(), false)
                .map_err(|e| StrandsDeciderError::Tokenizer(e.to_string()))?;
            ids.extend_from_slice(enc.get_ids());
            text_run.clear();
        }
        Ok(())
    };

    for part in parts {
        match part {
            Part::Control(id) => {
                flush(&mut text_run, &mut ids)?;
                ids.push(*id);
            }
            Part::Text(s) => text_run.push_str(s),
        }
    }
    flush(&mut text_run, &mut ids)?;
    Ok(ids)
}

/// Renders `request` into `state_ids`, optional prepared images, and per-question `question_ids`
/// using `strands-chat`, enforcing `max_length` (never silently truncating).
///
/// `tokenizer` MUST have `set_encode_special_tokens(true)` configured (done automatically by
/// [`crate::StrandsDeciderModel::load`]) so special-token strings inside user text stay plain text.
///
/// # Errors
///
/// Returns [`StrandsDeciderError`] if the request is empty, has invalid images, exceeds
/// `max_length`, or fails tokenization.
pub fn render_request(
    request: &DecideRequest,
    tokenizer: &Tokenizer,
    max_length: usize,
) -> Result<RenderedRequest> {
    if request.questions.is_empty() {
        return Err(StrandsDeciderError::InvalidRequest(
            "request must contain at least one question".to_owned(),
        ));
    }

    let mut prepared_images = Vec::with_capacity(request.images.len());
    for img_b64 in &request.images {
        prepared_images.push(decode_and_prepare_image(
            img_b64,
            GEMMA4_PATCH_SIZE,
            GEMMA4_POOLING_KERNEL_SIZE,
            GEMMA4_MAX_SOFT_TOKENS,
        )?);
    }

    let state_str = render_content(&request.state);
    let mut state_parts = vec![
        Part::Control(BOS_TOKEN_ID),
        Part::Control(TURN_OPEN_TOKEN_ID),
        Part::Text("user\n<state>\n".to_owned()),
    ];
    for img in &prepared_images {
        state_parts.push(Part::Control(IMAGE_OPEN_TOKEN_ID));
        for _ in 0..img.num_soft_tokens {
            state_parts.push(Part::Control(IMAGE_SOFT_TOKEN_ID));
        }
        state_parts.push(Part::Control(IMAGE_CLOSE_TOKEN_ID));
        state_parts.push(Part::Text("\n".to_owned()));
    }
    if !state_str.is_empty() {
        state_parts.push(Part::Text(format!("{state_str}\n")));
    }
    state_parts.push(Part::Text("</state>\n".to_owned()));
    let state_ids = encode_parts(tokenizer, &state_parts)?;

    // Record each image's exact soft-token placeholder start index inside `state_ids`.
    let mut img_idx = 0_usize;
    for (pos, &tok) in state_ids.iter().enumerate() {
        if tok == IMAGE_OPEN_TOKEN_ID {
            if let Some(im) = prepared_images.get_mut(img_idx) {
                im.span_start = pos + 1;
            }
            img_idx += 1;
        }
    }
    if img_idx != prepared_images.len() {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "internal image placeholder count mismatch: expected {}, found {img_idx}",
            prepared_images.len()
        )));
    }

    let mut questions = Vec::with_capacity(request.questions.len());
    for (name, spec) in request.questions.iter() {
        let norm = spec.normalise(name)?;
        let instructions = render_content(&norm.instructions);
        let codes: Vec<&'static str> = CODES[..norm.options.len()].to_vec();
        let mut descriptions = Vec::with_capacity(norm.options.len());
        let mut option_lines = String::new();
        for ((&code, opt), desc_val) in codes.iter().zip(&norm.options).zip(&norm.criteria) {
            let desc = desc_val.as_ref().map_or_else(String::new, render_content);
            option_lines.push_str(&option_line(code, opt, &desc));
            descriptions.push(desc);
        }

        let mut q_parts = vec![Part::Text(format!(
            "<question type=\"{}\">\n{}\n",
            norm.kind.as_str(),
            kind_header(norm.kind)
        ))];
        if !instructions.is_empty() {
            q_parts.push(Part::Text(format!("{instructions}\n")));
        }
        q_parts.push(Part::Text(format!(
            "<options>\n{option_lines}</options>\nAnswer with the code of one option.\n</question>"
        )));
        q_parts.push(Part::Control(TURN_CLOSE_TOKEN_ID));
        q_parts.push(Part::Text("\n".to_owned()));
        q_parts.push(Part::Control(TURN_OPEN_TOKEN_ID));
        q_parts.push(Part::Text("model\n".to_owned()));

        let question_ids = encode_parts(tokenizer, &q_parts)?;
        let total = state_ids.len() + question_ids.len();
        if total > max_length {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "question `{name}`: prompt of {total} tokens ({} state + {} question) exceeds \
                 limit {max_length}",
                state_ids.len(),
                question_ids.len()
            )));
        }
        questions.push(RenderedQuestion {
            name: name.clone(),
            kind: norm.kind,
            question_ids,
            codes,
            options: norm.options,
            descriptions,
        });
    }

    Ok(RenderedRequest {
        state_ids,
        images: prepared_images,
        questions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_format_option_line_with_em_dash_and_collapsed_whitespace() {
        assert_eq!(
            option_line(
                "A",
                "  billing \n team ",
                " handles   payouts\tand invoices "
            ),
            "A. billing team \u{2014} handles payouts and invoices\n"
        );
        assert_eq!(option_line("B", "sales", ""), "B. sales\n");
    }
}
