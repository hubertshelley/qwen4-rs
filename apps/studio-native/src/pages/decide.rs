//! The Decide page: Strands Decider v2, as the web Studio's page — the shared
//! state and the questions on the left, the decider's answer on the right.

use nsh_base::button;
use nsh_core::prelude::*;

use crate::{
    api::{
        decide::{DecisionAnswer, QuestionKind},
        dto::ModelState,
    },
    store::{decide, decide::DraftQuestion},
    ui::{
        icons::{IconName, Tint, icon},
        palette,
        parts::MONO,
        web::{self, text_mono},
    },
};

/// The page.
pub fn decide_page() -> impl IntoElement {
    view().flex_1().min_h_0().child(
        scroll().flex_1().child(
            view().flex_col().gap_5().p_6().child(decide_head()).child(
                view()
                    .flex_row()
                    .items_start()
                    .gap_5()
                    .child(
                        view()
                            .flex_1()
                            .min_w_0()
                            .flex_col()
                            .gap_4()
                            .child(state_card())
                            .child(questions_card()),
                    )
                    .child(
                        view()
                            .w(relative(5.0 / 12.0))
                            .flex_shrink_0()
                            .flex_col()
                            .gap_4()
                            .child(answer_card()),
                    ),
            ),
        ),
    )
}

/// The page's head: the decider's name and what it does, the decider chosen,
/// and the run.
fn decide_head() -> impl IntoElement {
    view()
        .flex_row()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap_3()
        .child(
            view()
                .flex_col()
                .gap_0p5()
                .items_start()
                .child(
                    text("Strands Decider v2")
                        .text_size(px(16.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::text()),
                )
                .child(
                    text(
                        "Single-pass Gemma 4 System-1 routing, guardrails & calibrated scoring \
                         (shared prefix KV)",
                    )
                    .text_xs()
                    .text_color(palette::text_muted()),
                ),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(when(move || !decide::deciders().is_empty(), decide_choice))
                .child(run_button()),
        )
}

/// The run: the accent button whose words follow the count and whether it
/// is running.
fn run_button() -> impl IntoElement {
    button()
        .on_press(|| {
            let _ = decide::run();
        })
        .disabled(|| !decide::can_run())
        .accessibility_label("Run Questions")
        .flex_row()
        .items_center()
        .gap_1p5()
        .h(px(32.0))
        .px_3()
        .rounded(px(8.0))
        .bg(palette::accent())
        .active(|style| style.bg(palette::accent_deep()))
        .disabled_style(|style| style.opacity(0.45))
        .child(
            icon()
                .name(IconName::Play)
                .size(14.0)
                .tint(move || Tint::from(palette::segment())),
        )
        .child(
            text(move || {
                SharedString::from(decide::decide().with(|state| {
                    if state.running {
                        "Evaluating…".to_owned()
                    } else {
                        let count = state.questions.len();
                        format!("Run {count} Question{}", if count == 1 { "" } else { "s" })
                    }
                }))
            })
            .text_xs()
            .font_weight(FontWeight::MEDIUM)
            .text_color(palette::segment()),
        )
}

/// The deciders the server lists, as a choice naming each with its state
/// (`strands-decider-e2b (unloaded)`); made again as the list changes.
fn decide_choice() -> impl IntoElement {
    dynamic(move || {
        let items: Vec<(SharedString, SharedString)> = decide::deciders()
            .into_iter()
            .map(|(id, state)| {
                let title = SharedString::from(decider_title(&id, state));
                (SharedString::from(id), title)
            })
            .collect();
        web::small_choice(
            move || Some(SharedString::from(decide::active_model())),
            items,
            crate::api::decide::DEFAULT_MODEL,
            "Decider",
            |picked: &SharedString| decide::set_model(picked),
        )
        .into_element()
    })
}

/// How a decider is named in the choice: its id and where it is, as the
/// web Studio writes it (`strands-decider-e2b (unloaded)`).
fn decider_title(id: &str, state: ModelState) -> String {
    format!("{id} ({})", state.label())
}

/// The share an option's probability takes, as a percentage cut at 100
/// (the web Studio's `Math.min(100, prob * 100)`).
fn percent_of(probability: f64) -> f64 {
    (probability * 100.0).min(100.0)
}

/// The shared state: its text and the images attached to it.
fn state_card() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .items_start()
        .p_4()
        .rounded(px(16.0))
        .border_1()
        .border_color(palette::border())
        .bg(palette::card())
        .child(
            view()
                .w_full()
                .flex_row()
                .items_center()
                .justify_between()
                .gap_2()
                .child(web::field_label("SHARED STATE (TEXT, JSON & IMAGES)"))
                .child(web::border_button(
                    "Attach Image",
                    Some(IconName::ImagePlus),
                    decide::pick_images,
                    || false,
                )),
        )
        .child(when(
            move || !decide::decide().with(|state| state.images.is_empty()),
            image_chips,
        ))
        .child(web::small_area(
            decide::decide,
            "Paste ticket, user message, agent trace, or JSON state…",
            160.0,
            false,
            |state| state.state_text.clone(),
            |state, value| state.state_text = value,
        ))
}

/// The attached images, each with a way to drop it.
fn image_chips() -> impl IntoElement {
    view().flex_row().flex_wrap().gap_2().child(each(
        move || {
            decide::decide().with(|state| {
                state
                    .images
                    .iter()
                    .map(|image| (image.id.clone(), image.name.clone()))
                    .collect::<Vec<_>>()
            })
        },
        |image| image.0.clone(),
        |image, _| {
            let (id, name) = (image.get_untracked().0, image.get_untracked().1);
            view()
                .flex_row()
                .items_center()
                .gap_1p5()
                .px_2()
                .py_1()
                .rounded(px(8.0))
                .border_1()
                .border_color(palette::border())
                .bg(palette::track())
                .child(
                    icon()
                        .name(IconName::ImagePlus)
                        .size(12.0)
                        .tint(move || Tint::from(palette::text_muted())),
                )
                .child(
                    text(name.clone())
                        .text_xs()
                        .number_of_lines(1)
                        .text_color(palette::text()),
                )
                .child(
                    button()
                        .on_press(move || decide::remove_image(&id))
                        .accessibility_label(move || SharedString::from(format!("Remove {name}")))
                        .child(
                            icon()
                                .name(IconName::XClose)
                                .size(12.0)
                                .tint(move || Tint::from(palette::text_muted())),
                        ),
                )
        },
    ))
}

/// The questions, each drafted, with a way to add a kind.
fn questions_card() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .items_start()
        .p_4()
        .rounded(px(16.0))
        .border_1()
        .border_color(palette::border())
        .bg(palette::card())
        .child(
            view()
                .w_full()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    text(move || {
                        SharedString::from(format!(
                            "QUESTIONS ({})",
                            decide::decide().with(|state| state.questions.len())
                        ))
                    })
                    .text_size(px(11.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(palette::text_muted()),
                )
                .child(view().flex_row().items_center().gap_1p5().children(
                    QuestionKind::ALL.into_iter().map(|kind| {
                        button()
                            .on_press(move || decide::add_question(kind))
                            .accessibility_label(move || {
                                SharedString::from(format!("Add {}", kind.word()))
                            })
                            .px_2()
                            .py_1()
                            .rounded(px(6.0))
                            .border_1()
                            .border_color(palette::border())
                            .bg(palette::card())
                            .child(
                                text(move || SharedString::from(format!("+ {}", kind.word())))
                                    .text_size(px(11.0))
                                    .text_color(palette::text_body()),
                            )
                    }),
                )),
        )
        .child(view().flex_col().gap_3().w_full().child(each(
            move || decide::decide().with(|state| state.questions.clone()),
            |question: &DraftQuestion| question.id.clone(),
            |question, _| question_card(question),
        )))
}

/// One question: its name, kind and removal; what it asks; its options.
fn question_card(question: ReadSignal<DraftQuestion>) -> impl IntoElement {
    view()
        .w_full()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border())
        .child(question_head(question))
        .child(question_fields(question))
}

/// A question's head: its name, its kind and a way to drop it.
fn question_head(question: ReadSignal<DraftQuestion>) -> impl IntoElement {
    let id = move || question.with(|question| question.id.clone());
    let kind = move || question.with(|question| question.kind);
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(view().w(px(120.0)).child(web::small_field(
            decide::decide,
            "name",
            true,
            move |state| {
                state
                    .questions
                    .iter()
                    .find(|q| q.id == id())
                    .map_or_else(String::new, |question| question.name.clone())
            },
            move |state, value| {
                let id = id();
                if let Some(question) = state.questions.iter_mut().find(|q| q.id == id) {
                    question.name = value;
                }
            },
        )))
        .child(web::small_choice(
            move || Some(SharedString::from(kind().word())),
            vec![
                (SharedString::from("choice"), SharedString::from("choice")),
                (
                    SharedString::from("noul"),
                    SharedString::from("noul (yes/no)"),
                ),
                (SharedString::from("score"), SharedString::from("score")),
            ],
            "choice",
            "Question kind",
            move |picked: &SharedString| {
                let kind = match picked.as_str() {
                    "noul" => QuestionKind::Noul,
                    "score" => QuestionKind::Score,
                    _ => QuestionKind::Choice,
                };
                decide::set_question_kind(&id(), kind);
            },
        ))
        .child(view().flex_1())
        .child(
            button()
                .on_press(move || decide::remove_question(&id()))
                .accessibility_label("Remove question")
                .child(
                    icon()
                        .name(IconName::Trash)
                        .size(14.0)
                        .tint(move || Tint::from(palette::danger())),
                ),
        )
}

/// What a question asks, and the options a choice or a score offers.
fn question_fields(question: ReadSignal<DraftQuestion>) -> impl IntoElement {
    let id = move || question.with(|question| question.id.clone());
    let kind = move || question.with(|question| question.kind);
    view()
        .flex_col()
        .gap_2()
        .child(web::small_field(
            decide::decide,
            "Question instructions…",
            false,
            move |state| {
                state
                    .questions
                    .iter()
                    .find(|q| q.id == id())
                    .map_or_else(String::new, |question| question.instructions.clone())
            },
            move |state, value| {
                let id = id();
                if let Some(question) = state.questions.iter_mut().find(|q| q.id == id) {
                    question.instructions = value;
                }
            },
        ))
        .child(when(
            move || kind() != QuestionKind::Noul,
            move || {
                web::small_area(
                    decide::decide,
                    kind().placeholder(),
                    64.0,
                    false,
                    move |state| {
                        state
                            .questions
                            .iter()
                            .find(|q| q.id == id())
                            .map_or_else(String::new, |question| question.options.clone())
                    },
                    move |state, value| {
                        let id = id();
                        if let Some(question) = state.questions.iter_mut().find(|q| q.id == id) {
                            question.options = value;
                        }
                    },
                )
            },
        ))
}

/// The decider's answer, or why it failed, or what to do.
fn answer_card() -> impl IntoElement {
    view()
        .flex_col()
        .gap_4()
        .child(when(
            move || decide::decide().with(|state| state.error.is_some()),
            move || {
                view()
                    .p_4()
                    .rounded(px(16.0))
                    .border_1()
                    .border_color(palette::danger().opacity(0.4))
                    .bg(palette::danger().opacity(0.1))
                    .child(
                        text(move || {
                            decide::decide().with(|state| state.error.clone().unwrap_or_default())
                        })
                        .text_xs()
                        .text_color(palette::danger()),
                    )
            },
        ))
        .child(dynamic(move || {
            let result = decide::decide().with(|state| state.result.clone());
            match result {
                Some(result) => result_card(result).into_element(),
                None => empty_answer().into_element(),
            }
        }))
}

/// The answer: the decider, what it cost, and each question's answer with
/// every option's share.
fn result_card(result: crate::api::decide::DecideResponse) -> impl IntoElement {
    let model = result.model.clone();
    let latency = result.usage.latency_ms;
    let tokens = (result.usage.state_tokens, result.usage.question_tokens);
    // The web's "KV hit" pill: the state's prefix came from the server's cache.
    let cache_hit = result.usage.state_cache_hit;
    view()
        .flex_col()
        .gap_4()
        .p_4()
        .rounded(px(16.0))
        .border_1()
        .border_color(palette::border())
        .bg(palette::card())
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap_2()
                .pb_3()
                .border_b_1()
                .border_b_color(palette::border())
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(
                            icon()
                                .name(IconName::Gauge)
                                .size(14.0)
                                .tint(move || Tint::from(palette::text())),
                        )
                        .child(
                            text(model)
                                .text_xs()
                                .font_family(MONO)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette::text()),
                        ),
                )
                .child(text_mono(
                    move || {
                        SharedString::from(format!(
                            "{latency:.1} ms · {}+{} toks",
                            tokens.0, tokens.1
                        ))
                    },
                    11.0,
                    palette::text_muted,
                ))
                .child(when(
                    move || cache_hit,
                    || {
                        view()
                            .px_2()
                            .py_0p5()
                            .rounded(px(999.0))
                            .bg(palette::ok().opacity(0.12))
                            .label(
                                "Reused cached state prefix KV (skipped state prefill & Vision \
                                 Tower)",
                            )
                            .child(
                                text_mono(|| SharedString::from("KV hit"), 10.0, palette::ok)
                                    .font_weight(FontWeight::SEMIBOLD),
                            )
                    },
                )),
        )
        .child(view().flex_col().gap_4().child(each(
            move || decide::answers_in_order(&result),
            |answer: &(String, DecisionAnswer)| answer.0.clone(),
            |answer, _| answer_row(answer),
        )))
}

/// One question's answer: its name and kind, the one line, and the shares.
fn answer_row(answer: ReadSignal<(String, DecisionAnswer)>) -> impl IntoElement {
    let summary = move || answer.with(|answer| answer.1.summary());
    view()
        .flex_col()
        .gap_2()
        .child(answer_head(answer))
        .child(text(summary).text_sm().text_color(palette::text()))
        .child(answer_bars(answer))
}

/// The answer's head: the question's name and the kind's badge.
fn answer_head(answer: ReadSignal<(String, DecisionAnswer)>) -> impl IntoElement {
    let name = move || answer.with(|answer| answer.0.clone());
    let kind = move || answer.with(|answer| answer.1.kind().to_owned());
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .gap_2()
        .child(
            text(name)
                .text_xs()
                .font_family(MONO)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette::text()),
        )
        .child(
            view()
                .px_2()
                .py_0p5()
                .rounded(px(999.0))
                .bg(palette::accent().opacity(0.12))
                .child(
                    text_mono(kind, 10.0, palette::accent_deep).font_weight(FontWeight::SEMIBOLD),
                ),
        )
}

/// The shares: a yes/no's one bar, or every option's bar with its name.
fn answer_bars(answer: ReadSignal<(String, DecisionAnswer)>) -> impl IntoElement {
    let yes = move || {
        answer.with(|answer| match &answer.1 {
            DecisionAnswer::Noul { noul } => Some(*noul),
            _ => None,
        })
    };
    let rows = move || answer.with(|answer| answer.1.probabilities());
    view()
        .flex_col()
        .gap_2()
        .child(when(
            move || yes().is_some(),
            move || {
                view()
                    .flex_col()
                    .gap_1()
                    .child(text_mono(
                        || SharedString::from("P(true)"),
                        11.0,
                        palette::text_muted,
                    ))
                    .child(web::fraction_bar(10.0, move || {
                        #[allow(clippy::cast_possible_truncation)] // a probability
                        {
                            yes().unwrap_or(0.0) as f32
                        }
                    }))
            },
        ))
        .child(when(
            move || !rows().is_empty(),
            move || {
                view().flex_col().gap_1p5().child(each(
                    rows,
                    |row: &(String, f64, Option<String>)| row.0.clone(),
                    |row, _| probability_row(row),
                ))
            },
        ))
}

/// One option's share: its name, the percentage and a bar.
fn probability_row(row: ReadSignal<(String, f64, Option<String>)>) -> impl IntoElement {
    let label = move || {
        row.with(|(option, _, legend)| {
            legend
                .clone()
                .map_or_else(|| option.clone(), |legend| format!("[{option}] {legend}"))
        })
    };
    let percent = move || percent_of(row.with(|(_, probability, _)| *probability));
    view()
        .flex_col()
        .gap_0p5()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text(label)
                        .text_size(px(11.0))
                        .font_weight(FontWeight::MEDIUM)
                        .number_of_lines(1)
                        .text_color(palette::text()),
                )
                .child(text_mono(
                    move || SharedString::from(format!("{:.1}%", percent())),
                    11.0,
                    palette::text_muted,
                )),
        )
        .child(web::fraction_bar(8.0, move || {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // a percentage
            {
                percent() as f32 / 100.0
            }
        }))
}

/// Before the first run: what the button does.
fn empty_answer() -> impl IntoElement {
    view()
        .h(px(224.0))
        .flex_col()
        .items_center()
        .justify_center()
        .gap_1()
        .p_6()
        .rounded(px(16.0))
        .border_1()
        .border_dashed()
        .border_color(palette::border())
        .items_center()
        .text_center()
        .child(
            icon()
                .name(IconName::Gauge)
                .size(24.0)
                .tint(move || Tint::from(palette::text_subtle())),
        )
        .child(
            text("Click “Run Questions” to evaluate via POST /v1/decide")
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_center()
                .text_color(palette::text()),
        )
        .child(
            text("All questions share a single bidirectional state KV pass on Metal 4 NAX / CUDA.")
                .text_xs()
                .text_center()
                .text_color(palette::text_subtle()),
        )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_name_a_decider_with_its_state() {
        assert_eq!(
            decider_title("strands-decider-e2b", ModelState::Unloaded),
            "strands-decider-e2b (unloaded)"
        );
        assert_eq!(
            decider_title("gemma-decide", ModelState::Ready),
            "gemma-decide (ready)"
        );
    }

    #[test]
    fn test_should_cut_an_options_share_at_one_hundred_percent() {
        assert!((percent_of(0.913) - 91.3).abs() < 1e-9);
        assert_eq!(percent_of(1.2), 100.0);
        assert_eq!(percent_of(0.0), 0.0);
    }
}
