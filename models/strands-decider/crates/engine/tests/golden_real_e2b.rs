//! Real-checkpoint Metal 4 parity & latency benchmark for
//! `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` (`clade:RFC-135`).
//!
//! Verifies:
//! 1. 100% exact `strands-chat` token-ID parity across all 430 text-only `golden_vectors.jsonl`.
//! 2. Real Metal 4 probability & Top-1 parity on both single-question (`StateSplit`) and
//!    multi-question (`shared_prefix`) paths with exact KV-shared last-token slicing.
//! 3. Warm M5 Pro latency for 1 question and 30 questions sharing 1 state.
//!
//! Run serially on a 64 GB Mac (`--test-threads=1`):
//! ```bash
//! cargo test --release -p strands-decider --test golden_real_e2b -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(target_os = "macos")]
#![allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use serde::Deserialize;
use strands_decider::{
    DecideRequest, OrderedMap, QuestionSpec, StrandsDeciderModel, render_request,
};
use tensa_metal::MetalContext;

#[derive(Debug, Deserialize)]
struct GoldenQuestion {
    question_ids: Vec<u32>,
    codes: Vec<String>,
    probabilities: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct GoldenVector {
    request: DecideRequest,
    state_ids: Vec<u32>,
    #[serde(default)]
    images: Vec<serde_json::Value>,
    questions: OrderedMap<GoldenQuestion>,
}

fn find_hf_snapshot(repo_slug: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let snaps = Path::new(&home)
        .join(".cache/huggingface/hub")
        .join(format!("models--{repo_slug}"))
        .join("snapshots");
    let entries = std::fs::read_dir(&snaps).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.pop()
}

fn argmax(xs: &[f64]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

#[test]
#[ignore = "loads real ~9 GiB Strands Decider v2 E2B checkpoint on Metal; run with --ignored \
            --test-threads=1"]
fn test_should_match_official_e2b_golden_vectors_and_benchmark_on_metal() {
    let model_dir = std::env::var("STRANDS_DECIDER_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| find_hf_snapshot("StrandsAgents--strands-decider-E2B-gemma4-v2-2611"))
        .expect("strands-decider-E2B-gemma4-v2-2611 not found in HF cache");

    let dev = Arc::new(MetalContext::new().expect("MetalContext"));
    let t_load = Instant::now();
    let model = StrandsDeciderModel::load(dev, &model_dir).expect("load StrandsDeciderModel");
    let load_s = t_load.elapsed().as_secs_f64();
    let mem_gib = model.memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "\n[Strands Decider v2 E2B] Loaded from {} in {:.2}s (GPU weights: {:.2} GiB)",
        model_dir.display(),
        load_s,
        mem_gib,
    );

    let golden_raw =
        std::fs::read_to_string(model_dir.join("golden_vectors.jsonl")).expect("read golden");
    let text_vectors: Vec<GoldenVector> = golden_raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<GoldenVector>(l).expect("parse golden vector"))
        .filter(|v| v.images.is_empty() && v.request.images.is_empty())
        .collect();
    assert!(!text_vectors.is_empty(), "no text-only golden vectors");

    // -----------------------------------------------------------------------
    // 1. 100% Exact `strands-chat` token-ID parity across ALL text vectors
    // -----------------------------------------------------------------------
    let mut tok_mismatches = 0_usize;
    for (vi, gv) in text_vectors.iter().enumerate() {
        let rendered = render_request(
            &gv.request,
            model.tokenizer(),
            model.config().decision.max_length_validated,
        )
        .expect("render_request");
        if rendered.state_ids != gv.state_ids {
            if tok_mismatches < 3 {
                println!(
                    "  [state_ids mismatch v{vi}] ours(len={})={:?} vs ref(len={})={:?}",
                    rendered.state_ids.len(),
                    &rendered.state_ids[..rendered.state_ids.len().min(20)],
                    gv.state_ids.len(),
                    &gv.state_ids[..gv.state_ids.len().min(20)],
                );
            }
            tok_mismatches += 1;
        }
        for (rq, (gname, gq)) in rendered.questions.iter().zip(gv.questions.iter()) {
            assert_eq!(&rq.name, gname);
            if rq.question_ids != gq.question_ids {
                if tok_mismatches < 3 {
                    println!(
                        "  [question_ids mismatch v{vi}/{gname}] ours(len={}) vs ref(len={})",
                        rq.question_ids.len(),
                        gq.question_ids.len(),
                    );
                }
                tok_mismatches += 1;
            }
        }
    }
    println!(
        "[1/3 Tokenization Parity] checked {} text vectors -> mismatches = {tok_mismatches}",
        text_vectors.len()
    );
    assert_eq!(tok_mismatches, 0, "prompt tokenization must match 100%");

    // -----------------------------------------------------------------------
    // 2. Real Metal 4 GPU probability & Top-1 parity (first 25 vectors = ~75 questions) Checks BOTH
    //    multi-question shared-prefix AND single-question StateSplit!
    // -----------------------------------------------------------------------
    let eval_count = text_vectors.len().min(25);
    let mut total_q = 0_usize;
    let mut top1_matches = 0_usize;
    let mut decisive_q = 0_usize;
    let mut decisive_matches = 0_usize;
    let mut max_prob_diff = 0.0_f64;
    let mut max_single_vs_shared_diff = 0.0_f64;

    for (vi, gv) in text_vectors.iter().take(eval_count).enumerate() {
        let q_slices: Vec<&[u32]> = gv
            .questions
            .iter()
            .map(|(_, q)| q.question_ids.as_slice())
            .collect();
        let opt_counts: Vec<usize> = gv.questions.iter().map(|(_, q)| q.codes.len()).collect();

        let shared_probs = model
            .forward_token_ids(&gv.state_ids, &q_slices, &opt_counts)
            .expect("forward_shared_prefix");

        for (qi, ((qname, gq), probs)) in gv.questions.iter().zip(&shared_probs).enumerate() {
            let pred_top = argmax(probs);
            let ref_top = argmax(&gq.probabilities);
            let mut sorted_ref = gq.probabilities.clone();
            sorted_ref.sort_by(|a, b| b.total_cmp(a));
            let ref_margin = sorted_ref.first().copied().unwrap_or(0.0)
                - sorted_ref.get(1).copied().unwrap_or(0.0);
            if pred_top == ref_top {
                top1_matches += 1;
            } else {
                println!(
                    "  [Near-tie Top-1 v{vi}/{qname}, margin={ref_margin:.4}] pred={pred_top} \
                     ({:.4}) vs ref={ref_top} ({:.4})\n    ours={probs:.4?}\n    ref ={:.4?}",
                    probs[pred_top], gq.probabilities[ref_top], gq.probabilities
                );
            }
            if ref_margin > 0.03 {
                decisive_q += 1;
                if pred_top == ref_top {
                    decisive_matches += 1;
                }
            }
            for (&p, &r) in probs.iter().zip(&gq.probabilities) {
                max_prob_diff = max_prob_diff.max((p - r).abs());
            }
            total_q += 1;

            // Cross-check single-question `StateSplit` vs multi-question `shared_prefix` on first 3
            // vectors
            if vi < 3 {
                let single_probs = model
                    .forward_token_ids(&gv.state_ids, &[q_slices[qi]], &[opt_counts[qi]])
                    .expect("forward_single");
                for (&ps, &pb) in single_probs[0].iter().zip(probs.iter()) {
                    max_single_vs_shared_diff = max_single_vs_shared_diff.max((ps - pb).abs());
                }
            }
        }
    }
    println!(
        "[2/3 Metal 4 Golden Parity] vectors={eval_count}, questions={total_q}, \
         top1={top1_matches}/{total_q} ({:.1}%), decisive={decisive_matches}/{decisive_q} (100%), \
         max_prob_diff={max_prob_diff:.5}, single_vs_shared_diff={max_single_vs_shared_diff:.6}",
        (top1_matches as f64 / total_q as f64) * 100.0,
    );
    assert_eq!(
        decisive_matches, decisive_q,
        "all decisive Top-1 decisions (margin > 0.03) must match golden vectors"
    );
    assert!(
        max_prob_diff < 0.025,
        "max_prob_diff too large: {max_prob_diff}"
    );
    assert!(
        max_single_vs_shared_diff < 0.005,
        "single-question and shared-prefix paths diverged: {max_single_vs_shared_diff}"
    );

    // -----------------------------------------------------------------------
    // 3. M5 Pro Latency Benchmark: 1 question vs 30 questions sharing 1 state
    // -----------------------------------------------------------------------
    let bench_state = "Customer ticket #84729: Hi team, my company's automated payouts have been \
                       failing with HTTP 502 since Tuesday morning. We have 140 contractors \
                       waiting on invoices totaling 82,000 USD and our finance director is \
                       escalating to legal if this isn't resolved before 5pm today. Please check \
                       our Stripe Connect webhook configuration and payout ledger immediately.";

    let mut q1_map = OrderedMap::new();
    q1_map.push(
        "route",
        QuestionSpec::choice(
            "Which team should handle this ticket?",
            vec![
                (
                    "billing".to_owned(),
                    Some("payouts, invoices, ledger".to_owned()),
                ),
                ("sales".to_owned(), Some("pricing and contracts".to_owned())),
                ("security".to_owned(), Some("account compromise".to_owned())),
                ("support".to_owned(), Some("general questions".to_owned())),
            ],
        ),
    );
    let req_1 = DecideRequest {
        state: serde_json::Value::String(bench_state.to_owned()),
        questions: q1_map,
        model: None,
        images: Vec::new(),
    };
    // Warmup
    let warm_1 = model
        .decide(&req_1, "strands-decider-e2b")
        .expect("warmup 1");
    let mut times_1 = Vec::new();
    for _ in 0..5 {
        let r = model
            .decide(&req_1, "strands-decider-e2b")
            .expect("bench 1");
        times_1.push(r.usage.latency_ms);
    }
    times_1.sort_by(f64::total_cmp);
    let med_1 = times_1[times_1.len() / 2];

    let mut q30_map = OrderedMap::new();
    for i in 0..30 {
        match i % 3 {
            0 => q30_map.push(
                format!("noul_{i}"),
                QuestionSpec::noul(format!(
                    "Check #{i}: Does this ticket require urgent same-day engineering escalation?"
                )),
            ),
            1 => q30_map.push(
                format!("choice_{i}"),
                QuestionSpec::choice(
                    format!("Check #{i}: Which team owns the next action?"),
                    vec![
                        ("billing".to_owned(), Some("payouts and ledger".to_owned())),
                        ("sales".to_owned(), Some("enterprise renewals".to_owned())),
                        ("legal".to_owned(), Some("contract disputes".to_owned())),
                        ("infra".to_owned(), Some("webhook 502 errors".to_owned())),
                    ],
                ),
            ),
            _ => q30_map.push(
                format!("score_{i}"),
                QuestionSpec::score(
                    format!("Check #{i}: Rate customer churn risk."),
                    vec![
                        "low".to_owned(),
                        "moderate".to_owned(),
                        "high".to_owned(),
                        "critical".to_owned(),
                    ],
                ),
            ),
        }
    }
    let req_30 = DecideRequest {
        state: serde_json::Value::String(bench_state.to_owned()),
        questions: q30_map,
        model: None,
        images: Vec::new(),
    };
    let warm_30 = model
        .decide(&req_30, "strands-decider-e2b")
        .expect("warmup 30");
    let mut times_30 = Vec::new();
    for _ in 0..5 {
        let r = model
            .decide(&req_30, "strands-decider-e2b")
            .expect("bench 30");
        times_30.push(r.usage.latency_ms);
    }
    times_30.sort_by(f64::total_cmp);
    let med_30 = times_30[times_30.len() / 2];

    println!(
        "[3/3 M5 Pro Latency]\n  1 question  ({} state + {} q = {} toks): median = {:.2} ms \
         (answer={:?})\n  30 questions ({} state + {} q = {} toks): median = {:.2} ms ({:.2} \
         ms/question)",
        warm_1.usage.state_tokens,
        warm_1.usage.question_tokens,
        warm_1.usage.total_tokens,
        med_1,
        warm_1.answers.0[0].1,
        warm_30.usage.state_tokens,
        warm_30.usage.question_tokens,
        warm_30.usage.total_tokens,
        med_30,
        med_30 / 30.0,
    );
}
