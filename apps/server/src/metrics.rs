//! Lock-free Prometheus metrics registry for `qwen4-rs-server`.

use std::{
    fmt::Write,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};

use qwen4_rs_model_metal::StreamGenerationStats;

/// Atomic counters and gauges rendered on `GET /metrics` in Prometheus text format.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    requests_total: AtomicU64,
    requests_failed: AtomicU64,
    requests_cancelled: AtomicU64,
    prompt_tokens_total: AtomicU64,
    cached_prefix_tokens_total: AtomicU64,
    prefix_cache_hits_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    ttft_micros_total: AtomicU64,
    decode_micros_total: AtomicU64,
    mtp_drafts_total: AtomicU64,
    mtp_accepted_total: AtomicU64,
    state_forks_total: AtomicU64,
    active_states: AtomicUsize,
    in_flight_requests: AtomicUsize,
    last_active_gpu_bytes: AtomicU64,
    last_peak_gpu_bytes: AtomicU64,
}

impl ServerMetrics {
    /// Creates a zeroed metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the start of an HTTP inference request.
    pub fn inc_in_flight(&self) {
        self.in_flight_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Records the completion of an HTTP inference request.
    pub fn dec_in_flight(&self) {
        self.in_flight_requests.fetch_sub(1, Ordering::Relaxed);
    }

    /// Records a failed inference request.
    pub fn record_failure(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, stats: &StreamGenerationStats) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        if stats.finish_reason == qwen4_rs_core::FinishReason::Cancelled {
            self.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        }
        self.prompt_tokens_total
            .fetch_add(stats.prompt_tokens as u64, Ordering::Relaxed);
        self.cached_prefix_tokens_total
            .fetch_add(stats.cached_prefix_tokens as u64, Ordering::Relaxed);
        if stats.cached_prefix_tokens > 0 {
            self.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
        }
        self.generated_tokens_total
            .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ttft_us = (stats.ttft_secs * 1e6).max(0.0) as u64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let decode_us = (stats.decode_secs * 1e6).max(0.0) as u64;
        self.ttft_micros_total.fetch_add(ttft_us, Ordering::Relaxed);
        self.decode_micros_total
            .fetch_add(decode_us, Ordering::Relaxed);
        self.mtp_drafts_total
            .fetch_add(stats.mtp_total_drafts as u64, Ordering::Relaxed);
        self.mtp_accepted_total
            .fetch_add(stats.mtp_accepted_drafts as u64, Ordering::Relaxed);
    }

    /// Records a `/v1/state/fork` operation creating `count` forked handles.
    pub fn record_state_fork(&self, count: usize) {
        self.state_forks_total
            .fetch_add(count as u64, Ordering::Relaxed);
    }

    /// Updates the current resident state handle gauge.
    pub fn set_active_states(&self, count: usize) {
        self.active_states.store(count, Ordering::Relaxed);
    }

    /// Updates the latest Metal 4 GPU memory snapshot gauges.
    pub fn set_gpu_memory(&self, active_bytes: usize, peak_bytes: usize) {
        self.last_active_gpu_bytes
            .store(active_bytes as u64, Ordering::Relaxed);
        self.last_peak_gpu_bytes
            .store(peak_bytes as u64, Ordering::Relaxed);
    }

    /// Renders all metrics in standard Prometheus text exposition format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let failed = self.requests_failed.load(Ordering::Relaxed);
        let cancelled = self.requests_cancelled.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let cached_toks = self.cached_prefix_tokens_total.load(Ordering::Relaxed);
        let prefix_hits = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        let gen_toks = self.generated_tokens_total.load(Ordering::Relaxed);
        let ttft_secs = self.ttft_micros_total.load(Ordering::Relaxed) as f64 / 1e6;
        let decode_secs = self.decode_micros_total.load(Ordering::Relaxed) as f64 / 1e6;
        let mtp_drafts = self.mtp_drafts_total.load(Ordering::Relaxed);
        let mtp_acc = self.mtp_accepted_total.load(Ordering::Relaxed);
        let mtp_ratio = if mtp_drafts > 0 {
            mtp_acc as f64 / mtp_drafts as f64
        } else {
            0.0
        };
        let avg_decode_tps = if decode_secs > 0.0 {
            gen_toks as f64 / decode_secs
        } else {
            0.0
        };

        let mut out = String::with_capacity(1024);
        let _ = writeln!(out, "# TYPE qwen4_requests_total counter");
        let _ = writeln!(out, "qwen4_requests_total {reqs}");
        let _ = writeln!(out, "# TYPE qwen4_requests_failed_total counter");
        let _ = writeln!(out, "qwen4_requests_failed_total {failed}");
        let _ = writeln!(out, "# TYPE qwen4_requests_cancelled_total counter");
        let _ = writeln!(out, "qwen4_requests_cancelled_total {cancelled}");
        let _ = writeln!(out, "# TYPE qwen4_in_flight_requests gauge");
        let _ = writeln!(
            out,
            "qwen4_in_flight_requests {}",
            self.in_flight_requests.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# TYPE qwen4_prompt_tokens_total counter");
        let _ = writeln!(out, "qwen4_prompt_tokens_total {prompt_toks}");
        let _ = writeln!(out, "# TYPE qwen4_cached_prefix_tokens_total counter");
        let _ = writeln!(out, "qwen4_cached_prefix_tokens_total {cached_toks}");
        let _ = writeln!(out, "# TYPE qwen4_prefix_cache_hits_total counter");
        let _ = writeln!(out, "qwen4_prefix_cache_hits_total {prefix_hits}");
        let _ = writeln!(out, "# TYPE qwen4_tokens_generated_total counter");
        let _ = writeln!(out, "qwen4_tokens_generated_total {gen_toks}");
        let _ = writeln!(out, "# TYPE qwen4_ttft_seconds_total counter");
        let _ = writeln!(out, "qwen4_ttft_seconds_total {ttft_secs:.6}");
        let _ = writeln!(out, "# TYPE qwen4_decode_seconds_total counter");
        let _ = writeln!(out, "qwen4_decode_seconds_total {decode_secs:.6}");
        let _ = writeln!(out, "# TYPE qwen4_decode_tok_per_sec gauge");
        let _ = writeln!(out, "qwen4_decode_tok_per_sec {avg_decode_tps:.2}");
        let _ = writeln!(out, "# TYPE qwen4_mtp_acceptance_ratio gauge");
        let _ = writeln!(out, "qwen4_mtp_acceptance_ratio {mtp_ratio:.4}");
        let _ = writeln!(out, "# TYPE qwen4_state_forks_total counter");
        let _ = writeln!(
            out,
            "qwen4_state_forks_total {}",
            self.state_forks_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# TYPE qwen4_active_states gauge");
        let _ = writeln!(
            out,
            "qwen4_active_states {}",
            self.active_states.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# TYPE qwen4_active_gpu_bytes gauge");
        let _ = writeln!(
            out,
            "qwen4_active_gpu_bytes {}",
            self.last_active_gpu_bytes.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# TYPE qwen4_peak_gpu_bytes gauge");
        let _ = writeln!(
            out,
            "qwen4_peak_gpu_bytes {}",
            self.last_peak_gpu_bytes.load(Ordering::Relaxed)
        );
        out
    }
}
