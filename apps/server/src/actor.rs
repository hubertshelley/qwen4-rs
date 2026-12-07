//! Dedicated single-thread Metal inference Actor (`qwen4-metal`) owning all `!Send` MLX arrays,
//! `Qwen4Model`, the `/v1/state/*` hybrid-state fork pool, and the automatic prefix cache.
//!
//! Tokio HTTP handlers communicate exclusively through bounded `flume` commands and `tokio::sync`
//! streaming channels carrying pure CPU values (`Vec<u32>`, token IDs, stats, `StateId`).

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Instant,
};

use qwen4_rs_core::{FinishReason, SamplingParams, ServerConfig, StateId};
use qwen4_rs_mlx_bridge::{MemorySnapshot, RuntimeConfig, init_runtime};
use qwen4_rs_model::{
    FirstTokenOutcome, GrammarDriver, HybridModelCache, MaskAction, ModelLoadOptions, Qwen4Model,
    StreamGenerationStats,
};
use qwen4_rs_tokenizer::GuidanceMatcher;
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use crate::metrics::ServerMetrics;

/// Minimum shared prefix token count required to trigger an automatic prefix-cache hit.
/// Because `HybridModelCache` now carries a synchronized 1-layer Lightning MTP cache, prefix hits
/// preserve full MTP acceleration even on short multi-turn chats.
const MIN_AUTO_PREFIX_HIT: usize = 16;

/// Maximum total cached tokens held across all automatic `PrefixCache` entries (~3.1 GB KV
/// ceiling at 128K on 64 GB M5 Pro, preventing stale long-context caches from starving new runs).
const MAX_PREFIX_CACHE_TOKENS: usize = 131_072;

/// Maximum total cached tokens held across all `/v1/state/*` pool entries (~6.2 GB KV ceiling on
/// 64 GB M5 Pro, preventing 32 long-context snapshots from exhausting unified RAM per
/// `clade:REV-57` P7).
const MAX_STATE_POOL_TOKENS: usize = 262_144;

/// Maximum concurrent requests decoded together in one heterogeneous continuous batch
/// (`clade:REV-57` P5 / Decision 2 + `clade:RES-161` B=8 -> 158.2 tok/s aggregate).
const MAX_ACTIVE_BATCH: usize = 8;

/// Trailing token history retained per active request for `repetition_penalty` (`clade:REV-57` C6).
const REP_PENALTY_WINDOW: usize = 64;

/// Categorized error returned by the Metal inference actor so HTTP routes map client errors
/// (`400`/`404`) accurately instead of turning them into `500 Internal Server Error`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActorErrorKind {
    /// Invalid request parameter or continuation context limit exceeded (`400`).
    BadRequest,
    /// Referenced `state_id` / `previous_response_id` was not found or evicted (`404`).
    NotFound,
    /// Unexpected engine / Metal failure (`500`).
    Internal,
}

/// Structured actor error emitted on [`TokenEvent::Error`].
#[derive(Debug, Clone)]
pub struct ActorError {
    /// HTTP-mappable error category.
    pub kind: ActorErrorKind,
    /// Human-readable error message.
    pub message: String,
}

impl ActorError {
    /// Creates a `BadRequest` actor error.
    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::BadRequest,
            message: message.into(),
        }
    }

    /// Creates a `NotFound` actor error.
    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::NotFound,
            message: message.into(),
        }
    }

    /// Creates an `Internal` actor error.
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::Internal,
            message: message.into(),
        }
    }
}

/// Streaming event pushed from the Metal actor back to a Tokio HTTP/SSE handler.
#[derive(Debug)]
pub enum TokenEvent {
    /// One generated token ID.
    Token(u32),
    /// Generation finished cleanly with telemetry and optional saved state ID.
    Done {
        /// Generation statistics.
        stats: StreamGenerationStats,
        /// Newly saved `state_id` when `save_state == true`.
        saved_state_id: Option<StateId>,
    },
    /// Fatal error during prefill or decode.
    Error(ActorError),
}

/// Public summary of a resident hybrid state handle returned by `GET /v1/state`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StateSummary {
    /// Handle identifier.
    pub state_id: StateId,
    /// Number of tokens encoded in this hybrid cache.
    pub tokens: usize,
    /// Age in seconds since creation.
    pub age_secs: u64,
}

/// Result of `POST /v1/state/snapshot`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotResult {
    /// Assigned handle ID.
    pub state_id: StateId,
    /// Number of prefilled tokens.
    pub tokens: usize,
    /// Prefill latency in milliseconds.
    pub prefill_ms: f64,
}

/// Result of `POST /v1/state/fork`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForkResult {
    /// Source state handle that was forked.
    pub source_state_id: StateId,
    /// Newly created independent zero-copy CoW state handles.
    pub forked_state_ids: Vec<StateId>,
    /// Token count shared by each forked branch.
    pub tokens: usize,
    /// Total fork latency in milliseconds.
    pub fork_ms: f64,
}

/// Request payload sent to the Metal actor for streaming generation.
#[derive(Debug)]
pub struct GenerateCommand {
    /// Complete prompt token IDs (or incremental suffix tokens when `base_state_id` is `Some`).
    pub prompt_ids: Vec<u32>,
    /// Absolute token offsets inside `prompt_ids` where mid-prefill prefix-cache checkpoints
    /// should be forked (e.g., `system+tools` and pre-generation message boundaries, per
    /// `clade:REV-57` C2). Ignored when `base_state_id` is `Some`.
    pub checkpoint_offsets: Vec<usize>,
    /// Optional explicit `/v1/state/*` handle to fork and continue from with zero re-prefill.
    pub base_state_id: Option<StateId>,
    /// When `true`, saves the post-generation `HybridModelCache` into the state pool.
    pub save_state: bool,
    /// Optional explicit [`StateId`] used when `save_state` is `true` (e.g. `resp_<uuid>` for
    /// OpenAI Responses API `previous_response_id` zero-copy continuation).
    pub requested_state_id: Option<StateId>,
    /// Validated sampling parameters.
    pub params: SamplingParams,
    /// Optional compiled `llguidance` structured output matcher.
    pub matcher: Option<GuidanceMatcher>,
    /// Optional trigger token ID (e.g., `</think>`) after which `matcher` activates. When `None`,
    /// `matcher` constrains decoding from token 0 (`clade:REV-57` H2 / Decision 3).
    pub matcher_activate_after: Option<u32>,
    /// Cooperative cancellation flag tripped on client disconnect or timeout.
    pub cancel: Arc<AtomicBool>,
    /// Streaming channel back to the Tokio HTTP task.
    pub tx: mpsc::UnboundedSender<TokenEvent>,
}

/// Commands accepted by the dedicated Metal actor thread.
#[derive(Debug)]
pub enum ActorCommand {
    /// Run streaming prefill + decode.
    Generate(Box<GenerateCommand>),
    /// Prefill `token_ids` into a new resident state handle without generating.
    Snapshot {
        /// Optional caller-requested state ID (generated randomly if `None`).
        requested_id: Option<StateId>,
        /// Prompt token IDs to prefill.
        token_ids: Vec<u32>,
        /// Cancellation flag.
        cancel: Arc<AtomicBool>,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<SnapshotResult, String>>,
    },
    /// Zero-copy CoW fork an existing state handle into `count` independent handles.
    Fork {
        /// Source handle to fork.
        source_id: StateId,
        /// Number of forks (`1..=16`).
        count: usize,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<ForkResult, String>>,
    },
    /// List all resident state handles.
    ListStates {
        /// Reply channel.
        reply: oneshot::Sender<Vec<StateSummary>>,
    },
    /// Delete a resident state handle.
    DeleteState {
        /// Handle to remove.
        state_id: StateId,
        /// Reply channel (`true` if existed).
        reply: oneshot::Sender<bool>,
    },
}

/// Metadata reported once the Metal actor finishes startup initialization.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineInfo {
    /// Detected Apple Silicon chip brand.
    pub chip_brand: String,
    /// Whether M5 NAX GEMM kernels are verified present.
    pub nax_verified: bool,
    /// Whether the loaded checkpoint includes an embedded Lightning MTP head.
    pub mtp_available: bool,
    /// Configured default MTP draft depth.
    pub mtp_draft_depth: usize,
    /// Total layers in the loaded model.
    pub num_layers: usize,
    /// Model vocabulary size.
    pub vocab_size: i32,
}

/// Cloneable async client handle to the dedicated Metal inference actor.
#[derive(Debug, Clone)]
pub struct ActorHandle {
    tx: flume::Sender<ActorCommand>,
    info: Arc<EngineInfo>,
    alive: Arc<AtomicBool>,
}

impl ActorHandle {
    /// Constructs an [`ActorHandle`] directly from a channel sender and info (useful for
    /// lightweight HTTP integration tests with a mock actor).
    #[must_use]
    pub fn from_parts(tx: flume::Sender<ActorCommand>, info: EngineInfo) -> Self {
        Self {
            tx,
            info: Arc::new(info),
            alive: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Returns static engine startup metadata.
    #[must_use]
    pub fn info(&self) -> &EngineInfo {
        &self.info
    }

    /// Returns `true` while the dedicated `qwen4-metal` OS thread is alive and its command channel
    /// is open (`clade:REV-57` N4).
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire) && !self.tx.is_disconnected()
    }

    /// Submits a command to the Metal actor queue asynchronously.
    ///
    /// # Errors
    ///
    /// Returns an error string if the actor thread has exited.
    pub async fn send(&self, cmd: ActorCommand) -> std::result::Result<(), String> {
        self.tx
            .send_async(cmd)
            .await
            .map_err(|_| "inference actor is shut down".to_owned())
    }
}

/// Running Metal inference actor thread guard; joins cleanly on drop / shutdown.
#[derive(Debug)]
pub struct MetalActor {
    handle: ActorHandle,
    shutdown: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl MetalActor {
    /// Spawns the dedicated OS Metal thread (`qwen4-metal`), initializes MLX + NAX startup gate,
    /// loads and warms up `Qwen4Model`, and waits until the engine is ready to serve requests.
    ///
    /// `message_end_tokens` holds the tokenized `<|im_end|>\n` delimiter used to finalize saved
    /// `/v1/state/*` states cleanly to a message boundary (`clade:REV-57` Decision 1).
    ///
    /// # Errors
    ///
    /// Returns an error if MLX initialization, NAX verification, model loading, or warmup fails.
    pub fn spawn(
        cfg: ServerConfig,
        metrics: Arc<ServerMetrics>,
        message_end_tokens: Vec<u32>,
    ) -> anyhow::Result<Self> {
        let (cmd_tx, cmd_rx) = flume::bounded::<ActorCommand>(cfg.max_concurrency.max(8) * 2);
        let (ready_tx, ready_rx) = oneshot::channel::<anyhow::Result<EngineInfo>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);
        let alive = Arc::new(AtomicBool::new(true));
        let alive_thread = Arc::clone(&alive);

        let join = thread::Builder::new()
            .name("qwen4-metal".to_owned())
            .spawn(move || {
                run_metal_thread(
                    cfg,
                    metrics,
                    message_end_tokens,
                    cmd_rx,
                    shutdown_thread,
                    alive_thread,
                    ready_tx,
                );
            })?;

        let info = ready_rx.blocking_recv().map_err(|_| {
            anyhow::anyhow!("qwen4-metal thread exited before signaling readiness")
        })??;

        Ok(Self {
            handle: ActorHandle {
                tx: cmd_tx,
                info: Arc::new(info),
                alive,
            },
            shutdown,
            join: Some(join),
        })
    }

    /// Returns a cloneable [`ActorHandle`] for Tokio HTTP routes.
    #[must_use]
    pub fn handle(&self) -> ActorHandle {
        self.handle.clone()
    }

    /// Signals graceful shutdown and joins the OS Metal thread.
    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        drop(self.handle);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

struct StateEntry {
    cache: HybridModelCache,
    tokens: usize,
    created_at: Instant,
}

struct StatePool {
    max_entries: usize,
    entries: HashMap<StateId, StateEntry>,
    lru: VecDeque<StateId>,
    total_tokens: usize,
}

impl StatePool {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            lru: VecDeque::new(),
            total_tokens: 0,
        }
    }

    fn insert(&mut self, id: StateId, cache: HybridModelCache, tokens: usize) {
        self.lru.retain(|k| k != &id);
        if let Some(prev) = self.entries.remove(&id) {
            self.total_tokens = self.total_tokens.saturating_sub(prev.tokens);
        }
        let mut evicted_large = false;
        while self.entries.len() >= self.max_entries
            || (self.total_tokens.saturating_add(tokens) > MAX_STATE_POOL_TOKENS
                && !self.entries.is_empty())
        {
            if let Some(oldest) = self.lru.pop_front() {
                if let Some(removed) = self.entries.remove(&oldest) {
                    self.total_tokens = self.total_tokens.saturating_sub(removed.tokens);
                    if removed.tokens >= 16_384 {
                        evicted_large = true;
                    }
                }
            } else {
                break;
            }
        }
        self.total_tokens = self.total_tokens.saturating_add(tokens);
        self.entries.insert(
            id.clone(),
            StateEntry {
                cache,
                tokens,
                created_at: Instant::now(),
            },
        );
        self.lru.push_back(id);
        if evicted_large {
            let _ = qwen4_rs_mlx_bridge::clear_and_reset_peak();
        }
    }

    fn fork_one(&mut self, id: &StateId) -> Option<(HybridModelCache, usize)> {
        let entry = self.entries.get(id)?;
        let forked = entry.cache.fork();
        let tokens = entry.tokens;
        self.lru.retain(|k| k != id);
        self.lru.push_back(id.clone());
        Some((forked, tokens))
    }

    fn remove(&mut self, id: &StateId) -> bool {
        self.lru.retain(|k| k != id);
        if let Some(removed) = self.entries.remove(id) {
            self.total_tokens = self.total_tokens.saturating_sub(removed.tokens);
            true
        } else {
            false
        }
    }

    fn list(&self) -> Vec<StateSummary> {
        self.entries
            .iter()
            .map(|(id, e)| StateSummary {
                state_id: id.clone(),
                tokens: e.tokens,
                age_secs: e.created_at.elapsed().as_secs(),
            })
            .collect()
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

struct PrefixEntry {
    token_ids: Vec<u32>,
    cache: HybridModelCache,
}

struct PrefixCache {
    max_entries: usize,
    entries: VecDeque<PrefixEntry>,
    total_tokens: usize,
}

impl PrefixCache {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: VecDeque::new(),
            total_tokens: 0,
        }
    }

    /// Finds the longest exact prefix entry strictly shorter than `prompt_ids.len()` (at least
    /// `MIN_AUTO_PREFIX_HIT` tokens) and promotes the matched entry to MRU position (`clade:REV-57`
    /// C2: true LRU eviction instead of FIFO).
    fn match_longest(&mut self, prompt_ids: &[u32]) -> Option<(HybridModelCache, usize)> {
        if self.max_entries == 0 || prompt_ids.len() <= MIN_AUTO_PREFIX_HIT {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let n = entry.token_ids.len();
            if n >= MIN_AUTO_PREFIX_HIT
                && n < prompt_ids.len()
                && prompt_ids.get(..n) == Some(entry.token_ids.as_slice())
                && best.is_none_or(|(_, b_len)| n > b_len)
            {
                best = Some((idx, n));
            }
        }
        let (best_idx, best_len) = best?;
        let entry = self.entries.remove(best_idx)?;
        let forked = entry.cache.fork();
        self.entries.push_back(entry);
        Some((forked, best_len))
    }

    /// Proactively evicts oldest automatic prefix-cache entries BEFORE a large incoming prefill
    /// starts so stale 32K/64K caches never co-exist in RAM with a new 128K prefill.
    fn make_room_for(&mut self, incoming_tokens: usize) {
        if self.max_entries == 0 || incoming_tokens < 16_384 {
            return;
        }
        let mut evicted_large = false;
        while !self.entries.is_empty()
            && self.total_tokens.saturating_add(incoming_tokens) > MAX_PREFIX_CACHE_TOKENS
        {
            if let Some(old) = self.entries.pop_front() {
                self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
                if old.token_ids.len() >= 16_384 {
                    evicted_large = true;
                }
            }
        }
        if evicted_large {
            let _ = qwen4_rs_mlx_bridge::clear_and_reset_peak();
        }
    }

    fn insert(&mut self, token_ids: Vec<u32>, cache: HybridModelCache) {
        let new_len = token_ids.len();
        if self.max_entries == 0 || new_len < MIN_AUTO_PREFIX_HIT {
            return;
        }
        let mut evicted_large = false;
        self.entries.retain(|e| {
            if e.token_ids == token_ids {
                self.total_tokens = self.total_tokens.saturating_sub(e.token_ids.len());
                false
            } else {
                true
            }
        });
        while self.entries.len() >= self.max_entries
            || (self.total_tokens.saturating_add(new_len) > MAX_PREFIX_CACHE_TOKENS
                && !self.entries.is_empty())
        {
            if let Some(old) = self.entries.pop_front() {
                self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
                if old.token_ids.len() >= 16_384 {
                    evicted_large = true;
                }
            }
        }
        if new_len <= MAX_PREFIX_CACHE_TOKENS {
            self.total_tokens = self.total_tokens.saturating_add(new_len);
            self.entries.push_back(PrefixEntry { token_ids, cache });
        }
        if evicted_large {
            let _ = qwen4_rs_mlx_bridge::clear_and_reset_peak();
        }
    }
}

/// RAII guard marking the `qwen4-metal` actor thread dead on exit or panic (`clade:REV-57` N4).
struct LivenessGuard(Arc<AtomicBool>);

impl Drop for LivenessGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[allow(clippy::too_many_lines)]
fn run_metal_thread(
    cfg: ServerConfig,
    metrics: Arc<ServerMetrics>,
    message_end_tokens: Vec<u32>,
    rx: flume::Receiver<ActorCommand>,
    shutdown: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    ready_tx: oneshot::Sender<anyhow::Result<EngineInfo>>,
) {
    let _liveness = LivenessGuard(alive);

    let mut rt_cfg = RuntimeConfig::default();
    rt_cfg.allow_missing_nax = cfg.allow_missing_nax;
    if cfg.wired_limit_gib > 0 {
        rt_cfg.wired_limit_bytes = Some(cfg.wired_limit_gib << 30);
    }
    // Cap MLX's idle Metal buffer pool at 2 GiB so long-context (64K-128K) prefill intermediates
    // are returned promptly to macOS instead of hoarding 15+ GB and triggering swap.
    rt_cfg.cache_limit_bytes = Some(2 << 30);

    let runtime = match init_runtime(&rt_cfg) {
        Ok(rt) => rt,
        Err(e) => {
            let _ = ready_tx.send(Err(anyhow::Error::from(e)));
            return;
        }
    };

    let load_start = Instant::now();
    let mut load_opts = ModelLoadOptions::default();
    load_opts.include_mtp = cfg.mtp_enabled;
    load_opts.dense_bits = cfg.dense_bits;
    let model_res = Qwen4Model::from_dir_with_options(&cfg.model_dir, load_opts);
    let model = match model_res {
        Ok(m) => m,
        Err(e) => {
            let _ = ready_tx.send(Err(anyhow::Error::from(e)));
            return;
        }
    };
    let load_secs = load_start.elapsed().as_secs_f64();

    // P2 (`clade:REV-57`): force lazy safetensors `pread` of all 40 layers' weights into RAM and
    // compile Metal pipelines before advertising readiness so Request #1 hits warm TTFT.
    let warmup_start = Instant::now();
    if let Err(e) = model.warmup() {
        let _ = ready_tx.send(Err(anyhow::Error::from(e)));
        return;
    }
    let warmup_secs = warmup_start.elapsed().as_secs_f64();

    tracing::info!(
        load_secs = format_args!("{load_secs:.2}"),
        warmup_secs = format_args!("{warmup_secs:.2}"),
        has_mtp = model.has_mtp(),
        mtp_enabled = cfg.mtp_enabled,
        mtp_draft_depth = cfg.mtp_draft_depth,
        "qwen4-metal actor loaded and warmed up model"
    );

    if let Ok(mem) = MemorySnapshot::capture() {
        metrics.set_gpu_memory(mem.active_bytes, mem.peak_bytes);
    }

    let eos_ids = model.config().all_eos_token_ids();
    let info = EngineInfo {
        chip_brand: runtime.nax_report.hardware.chip_brand.clone(),
        nax_verified: runtime.nax_report.status == qwen4_rs_mlx_bridge::NaxStatus::Present,
        mtp_available: model.has_mtp(),
        mtp_draft_depth: cfg.mtp_draft_depth,
        num_layers: model.config().text_config.num_hidden_layers,
        vocab_size: model.config().text_config.vocab_size,
    };
    if ready_tx.send(Ok(info)).is_err() {
        return;
    }

    let mut state_pool = StatePool::new(cfg.max_states);
    let mut prefix_cache = PrefixCache::new(cfg.max_prefix_cache);
    let mut pending_gens: VecDeque<GenerateCommand> = VecDeque::new();
    let mut active_batch: Vec<ActiveGen> = Vec::new();

    // P5 (`clade:REV-57` Decision 2): Adaptive Scheduler.
    // - 1 active request: full-speed Lightning MTP (K=2, 92–100 tok/s) yielding within <20 ms if
    //   another request or control command arrives.
    // - >=2 active requests: heterogeneous continuous batched decode (up to 8 slots, zero KV
    //   padding, 91–158 tok/s aggregate per `clade:RES-161`).
    // - Control-plane commands (`List`, `Fork`, `Delete`, `Snapshot`) are always serviced
    //   immediately between decode steps without head-of-line blocking.
    while !shutdown.load(Ordering::Relaxed) {
        let mut capture_mem = false;

        if active_batch.is_empty() && pending_gens.is_empty() {
            let Ok(first) = rx.recv() else {
                break;
            };
            let _ = dispatch_or_enqueue(
                first,
                &model,
                &metrics,
                &mut state_pool,
                &mut pending_gens,
                &mut capture_mem,
            );
        }
        while let Ok(cmd) = rx.try_recv() {
            let _ = dispatch_or_enqueue(
                cmd,
                &model,
                &metrics,
                &mut state_pool,
                &mut pending_gens,
                &mut capture_mem,
            );
        }

        // Single-request Lightning MTP fast path when idle and exactly 1 Generate is pending.
        if active_batch.is_empty() && pending_gens.len() == 1 {
            if let Some(req) = pending_gens.pop_front()
                && let Some(yielded_gen) = run_single_generate(
                    &model,
                    &cfg,
                    &eos_ids,
                    &message_end_tokens,
                    &metrics,
                    &mut state_pool,
                    &mut prefix_cache,
                    &rx,
                    req,
                )
            {
                active_batch.push(yielded_gen);
            }
            continue;
        }

        // Admit pending Generate requests into `active_batch` (up to `MAX_ACTIVE_BATCH`).
        while active_batch.len() < MAX_ACTIVE_BATCH {
            let Some(req) = pending_gens.pop_front() else {
                break;
            };
            if let Some(ag) = admit_into_batch(
                &model,
                &cfg,
                &eos_ids,
                &message_end_tokens,
                &metrics,
                &mut state_pool,
                &mut prefix_cache,
                req,
            ) {
                active_batch.push(ag);
            }
            while let Ok(cmd) = rx.try_recv() {
                let _ = dispatch_or_enqueue(
                    cmd,
                    &model,
                    &metrics,
                    &mut state_pool,
                    &mut pending_gens,
                    &mut capture_mem,
                );
            }
        }

        if active_batch.is_empty() {
            if capture_mem && let Ok(mem) = MemorySnapshot::capture() {
                metrics.set_gpu_memory(mem.active_bytes, mem.peak_bytes);
            }
            continue;
        }

        // If batch dropped back to a single active request with no others queued, seamlessly
        // resume Lightning MTP (`P5 + P6` cold-start recovery) for peak single-stream speed!
        if active_batch.len() == 1 && pending_gens.is_empty() && cfg.mtp_enabled && model.has_mtp()
        {
            let single = active_batch.remove(0);
            let remaining = single
                .req
                .params
                .max_tokens
                .saturating_sub(single.generated_ids.len());
            if remaining > 4 && !single.req.cancel.load(Ordering::Relaxed) {
                if let Some(still_active) = resume_single_in_mtp(
                    &model,
                    &cfg,
                    &eos_ids,
                    &message_end_tokens,
                    &metrics,
                    &mut state_pool,
                    &mut prefix_cache,
                    &rx,
                    single,
                ) {
                    active_batch.push(still_active);
                }
                continue;
            }
            active_batch.push(single);
        }

        // Execute one heterogeneous continuous-batch decode step across all active requests!
        step_active_batch(
            &model,
            &eos_ids,
            &message_end_tokens,
            &metrics,
            &mut state_pool,
            &mut prefix_cache,
            &mut active_batch,
        );
    }

    drop(active_batch);
    drop(pending_gens);
    drop(state_pool);
    drop(prefix_cache);
    drop(model);
    drop(runtime);
    tracing::info!("qwen4-metal actor shut down cleanly");
}

/// Immediately executes control-plane commands (`Snapshot`, `Fork`, `ListStates`, `DeleteState`),
/// or pushes `Generate` commands into `pending_gens`. Returns `true` if a control command ran.
fn dispatch_or_enqueue(
    cmd: ActorCommand,
    model: &Qwen4Model,
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    pending_gens: &mut VecDeque<GenerateCommand>,
    capture_mem: &mut bool,
) -> bool {
    match cmd {
        ActorCommand::Generate(req) => {
            pending_gens.push_back(*req);
            false
        }
        ActorCommand::Snapshot {
            requested_id,
            token_ids,
            cancel,
            reply,
        } => {
            let start = Instant::now();
            let res = (|| {
                let mut cache = model.new_cache().map_err(|e| e.to_string())?;
                let completed = model
                    .prefill_only(&token_ids, &mut cache, &cancel)
                    .map_err(|e| e.to_string())?;
                if !completed {
                    return Err("snapshot cancelled".to_owned());
                }
                if let Ok(mem) = MemorySnapshot::capture() {
                    metrics.set_gpu_memory(mem.active_bytes, mem.peak_bytes);
                }
                let id = requested_id.unwrap_or_else(StateId::generate);
                let tokens = usize::try_from(cache.processed_tokens).unwrap_or(token_ids.len());
                state_pool.insert(id.clone(), cache, tokens);
                metrics.set_active_states(state_pool.len());
                Ok(SnapshotResult {
                    state_id: id,
                    tokens,
                    prefill_ms: start.elapsed().as_secs_f64() * 1e3,
                })
            })();
            let _ = reply.send(res);
            *capture_mem = true;
            true
        }
        ActorCommand::Fork {
            source_id,
            count,
            reply,
        } => {
            let start = Instant::now();
            let res = if let Some((base_cache, tokens)) = state_pool.fork_one(&source_id) {
                let mut forked_ids = Vec::with_capacity(count);
                for i in 0..count {
                    let c = if i + 1 == count {
                        base_cache.clone()
                    } else {
                        base_cache.fork()
                    };
                    let new_id = StateId::generate();
                    state_pool.insert(new_id.clone(), c, tokens);
                    forked_ids.push(new_id);
                }
                metrics.record_state_fork(count);
                metrics.set_active_states(state_pool.len());
                Ok(ForkResult {
                    source_state_id: source_id,
                    forked_state_ids: forked_ids,
                    tokens,
                    fork_ms: start.elapsed().as_secs_f64() * 1e3,
                })
            } else {
                Err(format!("state `{source_id}` not found"))
            };
            let _ = reply.send(res);
            true
        }
        ActorCommand::ListStates { reply } => {
            let _ = reply.send(state_pool.list());
            true
        }
        ActorCommand::DeleteState { state_id, reply } => {
            let removed = state_pool.remove(&state_id);
            metrics.set_active_states(state_pool.len());
            let _ = reply.send(removed);
            *capture_mem = removed;
            true
        }
    }
}

/// Owned stateful `llguidance` driver implementing [`GrammarDriver`] with optional delayed
/// activation (`</think>`) AND exact speculative rollback across Lightning MTP (`clade:REV-57`
/// P4 + H2 + P5).
struct OwnedGrammarDriver {
    matcher: GuidanceMatcher,
    activate_after: Option<u32>,
    active: bool,
    activated_at_depth: Option<usize>,
    committed_to_matcher: Vec<bool>,
}

impl OwnedGrammarDriver {
    fn new(matcher: GuidanceMatcher, activate_after: Option<u32>) -> Self {
        Self {
            matcher,
            activate_after,
            active: activate_after.is_none(),
            activated_at_depth: None,
            committed_to_matcher: Vec::with_capacity(256),
        }
    }
}

impl GrammarDriver for OwnedGrammarDriver {
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String> {
        if !self.active {
            return Ok(MaskAction::Unconstrained);
        }
        match self
            .matcher
            .compute_mask_words()
            .map_err(|e| e.to_string())?
        {
            Some(words) => Ok(MaskAction::Bitmask(words)),
            None => Ok(MaskAction::Stop),
        }
    }

    fn commit_token(&mut self, tok: u32) -> std::result::Result<(), String> {
        if !self.active {
            self.committed_to_matcher.push(false);
            if Some(tok) == self.activate_after {
                self.active = true;
                self.activated_at_depth = Some(self.committed_to_matcher.len());
            }
            return Ok(());
        }
        self.matcher.commit_token(tok).map_err(|e| e.to_string())?;
        self.committed_to_matcher.push(true);
        Ok(())
    }

    fn rollback(&mut self, count: usize) -> std::result::Result<(), String> {
        let mut matcher_rollbacks = 0_usize;
        for _ in 0..count {
            if let Some(was_constrained) = self.committed_to_matcher.pop()
                && was_constrained
            {
                matcher_rollbacks += 1;
            }
        }
        if let Some(at_depth) = self.activated_at_depth
            && self.committed_to_matcher.len() < at_depth
        {
            self.active = false;
            self.activated_at_depth = None;
        }
        if matcher_rollbacks > 0 {
            self.matcher
                .rollback(matcher_rollbacks)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// Live in-flight generation managed by the P5 adaptive continuous-batching scheduler.
struct ActiveGen {
    req: GenerateCommand,
    cache: HybridModelCache,
    cached_prefix_tokens: usize,
    total_prompt: usize,
    generated_ids: Vec<u32>,
    cached_generated_ids: Vec<u32>,
    recent: Vec<u32>,
    /// Most recently emitted token (not yet fed into `cache`).
    cur_tok: u32,
    grammar: Option<OwnedGrammarDriver>,
    ttft_secs: f64,
    decode_secs: f64,
    mtp_used: bool,
    mtp_total_drafts: usize,
    mtp_accepted_drafts: usize,
    mtp_verify_steps: usize,
}

fn resolve_initial_cache(
    model: &Qwen4Model,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    req: &GenerateCommand,
) -> Option<(HybridModelCache, usize, usize)> {
    if let Some(ref base_id) = req.base_state_id {
        match state_pool.fork_one(base_id) {
            Some((forked, base_tokens)) => {
                let projected = base_tokens
                    .saturating_add(req.prompt_ids.len())
                    .saturating_add(req.params.max_tokens);
                if projected > cfg.max_context_tokens {
                    metrics.record_failure();
                    let _ = req
                        .tx
                        .send(TokenEvent::Error(ActorError::bad_request(format!(
                            "total context ({projected} tokens) exceeds max_context_tokens ({})",
                            cfg.max_context_tokens
                        ))));
                    return None;
                }
                Some((forked, base_tokens, 0))
            }
            None => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::not_found(format!(
                    "state `{base_id}` not found"
                ))));
                None
            }
        }
    } else if let Some((forked, hit_len)) = prefix_cache.match_longest(&req.prompt_ids) {
        Some((forked, hit_len, hit_len))
    } else {
        prefix_cache.make_room_for(req.prompt_ids.len());
        match model.new_cache() {
            Ok(c) => Some((c, 0, 0)),
            Err(e) => {
                metrics.record_failure();
                let _ = req
                    .tx
                    .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                None
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_generation(
    model: &Qwen4Model,
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    req: GenerateCommand,
    mut cache: HybridModelCache,
    stats: StreamGenerationStats,
) {
    metrics.record_generation(&stats);
    if let Ok(mem) = MemorySnapshot::capture() {
        metrics.set_gpu_memory(mem.active_bytes, mem.peak_bytes);
    }

    let cached_len = usize::try_from(cache.processed_tokens).unwrap_or(0);
    let exact_prefix_len = req
        .prompt_ids
        .len()
        .saturating_add(stats.cached_generated_ids.len());
    let should_prefix_cache = req.base_state_id.is_none()
        && stats.finish_reason != FinishReason::Cancelled
        && cached_len >= MIN_AUTO_PREFIX_HIT
        && exact_prefix_len == cached_len;

    if should_prefix_cache {
        let mut full_ids = Vec::with_capacity(exact_prefix_len);
        full_ids.extend_from_slice(&req.prompt_ids);
        full_ids.extend_from_slice(&stats.cached_generated_ids);
        if req.save_state {
            prefix_cache.insert(full_ids, cache.fork());
        } else {
            prefix_cache.insert(full_ids, cache);
            let _ = req.tx.send(TokenEvent::Done {
                stats,
                saved_state_id: None,
            });
            return;
        }
    }

    let saved_state_id = if req.save_state && stats.finish_reason != FinishReason::Cancelled {
        let mut tail_to_feed = Vec::new();
        let last_cached_is_im_end = message_end_tokens
            .first()
            .is_some_and(|im_end| stats.cached_generated_ids.last() == Some(im_end));
        if last_cached_is_im_end {
            if let Some(rest) = message_end_tokens.get(1..) {
                tail_to_feed.extend_from_slice(rest);
            }
        } else {
            if let Some(unfed) = stats.generated_ids.get(stats.cached_generated_ids.len()..) {
                tail_to_feed.extend_from_slice(unfed);
            }
            tail_to_feed.extend_from_slice(message_end_tokens);
        }

        let finalized_ok = if tail_to_feed.is_empty() {
            true
        } else {
            match model.prefill_only(&tail_to_feed, &mut cache, &req.cancel) {
                Ok(completed) => completed,
                Err(e) => {
                    tracing::warn!(error = %e, "failed to finalize saved state tail");
                    false
                }
            }
        };

        if finalized_ok {
            let final_tokens = usize::try_from(cache.processed_tokens).unwrap_or(0);
            let id = req.requested_state_id.unwrap_or_else(StateId::generate);
            state_pool.insert(id.clone(), cache, final_tokens);
            metrics.set_active_states(state_pool.len());
            Some(id)
        } else {
            None
        }
    } else {
        None
    };

    let _ = req.tx.send(TokenEvent::Done {
        stats,
        saved_state_id,
    });
}

#[allow(clippy::too_many_arguments)]
fn run_single_generate(
    model: &Qwen4Model,
    cfg: &ServerConfig,
    eos_ids: &[u32],
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    rx: &flume::Receiver<ActorCommand>,
    mut req: GenerateCommand,
) -> Option<ActiveGen> {
    let (mut cache, cached_prefix_tokens, slice_start) =
        resolve_initial_cache(model, cfg, metrics, state_pool, prefix_cache, &req)?;
    let mut grammar = req
        .matcher
        .take()
        .map(|m| OwnedGrammarDriver::new(m, req.matcher_activate_after));

    let checkpoints: &[usize] = if req.base_state_id.is_none() {
        &req.checkpoint_offsets
    } else {
        &[]
    };
    let new_prompt_slice = req.prompt_ids.get(slice_start..).unwrap_or_default();
    let prompt_for_cp = &req.prompt_ids;
    let tx = &req.tx;
    let cancel = &req.cancel;

    let res = model.generate_streaming(
        new_prompt_slice,
        cached_prefix_tokens,
        &mut cache,
        &req.params,
        eos_ids,
        cfg.mtp_enabled,
        cfg.mtp_draft_depth,
        cancel,
        || !rx.is_empty(),
        checkpoints,
        |cp_cache, cp_len| {
            if cp_len >= MIN_AUTO_PREFIX_HIT
                && usize::try_from(cp_cache.processed_tokens).unwrap_or(0) == cp_len
                && let Some(prefix_slice) = prompt_for_cp.get(..cp_len)
            {
                prefix_cache.insert(prefix_slice.to_vec(), cp_cache.fork());
            }
        },
        grammar.as_mut(),
        |tok| tx.send(TokenEvent::Token(tok)).is_ok(),
    );

    match res {
        Ok(stats) if stats.yielded => {
            let Some(&cur_tok) = stats.generated_ids.last() else {
                finalize_generation(
                    model,
                    message_end_tokens,
                    metrics,
                    state_pool,
                    prefix_cache,
                    req,
                    cache,
                    stats,
                );
                return None;
            };
            let mut recent: Vec<u32> = new_prompt_slice
                .iter()
                .rev()
                .take(REP_PENALTY_WINDOW)
                .copied()
                .collect();
            recent.reverse();
            recent.extend_from_slice(&stats.generated_ids);
            if recent.len() > REP_PENALTY_WINDOW {
                recent.drain(..recent.len() - REP_PENALTY_WINDOW);
            }
            Some(ActiveGen {
                req,
                cache,
                cached_prefix_tokens,
                total_prompt: stats.prompt_tokens,
                generated_ids: stats.generated_ids,
                cached_generated_ids: stats.cached_generated_ids,
                recent,
                cur_tok,
                grammar,
                ttft_secs: stats.ttft_secs,
                decode_secs: stats.decode_secs,
                mtp_used: stats.mtp_used,
                mtp_total_drafts: stats.mtp_total_drafts,
                mtp_accepted_drafts: stats.mtp_accepted_drafts,
                mtp_verify_steps: stats.mtp_verify_steps,
            })
        }
        Ok(stats) => {
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                state_pool,
                prefix_cache,
                req,
                cache,
                stats,
            );
            None
        }
        Err(e) => {
            metrics.record_failure();
            let _ = req
                .tx
                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_into_batch(
    model: &Qwen4Model,
    cfg: &ServerConfig,
    eos_ids: &[u32],
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    mut req: GenerateCommand,
) -> Option<ActiveGen> {
    let (mut cache, cached_prefix_tokens, slice_start) =
        resolve_initial_cache(model, cfg, metrics, state_pool, prefix_cache, &req)?;
    let mut grammar = req
        .matcher
        .take()
        .map(|m| OwnedGrammarDriver::new(m, req.matcher_activate_after));

    let checkpoints: &[usize] = if req.base_state_id.is_none() {
        &req.checkpoint_offsets
    } else {
        &[]
    };
    let new_prompt_slice = req.prompt_ids.get(slice_start..).unwrap_or_default();
    let total_prompt = cached_prefix_tokens + new_prompt_slice.len();
    let prompt_for_cp = &req.prompt_ids;

    let outcome = model.prefill_and_sample_first(
        new_prompt_slice,
        cached_prefix_tokens,
        &mut cache,
        &req.params,
        eos_ids,
        checkpoints,
        |cp_cache, cp_len| {
            if cp_len >= MIN_AUTO_PREFIX_HIT
                && usize::try_from(cp_cache.processed_tokens).unwrap_or(0) == cp_len
                && let Some(prefix_slice) = prompt_for_cp.get(..cp_len)
            {
                prefix_cache.insert(prefix_slice.to_vec(), cp_cache.fork());
            }
        },
        grammar.as_mut(),
        &req.cancel,
    );

    match outcome {
        Ok(FirstTokenOutcome::Cancelled) => {
            let mut stats = StreamGenerationStats::default();
            stats.prompt_tokens = total_prompt;
            stats.cached_prefix_tokens = cached_prefix_tokens;
            stats.finish_reason = FinishReason::Cancelled;
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                state_pool,
                prefix_cache,
                req,
                cache,
                stats,
            );
            None
        }
        Ok(FirstTokenOutcome::Stopped { ttft_secs }) => {
            let mut stats = StreamGenerationStats::default();
            stats.prompt_tokens = total_prompt;
            stats.cached_prefix_tokens = cached_prefix_tokens;
            stats.ttft_secs = ttft_secs;
            stats.finish_reason = FinishReason::Stop;
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                state_pool,
                prefix_cache,
                req,
                cache,
                stats,
            );
            None
        }
        Ok(FirstTokenOutcome::Token {
            token_id,
            ttft_secs,
        }) => {
            let receiver_ok = req.tx.send(TokenEvent::Token(token_id)).is_ok();
            let generated_ids = vec![token_id];
            if !receiver_ok || req.params.max_tokens <= 1 {
                let mut stats = StreamGenerationStats::default();
                stats.prompt_tokens = total_prompt;
                stats.cached_prefix_tokens = cached_prefix_tokens;
                stats.generated_tokens = 1;
                stats.generated_ids = generated_ids;
                stats.ttft_secs = ttft_secs;
                stats.finish_reason = if req.cancel.load(Ordering::Relaxed) {
                    FinishReason::Cancelled
                } else if req.params.max_tokens <= 1 {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                };
                finalize_generation(
                    model,
                    message_end_tokens,
                    metrics,
                    state_pool,
                    prefix_cache,
                    req,
                    cache,
                    stats,
                );
                return None;
            }
            let mut recent: Vec<u32> = new_prompt_slice
                .iter()
                .rev()
                .take(REP_PENALTY_WINDOW)
                .copied()
                .collect();
            recent.reverse();
            recent.push(token_id);
            Some(ActiveGen {
                req,
                cache,
                cached_prefix_tokens,
                total_prompt,
                generated_ids,
                cached_generated_ids: Vec::new(),
                recent,
                cur_tok: token_id,
                grammar,
                ttft_secs,
                decode_secs: 0.0,
                mtp_used: false,
                mtp_total_drafts: 0,
                mtp_accepted_drafts: 0,
                mtp_verify_steps: 0,
            })
        }
        Err(e) => {
            metrics.record_failure();
            let _ = req
                .tx
                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resume_single_in_mtp(
    model: &Qwen4Model,
    cfg: &ServerConfig,
    eos_ids: &[u32],
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    rx: &flume::Receiver<ActorCommand>,
    mut ag: ActiveGen,
) -> Option<ActiveGen> {
    let remaining = ag
        .req
        .params
        .max_tokens
        .saturating_sub(ag.generated_ids.len());
    let mut resume_params = ag.req.params.clone();
    resume_params.max_tokens = remaining;

    let pre_cached = usize::try_from(ag.cache.processed_tokens).unwrap_or(0);
    let fed_cur = ag.cur_tok;
    let tx = &ag.req.tx;
    let cancel = &ag.req.cancel;
    let step_start = Instant::now();

    let res = model.generate_streaming(
        &[fed_cur],
        pre_cached,
        &mut ag.cache,
        &resume_params,
        eos_ids,
        cfg.mtp_enabled,
        cfg.mtp_draft_depth,
        cancel,
        || !rx.is_empty(),
        &[],
        |_, _| {},
        ag.grammar.as_mut(),
        |tok| tx.send(TokenEvent::Token(tok)).is_ok(),
    );

    match res {
        Ok(sub) => {
            ag.decode_secs += step_start.elapsed().as_secs_f64();
            ag.cached_generated_ids.push(fed_cur);
            ag.cached_generated_ids
                .extend_from_slice(&sub.cached_generated_ids);
            ag.generated_ids.extend_from_slice(&sub.generated_ids);
            ag.recent.extend_from_slice(&sub.generated_ids);
            if ag.recent.len() > REP_PENALTY_WINDOW {
                ag.recent.drain(..ag.recent.len() - REP_PENALTY_WINDOW);
            }
            ag.mtp_used |= sub.mtp_used;
            ag.mtp_total_drafts += sub.mtp_total_drafts;
            ag.mtp_accepted_drafts += sub.mtp_accepted_drafts;
            ag.mtp_verify_steps += sub.mtp_verify_steps;

            if sub.yielded
                && let Some(&last_tok) = ag.generated_ids.last()
            {
                ag.cur_tok = last_tok;
                return Some(ag);
            }

            let mut final_stats = StreamGenerationStats::default();
            final_stats.prompt_tokens = ag.total_prompt;
            final_stats.cached_prefix_tokens = ag.cached_prefix_tokens;
            final_stats.generated_tokens = ag.generated_ids.len();
            final_stats.generated_ids = ag.generated_ids;
            final_stats.cached_generated_ids = ag.cached_generated_ids;
            final_stats.ttft_secs = ag.ttft_secs;
            final_stats.decode_secs = ag.decode_secs;
            final_stats.finish_reason = sub.finish_reason;
            final_stats.mtp_used = ag.mtp_used;
            final_stats.mtp_total_drafts = ag.mtp_total_drafts;
            final_stats.mtp_accepted_drafts = ag.mtp_accepted_drafts;
            final_stats.mtp_verify_steps = ag.mtp_verify_steps;
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                state_pool,
                prefix_cache,
                ag.req,
                ag.cache,
                final_stats,
            );
            None
        }
        Err(e) => {
            metrics.record_failure();
            let _ = ag
                .req
                .tx
                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
            None
        }
    }
}

fn step_active_batch(
    model: &Qwen4Model,
    eos_ids: &[u32],
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    active_batch: &mut Vec<ActiveGen>,
) {
    let mut i = 0;
    while i < active_batch.len() {
        if active_batch
            .get(i)
            .is_some_and(|ag| ag.req.cancel.load(Ordering::Relaxed))
        {
            let ag = active_batch.remove(i);
            let mut stats = StreamGenerationStats::default();
            stats.prompt_tokens = ag.total_prompt;
            stats.cached_prefix_tokens = ag.cached_prefix_tokens;
            stats.generated_tokens = ag.generated_ids.len();
            stats.generated_ids = ag.generated_ids;
            stats.cached_generated_ids = ag.cached_generated_ids;
            stats.ttft_secs = ag.ttft_secs;
            stats.decode_secs = ag.decode_secs;
            stats.finish_reason = FinishReason::Cancelled;
            stats.mtp_used = ag.mtp_used;
            stats.mtp_total_drafts = ag.mtp_total_drafts;
            stats.mtp_accepted_drafts = ag.mtp_accepted_drafts;
            stats.mtp_verify_steps = ag.mtp_verify_steps;
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                state_pool,
                prefix_cache,
                ag.req,
                ag.cache,
                stats,
            );
        } else {
            i += 1;
        }
    }
    if active_batch.is_empty() {
        return;
    }

    let step_start = Instant::now();
    let cur_tokens: Vec<u32> = active_batch.iter().map(|ag| ag.cur_tok).collect();

    let mut params_list: Vec<&SamplingParams> = Vec::with_capacity(active_batch.len());
    let mut recent_list: Vec<&[u32]> = Vec::with_capacity(active_batch.len());
    let mut caches: Vec<&mut HybridModelCache> = Vec::with_capacity(active_batch.len());
    let mut grammars: Vec<Option<&mut OwnedGrammarDriver>> = Vec::with_capacity(active_batch.len());
    for ag in active_batch.iter_mut() {
        params_list.push(&ag.req.params);
        recent_list.push(ag.recent.as_slice());
        caches.push(&mut ag.cache);
        grammars.push(ag.grammar.as_mut());
    }

    let step_res = model.batched_decode_step_sample(
        &cur_tokens,
        &mut caches,
        &params_list,
        &recent_list,
        &mut grammars,
    );
    drop(caches);
    drop(grammars);
    drop(params_list);
    drop(recent_list);
    let step_secs = step_start.elapsed().as_secs_f64();

    let next_tokens = match step_res {
        Ok(toks) => toks,
        Err(e) => {
            let msg = e.to_string();
            for ag in active_batch.drain(..) {
                metrics.record_failure();
                let _ = ag
                    .req
                    .tx
                    .send(TokenEvent::Error(ActorError::internal(msg.clone())));
            }
            return;
        }
    };

    let mut finished_indices: Vec<(usize, FinishReason)> = Vec::new();
    for (idx, (ag, next_opt)) in active_batch.iter_mut().zip(next_tokens).enumerate() {
        ag.decode_secs += step_secs;
        ag.cached_generated_ids.push(ag.cur_tok);

        let Some(tok) = next_opt else {
            finished_indices.push((idx, FinishReason::Stop));
            continue;
        };
        if eos_ids.contains(&tok) {
            finished_indices.push((idx, FinishReason::Stop));
            continue;
        }
        if let Some(ref mut drv) = ag.grammar
            && let Err(e) = drv.commit_token(tok)
        {
            metrics.record_failure();
            let _ = ag.req.tx.send(TokenEvent::Error(ActorError::internal(e)));
            finished_indices.push((idx, FinishReason::Cancelled));
            continue;
        }
        ag.generated_ids.push(tok);
        ag.recent.push(tok);
        if ag.recent.len() > REP_PENALTY_WINDOW {
            ag.recent.drain(..ag.recent.len() - REP_PENALTY_WINDOW);
        }
        ag.cur_tok = tok;

        if ag.req.tx.send(TokenEvent::Token(tok)).is_err() {
            let reason = if ag.req.cancel.load(Ordering::Relaxed) {
                FinishReason::Cancelled
            } else {
                FinishReason::Stop
            };
            finished_indices.push((idx, reason));
        } else if ag.generated_ids.len() >= ag.req.params.max_tokens {
            finished_indices.push((idx, FinishReason::Length));
        }
    }

    for (idx, reason) in finished_indices.into_iter().rev() {
        let mut ag = active_batch.remove(idx);
        if ag.req.save_state
            || (ag.req.base_state_id.is_none() && reason != FinishReason::Cancelled)
        {
            // Detach zero-copy axis-0 batch slices into standalone [1, ...] buffers once on the
            // cold finalize path so PrefixCache/StatePool never pin a [B, ...] allocation.
            ag.cache.detach_delta_views();
        }
        let mut stats = StreamGenerationStats::default();
        stats.prompt_tokens = ag.total_prompt;
        stats.cached_prefix_tokens = ag.cached_prefix_tokens;
        stats.generated_tokens = ag.generated_ids.len();
        stats.generated_ids = ag.generated_ids;
        stats.cached_generated_ids = ag.cached_generated_ids;
        stats.ttft_secs = ag.ttft_secs;
        stats.decode_secs = ag.decode_secs;
        stats.finish_reason = reason;
        stats.mtp_used = ag.mtp_used;
        stats.mtp_total_drafts = ag.mtp_total_drafts;
        stats.mtp_accepted_drafts = ag.mtp_accepted_drafts;
        stats.mtp_verify_steps = ag.mtp_verify_steps;
        finalize_generation(
            model,
            message_end_tokens,
            metrics,
            state_pool,
            prefix_cache,
            ag.req,
            ag.cache,
            stats,
        );
    }
}
