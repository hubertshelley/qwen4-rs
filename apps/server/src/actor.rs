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

use qwen4_rs_core::{SamplingParams, ServerConfig, StateId};
use qwen4_rs_mlx_bridge::{MemorySnapshot, RuntimeConfig, init_runtime};
use qwen4_rs_model::{
    GrammarDriver, HybridModelCache, MaskAction, Qwen4Model, StreamGenerationStats,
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
    /// Unrecoverable runtime error during prefill or decode.
    Error(String),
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
}

impl ActorHandle {
    /// Constructs an [`ActorHandle`] directly from a channel sender and info (useful for
    /// lightweight HTTP integration tests with a mock actor).
    #[must_use]
    pub fn from_parts(tx: flume::Sender<ActorCommand>, info: EngineInfo) -> Self {
        Self {
            tx,
            info: Arc::new(info),
        }
    }

    /// Returns static engine startup metadata.
    #[must_use]
    pub fn info(&self) -> &EngineInfo {
        &self.info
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

        let join = thread::Builder::new()
            .name("qwen4-metal".to_owned())
            .spawn(move || {
                run_metal_thread(
                    cfg,
                    metrics,
                    message_end_tokens,
                    cmd_rx,
                    shutdown_thread,
                    ready_tx,
                );
            })?;

        let info = ready_rx.blocking_recv().map_err(|_| {
            anyhow::anyhow!("qwen4-metal thread exited before signaling readiness")
        })??;

        Ok(Self {
            handle: ActorHandle::from_parts(cmd_tx, info),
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

fn run_metal_thread(
    cfg: ServerConfig,
    metrics: Arc<ServerMetrics>,
    message_end_tokens: Vec<u32>,
    rx: flume::Receiver<ActorCommand>,
    shutdown: Arc<AtomicBool>,
    ready_tx: oneshot::Sender<anyhow::Result<EngineInfo>>,
) {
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
    let model_res = if cfg.mtp_enabled {
        Qwen4Model::from_dir_with_mtp(&cfg.model_dir)
    } else {
        Qwen4Model::from_dir(&cfg.model_dir)
    };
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

    while !shutdown.load(Ordering::Relaxed) {
        let Ok(cmd) = rx.recv() else {
            break;
        };
        let mut capture_mem = false;
        match cmd {
            ActorCommand::Generate(req) => {
                handle_generate(
                    &model,
                    &cfg,
                    &eos_ids,
                    &message_end_tokens,
                    &metrics,
                    &mut state_pool,
                    &mut prefix_cache,
                    *req,
                );
                capture_mem = true;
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
                capture_mem = true;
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
            }
            ActorCommand::ListStates { reply } => {
                let _ = reply.send(state_pool.list());
            }
            ActorCommand::DeleteState { state_id, reply } => {
                let removed = state_pool.remove(&state_id);
                metrics.set_active_states(state_pool.len());
                let _ = reply.send(removed);
                capture_mem = removed;
            }
        }

        if capture_mem && let Ok(mem) = MemorySnapshot::capture() {
            metrics.set_gpu_memory(mem.active_bytes, mem.peak_bytes);
        }
    }

    drop(state_pool);
    drop(prefix_cache);
    drop(model);
    drop(runtime);
    tracing::info!("qwen4-metal actor shut down cleanly");
}

/// Stateful `llguidance` driver implementing [`GrammarDriver`] with optional delayed activation
/// (e.g. unconstrained `<think>...</think>` until `</think>`, then constrained JSON) AND exact
/// speculative rollback across Lightning MTP draft verification (`clade:REV-57` P4 + H2).
struct ServerGrammarDriver<'a> {
    matcher: &'a mut GuidanceMatcher,
    activate_after: Option<u32>,
    active: bool,
    activated_at_depth: Option<usize>,
    /// Per-committed-token flag: `true` if forwarded to `llguidance::Matcher`, `false` if
    /// unconstrained (including the `</think>` trigger token itself).
    committed_to_matcher: Vec<bool>,
}

impl<'a> ServerGrammarDriver<'a> {
    fn new(matcher: &'a mut GuidanceMatcher, activate_after: Option<u32>) -> Self {
        Self {
            matcher,
            activate_after,
            active: activate_after.is_none(),
            activated_at_depth: None,
            committed_to_matcher: Vec::with_capacity(256),
        }
    }
}

impl GrammarDriver for ServerGrammarDriver<'_> {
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

#[allow(clippy::too_many_arguments)]
fn handle_generate(
    model: &Qwen4Model,
    cfg: &ServerConfig,
    eos_ids: &[u32],
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    mut req: GenerateCommand,
) {
    let (mut cache, cached_prefix_tokens, new_prompt_slice): (HybridModelCache, usize, &[u32]) =
        if let Some(ref base_id) = req.base_state_id {
            match state_pool.fork_one(base_id) {
                Some((forked, base_tokens)) => {
                    let projected = base_tokens
                        .saturating_add(req.prompt_ids.len())
                        .saturating_add(req.params.max_tokens);
                    if projected > cfg.max_context_tokens {
                        metrics.record_failure();
                        let _ = req.tx.send(TokenEvent::Error(format!(
                            "total context ({projected} tokens) exceeds max_context_tokens ({})",
                            cfg.max_context_tokens
                        )));
                        return;
                    }
                    (forked, base_tokens, &req.prompt_ids)
                }
                None => {
                    metrics.record_failure();
                    let _ = req
                        .tx
                        .send(TokenEvent::Error(format!("state `{base_id}` not found")));
                    return;
                }
            }
        } else if let Some((forked, hit_len)) = prefix_cache.match_longest(&req.prompt_ids) {
            (forked, hit_len, &req.prompt_ids[hit_len..])
        } else {
            prefix_cache.make_room_for(req.prompt_ids.len());
            match model.new_cache() {
                Ok(c) => (c, 0, &req.prompt_ids),
                Err(e) => {
                    metrics.record_failure();
                    let _ = req.tx.send(TokenEvent::Error(e.to_string()));
                    return;
                }
            }
        };

    let mut grammar_driver = req
        .matcher
        .as_mut()
        .map(|matcher| ServerGrammarDriver::new(matcher, req.matcher_activate_after));

    // Only emit mid-prefill prefix-cache checkpoints for normal full-prompt requests (not
    // `/v1/state/*` continuations, which hold only incremental turn tokens).
    let checkpoints: &[usize] = if req.base_state_id.is_none() {
        &req.checkpoint_offsets
    } else {
        &[]
    };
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
        checkpoints,
        |cp_cache, cp_len| {
            if cp_len >= MIN_AUTO_PREFIX_HIT
                && usize::try_from(cp_cache.processed_tokens).unwrap_or(0) == cp_len
                && let Some(prefix_slice) = prompt_for_cp.get(..cp_len)
            {
                prefix_cache.insert(prefix_slice.to_vec(), cp_cache.fork());
            }
        },
        grammar_driver.as_mut(),
        |tok| tx.send(TokenEvent::Token(tok)).is_ok(),
    );

    match res {
        Ok(stats) => {
            metrics.record_generation(&stats);

            // C1 (`clade:REV-57`): construct the exact token vector fed into `cache` using
            // `stats.cached_generated_ids` (never blindly truncating `prompt + generated_ids`,
            // which could drop or misalign EOS tokens in the double-buffered non-MTP path).
            let cached_len = usize::try_from(cache.processed_tokens).unwrap_or(0);
            let exact_prefix_len = req
                .prompt_ids
                .len()
                .saturating_add(stats.cached_generated_ids.len());
            let should_prefix_cache = req.base_state_id.is_none()
                && stats.finish_reason != qwen4_rs_core::FinishReason::Cancelled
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

            let saved_state_id = if req.save_state
                && stats.finish_reason != qwen4_rs_core::FinishReason::Cancelled
            {
                // C3 / Owner Decision 1 (`clade:REV-57`): finalize saved state to an exact
                // assistant message boundary (`...<|im_end|>\n`) by feeding any unfed trailing
                // generated token(s) plus the remaining message-end delimiter so subsequent
                // `state_id` continuations can append `<|im_start|>user\n...` directly.
                let mut tail_to_feed = Vec::new();
                let last_cached_is_im_end = message_end_tokens
                    .first()
                    .is_some_and(|im_end| stats.cached_generated_ids.last() == Some(im_end));
                if last_cached_is_im_end {
                    if let Some(rest) = message_end_tokens.get(1..) {
                        tail_to_feed.extend_from_slice(rest);
                    }
                } else {
                    if let Some(unfed) = stats.generated_ids.get(stats.cached_generated_ids.len()..)
                    {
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
                    let id = StateId::generate();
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
        Err(e) => {
            metrics.record_failure();
            let _ = req.tx.send(TokenEvent::Error(e.to_string()));
        }
    }
}
