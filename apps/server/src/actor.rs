//! Dedicated single-thread Native Metal 4 inference Actor (`qwen4-metal`, Zero-MLX!) owning
//! `MetalQwen4Model`, the `/v1/state/*` hybrid-state fork pool, and the automatic LRU prefix cache
//! (`clade:DES-398` Phase M4).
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
use qwen4_rs_model_metal::{
    MetalGrammarDriver, MetalMaskAction, MetalModelCache, MetalQwen4Model, StreamGenerationStats,
};
use qwen4_rs_tokenizer::GuidanceMatcher;
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use crate::metrics::ServerMetrics;

/// Minimum shared prefix token count required to trigger an automatic prefix-cache hit.
const MIN_AUTO_PREFIX_HIT: usize = 16;

/// Maximum total cached tokens held across all automatic `PrefixCache` entries (~3.1 GB KV
/// ceiling at 128K on 64 GB M5 Pro, preventing stale long-context caches from starving new runs).
const MAX_PREFIX_CACHE_TOKENS: usize = 131_072;

/// Maximum total cached tokens held across all `/v1/state/*` pool entries (~6.2 GB KV ceiling on
/// 64 GB M5 Pro).
const MAX_STATE_POOL_TOKENS: usize = 262_144;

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
    /// Newly created independent GPU-cloned state handles.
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
    /// should be cloned (e.g., `system+tools` and pre-generation message boundaries). Ignored
    /// when `base_state_id` is `Some`.
    pub checkpoint_offsets: Vec<usize>,
    /// Optional explicit `/v1/state/*` handle to fork and continue from with zero re-prefill.
    pub base_state_id: Option<StateId>,
    /// When `true`, saves the post-generation `MetalModelCache` into the state pool.
    pub save_state: bool,
    /// Optional explicit [`StateId`] used when `save_state` is `true` (e.g. `resp_<uuid>` for
    /// OpenAI Responses API `previous_response_id` zero-copy continuation).
    pub requested_state_id: Option<StateId>,
    /// Validated sampling parameters.
    pub params: SamplingParams,
    /// Optional compiled `llguidance` structured output matcher.
    pub matcher: Option<GuidanceMatcher>,
    /// Optional trigger token ID (e.g., `</think>`) after which `matcher` activates. When `None`,
    /// `matcher` constrains decoding from token 0.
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
        /// Also seed the automatic prefix cache with this snapshot.
        share_to_prefix_cache: bool,
        /// Cancellation flag.
        cancel: Arc<AtomicBool>,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<SnapshotResult, String>>,
    },
    /// GPU-clone an existing state handle into `count` independent handles.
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
    /// Whether native Metal 4 NAX AOT pipelines are loaded and verified.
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
    /// is open.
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
    /// Spawns the dedicated OS Metal thread (`qwen4-metal`), loads and warms up the Zero-MLX
    /// Native Metal 4 [`MetalQwen4Model`], and waits until the engine is ready to serve requests.
    ///
    /// `message_end_tokens` holds the tokenized `<|im_end|>\n` delimiter used to finalize saved
    /// `/v1/state/*` states cleanly to a message boundary.
    ///
    /// # Errors
    ///
    /// Returns an error if Metal initialization, model loading, or warmup fails.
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
    cache: MetalModelCache,
    tokens: usize,
    created_at: Instant,
    /// Full token sequence that produced `cache` (base tokens for continuations).
    /// Retained so continuation generations can write the complete sequence back
    /// into the automatic prefix cache.
    token_ids: Vec<u32>,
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

    #[allow(dead_code)]
    fn insert(&mut self, id: StateId, cache: MetalModelCache, tokens: usize) {
        self.insert_with_tokens(id, cache, tokens, Vec::new());
    }

    fn insert_with_tokens(
        &mut self,
        id: StateId,
        cache: MetalModelCache,
        tokens: usize,
        token_ids: Vec<u32>,
    ) {
        self.lru.retain(|k| k != &id);
        if let Some(prev) = self.entries.remove(&id) {
            self.total_tokens = self.total_tokens.saturating_sub(prev.tokens);
        }
        while self.entries.len() >= self.max_entries
            || (self.total_tokens.saturating_add(tokens) > MAX_STATE_POOL_TOKENS
                && !self.entries.is_empty())
        {
            if let Some(oldest) = self.lru.pop_front() {
                if let Some(removed) = self.entries.remove(&oldest) {
                    self.total_tokens = self.total_tokens.saturating_sub(removed.tokens);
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
                token_ids,
            },
        );
        self.lru.push_back(id);
    }

    fn fork_one(
        &mut self,
        model: &MetalQwen4Model,
        id: &StateId,
    ) -> std::result::Result<Option<(MetalModelCache, usize, Vec<u32>)>, String> {
        let Some(entry) = self.entries.get(id) else {
            return Ok(None);
        };
        let forked = model.clone_cache(&entry.cache).map_err(|e| e.to_string())?;
        let tokens = entry.tokens;
        let token_ids = entry.token_ids.clone();
        self.lru.retain(|k| k != id);
        self.lru.push_back(id.clone());
        Ok(Some((forked, tokens, token_ids)))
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
    cache: MetalModelCache,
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
    /// `MIN_AUTO_PREFIX_HIT` tokens) and promotes the matched entry to MRU position.
    fn match_longest(
        &mut self,
        model: &MetalQwen4Model,
        prompt_ids: &[u32],
    ) -> std::result::Result<Option<(MetalModelCache, usize)>, String> {
        if self.max_entries == 0 || prompt_ids.len() <= MIN_AUTO_PREFIX_HIT {
            return Ok(None);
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
        let Some((best_idx, best_len)) = best else {
            return Ok(None);
        };
        let Some(entry) = self.entries.remove(best_idx) else {
            return Ok(None);
        };
        let forked = model.clone_cache(&entry.cache).map_err(|e| e.to_string())?;
        self.entries.push_back(entry);
        Ok(Some((forked, best_len)))
    }

    /// Proactively evicts oldest automatic prefix-cache entries BEFORE a large incoming prefill.
    fn make_room_for(&mut self, incoming_tokens: usize) {
        if self.max_entries == 0 || incoming_tokens < 16_384 {
            return;
        }
        while !self.entries.is_empty()
            && self.total_tokens.saturating_add(incoming_tokens) > MAX_PREFIX_CACHE_TOKENS
        {
            if let Some(old) = self.entries.pop_front() {
                self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
            }
        }
    }

    fn insert(&mut self, token_ids: Vec<u32>, cache: MetalModelCache) {
        let new_len = token_ids.len();
        if self.max_entries == 0 || new_len < MIN_AUTO_PREFIX_HIT {
            return;
        }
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
            }
        }
        if new_len <= MAX_PREFIX_CACHE_TOKENS {
            self.total_tokens = self.total_tokens.saturating_add(new_len);
            self.entries.push_back(PrefixEntry { token_ids, cache });
        }
    }
}

/// RAII guard marking the `qwen4-metal` actor thread dead on exit or panic.
struct LivenessGuard(Arc<AtomicBool>);

impl Drop for LivenessGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Owned stateful `llguidance` driver implementing [`MetalGrammarDriver`] with optional delayed
/// activation after `</think>`.
struct OwnedGrammarDriver {
    matcher: GuidanceMatcher,
    activate_after: Option<u32>,
    active: bool,
}

impl OwnedGrammarDriver {
    fn new(matcher: GuidanceMatcher, activate_after: Option<u32>) -> Self {
        Self {
            matcher,
            activate_after,
            active: activate_after.is_none(),
        }
    }
}

impl MetalGrammarDriver for OwnedGrammarDriver {
    fn next_mask(&mut self) -> std::result::Result<MetalMaskAction, String> {
        if !self.active {
            return Ok(MetalMaskAction::Unconstrained);
        }
        match self
            .matcher
            .compute_mask_words()
            .map_err(|e| e.to_string())?
        {
            Some(words) => Ok(MetalMaskAction::Bitmask(words)),
            None => Ok(MetalMaskAction::Stop),
        }
    }

    fn commit_token(&mut self, tok: u32) -> std::result::Result<(), String> {
        if !self.active {
            if Some(tok) == self.activate_after {
                self.active = true;
            }
            return Ok(());
        }
        self.matcher.commit_token(tok).map_err(|e| e.to_string())
    }
}

fn update_gpu_metrics(model: &MetalQwen4Model, metrics: &ServerMetrics, peak_bytes: &mut usize) {
    let active = model.current_allocated_bytes();
    if active > *peak_bytes {
        *peak_bytes = active;
    }
    metrics.set_gpu_memory(active, *peak_bytes);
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

    let load_start = Instant::now();
    let load_opts = qwen4_rs_model_metal::ModelLoadOptions {
        dense_bits: cfg.dense_bits,
        vocab_filter: cfg.vocab_filter,
        lm_head_bits: cfg.lm_head_bits,
        ple_bits: cfg.ple_bits,
        ple_resident: cfg.ple_resident,
        tokenizer_path: cfg.tokenizer_path.clone(),
        include_mtp: cfg.mtp_enabled,
    };
    let model = match MetalQwen4Model::from_dir_with_load_options(&cfg.model_dir, &load_opts) {
        Ok(m) => m,
        Err(e) => {
            let _ = ready_tx.send(Err(anyhow::Error::from(e)));
            return;
        }
    };
    let load_secs = load_start.elapsed().as_secs_f64();

    let warmup_start = Instant::now();
    if let Err(e) = model.warmup() {
        let _ = ready_tx.send(Err(anyhow::Error::from(e)));
        return;
    }
    let warmup_secs = warmup_start.elapsed().as_secs_f64();

    tracing::info!(
        device = model.device_name(),
        load_secs = format_args!("{load_secs:.2}"),
        warmup_secs = format_args!("{warmup_secs:.2}"),
        dense_bits = %cfg.dense_bits,
        vocab_filter = %cfg.vocab_filter,
        active_vocab = model.active_vocab(),
        lm_head_bits = model.lm_head_bits(),
        ple_bits = %cfg.ple_bits,
        ple_resident = cfg.ple_resident,
        wired_mib = model.wired_bytes() / (1024 * 1024),
        metallib_kb = model.aot_metallib_bytes() / 1024,
        has_mtp = model.has_mtp(),
        mtp_enabled = cfg.mtp_enabled,
        mtp_draft_depth = cfg.mtp_draft_depth,
        "qwen4-metal actor loaded and warmed up Zero-MLX Native Metal 4 model"
    );

    let mut peak_gpu_bytes = model.current_allocated_bytes();
    update_gpu_metrics(&model, &metrics, &mut peak_gpu_bytes);

    let eos_ids = model.config().all_eos_token_ids();
    let info = EngineInfo {
        chip_brand: model.device_name().to_owned(),
        nax_verified: true,
        mtp_available: model.has_mtp(),
        mtp_draft_depth: cfg.mtp_draft_depth,
        num_layers: model.config().text_config.num_hidden_layers,
        vocab_size: i32::try_from(model.config().text_config.vocab_size).unwrap_or(248_320),
    };
    if ready_tx.send(Ok(info)).is_err() {
        return;
    }

    let mut state_pool = StatePool::new(cfg.max_states);
    let mut prefix_cache = PrefixCache::new(cfg.max_prefix_cache);
    // Restore persisted snapshots (if configured) so prefilled headers survive restarts.
    if cfg.snapshot_persist {
        if let Some(dir) = &cfg.snapshot_cache_dir {
            restore_persisted_snapshots(&model, &cfg, dir, &mut state_pool, &mut prefix_cache);
            metrics.set_active_states(state_pool.len());
        }
    }
    let mut pending_gens: VecDeque<GenerateCommand> = VecDeque::new();

    while !shutdown.load(Ordering::Relaxed) {
        if pending_gens.is_empty() {
            let Ok(first) = rx.recv() else {
                break;
            };
            dispatch_or_enqueue(
                first,
                &model,
                &cfg,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut pending_gens,
            );
        }
        while let Ok(cmd) = rx.try_recv() {
            dispatch_or_enqueue(
                cmd,
                &model,
                &cfg,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut pending_gens,
            );
        }

        if let Some(req) = pending_gens.pop_front() {
            run_generate(
                &model,
                &cfg,
                &eos_ids,
                &message_end_tokens,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                req,
            );
        }
    }

    drop(pending_gens);
    drop(state_pool);
    drop(prefix_cache);
    drop(model);
    tracing::info!("qwen4-metal actor shut down cleanly");
}

fn dispatch_or_enqueue(
    cmd: ActorCommand,
    model: &MetalQwen4Model,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    pending_gens: &mut VecDeque<GenerateCommand>,
) {
    match cmd {
        ActorCommand::Generate(req) => {
            pending_gens.push_back(*req);
        }
        ActorCommand::Snapshot {
            requested_id,
            token_ids,
            share_to_prefix_cache,
            cancel,
            reply,
        } => {
            let start = Instant::now();
            let res = (|| {
                let init_ctx = u32::try_from(token_ids.len() + 64)
                    .unwrap_or(4096)
                    .next_power_of_two()
                    .clamp(2048, 131_072);
                let mut cache = model.new_cache(init_ctx).map_err(|e| e.to_string())?;
                let completed = model
                    .prefill_only(&token_ids, &mut cache, &cancel)
                    .map_err(|e| e.to_string())?;
                if !completed {
                    return Err("snapshot cancelled".to_owned());
                }
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
                let id = requested_id.unwrap_or_else(StateId::generate);
                let tokens = usize::try_from(cache.processed_tokens).unwrap_or(token_ids.len());
                // Bridge (opt-out): also seed the automatic prefix cache so plain
                // (non-`state_id`) requests with the same header hit this prefill
                // immediately. Skipped when `share_to_prefix_cache` is false.
                if share_to_prefix_cache {
                    if let Ok(cloned) = model.clone_cache(&cache) {
                        prefix_cache.insert(token_ids.clone(), cloned);
                    }
                }
                // Persist to disk when configured so the snapshot survives restarts.
                if cfg.snapshot_persist {
                    if let Some(dir) = &cfg.snapshot_cache_dir {
                        let path = dir.join(format!("{}.qwc", id.as_str()));
                        let fingerprint = snapshot_fingerprint(&cfg.model_dir);
                        if let Err(e) = cache.save_to_disk(
                            model.ctx(),
                            model.pipes(),
                            &model.config().text_config,
                            &path,
                            &fingerprint,
                            &token_ids,
                        ) {
                            tracing::warn!(error = %e, state_id = %id, "snapshot persist failed");
                        }
                    }
                }
                state_pool.insert_with_tokens(id.clone(), cache, tokens, token_ids);
                metrics.set_active_states(state_pool.len());
                Ok(SnapshotResult {
                    state_id: id,
                    tokens,
                    prefill_ms: start.elapsed().as_secs_f64() * 1e3,
                })
            })();
            let _ = reply.send(res);
        }
        ActorCommand::Fork {
            source_id,
            count,
            reply,
        } => {
            let start = Instant::now();
            let res = match state_pool.fork_one(model, &source_id) {
                Ok(Some((base_cache, tokens, base_token_ids))) => {
                    let mut forked_ids = Vec::with_capacity(count);
                    let mut err_msg: Option<String> = None;
                    let mut base_opt = Some(base_cache);
                    for i in 0..count {
                        let c = if i + 1 == count {
                            let Some(c) = base_opt.take() else {
                                break;
                            };
                            c
                        } else if let Some(ref b) = base_opt {
                            match model.clone_cache(b) {
                                Ok(cl) => cl,
                                Err(e) => {
                                    err_msg = Some(e.to_string());
                                    break;
                                }
                            }
                        } else {
                            break;
                        };
                        let new_id = StateId::generate();
                        state_pool.insert_with_tokens(new_id.clone(), c, tokens, base_token_ids.clone());
                        forked_ids.push(new_id);
                    }
                    if let Some(msg) = err_msg {
                        Err(msg)
                    } else {
                        metrics.record_state_fork(count);
                        metrics.set_active_states(state_pool.len());
                        update_gpu_metrics(model, metrics, peak_gpu_bytes);
                        Ok(ForkResult {
                            source_state_id: source_id,
                            forked_state_ids: forked_ids,
                            tokens,
                            fork_ms: start.elapsed().as_secs_f64() * 1e3,
                        })
                    }
                }
                Ok(None) => Err(format!("state `{source_id}` not found")),
                Err(e) => Err(e),
            };
            let _ = reply.send(res);
        }
        ActorCommand::ListStates { reply } => {
            let _ = reply.send(state_pool.list());
        }
        ActorCommand::DeleteState { state_id, reply } => {
            let removed = state_pool.remove(&state_id);
            metrics.set_active_states(state_pool.len());
            if removed {
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
            }
            let _ = reply.send(removed);
        }
    }
}

fn resolve_initial_cache(
    model: &MetalQwen4Model,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    req: &GenerateCommand,
) -> Option<(MetalModelCache, usize, usize)> {
    if let Some(ref base_id) = req.base_state_id {
        match state_pool.fork_one(model, base_id) {
            Ok(Some((forked, base_tokens, _))) => {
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
            Ok(None) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::not_found(format!(
                    "state `{base_id}` not found"
                ))));
                None
            }
            Err(e) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::internal(e)));
                None
            }
        }
    } else {
        match prefix_cache.match_longest(model, &req.prompt_ids) {
            Ok(Some((forked, hit_len))) => Some((forked, hit_len, hit_len)),
            Ok(None) => {
                prefix_cache.make_room_for(req.prompt_ids.len());
                let init_ctx =
                    u32::try_from(req.prompt_ids.len() + req.params.max_tokens.min(512) + 64)
                        .unwrap_or(4096)
                        .next_power_of_two()
                        .clamp(512, 131_072);
                match model.new_cache(init_ctx) {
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
            Err(e) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::internal(e)));
                None
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_generation(
    model: &MetalQwen4Model,
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    req: GenerateCommand,
    mut cache: MetalModelCache,
    stats: StreamGenerationStats,
) {
    metrics.record_generation(&stats);
    update_gpu_metrics(model, metrics, peak_gpu_bytes);

    let cached_len = usize::try_from(cache.processed_tokens).unwrap_or(0);
    // For continuations, the full sequence is base tokens + incremental prompt +
    // generated ids; base token ids are recovered from the state pool entry.
    let base_token_ids: Vec<u32> = req
        .base_state_id
        .as_ref()
        .and_then(|id| state_pool.entries.get(id))
        .map_or_else(Vec::new, |e| e.token_ids.clone());
    let exact_prefix_len = base_token_ids
        .len()
        .saturating_add(req.prompt_ids.len())
        .saturating_add(stats.cached_generated_ids.len());
    let should_prefix_cache = stats.finish_reason != FinishReason::Cancelled
        && cached_len >= MIN_AUTO_PREFIX_HIT
        && exact_prefix_len == cached_len;
    if should_prefix_cache {
        let mut full_ids = Vec::with_capacity(exact_prefix_len);
        full_ids.extend_from_slice(&base_token_ids);
        full_ids.extend_from_slice(&req.prompt_ids);
        full_ids.extend_from_slice(&stats.cached_generated_ids);
        if req.save_state {
            if let Ok(cloned) = model.clone_cache(&cache) {
                prefix_cache.insert(full_ids, cloned);
            }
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
            let mut saved_token_ids = base_token_ids.clone();
            saved_token_ids.extend_from_slice(&req.prompt_ids);
            saved_token_ids.extend_from_slice(&tail_to_feed);
            state_pool.insert_with_tokens(id.clone(), cache, final_tokens, saved_token_ids);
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
fn run_generate(
    model: &MetalQwen4Model,
    cfg: &ServerConfig,
    eos_ids: &[u32],
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    mut req: GenerateCommand,
) {
    let Some((mut cache, cached_prefix_tokens, slice_start)) =
        resolve_initial_cache(model, cfg, metrics, state_pool, prefix_cache, &req)
    else {
        return;
    };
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

    let res = model.generate_server_stream(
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
                && let Ok(cloned) = model.clone_cache(cp_cache)
            {
                prefix_cache.insert(prefix_slice.to_vec(), cloned);
            }
        },
        grammar.as_mut(),
        |tok| tx.send(TokenEvent::Token(tok)).is_ok(),
    );

    match res {
        Ok(stats) => {
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                peak_gpu_bytes,
                state_pool,
                prefix_cache,
                req,
                cache,
                stats,
            );
        }
        Err(e) => {
            metrics.record_failure();
            let _ = req
                .tx
                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
        }
    }
}

/// Computes a stable fingerprint of the loaded model directory (config.json
/// size + a cheap FNV-1a hash of its bytes) used to validate persisted
/// snapshot caches across restarts. Returns `"unknown"` if the config cannot
/// be read (snapshots saved with that fingerprint will simply never match a
/// later readable fingerprint, which is the safe failure mode).
fn snapshot_fingerprint(model_dir: &std::path::Path) -> String {
    let path = model_dir.join("config.json");
    let Ok(bytes) = std::fs::read(&path) else {
        return "unknown".to_owned();
    };
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in &bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{}:{}", bytes.len(), hash)
}

/// Reloads every persisted snapshot in `dir` into the state pool and the
/// automatic prefix cache. Files whose fingerprint does not match the
/// currently loaded model, whose token sequence is empty, or which fail to
/// load are skipped (and logged); a bad snapshot never blocks startup.
fn restore_persisted_snapshots(
    model: &MetalQwen4Model,
    cfg: &ServerConfig,
    dir: &std::path::Path,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
) {
    let fingerprint = snapshot_fingerprint(&cfg.model_dir);
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            tracing::warn!(error = %e, dir = %dir.display(), "snapshot cache dir unreadable; skipping restore");
            return;
        }
    };
    let mut restored = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|x| x != "qwc") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(state_id) = StateId::parse(stem.to_owned()) else {
            continue;
        };
        let (meta, token_ids) = match MetalModelCache::read_snapshot_meta(&path) {
            Ok(Some(v)) => v,
            Ok(None) => continue,
            Err(e) => {
                tracing::warn!(error = %e, path = %path.display(), "snapshot meta read failed; skipping");
                continue;
            }
        };
        if meta.fingerprint != fingerprint {
            tracing::warn!(
                path = %path.display(),
                saved = %meta.fingerprint,
                current = %fingerprint,
                "snapshot fingerprint mismatch; skipping"
            );
            continue;
        }
        if token_ids.is_empty() {
            continue;
        }
        let target_max_ctx = u32::try_from(token_ids.len() + 64)
            .unwrap_or(4096)
            .next_power_of_two()
            .clamp(2048, 131_072);
        match MetalModelCache::load_from_disk(
            model.ctx(),
            model.pipes(),
            &model.config().text_config,
            model.primary_eos_id(),
            &path,
            target_max_ctx,
        ) {
            Ok(cache) => {
                let tokens = usize::try_from(cache.processed_tokens).unwrap_or(token_ids.len());
                if let Ok(cloned) = model.clone_cache(&cache) {
                    prefix_cache.insert(token_ids.clone(), cloned);
                }
                state_pool.insert_with_tokens(state_id, cache, tokens, token_ids);
                restored += 1;
            }
            Err(e) => {
                tracing::warn!(error = %e, path = %path.display(), "snapshot load failed; skipping");
            }
        }
    }
    if restored > 0 {
        tracing::info!(restored, dir = %dir.display(), "restored persisted snapshots");
    }
}
