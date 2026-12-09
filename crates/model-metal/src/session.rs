//! Stepwise cooperative streaming generation session (`MetalStreamSession`) enabling
//! multi-agent round-robin scheduling without head-of-line blocking, exact MTP prefix-cache
//! alignment on exit, and zero-overhead degenerate repetition loop breaking.

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use qwen4_rs_core::{FinishReason, SamplingParams};
use qwen4_rs_metal_runtime::{
    MetalBuffer, StorageMode, encode_copy_bf16_slice, encode_mtp_pack_token,
    encode_target_prob_of_token_mapped,
};

use crate::{
    cache::{MetalLayerCache, MetalModelCache, MetalScratch, MetalVerifyTrace},
    error::{MetalModelError, Result},
    model::MetalQwen4Model,
    mtp::{
        DegenerateLoopDetector, MetalGrammarDriver, MetalMaskAction, MetalSamplingConfig,
        PromptLookupDrafter, StreamGenerationStats,
    },
};

/// Result of advancing a [`MetalStreamSession`] by one cooperative quantum (one prefill chunk or
/// up to `max_decode_cycles` decode steps).
#[derive(Debug)]
pub enum StreamStepOutcome {
    /// Session still has remaining prefill chunks or decode tokens to produce.
    Continue,
    /// Session terminated cleanly (EOS, `max_tokens`, stop/cancel, grammar stop, or loop breaker).
    Finished(StreamGenerationStats),
}

struct PrefillState {
    prompt_i32: Vec<i32>,
    chunk_bounds: Vec<(usize, usize, bool)>,
    next_chunk_idx: usize,
    prefill_scratch: MetalScratch,
    ids_buf: MetalBuffer,
    prefill_h_buf: Option<MetalBuffer>,
    prev_chunk_last_h: Option<MetalBuffer>,
    had_prev_chunk_h: bool,
    grammar_stopped_at_zero: bool,
    prefill_start: Instant,
}

struct SingleDecodeState {
    decode_scratch: MetalScratch,
    in_buf: MetalBuffer,
    last_tok: u32,
    decode_start: Instant,
}

struct MtpDecodeState {
    verify_scratch: MetalScratch,
    verify_trace: MetalVerifyTrace,
    verify_ids_buf: MetalBuffer,
    pending_toks_buf: MetalBuffer,
    rollback_ids_buf: MetalBuffer,
    draft_tok_bufs: Vec<MetalBuffer>,
    draft_prob_bufs: Vec<MetalBuffer>,
    target_draft_probs_buf: MetalBuffer,
    mtp_chain_h: [MetalBuffer; 2],
    saved_verify_h: MetalBuffer,
    pending_sync_toks: Vec<i32>,
    last_committed_tok: u32,
    lookup: Option<PromptLookupDrafter>,
    total_drafted: usize,
    total_accepted: usize,
    verify_cycles: usize,
    mtp_synced_offset: u32,
    last_saved_h_row: u32,
    /// Number of accepted draft tokens committed to the main KV cache in the most recent verify
    /// cycle that have not yet been fed into `cache.mtp_layer`. Synced cleanly on session exit so
    /// prefix-cache reuse never sees a shifted MTP KV offset.
    last_cycle_unsynced_drafts: u32,
    prev_qsa_offsets: Vec<u32>,
    pending_rollback: Option<u32>,
    verify_ids_arr: [i32; 8],
    target_ids_arr: [u32; 8],
    p_targets_arr: [f32; 8],
    decode_start: Instant,
}

enum StreamPhase {
    Prefill(Box<PrefillState>),
    DecodeSingle(Box<SingleDecodeState>),
    DecodeMtp(Box<MtpDecodeState>),
    Finished,
}

/// Resumable, cooperatively preemptible streaming generation session over a caller-owned
/// [`MetalModelCache`].
///
/// Advancing one quantum at a time (`step`) lets the single-thread Metal actor interleave
/// prefill chunks and short decode quanta across multiple concurrent agents so a long or runaway
/// request can never starve other agents.
pub struct MetalStreamSession {
    eos_ids: Vec<u32>,
    new_prompt_ids: Vec<u32>,
    cached_prefix_tokens: usize,
    total_prompt: usize,
    max_new_tokens: usize,
    sampling: MetalSamplingConfig,
    use_mtp: bool,
    k_depth: usize,
    m_verify: u32,
    tok_out_buf: MetalBuffer,
    prob_out_buf: MetalBuffer,
    freq_map: HashMap<u32, u32>,
    rng_counter: u64,
    generated_ids: Vec<u32>,
    cached_generated_ids: Vec<u32>,
    ttft_secs: f64,
    loop_detector: DegenerateLoopDetector,
    phase: StreamPhase,
}

impl std::fmt::Debug for MetalStreamSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let phase_name = match &self.phase {
            StreamPhase::Prefill(_) => "Prefill",
            StreamPhase::DecodeSingle(_) => "DecodeSingle",
            StreamPhase::DecodeMtp(_) => "DecodeMtp",
            StreamPhase::Finished => "Finished",
        };
        f.debug_struct("MetalStreamSession")
            .field("phase", &phase_name)
            .field("total_prompt", &self.total_prompt)
            .field("generated", &self.generated_ids.len())
            .field("use_mtp", &self.use_mtp)
            .finish()
    }
}

impl MetalStreamSession {
    /// Initializes a new stepwise streaming session over `cache`, allocating only prefill scratch
    /// up front (released immediately upon transitioning to decode).
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or Metal allocation errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start(
        model: &MetalQwen4Model,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut MetalModelCache,
        params: &SamplingParams,
        eos_ids: &[u32],
        mtp_enabled: bool,
        mtp_draft_depth: usize,
        has_grammar: bool,
        checkpoints: &[usize],
    ) -> Result<Self> {
        if new_prompt_ids.is_empty() {
            return Err(MetalModelError::InvalidInput(
                "new_prompt_ids must be non-empty".to_owned(),
            ));
        }

        let tc = &model.config.text_config;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            MetalModelError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let total_prompt = cached_prefix_tokens.saturating_add(new_prompt_ids.len());
        let max_new_tokens = params.max_tokens;
        let sampling = MetalSamplingConfig::from_sampling_params(params);

        let needed_ctx = u32::try_from(
            total_prompt
                .saturating_add(max_new_tokens.min(512))
                .saturating_add(64),
        )
        .unwrap_or(131_072);
        cache.ensure_capacity(&model.ctx, &model.pipes, tc, needed_ctx)?;

        let mtp_offset_aligned = match cache.mtp_layer.as_ref() {
            Some(MetalLayerCache::Qsa { offset, .. }) => {
                *offset == cache.processed_tokens.saturating_sub(1)
            }
            _ => false,
        };
        let mtp_cache_ready =
            cache.processed_tokens == 0 || (mtp_offset_aligned && cache.last_h.is_some());
        let use_mtp = mtp_enabled
            && model.mtp.is_some()
            && mtp_draft_depth > 0
            && !has_grammar
            && !sampling.has_penalties()
            && mtp_cache_ready;
        let k_depth = mtp_draft_depth.clamp(1, 4);
        let m_verify = u32::try_from(k_depth + 1).unwrap_or(3);
        let keep_mtp_synced =
            model.mtp.is_some() && (use_mtp || (!checkpoints.is_empty() && mtp_cache_ready));

        if keep_mtp_synced && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(MetalModelCache::new_qsa_layer(
                &model.ctx,
                tc,
                cache.max_ctx,
            )?);
        } else if !keep_mtp_synced && !mtp_cache_ready {
            // Drop any stale unaligned MTP layer rather than propagating drift.
            cache.mtp_layer = None;
            cache.last_h = None;
        }

        let mut freq_map: HashMap<u32, u32> = HashMap::new();
        if sampling.has_penalties() {
            for &id in new_prompt_ids {
                let entry = freq_map.entry(id).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        let rng_counter: u64 = sampling
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);

        const PREFILL_CHUNK: usize = 512;
        let mut chunk_bounds: Vec<(usize, usize, bool)> = Vec::new();
        let mut sorted_cps: Vec<usize> = checkpoints
            .iter()
            .copied()
            .filter(|&cp| cp > cached_prefix_tokens && cp < total_prompt)
            .collect();
        sorted_cps.sort_unstable();
        sorted_cps.dedup();
        let mut rel_pos = 0_usize;
        for abs_cp in sorted_cps {
            let rel_cp = abs_cp.saturating_sub(cached_prefix_tokens);
            while rel_pos < rel_cp {
                let end = rel_pos.saturating_add(PREFILL_CHUNK).min(rel_cp);
                chunk_bounds.push((rel_pos, end, end == rel_cp));
                rel_pos = end;
            }
        }
        while rel_pos < new_prompt_ids.len() {
            let end = rel_pos
                .saturating_add(PREFILL_CHUNK)
                .min(new_prompt_ids.len());
            chunk_bounds.push((rel_pos, end, false));
            rel_pos = end;
        }

        let prompt_i32: Vec<i32> = new_prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let prefill_max_s = u32::try_from(
            chunk_bounds
                .iter()
                .map(|(a, b, _)| b.saturating_sub(*a))
                .max()
                .unwrap_or(1),
        )
        .unwrap_or(1);
        let prefill_scratch = model.new_scratch_for_ctx(prefill_max_s, cache.max_ctx)?;
        let ids_buf = model.ctx.alloc_buffer(
            (prefill_max_s as usize).saturating_mul(4),
            StorageMode::Shared,
        )?;
        let tok_out_buf = model.ctx.alloc_buffer(
            4_usize.saturating_mul((m_verify as usize).max(2)),
            StorageMode::Shared,
        )?;
        let prob_out_buf = model.ctx.alloc_buffer(
            4_usize.saturating_mul((m_verify as usize).max(2)),
            StorageMode::Shared,
        )?;

        let prefill_h_buf = if keep_mtp_synced {
            let h_bytes = (prefill_max_s as usize)
                .checked_mul(hc_d as usize)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| {
                    MetalModelError::InvalidConfig("prefill_h_buf size overflow".to_owned())
                })?;
            Some(
                model
                    .ctx
                    .alloc_buffer(h_bytes, StorageMode::PrivateUntracked)?,
            )
        } else {
            None
        };
        let prev_chunk_last_h = if keep_mtp_synced {
            let last_h_bytes = (hc_d as usize).checked_mul(2).ok_or_else(|| {
                MetalModelError::InvalidConfig("prev_chunk_last_h size overflow".to_owned())
            })?;
            Some(
                cache.last_h.take().unwrap_or(
                    model
                        .ctx
                        .alloc_buffer(last_h_bytes, StorageMode::PrivateUntracked)?,
                ),
            )
        } else {
            None
        };
        let had_prev_chunk_h = cache.processed_tokens > 0;

        Ok(Self {
            eos_ids: eos_ids.to_vec(),
            new_prompt_ids: new_prompt_ids.to_vec(),
            cached_prefix_tokens,
            total_prompt,
            max_new_tokens,
            sampling,
            use_mtp,
            k_depth,
            m_verify,
            tok_out_buf,
            prob_out_buf,
            freq_map,
            rng_counter,
            generated_ids: Vec::with_capacity(max_new_tokens.min(4096)),
            cached_generated_ids: Vec::with_capacity(max_new_tokens.min(4096)),
            ttft_secs: 0.0,
            loop_detector: DegenerateLoopDetector::new(),
            phase: StreamPhase::Prefill(Box::new(PrefillState {
                prompt_i32,
                chunk_bounds,
                next_chunk_idx: 0,
                prefill_scratch,
                ids_buf,
                prefill_h_buf,
                prev_chunk_last_h,
                had_prev_chunk_h,
                grammar_stopped_at_zero: false,
                prefill_start: Instant::now(),
            })),
        })
    }

    fn next_seed(&mut self) -> u32 {
        self.rng_counter = self
            .rng_counter
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng_counter >> 32) as u32
    }

    fn make_stats(
        &mut self,
        decode_secs: f64,
        finish_reason: FinishReason,
        mtp_used: bool,
        mtp_total_drafts: usize,
        mtp_accepted_drafts: usize,
        mtp_verify_steps: usize,
    ) -> StreamGenerationStats {
        let generated_ids = std::mem::take(&mut self.generated_ids);
        let cached_generated_ids = std::mem::take(&mut self.cached_generated_ids);
        StreamGenerationStats {
            prompt_tokens: self.total_prompt,
            cached_prefix_tokens: self.cached_prefix_tokens,
            generated_tokens: generated_ids.len(),
            generated_ids,
            cached_generated_ids,
            ttft_secs: self.ttft_secs,
            decode_secs,
            finish_reason,
            mtp_used,
            mtp_total_drafts,
            mtp_accepted_drafts,
            mtp_verify_steps,
        }
    }

    /// Advances the session by one cooperative quantum:
    /// - During `Prefill`: runs **one** chunk (`<= 512` tokens) and yields so other active agents
    ///   never stall behind a long prefill.
    /// - During `Decode`: runs up to `max_decode_cycles` steps (tokens in single-token mode, or
    ///   verify cycles in Lightning MTP mode) before yielding.
    ///
    /// # Errors
    ///
    /// Propagates Metal runtime, invalid-input, or grammar driver errors.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step<G, F, C>(
        &mut self,
        model: &MetalQwen4Model,
        cache: &mut MetalModelCache,
        cancel: &AtomicBool,
        max_decode_cycles: usize,
        mut grammar: Option<&mut G>,
        mut on_checkpoint: C,
        mut on_token: F,
    ) -> Result<StreamStepOutcome>
    where
        G: MetalGrammarDriver,
        F: FnMut(u32) -> bool,
        C: FnMut(&MetalModelCache, usize),
    {
        let budget = max_decode_cycles.max(1);
        let phase = std::mem::replace(&mut self.phase, StreamPhase::Finished);
        match phase {
            StreamPhase::Prefill(mut st) => {
                let tc = &model.config.text_config;
                let hc_d = tc.hc_count * tc.hidden_size;
                if cancel.load(Ordering::Relaxed) {
                    cache.last_h = st.prev_chunk_last_h.take();
                    self.ttft_secs = st.prefill_start.elapsed().as_secs_f64();
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        0.0,
                        FinishReason::Cancelled,
                        false,
                        0,
                        0,
                        0,
                    )));
                }

                let ci = st.next_chunk_idx;
                let n_chunks = st.chunk_bounds.len();
                let (start, end, is_cp) = st.chunk_bounds[ci];
                let is_last_chunk = ci + 1 == n_chunks;
                let chunk = &st.prompt_i32[start..end];
                let cs = u32::try_from(chunk.len()).unwrap_or(1);
                st.ids_buf.write_slice(chunk)?;

                let gmask_buf = if is_last_chunk {
                    if let Some(drv) = grammar.as_deref_mut() {
                        match drv.next_mask().map_err(MetalModelError::InvalidInput)? {
                            MetalMaskAction::Unconstrained => None,
                            MetalMaskAction::Bitmask(words) => {
                                let mw = u32::try_from(words.len()).unwrap_or(0);
                                Some((model.ctx.buffer_from_slice(&words)?, mw))
                            }
                            MetalMaskAction::Stop => {
                                st.grammar_stopped_at_zero = true;
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let pen_bufs = if is_last_chunk && self.sampling.has_penalties() {
                    model.build_penalty_bufs(&self.freq_map)?
                } else {
                    None
                };

                let step_seed = self.next_seed();
                let mut batch = model.ctx.begin_concurrent_batch(true)?;
                model.encode_forward_impl(
                    &mut batch,
                    st.ids_buf.view(),
                    cs,
                    cache,
                    &st.prefill_scratch,
                    None,
                    st.prefill_h_buf.as_ref().map(MetalBuffer::view),
                    self.tok_out_buf.view(),
                    Some(self.prob_out_buf.view()),
                    if is_last_chunk {
                        self.sampling
                    } else {
                        MetalSamplingConfig::default()
                    },
                    step_seed,
                    pen_bufs
                        .as_ref()
                        .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                    gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                    true,
                    is_last_chunk,
                )?;

                if let (Some(mtp), Some(mtp_c), Some(ph), Some(prev_h)) = (
                    model.mtp.as_ref(),
                    cache.mtp_layer.as_mut(),
                    st.prefill_h_buf.as_ref(),
                    st.prev_chunk_last_h.as_ref(),
                ) {
                    if st.had_prev_chunk_h {
                        let first_id_v = st.ids_buf.slice(0, 4)?;
                        mtp.encode_step(
                            &mut batch,
                            &model.pipes,
                            tc,
                            &model.embed,
                            prev_h.view(),
                            first_id_v,
                            1,
                            mtp_c,
                            &st.prefill_scratch,
                            None,
                            None,
                        )?;
                    }
                    if cs > 1 {
                        let h_prefix = ph.slice(0, ((cs - 1) as usize) * (hc_d as usize) * 2)?;
                        let ids_shift = st.ids_buf.slice(4, ((cs - 1) as usize) * 4)?;
                        mtp.encode_step(
                            &mut batch,
                            &model.pipes,
                            tc,
                            &model.embed,
                            h_prefix,
                            ids_shift,
                            cs - 1,
                            mtp_c,
                            &st.prefill_scratch,
                            None,
                            None,
                        )?;
                    }
                    encode_copy_bf16_slice(
                        &mut batch,
                        &model.pipes,
                        ph.view(),
                        prev_h.view(),
                        (cs - 1) * hc_d,
                        0,
                        hc_d,
                    )?;
                    st.had_prev_chunk_h = true;
                }
                batch.commit_and_wait()?;

                if is_cp {
                    cache.last_h = st.prev_chunk_last_h.take();
                    on_checkpoint(cache, self.cached_prefix_tokens + end);
                    st.prev_chunk_last_h = cache.last_h.take();
                }

                st.next_chunk_idx += 1;
                if !is_last_chunk {
                    self.phase = StreamPhase::Prefill(st);
                    return Ok(StreamStepOutcome::Continue);
                }

                // Prefill completed: sample token 0 and either finish or transition to decode.
                self.ttft_secs = st.prefill_start.elapsed().as_secs_f64();
                let prev_chunk_last_h = st.prev_chunk_last_h.take();
                let grammar_stopped_at_zero = st.grammar_stopped_at_zero;
                // Explicitly release the ~47 MiB prefill scratch arena before allocating decode
                // state.
                drop(st);

                if self.max_new_tokens == 0 || grammar_stopped_at_zero {
                    cache.last_h = prev_chunk_last_h;
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        0.0,
                        FinishReason::Stop,
                        false,
                        0,
                        0,
                        0,
                    )));
                }

                let first_tok = self.tok_out_buf.read_scalar::<u32>(0)?;
                if self.eos_ids.contains(&first_tok) {
                    cache.last_h = prev_chunk_last_h;
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        0.0,
                        FinishReason::Stop,
                        false,
                        0,
                        0,
                        0,
                    )));
                }

                if let Some(drv) = grammar.as_deref_mut() {
                    drv.commit_token(first_tok)
                        .map_err(MetalModelError::InvalidInput)?;
                }
                if self.sampling.has_penalties() {
                    *self.freq_map.entry(first_tok).or_insert(0) += 1;
                }
                self.generated_ids.push(first_tok);
                let _ = self.loop_detector.push(first_tok);

                if !on_token(first_tok) {
                    cache.last_h = prev_chunk_last_h;
                    let reason = if cancel.load(Ordering::Relaxed) {
                        FinishReason::Cancelled
                    } else {
                        FinishReason::Stop
                    };
                    return Ok(StreamStepOutcome::Finished(
                        self.make_stats(0.0, reason, false, 0, 0, 0),
                    ));
                }
                if self.max_new_tokens == 1 {
                    cache.last_h = prev_chunk_last_h;
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        0.0,
                        FinishReason::Length,
                        false,
                        0,
                        0,
                        0,
                    )));
                }

                if !self.use_mtp {
                    let decode_scratch = model.new_scratch_for_ctx(1, cache.max_ctx)?;
                    let in_buf = model.ctx.alloc_buffer(4, StorageMode::Shared)?;
                    cache.mtp_layer = None;
                    cache.last_h = None;
                    self.phase = StreamPhase::DecodeSingle(Box::new(SingleDecodeState {
                        decode_scratch,
                        in_buf,
                        last_tok: first_tok,
                        decode_start: Instant::now(),
                    }));
                    return Ok(StreamStepOutcome::Continue);
                }

                // Transition to Single-CommandBuffer Lightning MTP decode.
                let verify_scratch = model.new_scratch_for_ctx(self.m_verify, cache.max_ctx)?;
                let verify_trace = model.new_verify_trace(self.m_verify)?;
                let verify_ids_buf = model
                    .ctx
                    .alloc_buffer((self.m_verify as usize) * 4, StorageMode::Shared)?;
                let pending_toks_buf = model
                    .ctx
                    .alloc_buffer((self.m_verify as usize) * 4, StorageMode::Shared)?;
                let rollback_ids_buf = model
                    .ctx
                    .alloc_buffer((self.m_verify as usize) * 4, StorageMode::Shared)?;
                let draft_tok_bufs: Vec<MetalBuffer> = (0..self.k_depth)
                    .map(|_| model.ctx.alloc_buffer(4, StorageMode::Shared))
                    .collect::<qwen4_rs_metal_runtime::Result<Vec<_>>>()?;
                let draft_prob_bufs: Vec<MetalBuffer> = (0..self.k_depth)
                    .map(|_| model.ctx.alloc_buffer(4, StorageMode::Shared))
                    .collect::<qwen4_rs_metal_runtime::Result<Vec<_>>>()?;
                let target_draft_probs_buf = model
                    .ctx
                    .alloc_buffer(self.k_depth * 4, StorageMode::Shared)?;
                let mtp_chain_h = [
                    model
                        .ctx
                        .alloc_buffer((hc_d as usize) * 2, StorageMode::PrivateUntracked)?,
                    model
                        .ctx
                        .alloc_buffer((hc_d as usize) * 2, StorageMode::PrivateUntracked)?,
                ];
                let saved_verify_h = model.ctx.alloc_buffer(
                    (self.m_verify as usize) * (hc_d as usize) * 2,
                    StorageMode::PrivateUntracked,
                )?;
                if let Some(ref lh) = prev_chunk_last_h {
                    let mut b0 = model.ctx.begin_concurrent_batch(true)?;
                    encode_copy_bf16_slice(
                        &mut b0,
                        &model.pipes,
                        lh.view(),
                        saved_verify_h.view(),
                        0,
                        0,
                        hc_d,
                    )?;
                    b0.commit_and_wait()?;
                }
                let mut pending_sync_toks = Vec::with_capacity(self.m_verify as usize);
                pending_sync_toks.push(i32::try_from(first_tok).unwrap_or(0));
                let lookup = if self.sampling.is_greedy() {
                    let mut pl = PromptLookupDrafter::new(&self.new_prompt_ids);
                    pl.extend(&[first_tok]);
                    Some(pl)
                } else {
                    None
                };
                let mtp_synced_offset: u32 = match cache.mtp_layer.as_ref() {
                    Some(MetalLayerCache::Qsa { offset, .. }) => *offset,
                    _ => 0,
                };
                self.phase = StreamPhase::DecodeMtp(Box::new(MtpDecodeState {
                    verify_scratch,
                    verify_trace,
                    verify_ids_buf,
                    pending_toks_buf,
                    rollback_ids_buf,
                    draft_tok_bufs,
                    draft_prob_bufs,
                    target_draft_probs_buf,
                    mtp_chain_h,
                    saved_verify_h,
                    pending_sync_toks,
                    last_committed_tok: first_tok,
                    lookup,
                    total_drafted: 0,
                    total_accepted: 0,
                    verify_cycles: 0,
                    mtp_synced_offset,
                    last_saved_h_row: 0,
                    last_cycle_unsynced_drafts: 0,
                    prev_qsa_offsets: vec![0_u32; cache.layers.len()],
                    pending_rollback: None,
                    verify_ids_arr: [0_i32; 8],
                    target_ids_arr: [0_u32; 8],
                    p_targets_arr: [0.0_f32; 8],
                    decode_start: Instant::now(),
                }));
                Ok(StreamStepOutcome::Continue)
            }

            StreamPhase::DecodeSingle(mut st) => {
                let tc = &model.config.text_config;
                let idx_r = tc.indexer_compress_ratio.max(1);
                let mut finish_reason: Option<FinishReason> = None;
                let mut cycles = 0_usize;

                while self.generated_ids.len() < self.max_new_tokens && cycles < budget {
                    if cancel.load(Ordering::Relaxed) {
                        finish_reason = Some(FinishReason::Cancelled);
                        break;
                    }
                    if cache.processed_tokens + 4 > cache.max_ctx {
                        cache.ensure_capacity(
                            &model.ctx,
                            &model.pipes,
                            tc,
                            cache.processed_tokens + 64,
                        )?;
                        if cache.max_ctx / idx_r + 16 > st.decode_scratch.max_idx_blocks {
                            st.decode_scratch = model.new_scratch_for_ctx(1, cache.max_ctx)?;
                        }
                    }
                    let gmask_buf = if let Some(drv) = grammar.as_deref_mut() {
                        match drv.next_mask().map_err(MetalModelError::InvalidInput)? {
                            MetalMaskAction::Unconstrained => None,
                            MetalMaskAction::Bitmask(words) => {
                                let mw = u32::try_from(words.len()).unwrap_or(0);
                                Some((model.ctx.buffer_from_slice(&words)?, mw))
                            }
                            MetalMaskAction::Stop => {
                                finish_reason = Some(FinishReason::Stop);
                                break;
                            }
                        }
                    } else {
                        None
                    };
                    let pen_bufs = if self.sampling.has_penalties() {
                        model.build_penalty_bufs(&self.freq_map)?
                    } else {
                        None
                    };
                    let step_seed = self.next_seed();
                    st.in_buf
                        .write_slice(&[i32::try_from(st.last_tok).unwrap_or(0)])?;
                    let mut b = model.ctx.begin_unretained_batch()?;
                    model.encode_forward_core(
                        &mut b,
                        st.in_buf.view(),
                        1,
                        cache,
                        &st.decode_scratch,
                        None,
                        None,
                        self.tok_out_buf.view(),
                        None,
                        self.sampling,
                        step_seed,
                        pen_bufs
                            .as_ref()
                            .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                        gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                        true,
                    )?;
                    b.commit_and_wait()?;
                    self.cached_generated_ids.push(st.last_tok);
                    cycles += 1;

                    let tok = self.tok_out_buf.read_scalar::<u32>(0)?;
                    if self.eos_ids.contains(&tok) {
                        finish_reason = Some(FinishReason::Stop);
                        break;
                    }
                    if let Some(drv) = grammar.as_deref_mut() {
                        drv.commit_token(tok)
                            .map_err(MetalModelError::InvalidInput)?;
                    }
                    if self.sampling.has_penalties() {
                        *self.freq_map.entry(tok).or_insert(0) += 1;
                    }
                    self.generated_ids.push(tok);
                    st.last_tok = tok;
                    if !on_token(tok) {
                        finish_reason = Some(if cancel.load(Ordering::Relaxed) {
                            FinishReason::Cancelled
                        } else {
                            FinishReason::Stop
                        });
                        break;
                    }
                    if let Some(period) = self.loop_detector.push(tok) {
                        tracing::warn!(
                            period,
                            generated_tokens = self.generated_ids.len(),
                            "degenerate repetition loop detected; halting generation early"
                        );
                        finish_reason = Some(FinishReason::Stop);
                        break;
                    }
                }

                if finish_reason.is_none() && self.generated_ids.len() >= self.max_new_tokens {
                    finish_reason = Some(FinishReason::Length);
                }

                if let Some(reason) = finish_reason {
                    let decode_secs = st.decode_start.elapsed().as_secs_f64();
                    Ok(StreamStepOutcome::Finished(self.make_stats(
                        decode_secs,
                        reason,
                        false,
                        0,
                        0,
                        0,
                    )))
                } else {
                    self.phase = StreamPhase::DecodeSingle(st);
                    Ok(StreamStepOutcome::Continue)
                }
            }

            StreamPhase::DecodeMtp(mut st) => {
                let tc = &model.config.text_config;
                let hc_d = tc.hc_count * tc.hidden_size;
                let idx_r = tc.indexer_compress_ratio.max(1);
                let mtp = model.mtp.as_ref().ok_or_else(|| {
                    MetalModelError::InvalidInput(
                        "MTP requested without loaded MTP head".to_owned(),
                    )
                })?;

                let mut finish_reason: Option<FinishReason> = None;
                let mut cycles = 0_usize;

                while self.generated_ids.len() < self.max_new_tokens && cycles < budget {
                    if cancel.load(Ordering::Relaxed) {
                        finish_reason = Some(FinishReason::Cancelled);
                        break;
                    }
                    if cache.processed_tokens + self.m_verify + 8 > cache.max_ctx {
                        cache.ensure_capacity(
                            &model.ctx,
                            &model.pipes,
                            tc,
                            cache.processed_tokens + self.m_verify + 64,
                        )?;
                        if cache.max_ctx / idx_r + 16 > st.verify_scratch.max_idx_blocks {
                            st.verify_scratch =
                                model.new_scratch_for_ctx(self.m_verify, cache.max_ctx)?;
                        }
                    }
                    let rem = self.max_new_tokens - self.generated_ids.len();
                    let cur_k = self.k_depth.min(rem.saturating_sub(1));
                    if cur_k == 0 {
                        let step_seed = self.next_seed();
                        let sync_len = u32::try_from(st.pending_sync_toks.len()).unwrap_or(1);
                        st.pending_toks_buf.write_slice(&st.pending_sync_toks)?;
                        st.verify_ids_buf
                            .write_slice(&[i32::try_from(st.last_committed_tok).unwrap_or(0)])?;
                        let mut b = model.ctx.begin_unretained_batch()?;
                        if let Some(rb_len) = st.pending_rollback.take() {
                            model.encode_rollback_partial_verify(
                                &mut b,
                                cache,
                                &st.verify_trace,
                                st.rollback_ids_buf.view(),
                                rb_len,
                            )?;
                            b.barrier()?;
                        }
                        if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                            let h_slice = st
                                .saved_verify_h
                                .slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                            mtp.encode_step(
                                &mut b,
                                &model.pipes,
                                tc,
                                &model.embed,
                                h_slice,
                                st.pending_toks_buf.view(),
                                sync_len,
                                mtp_c,
                                &st.verify_scratch,
                                None,
                                None,
                            )?;
                            st.mtp_synced_offset += sync_len;
                        }
                        if let Some(MetalLayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut()
                        {
                            *offset = st.mtp_synced_offset;
                        }
                        b.barrier()?;
                        model.encode_forward_core(
                            &mut b,
                            st.verify_ids_buf.view(),
                            1,
                            cache,
                            &st.verify_scratch,
                            None,
                            Some(st.saved_verify_h.view()),
                            self.tok_out_buf.view(),
                            None,
                            self.sampling,
                            step_seed,
                            None,
                            None,
                            true,
                        )?;
                        b.commit_and_wait()?;
                        self.cached_generated_ids.push(st.last_committed_tok);
                        st.last_cycle_unsynced_drafts = 0;

                        let tok = self.tok_out_buf.read_scalar::<u32>(0)?;
                        let reason = if self.eos_ids.contains(&tok) {
                            FinishReason::Stop
                        } else {
                            self.generated_ids.push(tok);
                            if !on_token(tok) {
                                if cancel.load(Ordering::Relaxed) {
                                    FinishReason::Cancelled
                                } else {
                                    FinishReason::Stop
                                }
                            } else {
                                FinishReason::Length
                            }
                        };
                        st.last_saved_h_row = 0;
                        finish_reason = Some(reason);
                        break;
                    }

                    let cur_m = u32::try_from(cur_k + 1).unwrap_or(3);
                    let cur_m_usize = cur_m as usize;
                    for (dst, l) in st.prev_qsa_offsets.iter_mut().zip(cache.layers.iter()) {
                        *dst = match l {
                            MetalLayerCache::Qsa { offset, .. } => *offset,
                            MetalLayerCache::DeltaNet { .. } => 0,
                        };
                    }
                    let prev_processed = cache.processed_tokens;

                    let lookup_draft = st.lookup.as_ref().and_then(|pl| pl.try_draft(cur_k));
                    let sync_len = u32::try_from(st.pending_sync_toks.len()).unwrap_or(1);
                    st.pending_toks_buf.write_slice(&st.pending_sync_toks)?;
                    if let Some(ref pl_toks) = lookup_draft {
                        st.verify_ids_arr[0] = i32::try_from(st.last_committed_tok).unwrap_or(0);
                        for (j, &d_tok) in pl_toks.iter().enumerate() {
                            st.verify_ids_arr[j + 1] = i32::try_from(d_tok).unwrap_or(0);
                        }
                        st.verify_ids_buf
                            .write_slice(&st.verify_ids_arr[..cur_m_usize])?;
                    } else {
                        st.verify_ids_buf
                            .write_slice(&[i32::try_from(st.last_committed_tok).unwrap_or(0)])?;
                    }

                    let mut batch = model.ctx.begin_unretained_batch()?;
                    if let Some(rb_len) = st.pending_rollback.take() {
                        model.encode_rollback_partial_verify(
                            &mut batch,
                            cache,
                            &st.verify_trace,
                            st.rollback_ids_buf.view(),
                            rb_len,
                        )?;
                    }

                    if lookup_draft.is_some() {
                        if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                            let h_slice = st
                                .saved_verify_h
                                .slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                            mtp.encode_step(
                                &mut batch,
                                &model.pipes,
                                tc,
                                &model.embed,
                                h_slice,
                                st.pending_toks_buf.view(),
                                sync_len,
                                mtp_c,
                                &st.verify_scratch,
                                None,
                                None,
                            )?;
                            st.mtp_synced_offset += sync_len;
                        }
                    } else {
                        let mtp_c = cache.mtp_layer.as_mut().ok_or_else(|| {
                            MetalModelError::InvalidInput("missing MTP layer cache".to_owned())
                        })?;
                        let h_slice = st
                            .saved_verify_h
                            .slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                        let draft0_seed = self.next_seed();
                        mtp.encode_step(
                            &mut batch,
                            &model.pipes,
                            tc,
                            &model.embed,
                            h_slice,
                            st.pending_toks_buf.view(),
                            sync_len,
                            mtp_c,
                            &st.verify_scratch,
                            Some(st.mtp_chain_h[0].view()),
                            Some((
                                st.draft_tok_bufs[0].view(),
                                Some(st.draft_prob_bufs[0].view()),
                                self.sampling,
                                draft0_seed,
                            )),
                        )?;
                        st.mtp_synced_offset += sync_len;
                        encode_mtp_pack_token(
                            &mut batch,
                            &model.pipes,
                            st.draft_tok_bufs[0].view(),
                            st.verify_ids_buf.view(),
                            0,
                            1,
                        )?;
                        for j in 1..cur_k {
                            let prev_h_slot = (j - 1) & 1;
                            let next_h_slot = j & 1;
                            let dj_seed = self.next_seed();
                            mtp.encode_step(
                                &mut batch,
                                &model.pipes,
                                tc,
                                &model.embed,
                                st.mtp_chain_h[prev_h_slot].view(),
                                st.draft_tok_bufs[j - 1].view(),
                                1,
                                mtp_c,
                                &st.verify_scratch,
                                Some(st.mtp_chain_h[next_h_slot].view()),
                                Some((
                                    st.draft_tok_bufs[j].view(),
                                    Some(st.draft_prob_bufs[j].view()),
                                    self.sampling,
                                    dj_seed,
                                )),
                            )?;
                            encode_mtp_pack_token(
                                &mut batch,
                                &model.pipes,
                                st.draft_tok_bufs[j].view(),
                                st.verify_ids_buf.view(),
                                0,
                                u32::try_from(j + 1).unwrap_or(1),
                            )?;
                        }
                    }

                    if let Some(MetalLayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                        *offset = st.mtp_synced_offset;
                    }
                    batch.barrier()?;

                    let verify_seed = self.next_seed();
                    model.encode_forward_core(
                        &mut batch,
                        st.verify_ids_buf.view(),
                        cur_m,
                        cache,
                        &st.verify_scratch,
                        Some(&st.verify_trace),
                        Some(st.saved_verify_h.view()),
                        self.tok_out_buf.view(),
                        Some(self.prob_out_buf.view()),
                        self.sampling,
                        verify_seed,
                        None,
                        None,
                        false,
                    )?;

                    if !self.sampling.is_greedy() {
                        let logits_v = st.verify_scratch.arena.view(st.verify_scratch.logits)?;
                        let draft_slice_v = st.verify_ids_buf.slice(4, cur_k * 4)?;
                        encode_target_prob_of_token_mapped(
                            &mut batch,
                            &model.pipes,
                            logits_v,
                            draft_slice_v,
                            st.target_draft_probs_buf.view(),
                            model.vocab_o2c(),
                            self.sampling.to_gpu_params_full(
                                u32::try_from(cur_k).unwrap_or(2),
                                model.active_vocab(),
                                tc.vocab_size,
                                false,
                                verify_seed,
                            ),
                        )?;
                    }

                    batch.commit_and_wait()?;
                    cycles += 1;

                    st.verify_ids_buf
                        .read_into(&mut st.verify_ids_arr[..cur_m_usize])?;
                    self.tok_out_buf
                        .read_into(&mut st.target_ids_arr[..cur_m_usize])?;
                    let mut accepted = 0_usize;

                    if self.sampling.is_greedy() {
                        for j in 0..cur_k {
                            let drafted = u32::try_from(st.verify_ids_arr[j + 1]).unwrap_or(0);
                            if drafted == st.target_ids_arr[j] {
                                accepted += 1;
                            } else {
                                break;
                            }
                        }
                    } else {
                        st.target_draft_probs_buf
                            .read_into(&mut st.p_targets_arr[..cur_k])?;
                        for j in 0..cur_k {
                            let p_t = st.p_targets_arr[j];
                            let p_d = st.draft_prob_bufs[j].read_scalar::<f32>(0)?.max(1e-12);
                            let accept_prob = (p_t / p_d).min(1.0);
                            #[allow(clippy::cast_precision_loss)]
                            let u = (self.next_seed() >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32);
                            if u < accept_prob {
                                accepted += 1;
                            } else {
                                break;
                            }
                        }
                    }

                    st.total_drafted += cur_k;
                    st.total_accepted += accepted;
                    st.verify_cycles += 1;

                    let mut effective_accepted = accepted;
                    let mut hit_eos = false;
                    for j in 0..accepted {
                        let tok = u32::try_from(st.verify_ids_arr[j + 1]).unwrap_or(0);
                        if self.eos_ids.contains(&tok) {
                            effective_accepted = j;
                            hit_eos = true;
                            break;
                        }
                    }
                    let bonus_tok = st.target_ids_arr[effective_accepted];
                    if !hit_eos && self.eos_ids.contains(&bonus_tok) {
                        hit_eos = true;
                    }

                    let committed_len = u32::try_from(effective_accepted + 1).unwrap_or(1);
                    st.last_saved_h_row = committed_len.saturating_sub(1);
                    st.last_cycle_unsynced_drafts = u32::try_from(effective_accepted).unwrap_or(0);
                    if effective_accepted == cur_k {
                        MetalQwen4Model::swap_commit_verify_state(cache, &mut st.verify_trace);
                    } else {
                        MetalQwen4Model::apply_partial_qsa_rollback(
                            cache,
                            &st.prev_qsa_offsets,
                            prev_processed,
                            committed_len,
                        );
                        st.rollback_ids_buf
                            .write_slice(&st.verify_ids_arr[..cur_m_usize])?;
                        st.pending_rollback = Some(committed_len);
                    }

                    self.cached_generated_ids.push(st.last_committed_tok);
                    let mut newly_emitted = Vec::with_capacity(effective_accepted + 1);
                    for j in 0..effective_accepted {
                        let d_tok = u32::try_from(st.verify_ids_arr[j + 1]).unwrap_or(0);
                        self.cached_generated_ids.push(d_tok);
                        newly_emitted.push(d_tok);
                    }
                    if !hit_eos {
                        newly_emitted.push(bonus_tok);
                    }

                    st.pending_sync_toks.clear();
                    for &t in &newly_emitted {
                        st.pending_sync_toks.push(i32::try_from(t).unwrap_or(0));
                    }
                    if !newly_emitted.is_empty() {
                        st.last_committed_tok = *newly_emitted.last().unwrap_or(&bonus_tok);
                    }
                    if let Some(ref mut pl) = st.lookup {
                        pl.extend(&newly_emitted);
                    }

                    let mut stop_now = hit_eos;
                    for tok in newly_emitted {
                        self.generated_ids.push(tok);
                        if !on_token(tok) {
                            finish_reason = Some(if cancel.load(Ordering::Relaxed) {
                                FinishReason::Cancelled
                            } else {
                                FinishReason::Stop
                            });
                            stop_now = true;
                            break;
                        }
                        if let Some(period) = self.loop_detector.push(tok) {
                            tracing::warn!(
                                period,
                                generated_tokens = self.generated_ids.len(),
                                "degenerate repetition loop detected in MTP decode; halting early"
                            );
                            finish_reason = Some(FinishReason::Stop);
                            stop_now = true;
                            break;
                        }
                        if self.generated_ids.len() >= self.max_new_tokens {
                            finish_reason = Some(FinishReason::Length);
                            stop_now = true;
                            break;
                        }
                    }
                    if hit_eos && finish_reason.is_none() {
                        finish_reason = Some(FinishReason::Stop);
                    }
                    if stop_now {
                        break;
                    }
                }

                if finish_reason.is_none() && self.generated_ids.len() >= self.max_new_tokens {
                    finish_reason = Some(FinishReason::Length);
                }

                if let Some(reason) = finish_reason {
                    self.finalize_mtp_state(model, cache, &mut st)?;
                    let decode_secs = st.decode_start.elapsed().as_secs_f64();
                    Ok(StreamStepOutcome::Finished(self.make_stats(
                        decode_secs,
                        reason,
                        true,
                        st.total_drafted,
                        st.total_accepted,
                        st.verify_cycles,
                    )))
                } else {
                    self.phase = StreamPhase::DecodeMtp(st);
                    Ok(StreamStepOutcome::Continue)
                }
            }

            StreamPhase::Finished => Ok(StreamStepOutcome::Finished(self.make_stats(
                0.0,
                FinishReason::Stop,
                false,
                0,
                0,
                0,
            ))),
        }
    }

    /// Flushes any deferred DeltaNet/PLE rollback, synchronizes remaining accepted draft tokens
    /// into `cache.mtp_layer` so `mtp_layer.offset == cache.processed_tokens - 1`, and saves the
    /// final `last_h` row so subsequent prefix-cache hits reuse MTP with zero KV drift.
    fn finalize_mtp_state(
        &self,
        model: &MetalQwen4Model,
        cache: &mut MetalModelCache,
        st: &mut MtpDecodeState,
    ) -> Result<()> {
        let tc = &model.config.text_config;
        let hc_d = tc.hc_count * tc.hidden_size;
        let final_h = model
            .ctx
            .alloc_buffer((hc_d as usize) * 2, StorageMode::PrivateUntracked)?;
        let mut b_end = model.ctx.begin_unretained_batch()?;
        if let Some(rb_len) = st.pending_rollback.take() {
            model.encode_rollback_partial_verify(
                &mut b_end,
                cache,
                &st.verify_trace,
                st.rollback_ids_buf.view(),
                rb_len,
            )?;
        }
        if st.last_cycle_unsynced_drafts > 0
            && let (Some(mtp), Some(mtp_c)) = (model.mtp.as_ref(), cache.mtp_layer.as_mut())
        {
            let unsynced = st.last_cycle_unsynced_drafts;
            let h_slice = st
                .saved_verify_h
                .slice(0, (unsynced as usize) * (hc_d as usize) * 2)?;
            let ids_slice = st.verify_ids_buf.slice(4, (unsynced as usize) * 4)?;
            mtp.encode_step(
                &mut b_end,
                &model.pipes,
                tc,
                &model.embed,
                h_slice,
                ids_slice,
                unsynced,
                mtp_c,
                &st.verify_scratch,
                None,
                None,
            )?;
            st.mtp_synced_offset += unsynced;
            st.last_cycle_unsynced_drafts = 0;
        }
        encode_copy_bf16_slice(
            &mut b_end,
            &model.pipes,
            st.saved_verify_h.view(),
            final_h.view(),
            st.last_saved_h_row * hc_d,
            0,
            hc_d,
        )?;
        b_end.commit_and_wait()?;
        cache.last_h = Some(final_h);

        // Hard safety invariant: never leave a misaligned `mtp_layer` in a cache that may be
        // inserted into `PrefixCache` or `StatePool`.
        let expected_mtp_off = cache.processed_tokens.saturating_sub(1);
        if let Some(MetalLayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_ref()
            && *offset != expected_mtp_off
        {
            tracing::debug!(
                mtp_offset = *offset,
                expected = expected_mtp_off,
                "dropping misaligned MTP layer cache on session exit"
            );
            cache.mtp_layer = None;
        }
        Ok(())
    }
}
