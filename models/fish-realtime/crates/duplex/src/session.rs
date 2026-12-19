//! Pure-Rust full-duplex voice session state machine (`DuplexSession`, `clade:RFC-134`).
//!
//! Coordinates sample-clock timing, ATD turn events (`EV_TAKEN`, `EV_EAGER`, `EV_RESUMED`,
//! `EV_TURN_END`), multi-speaker (third-party) speech tracking, speculative draft generation,
//! instant barge-in cancellation, and synchronized audio/transcript playout.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use fish_atd::{ChunkResult, TurnToken};
use fish_audio_encoder::{CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES};
use uuid::Uuid;

use crate::{
    audio::{WireAudioFormat, encode_wire_audio_from_24k, wire_to_16k},
    protocol::{ServerEvent, SessionUpdatePayload},
    talker::{PlayoutSynchronizer, TalkerAudioChunk},
};

/// Current lifecycle phase of a full-duplex voice turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexPhase {
    /// Waiting for caller speech.
    Idle,
    /// Caller is speaking; accumulating turn audio for Thinker.
    UserSpeaking,
    /// ATD emitted `EV_EAGER`; speculative reply is drafting silently (not played yet).
    EagerDrafting,
    /// Assistant reply is actively streaming audio to the caller.
    AssistantSpeaking,
}

/// High-level action requested by [`DuplexSession`] from the async runtime actor.
#[derive(Debug, Clone)]
pub enum DuplexAction {
    /// Emit a WebSocket [`ServerEvent`] to the caller.
    SendEvent(ServerEvent),
    /// Start Thinker + Talker speculative/live generation on the accumulated 16 kHz caller turn
    /// audio.
    StartGeneration {
        /// Monotonic generation ID.
        generation_id: u64,
        /// OpenAI response ID.
        response_id: String,
        /// Captured 16 kHz caller audio for this turn.
        caller_audio_16k: Vec<f32>,
        /// Cancellation token shared with Thinker and Talker.
        cancel: Arc<AtomicBool>,
    },
    /// Cancel any in-flight generation matching `generation_id`.
    CancelGeneration {
        /// Monotonic generation ID being cancelled.
        generation_id: u64,
    },
}

/// Sample-clock-driven full-duplex voice session orchestrator.
#[derive(Debug)]
pub struct DuplexSession {
    session_id: String,
    phase: DuplexPhase,
    input_format: WireAudioFormat,
    output_format: WireAudioFormat,
    instructions: String,
    voice: Option<String>,
    tools: Vec<serde_json::Value>,
    /// Total caller audio samples received (converted to 16 kHz clock).
    clock_samples_16k: u64,
    /// Pending 16 kHz samples awaiting the next 320 ms ATD step (`5360` first chunk, `5120`
    /// after).
    atd_pending_16k: Vec<f32>,
    atd_first_chunk_sent: bool,
    /// Accumulated 16 kHz caller audio for the active user turn.
    current_turn_audio_16k: Vec<f32>,
    /// Monotonic generation counter to fence stale async audio chunks.
    generation_id: u64,
    active_response_id: Option<String>,
    active_cancel: Option<Arc<AtomicBool>>,
    /// Whether `response.created` has already been sent for the current generation.
    response_announced: bool,
    /// Whether the active generation has finished emitting all sentences to
    /// [`PlayoutSynchronizer`].
    generation_finished: bool,
    /// Whether ATD currently classifies caller-side audio as third-party (non-user) speech.
    third_party_speaking: bool,
    playout: PlayoutSynchronizer,
}

impl DuplexSession {
    /// Creates a new full-duplex session ready for WebSocket streaming.
    #[must_use]
    pub fn new(model_label: &str) -> (Self, ServerEvent) {
        let session_id = format!("sess_{}", Uuid::new_v4().simple());
        let created = ServerEvent::SessionCreated {
            session_id: session_id.clone(),
            model: model_label.to_owned(),
        };
        let session = Self {
            session_id,
            phase: DuplexPhase::Idle,
            input_format: WireAudioFormat::Pcm16_24k,
            output_format: WireAudioFormat::Pcm16_24k,
            instructions: String::new(),
            voice: None,
            tools: Vec::new(),
            clock_samples_16k: 0,
            atd_pending_16k: Vec::new(),
            atd_first_chunk_sent: false,
            current_turn_audio_16k: Vec::new(),
            generation_id: 0,
            active_response_id: None,
            active_cancel: None,
            response_announced: false,
            generation_finished: false,
            third_party_speaking: false,
            playout: PlayoutSynchronizer::new(),
        };
        (session, created)
    }

    /// Unique session ID.
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Current full-duplex phase.
    #[must_use]
    pub const fn phase(&self) -> DuplexPhase {
        self.phase
    }

    /// Configured input audio wire format.
    #[must_use]
    pub const fn input_format(&self) -> WireAudioFormat {
        self.input_format
    }

    /// Configured output audio wire format.
    #[must_use]
    pub const fn output_format(&self) -> WireAudioFormat {
        self.output_format
    }

    /// Configured system instructions.
    #[must_use]
    pub fn instructions(&self) -> &str {
        &self.instructions
    }

    /// Configured voice reference / preset.
    #[must_use]
    pub fn voice(&self) -> Option<&str> {
        self.voice.as_deref()
    }

    /// Configured tool schemas.
    #[must_use]
    pub fn tools(&self) -> &[serde_json::Value] {
        &self.tools
    }

    /// Current caller sample-clock position in milliseconds.
    #[must_use]
    pub const fn clock_ms(&self) -> u64 {
        (self.clock_samples_16k * 1000) / 16_000
    }

    /// Returns `true` if the assistant is currently actively playing audio to the caller
    /// (passed as `playing` into ATD!).
    #[must_use]
    pub fn is_assistant_playing(&self) -> bool {
        self.phase == DuplexPhase::AssistantSpeaking && self.playout.is_playing()
    }

    /// Returns `true` when ATD currently classifies caller-side audio as third-party (non-user)
    /// speech — i.e. another person is speaking near the caller.
    #[must_use]
    pub const fn is_third_party_speaking(&self) -> bool {
        self.third_party_speaking
    }

    /// Applies a `session.update` payload and returns `session.updated`.
    pub fn apply_update(&mut self, update: SessionUpdatePayload) -> ServerEvent {
        if let Some(inst) = update.instructions {
            self.instructions = inst;
        }
        if let Some(fmt) = update.input_audio_format {
            self.input_format = fmt;
        }
        if let Some(fmt) = update.output_audio_format {
            self.output_format = fmt;
        }
        if let Some(v) = update.voice {
            self.voice = Some(v);
        }
        if let Some(t) = update.tools {
            self.tools = t;
        }
        ServerEvent::SessionUpdated {
            session_id: self.session_id.clone(),
        }
    }

    /// Ingests caller wire PCM samples (already decoded to f32 at `input_format.sample_rate()`),
    /// advances the sample clock, returns ready 16 kHz ATD chunks (5360 first, 5120 thereafter)
    /// AND emits synchronized playout audio frames paced by the caller clock.
    pub fn ingest_caller_audio(
        &mut self,
        wire_samples: &[f32],
    ) -> (Vec<Vec<f32>>, Vec<DuplexAction>) {
        let pcm_16k = wire_to_16k(wire_samples, self.input_format);
        let n16 = pcm_16k.len();
        self.clock_samples_16k += n16 as u64;
        self.atd_pending_16k.extend_from_slice(&pcm_16k);

        if matches!(
            self.phase,
            DuplexPhase::UserSpeaking | DuplexPhase::EagerDrafting
        ) {
            self.current_turn_audio_16k.extend_from_slice(&pcm_16k);
        }

        let mut ready_atd_chunks = Vec::new();
        loop {
            let need = if self.atd_first_chunk_sent {
                CHUNK_SAMPLES
            } else {
                CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
            };
            if self.atd_pending_16k.len() < need {
                break;
            }
            let chunk: Vec<f32> = self.atd_pending_16k.drain(..need).collect();
            self.atd_first_chunk_sent = true;
            ready_atd_chunks.push(chunk);
        }

        // Drive playout strictly by caller sample clock (16 kHz -> 24 kHz = 3/2 ratio).
        let mut actions = Vec::new();
        if self.phase == DuplexPhase::AssistantSpeaking {
            let budget_24k = (n16 * 3) / 2;
            self.flush_playout(budget_24k, &mut actions);
        }

        (ready_atd_chunks, actions)
    }

    /// Applies one decoded ATD [`TurnToken`] and returns resulting orchestration actions.
    ///
    /// This is the token-only entry point. Prefer [`Self::on_atd_chunk`] whenever the full
    /// [`ChunkResult`] is available, so third-party detections carry their ATD confidence.
    pub fn on_atd_token(&mut self, token: TurnToken) -> Vec<DuplexAction> {
        self.on_atd_result(token, None)
    }

    /// Applies one full ATD [`ChunkResult`] (decoded turn token plus the 8-way turn probability
    /// distribution) and returns resulting orchestration actions.
    ///
    /// Besides the turn events handled by [`Self::on_atd_token`], this tracks multi-speaker
    /// (third-party) speech: entering `<|background_third_party|>` emits
    /// `input_audio_buffer.third_party_speech_started` with the class posterior `confidence`,
    /// and leaving it emits `input_audio_buffer.third_party_speech_stopped`. Third-party audio
    /// never opens a caller turn and never interrupts the assistant.
    pub fn on_atd_chunk(&mut self, chunk: &ChunkResult) -> Vec<DuplexAction> {
        self.on_atd_result(chunk.decoded_token, Some(&chunk.probs))
    }

    fn on_atd_result(&mut self, token: TurnToken, probs: Option<&[f32; 8]>) -> Vec<DuplexAction> {
        let mut actions = Vec::new();
        match token {
            TurnToken::EvTaken => {
                // Caller took the floor (or barged in while assistant was speaking!).
                if self.phase == DuplexPhase::AssistantSpeaking {
                    self.cancel_active_generation(&mut actions, true);
                } else if self.phase == DuplexPhase::EagerDrafting {
                    self.cancel_active_generation(&mut actions, false);
                }
                self.phase = DuplexPhase::UserSpeaking;
                self.current_turn_audio_16k.clear();
                actions.push(DuplexAction::SendEvent(ServerEvent::SpeechStarted {
                    audio_start_ms: self.clock_ms(),
                }));
            }
            TurnToken::EvEager => {
                if self.phase == DuplexPhase::UserSpeaking {
                    self.phase = DuplexPhase::EagerDrafting;
                    self.start_generation(&mut actions);
                }
            }
            TurnToken::EvResumed => {
                // Caller kept talking -> discard speculative draft immediately!
                if self.phase == DuplexPhase::EagerDrafting {
                    self.cancel_active_generation(&mut actions, false);
                    self.phase = DuplexPhase::UserSpeaking;
                }
            }
            TurnToken::EvTurnEnd => {
                actions.push(DuplexAction::SendEvent(ServerEvent::SpeechStopped {
                    audio_end_ms: self.clock_ms(),
                }));
                match self.phase {
                    DuplexPhase::EagerDrafting => {
                        // Promote already-drafting response to live playout with zero wait!
                        self.phase = DuplexPhase::AssistantSpeaking;
                        self.announce_response_if_needed(&mut actions);
                        // Flush initial 80 ms (1920 samples) immediately if already synthesized.
                        self.flush_playout(1920, &mut actions);
                    }
                    DuplexPhase::UserSpeaking | DuplexPhase::Idle => {
                        self.phase = DuplexPhase::AssistantSpeaking;
                        self.start_generation(&mut actions);
                        self.announce_response_if_needed(&mut actions);
                    }
                    DuplexPhase::AssistantSpeaking => {}
                }
            }
            TurnToken::BgSilent
            | TurnToken::BgSpeak
            | TurnToken::BgThirdParty
            | TurnToken::EvBackchannel => {}
        }
        // Multi-speaker (third-party) tracking: ATD's `<|background_third_party|>` class marks
        // bounded non-user audio. Surface segment boundaries without touching turn logic.
        if token == TurnToken::BgThirdParty {
            if !self.third_party_speaking {
                self.third_party_speaking = true;
                actions.push(DuplexAction::SendEvent(
                    ServerEvent::ThirdPartySpeechStarted {
                        audio_start_ms: self.clock_ms(),
                        confidence: probs.map(|p| p[TurnToken::BgThirdParty.index()]),
                    },
                ));
            }
        } else if self.third_party_speaking {
            self.third_party_speaking = false;
            actions.push(DuplexAction::SendEvent(
                ServerEvent::ThirdPartySpeechStopped {
                    audio_end_ms: self.clock_ms(),
                },
            ));
        }
        actions
    }

    /// Receives one synthesized 24 kHz audio chunk from [`crate::TalkerStream`].
    pub fn on_talker_chunk(&mut self, chunk: TalkerAudioChunk) -> Vec<DuplexAction> {
        // Fence stale chunks from cancelled/previous generations!
        if chunk.generation_id != self.generation_id {
            return Vec::new();
        }
        self.playout.push_chunk(chunk);
        let mut actions = Vec::new();
        if self.phase == DuplexPhase::AssistantSpeaking {
            self.announce_response_if_needed(&mut actions);
            // Emit first burst promptly when playout starts.
            if self.playout.total_played_samples_24k() == 0 {
                self.flush_playout(1920, &mut actions);
            }
        }
        actions
    }

    /// Marks the active Thinker+Talker generation stream as complete (no more chunks coming).
    pub fn on_generation_complete(&mut self, generation_id: u64) -> Vec<DuplexAction> {
        if generation_id != self.generation_id {
            return Vec::new();
        }
        self.generation_finished = true;
        let mut actions = Vec::new();
        if self.phase == DuplexPhase::AssistantSpeaking && !self.playout.is_playing() {
            self.finish_response(&mut actions);
        }
        actions
    }

    /// Handles explicit client `response.cancel`.
    pub fn on_client_cancel(&mut self) -> Vec<DuplexAction> {
        let mut actions = Vec::new();
        let was_speaking = self.phase == DuplexPhase::AssistantSpeaking;
        self.cancel_active_generation(&mut actions, was_speaking);
        self.phase = DuplexPhase::Idle;
        actions
    }

    fn start_generation(&mut self, actions: &mut Vec<DuplexAction>) {
        self.generation_id += 1;
        let response_id = format!("resp_{}", Uuid::new_v4().simple());
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_response_id = Some(response_id.clone());
        self.active_cancel = Some(Arc::clone(&cancel));
        self.response_announced = false;
        self.generation_finished = false;
        self.playout.discard_all();

        let audio = std::mem::take(&mut self.current_turn_audio_16k);
        actions.push(DuplexAction::StartGeneration {
            generation_id: self.generation_id,
            response_id,
            caller_audio_16k: audio,
            cancel,
        });
    }

    fn announce_response_if_needed(&mut self, actions: &mut Vec<DuplexAction>) {
        if !self.response_announced
            && let Some(rid) = &self.active_response_id
        {
            self.response_announced = true;
            actions.push(DuplexAction::SendEvent(ServerEvent::ResponseCreated {
                response_id: rid.clone(),
            }));
        }
    }

    fn flush_playout(&mut self, budget_24k: usize, actions: &mut Vec<DuplexAction>) {
        if budget_24k == 0 {
            return;
        }
        let (pcm, transcripts) = self.playout.pull_samples(budget_24k);
        if let Some(rid) = self.active_response_id.clone() {
            for t in transcripts {
                actions.push(DuplexAction::SendEvent(
                    ServerEvent::ResponseAudioTranscriptDelta {
                        response_id: rid.clone(),
                        delta: t,
                    },
                ));
            }
            if !pcm.is_empty() {
                let delta = encode_wire_audio_from_24k(&pcm, self.output_format);
                actions.push(DuplexAction::SendEvent(ServerEvent::ResponseAudioDelta {
                    response_id: rid,
                    delta,
                }));
            }
        }
        if self.generation_finished && !self.playout.is_playing() {
            self.finish_response(actions);
        }
    }

    fn finish_response(&mut self, actions: &mut Vec<DuplexAction>) {
        let heard = self.playout.finish_and_collect_heard();
        if let Some(rid) = self.active_response_id.take() {
            actions.push(DuplexAction::SendEvent(ServerEvent::ResponseDone {
                response_id: rid,
                status: "completed",
                heard_transcript: heard,
            }));
        }
        self.active_cancel = None;
        self.response_announced = false;
        self.generation_finished = false;
        self.phase = DuplexPhase::Idle;
    }

    fn cancel_active_generation(&mut self, actions: &mut Vec<DuplexAction>, emit_done: bool) {
        if let Some(cancel) = self.active_cancel.take() {
            cancel.store(true, Ordering::Release);
            actions.push(DuplexAction::CancelGeneration {
                generation_id: self.generation_id,
            });
        }
        if emit_done {
            let heard = self.playout.interrupt_and_collect_heard();
            if let Some(rid) = self.active_response_id.take() {
                actions.push(DuplexAction::SendEvent(ServerEvent::ResponseDone {
                    response_id: rid,
                    status: "cancelled",
                    heard_transcript: heard,
                }));
            }
        } else {
            self.playout.discard_all();
            self.active_response_id = None;
        }
        self.response_announced = false;
        self.generation_finished = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_draft_on_eager_discard_on_resumed_and_play_on_turn_end() {
        let (mut sess, _) = DuplexSession::new("fish-realtime1-mini+voxcpm2");

        // Caller starts speaking.
        let a1 = sess.on_atd_token(TurnToken::EvTaken);
        assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
        assert!(matches!(
            a1.first(),
            Some(DuplexAction::SendEvent(ServerEvent::SpeechStarted { .. }))
        ));

        // Eager fires -> starts speculative generation silently (no ResponseCreated sent yet!).
        let a2 = sess.on_atd_token(TurnToken::EvEager);
        assert_eq!(sess.phase(), DuplexPhase::EagerDrafting);
        let (gen1, cancel1) = match a2.first() {
            Some(DuplexAction::StartGeneration {
                generation_id,
                cancel,
                ..
            }) => (*generation_id, Arc::clone(cancel)),
            other => panic!("expected StartGeneration, got {other:?}"),
        };

        // Draft audio arrives while still in EagerDrafting -> buffered, NOT played yet.
        let a_buf = sess.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen1,
            sentence_text: Some("Draft one.".to_owned()),
            pcm_24k: vec![0.1; 1920],
            is_sentence_end: true,
        });
        assert!(a_buf.is_empty());

        // Caller resumes speaking -> draft cancelled, cancel flag set, audio discarded!
        let a3 = sess.on_atd_token(TurnToken::EvResumed);
        assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
        assert!(cancel1.load(Ordering::Acquire));
        assert!(matches!(
            a3.first(),
            Some(DuplexAction::CancelGeneration { generation_id }) if *generation_id == gen1
        ));

        // Second eager + turn_end -> promotes immediately and flushes buffered audio!
        let a4 = sess.on_atd_token(TurnToken::EvEager);
        let gen2 = match a4.first() {
            Some(DuplexAction::StartGeneration { generation_id, .. }) => *generation_id,
            other => panic!("expected StartGeneration, got {other:?}"),
        };
        let _ = sess.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen2,
            sentence_text: Some("Final answer.".to_owned()),
            pcm_24k: vec![0.2; 1920],
            is_sentence_end: true,
        });
        let a5 = sess.on_atd_token(TurnToken::EvTurnEnd);
        assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);
        assert!(a5.iter().any(|a| matches!(
            a,
            DuplexAction::SendEvent(ServerEvent::ResponseAudioDelta { .. })
        )));
    }

    #[test]
    fn test_should_interrupt_assistant_and_report_exact_heard_transcript_on_barge_in() {
        let (mut sess, _) = DuplexSession::new("fish-realtime1-mini+voxcpm2");
        let _ = sess.on_atd_token(TurnToken::EvTaken);
        let start = sess.on_atd_token(TurnToken::EvTurnEnd);
        let (gen_id, cancel) = start
            .iter()
            .find_map(|a| match a {
                DuplexAction::StartGeneration {
                    generation_id,
                    cancel,
                    ..
                } => Some((*generation_id, Arc::clone(cancel))),
                _ => None,
            })
            .unwrap_or_else(|| panic!("expected StartGeneration"));

        // Feed 4800 samples (200 ms) of speech -> first 1920 samples (40%) play immediately.
        let _ = sess.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen_id,
            sentence_text: Some("This is a long sentence for barge-in testing.".to_owned()),
            pcm_24k: vec![0.1; 4800],
            is_sentence_end: true,
        });
        assert!(sess.is_assistant_playing());

        // Caller barges in -> cancels TTS, stops playout, emits ResponseDone(cancelled) with
        // truncated heard text!
        let barge = sess.on_atd_token(TurnToken::EvTaken);
        assert!(cancel.load(Ordering::Acquire));
        assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
        let done = barge.iter().find_map(|a| match a {
            DuplexAction::SendEvent(ServerEvent::ResponseDone {
                status,
                heard_transcript,
                ..
            }) => Some((*status, heard_transcript.clone())),
            _ => None,
        });
        let (status, heard) = done.unwrap_or_else(|| panic!("expected ResponseDone"));
        assert_eq!(status, "cancelled");
        assert!(!heard.is_empty());
        assert!(heard.len() < "This is a long sentence for barge-in testing.".len());
    }

    fn chunk_with(decoded: TurnToken, confidence: f32) -> ChunkResult {
        let mut probs = [0.0_f32; 8];
        probs[decoded.index()] = confidence;
        ChunkResult {
            chunk: 0,
            engine_chunk: 0,
            ctx_chunk: 0,
            t_end_s: 0.32,
            raw_token: decoded,
            aggregated_token: decoded,
            decoded_token: decoded,
            aggregator_rule: None,
            state_machine_rule: None,
            logits: [0.0; 8],
            probs,
            step_ms: 0.0,
            reset_due: None,
        }
    }

    #[test]
    fn test_should_emit_third_party_speech_started_and_stopped_from_atd_chunks() {
        let (mut sess, _) = DuplexSession::new("fish-realtime1-mini+voxcpm2");
        // Entering the third-party class emits one started event carrying ATD confidence.
        let started = sess.on_atd_chunk(&chunk_with(TurnToken::BgThirdParty, 0.93));
        assert!(sess.is_third_party_speaking());
        assert_eq!(sess.phase(), DuplexPhase::Idle);
        match started.as_slice() {
            [
                DuplexAction::SendEvent(ServerEvent::ThirdPartySpeechStarted {
                    audio_start_ms,
                    confidence,
                }),
            ] => {
                assert_eq!(*audio_start_ms, 0);
                let conf = confidence.unwrap_or_else(|| panic!("missing confidence"));
                assert!((conf - 0.93).abs() < 1e-6, "conf={conf}");
            }
            other => panic!("expected ThirdPartySpeechStarted, got {other:?}"),
        }
        // Consecutive third-party chunks do not re-emit started.
        let again = sess.on_atd_chunk(&chunk_with(TurnToken::BgThirdParty, 0.81));
        assert!(again.is_empty(), "unexpected actions: {again:?}");
        // Leaving the third-party class emits stopped and clears the flag.
        let stopped = sess.on_atd_chunk(&chunk_with(TurnToken::BgSilent, 0.9));
        assert!(!sess.is_third_party_speaking());
        match stopped.as_slice() {
            [DuplexAction::SendEvent(ServerEvent::ThirdPartySpeechStopped { audio_end_ms })] => {
                assert_eq!(*audio_end_ms, 0);
            }
            other => panic!("expected ThirdPartySpeechStopped, got {other:?}"),
        }
        // A new third-party segment re-emits started.
        let restarted = sess.on_atd_chunk(&chunk_with(TurnToken::BgThirdParty, 0.77));
        assert!(sess.is_third_party_speaking());
        assert!(restarted.iter().any(|a| matches!(
            a,
            DuplexAction::SendEvent(ServerEvent::ThirdPartySpeechStarted { .. })
        )));
    }

    #[test]
    fn test_should_not_treat_third_party_speech_as_user_turn_or_barge_in() {
        let (mut sess, _) = DuplexSession::new("fish-realtime1-mini+voxcpm2");
        let _ = sess.on_atd_token(TurnToken::EvTaken);
        let start = sess.on_atd_token(TurnToken::EvTurnEnd);
        let (gen_id, cancel) = start
            .iter()
            .find_map(|a| match a {
                DuplexAction::StartGeneration {
                    generation_id,
                    cancel,
                    ..
                } => Some((*generation_id, Arc::clone(cancel))),
                _ => None,
            })
            .unwrap_or_else(|| panic!("expected StartGeneration"));
        let _ = sess.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen_id,
            sentence_text: Some("Assistant reply in progress.".to_owned()),
            pcm_24k: vec![0.1; 4800],
            is_sentence_end: true,
        });
        assert!(sess.is_assistant_playing());
        // Third-party speech while the assistant is playing must not barge in or start a turn.
        let actions = sess.on_atd_chunk(&chunk_with(TurnToken::BgThirdParty, 0.96));
        assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);
        assert!(sess.is_assistant_playing());
        assert!(!cancel.load(Ordering::Acquire));
        assert!(sess.is_third_party_speaking());
        assert!(actions.iter().any(|a| matches!(
            a,
            DuplexAction::SendEvent(ServerEvent::ThirdPartySpeechStarted {
                confidence: Some(_),
                ..
            })
        )));
        assert!(!actions.iter().any(|a| matches!(
            a,
            DuplexAction::CancelGeneration { .. } | DuplexAction::StartGeneration { .. }
        )));
    }
}
