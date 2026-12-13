//! 12-layer DeepseekV2 Sparse MoE Decoder (standard MHA, `use_mla=false`) on Native Apple Metal 4
//! (`clade:DES-401`).
//!
//! Architecture constants for `baidu/Unlimited-SVG`:
//! - `num_hidden_layers = 12` (Layer 0 Dense SwiGLU, Layers 1..12 64-expert Top-6 Softmax MoE + 2
//!   shared)
//! - `hidden_size = 1280`, `num_attention_heads = 10`, `head_dim = 128`, `rope_theta = 10000.0`
//! - `vocab_size = 129280`, `bos_token_id = 0`, `eos_token_id = 1`

use rand::{Rng, SeedableRng, rngs::StdRng};
use unlimited_svg_core::Precision;
use unlimited_svg_metal_runtime::{
    ArenaSlot, CommandList, DeviceBuffer, MetalBuffer, MetalContext, SafetensorsReader,
    ScratchArena, StorageMode, WeightMatrix, ops,
};

use crate::error::{EngineError, Result};

/// Number of transformer decoder layers.
pub const LLM_LAYERS: usize = 12;
/// Hidden dimension.
pub const LLM_DIM: usize = 1280;
/// Number of attention heads (MHA, `num_kv_heads == num_heads`).
pub const LLM_HEADS: usize = 10;
/// Per-head dimension (`1280 / 10 = 128`).
pub const LLM_HEAD_DIM: usize = 128;
/// Layer 0 dense FFN intermediate size.
pub const LLM_DENSE_INTER: usize = 6848;
/// Routed MoE expert intermediate size.
pub const LLM_MOE_INTER: usize = 896;
/// Fused 2-shared-expert intermediate size (`2 * 896 = 1792`).
pub const LLM_SHARED_INTER: usize = 1792;
/// Number of routed experts per MoE layer.
pub const LLM_NUM_EXPERTS: usize = 64;
/// Active experts per token.
pub const LLM_TOP_K: usize = 6;
/// Vocabulary size.
pub const LLM_VOCAB_SIZE: usize = 129_280;
/// BOS token ID.
pub const BOS_TOKEN_ID: u32 = 0;
/// EOS token ID.
pub const EOS_TOKEN_ID: u32 = 1;
/// Image placeholder token ID (`<image>`).
pub const IMAGE_TOKEN_ID: u32 = 128_815;
/// RMSNorm epsilon.
pub const LLM_RMS_EPS: f32 = 1e-6;
/// RoPE base theta.
pub const LLM_ROPE_THETA: f32 = 10_000.0;
/// Number of Split-KV partitions for long-context Flash-Decoding.
const SPLIT_KV_PARTITIONS: usize = 16;

#[derive(Debug)]
struct DenseMlpWeights {
    gate_w: MetalBuffer,
    up_w: MetalBuffer,
    down_w: MetalBuffer,
}

#[derive(Debug)]
struct MoeMlpWeights {
    router_w: MetalBuffer,
    experts_gate: WeightMatrix, // [64 * 896, 1280]
    experts_up: WeightMatrix,   // [64 * 896, 1280]
    experts_down: WeightMatrix, // [64 * 1280, 896]
    shared_gate: MetalBuffer,   // [1792, 1280]
    shared_up: MetalBuffer,     // [1792, 1280]
    shared_down: MetalBuffer,   // [1280, 1792]
}

#[derive(Debug)]
enum LayerMlp {
    Dense(DenseMlpWeights),
    Moe(Box<MoeMlpWeights>),
}

#[derive(Debug)]
struct DecoderLayerWeights {
    input_ln: MetalBuffer,
    q_proj: MetalBuffer,
    k_proj: MetalBuffer,
    v_proj: MetalBuffer,
    o_proj: MetalBuffer,
    post_attn_ln: MetalBuffer,
    mlp: LayerMlp,
}

/// GPU-resident weights for the 12-layer DeepseekV2 MoE decoder.
#[derive(Debug)]
pub struct DeepseekDecoder {
    embed_tokens: MetalBuffer,
    layers: Vec<DecoderLayerWeights>,
    final_norm: MetalBuffer,
    lm_head: WeightMatrix,
    precision: Precision,
}

/// Preallocated static KV cache (`12 layers x [K, V] x [max_seq, 1280] BF16`).
#[derive(Debug)]
pub struct KvCache {
    k_caches: Vec<MetalBuffer>,
    v_caches: Vec<MetalBuffer>,
    max_seq: usize,
    cur_len: usize,
}

impl KvCache {
    /// Allocates static private GPU KV cache for up to `max_seq` total tokens.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc(ctx: &MetalContext, max_seq: usize) -> Result<Self> {
        let per_layer_bytes = max_seq * LLM_DIM * 2; // bf16
        let mut k_caches = Vec::with_capacity(LLM_LAYERS);
        let mut v_caches = Vec::with_capacity(LLM_LAYERS);
        for _ in 0..LLM_LAYERS {
            k_caches.push(ctx.alloc_buffer(per_layer_bytes, StorageMode::Private)?);
            v_caches.push(ctx.alloc_buffer(per_layer_bytes, StorageMode::Private)?);
        }
        Ok(Self {
            k_caches,
            v_caches,
            max_seq,
            cur_len: 0,
        })
    }

    /// Resets logical sequence position to 0 without deallocating GPU buffers.
    pub const fn reset(&mut self) {
        self.cur_len = 0;
    }

    /// Current cached sequence length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.cur_len
    }

    /// Returns `true` if no tokens are cached.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.cur_len == 0
    }

    /// Maximum sequence capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.max_seq
    }

    /// Total GPU bytes occupied by the static KV cache.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.k_caches
            .iter()
            .map(MetalBuffer::len_bytes)
            .sum::<usize>()
            + self
                .v_caches
                .iter()
                .map(MetalBuffer::len_bytes)
                .sum::<usize>()
    }
}

/// Static preallocated scratchpad for `S == 1` autoregressive decode (zero runtime allocation).
#[derive(Debug)]
pub struct DecodeScratch {
    arena: ScratchArena,
    hidden: ArenaSlot,
    normed: ArenaSlot,
    q: ArenaSlot,
    k: ArenaSlot,
    v: ArenaSlot,
    attn_out: ArenaSlot,
    o_out: ArenaSlot,
    partial_o: ArenaSlot,
    partial_m: ArenaSlot,
    partial_l: ArenaSlot,
    dense_gate: ArenaSlot,
    dense_up: ArenaSlot,
    shared_gate: ArenaSlot,
    shared_up: ArenaSlot,
    shared_out: ArenaSlot,
    topk_idx: ArenaSlot,
    topk_w: ArenaSlot,
    moe_inter: ArenaSlot,
    logits_bf16: ArenaSlot,
    argmax_vals: ArenaSlot,
    argmax_ids: ArenaSlot,
    // Small shared host-visible buffers for 1-token input & 4-byte greedy output (or f32 logits)
    token_in: MetalBuffer,
    token_out: MetalBuffer,
    logits_f32: MetalBuffer,
}

impl DecodeScratch {
    /// Allocates all decode scratch buffers once at engine startup (~2.5 MiB total).
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc(ctx: &MetalContext) -> Result<Self> {
        let mut arena = ctx.alloc_arena(4 * 1024 * 1024, StorageMode::Private)?;
        let hidden = arena.reserve(LLM_DIM * 2)?;
        let normed = arena.reserve(LLM_DIM * 2)?;
        let q = arena.reserve(LLM_DIM * 2)?;
        let k = arena.reserve(LLM_DIM * 2)?;
        let v = arena.reserve(LLM_DIM * 2)?;
        let attn_out = arena.reserve(LLM_DIM * 2)?;
        let o_out = arena.reserve(LLM_DIM * 2)?;
        let partial_o = arena.reserve(LLM_HEADS * SPLIT_KV_PARTITIONS * LLM_HEAD_DIM * 4)?;
        let partial_m = arena.reserve(LLM_HEADS * SPLIT_KV_PARTITIONS * 4)?;
        let partial_l = arena.reserve(LLM_HEADS * SPLIT_KV_PARTITIONS * 4)?;
        let dense_gate = arena.reserve(LLM_DENSE_INTER * 2)?;
        let dense_up = arena.reserve(LLM_DENSE_INTER * 2)?;
        let shared_gate = arena.reserve(LLM_SHARED_INTER * 2)?;
        let shared_up = arena.reserve(LLM_SHARED_INTER * 2)?;
        let shared_out = arena.reserve(LLM_DIM * 2)?;
        let topk_idx = arena.reserve(LLM_TOP_K * 4)?;
        let topk_w = arena.reserve(LLM_TOP_K * 4)?;
        let moe_inter = arena.reserve(LLM_TOP_K * LLM_MOE_INTER * 2)?;
        let logits_bf16 = arena.reserve(LLM_VOCAB_SIZE * 2)?;
        let argmax_vals = arena.reserve(256 * 4)?;
        let argmax_ids = arena.reserve(256 * 4)?;

        let token_in = ctx.alloc_buffer(4, StorageMode::Shared)?;
        let token_out = ctx.alloc_buffer(4, StorageMode::Shared)?;
        let logits_f32 = ctx.alloc_buffer(LLM_VOCAB_SIZE * 4, StorageMode::Shared)?;

        Ok(Self {
            arena,
            hidden,
            normed,
            q,
            k,
            v,
            attn_out,
            o_out,
            partial_o,
            partial_m,
            partial_l,
            dense_gate,
            dense_up,
            shared_gate,
            shared_up,
            shared_out,
            topk_idx,
            topk_w,
            moe_inter,
            logits_bf16,
            argmax_vals,
            argmax_ids,
            token_in,
            token_out,
            logits_f32,
        })
    }
}

impl DeepseekDecoder {
    /// Loads all 12 decoder layers from `reader`, stacking the 64 routed experts per MoE layer
    /// into contiguous GPU buffers and optionally quantizing MoE + `lm_head` to `Q8` or `Q4`
    /// on GPU at load time.
    ///
    /// # Errors
    ///
    /// Propagates weight loading or Metal errors.
    pub fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        precision: Precision,
    ) -> Result<Self> {
        let (_, embed_tokens) = reader.load_bf16_buffer(ctx, "model.embed_tokens.weight")?;
        let (_, final_norm) = reader.load_bf16_buffer(ctx, "model.norm.weight")?;
        let (_, lm_head_bf16) = reader.load_bf16_buffer(ctx, "lm_head.weight")?;
        let lm_head =
            WeightMatrix::from_bf16_buffer(ctx, lm_head_bf16, LLM_VOCAB_SIZE, LLM_DIM, precision)?;

        let mut layers = Vec::with_capacity(LLM_LAYERS);
        for l in 0..LLM_LAYERS {
            let pfx = format!("model.layers.{l}");
            let input_ln = reader
                .load_bf16_buffer(ctx, &format!("{pfx}.input_layernorm.weight"))?
                .1;
            let q_proj = reader
                .load_bf16_buffer(ctx, &format!("{pfx}.self_attn.q_proj.weight"))?
                .1;
            let k_proj = reader
                .load_bf16_buffer(ctx, &format!("{pfx}.self_attn.k_proj.weight"))?
                .1;
            let v_proj = reader
                .load_bf16_buffer(ctx, &format!("{pfx}.self_attn.v_proj.weight"))?
                .1;
            let o_proj = reader
                .load_bf16_buffer(ctx, &format!("{pfx}.self_attn.o_proj.weight"))?
                .1;
            let post_attn_ln = reader
                .load_bf16_buffer(ctx, &format!("{pfx}.post_attention_layernorm.weight"))?
                .1;

            let mlp = if l == 0 {
                LayerMlp::Dense(DenseMlpWeights {
                    gate_w: reader
                        .load_bf16_buffer(ctx, &format!("{pfx}.mlp.gate_proj.weight"))?
                        .1,
                    up_w: reader
                        .load_bf16_buffer(ctx, &format!("{pfx}.mlp.up_proj.weight"))?
                        .1,
                    down_w: reader
                        .load_bf16_buffer(ctx, &format!("{pfx}.mlp.down_proj.weight"))?
                        .1,
                })
            } else {
                let router_w = reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.gate.weight"))?
                    .1;
                let shared_gate = reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.shared_experts.gate_proj.weight"))?
                    .1;
                let shared_up = reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.shared_experts.up_proj.weight"))?
                    .1;
                let shared_down = reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.shared_experts.down_proj.weight"))?
                    .1;

                let gate_names: Vec<String> = (0..LLM_NUM_EXPERTS)
                    .map(|e| format!("{pfx}.mlp.experts.{e}.gate_proj.weight"))
                    .collect();
                let up_names: Vec<String> = (0..LLM_NUM_EXPERTS)
                    .map(|e| format!("{pfx}.mlp.experts.{e}.up_proj.weight"))
                    .collect();
                let down_names: Vec<String> = (0..LLM_NUM_EXPERTS)
                    .map(|e| format!("{pfx}.mlp.experts.{e}.down_proj.weight"))
                    .collect();

                let (_, g_bf16) = reader.load_stacked_bf16_experts(ctx, &gate_names)?;
                let (_, u_bf16) = reader.load_stacked_bf16_experts(ctx, &up_names)?;
                let (_, d_bf16) = reader.load_stacked_bf16_experts(ctx, &down_names)?;

                let experts_gate = WeightMatrix::from_bf16_buffer(
                    ctx,
                    g_bf16,
                    LLM_NUM_EXPERTS * LLM_MOE_INTER,
                    LLM_DIM,
                    precision,
                )?;
                let experts_up = WeightMatrix::from_bf16_buffer(
                    ctx,
                    u_bf16,
                    LLM_NUM_EXPERTS * LLM_MOE_INTER,
                    LLM_DIM,
                    precision,
                )?;
                let experts_down = WeightMatrix::from_bf16_buffer(
                    ctx,
                    d_bf16,
                    LLM_NUM_EXPERTS * LLM_DIM,
                    LLM_MOE_INTER,
                    precision,
                )?;

                LayerMlp::Moe(Box::new(MoeMlpWeights {
                    router_w,
                    experts_gate,
                    experts_up,
                    experts_down,
                    shared_gate,
                    shared_up,
                    shared_down,
                }))
            };

            layers.push(DecoderLayerWeights {
                input_ln,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                post_attn_ln,
                mlp,
            });
        }

        Ok(Self {
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            precision,
        })
    }

    /// Decoder quantization precision.
    #[must_use]
    pub const fn precision(&self) -> Precision {
        self.precision
    }

    /// Collects all weight buffer references for `MTLResidencySet` wiring.
    pub fn push_buffers<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        out.push(&self.embed_tokens);
        out.push(&self.final_norm);
        self.lm_head.push_buffers(out);
        for l in &self.layers {
            out.extend([
                &l.input_ln,
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.o_proj,
                &l.post_attn_ln,
            ]);
            match &l.mlp {
                LayerMlp::Dense(d) => out.extend([&d.gate_w, &d.up_w, &d.down_w]),
                LayerMlp::Moe(m) => {
                    out.extend([&m.router_w, &m.shared_gate, &m.shared_up, &m.shared_down]);
                    m.experts_gate.push_buffers(out);
                    m.experts_up.push_buffers(out);
                    m.experts_down.push_buffers(out);
                }
            }
        }
    }

    /// Total GPU memory occupied by decoder weights in bytes.
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        let mut bufs = Vec::with_capacity(200);
        self.push_buffers(&mut bufs);
        bufs.iter().map(|b| b.len_bytes()).sum()
    }

    /// Prefills the 1,060-token multimodal prompt (`[BOS, 1057 visual tokens, suffix_ids...]`)
    /// into `kv`, returning the first sampled token ID and optionally the first-step `f32` logits.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ContextOverflow`] or propagates Metal execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &self,
        ctx: &MetalContext,
        prompt_ids: &[u32],
        vis_tokens: &MetalBuffer,
        vis_offset: usize,
        num_vis: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        temperature: f32,
        top_p: f32,
        rng: &mut StdRng,
    ) -> Result<u32> {
        let seq_len = prompt_ids.len();
        if seq_len > kv.capacity() {
            return Err(EngineError::ContextOverflow {
                needed: seq_len,
                capacity: kv.capacity(),
            });
        }
        kv.reset();

        // Allocate prefill arena (~48 MiB for seq_len=1060)
        let mut pf_arena = ctx.alloc_arena(64 * 1024 * 1024, StorageMode::Private)?;
        let slot_hidden = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_normed = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_q = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_k = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_v = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_attn = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_o = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let mlp_mark = pf_arena.checkpoint();

        let ids_buf = ctx.buffer_from_slice(prompt_ids)?;

        // Embed prompt tokens + scatter visual tokens into [vis_offset..vis_offset+num_vis]
        {
            let mut batch = ctx.begin_batch()?;
            ops::embed_lookup(
                ctx,
                &mut batch,
                ids_buf.view(),
                self.embed_tokens.view(),
                pf_arena.view(slot_hidden)?,
                seq_len,
                LLM_DIM,
            )?;
            ops::scatter_vis_tokens(
                ctx,
                &mut batch,
                vis_tokens.view(),
                pf_arena.view(slot_hidden)?,
                vis_offset,
                num_vis,
                LLM_DIM,
            )?;
            batch.commit_and_wait()?;
        }

        // Run all 12 layers over full prompt (one batch per layer keeps memory tiny and GPU snappy)
        for (l_idx, layer) in self.layers.iter().enumerate() {
            pf_arena.rewind_to(mlp_mark);
            let mut batch = ctx.begin_batch()?;

            ops::rms_norm_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_hidden)?,
                layer.input_ln.view(),
                pf_arena.view(slot_normed)?,
                seq_len,
                LLM_DIM,
                LLM_RMS_EPS,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_normed)?,
                layer.q_proj.view(),
                None,
                pf_arena.view(slot_q)?,
                seq_len,
                LLM_DIM,
                LLM_DIM,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_normed)?,
                layer.k_proj.view(),
                None,
                pf_arena.view(slot_k)?,
                seq_len,
                LLM_DIM,
                LLM_DIM,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_normed)?,
                layer.v_proj.view(),
                None,
                pf_arena.view(slot_v)?,
                seq_len,
                LLM_DIM,
                LLM_DIM,
            )?;
            ops::rope_and_kv_write(
                ctx,
                &mut batch,
                pf_arena.view(slot_q)?,
                pf_arena.view(slot_k)?,
                pf_arena.view(slot_v)?,
                kv.k_caches[l_idx].view(),
                kv.v_caches[l_idx].view(),
                seq_len,
                0,
                LLM_HEADS,
                LLM_HEAD_DIM,
                LLM_ROPE_THETA,
            )?;
            ops::causal_flash_attn(
                ctx,
                &mut batch,
                pf_arena.view(slot_q)?,
                kv.k_caches[l_idx].view(),
                kv.v_caches[l_idx].view(),
                pf_arena.view(slot_attn)?,
                seq_len,
                0,
                LLM_HEADS,
                LLM_HEAD_DIM,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_attn)?,
                layer.o_proj.view(),
                None,
                pf_arena.view(slot_o)?,
                seq_len,
                LLM_DIM,
                LLM_DIM,
            )?;
            ops::residual_add_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_hidden)?,
                pf_arena.view(slot_o)?,
                seq_len * LLM_DIM,
            )?;

            ops::rms_norm_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_hidden)?,
                layer.post_attn_ln.view(),
                pf_arena.view(slot_normed)?,
                seq_len,
                LLM_DIM,
                LLM_RMS_EPS,
            )?;

            match &layer.mlp {
                LayerMlp::Dense(d) => {
                    let s_gate = pf_arena.reserve(seq_len * LLM_DENSE_INTER * 2)?;
                    let s_up = pf_arena.reserve(seq_len * LLM_DENSE_INTER * 2)?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        d.gate_w.view(),
                        None,
                        pf_arena.view(s_gate)?,
                        seq_len,
                        LLM_DENSE_INTER,
                        LLM_DIM,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        d.up_w.view(),
                        None,
                        pf_arena.view(s_up)?,
                        seq_len,
                        LLM_DENSE_INTER,
                        LLM_DIM,
                    )?;
                    ops::swiglu_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(s_gate)?,
                        pf_arena.view(s_up)?,
                        pf_arena.view(s_gate)?,
                        seq_len * LLM_DENSE_INTER,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(s_gate)?,
                        d.down_w.view(),
                        None,
                        pf_arena.view(slot_o)?,
                        seq_len,
                        LLM_DIM,
                        LLM_DENSE_INTER,
                    )?;
                    ops::residual_add_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_hidden)?,
                        pf_arena.view(slot_o)?,
                        seq_len * LLM_DIM,
                    )?;
                }
                LayerMlp::Moe(m) => {
                    let s_sgate = pf_arena.reserve(seq_len * LLM_SHARED_INTER * 2)?;
                    let s_sup = pf_arena.reserve(seq_len * LLM_SHARED_INTER * 2)?;
                    let s_sout = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
                    let s_tidx = pf_arena.reserve(seq_len * LLM_TOP_K * 4)?;
                    let s_tw = pf_arena.reserve(seq_len * LLM_TOP_K * 4)?;
                    let s_inter = pf_arena.reserve(seq_len * LLM_TOP_K * LLM_MOE_INTER * 2)?;

                    // Shared experts (2 fused)
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        m.shared_gate.view(),
                        None,
                        pf_arena.view(s_sgate)?,
                        seq_len,
                        LLM_SHARED_INTER,
                        LLM_DIM,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        m.shared_up.view(),
                        None,
                        pf_arena.view(s_sup)?,
                        seq_len,
                        LLM_SHARED_INTER,
                        LLM_DIM,
                    )?;
                    ops::swiglu_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(s_sgate)?,
                        pf_arena.view(s_sup)?,
                        pf_arena.view(s_sgate)?,
                        seq_len * LLM_SHARED_INTER,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(s_sgate)?,
                        m.shared_down.view(),
                        None,
                        pf_arena.view(s_sout)?,
                        seq_len,
                        LLM_DIM,
                        LLM_SHARED_INTER,
                    )?;

                    // Routed Top-6 MoE + fused combine + shared + residual
                    ops::moe_router_topk6(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        m.router_w.view(),
                        pf_arena.view(s_tidx)?,
                        pf_arena.view(s_tw)?,
                        seq_len,
                        LLM_DIM,
                        LLM_NUM_EXPERTS,
                        LLM_TOP_K,
                    )?;
                    ops::moe_gate_up_swiglu(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        &m.experts_gate,
                        &m.experts_up,
                        pf_arena.view(s_tidx)?,
                        pf_arena.view(s_inter)?,
                        seq_len,
                        LLM_DIM,
                        LLM_MOE_INTER,
                        LLM_NUM_EXPERTS,
                        LLM_TOP_K,
                    )?;
                    ops::moe_down_combine(
                        ctx,
                        &mut batch,
                        pf_arena.view(s_inter)?,
                        &m.experts_down,
                        pf_arena.view(s_tidx)?,
                        pf_arena.view(s_tw)?,
                        pf_arena.view(s_sout)?,
                        pf_arena.view(slot_hidden)?,
                        seq_len,
                        LLM_DIM,
                        LLM_MOE_INTER,
                        LLM_NUM_EXPERTS,
                        LLM_TOP_K,
                    )?;
                }
            }
            batch.commit_and_wait()?;
        }

        kv.cur_len = seq_len;

        // Final norm + lm_head on ONLY the last token `[seq_len - 1]` -> sample token 0
        let last_row_off = (seq_len - 1) * LLM_DIM * 2;
        let last_hidden = pf_arena
            .buffer()
            .slice(slot_hidden.offset + last_row_off, LLM_DIM * 2)?;

        let mut batch = ctx.begin_batch()?;
        ops::rms_norm_bf16(
            ctx,
            &mut batch,
            last_hidden,
            self.final_norm.view(),
            scratch.arena.view(scratch.normed)?,
            1,
            LLM_DIM,
            LLM_RMS_EPS,
        )?;
        ops::linear_weight(
            ctx,
            &mut batch,
            scratch.arena.view(scratch.normed)?,
            &self.lm_head,
            scratch.arena.view(scratch.logits_bf16)?,
            1,
        )?;

        if temperature <= 0.0 {
            ops::argmax_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.logits_bf16)?,
                scratch.arena.view(scratch.argmax_vals)?,
                scratch.arena.view(scratch.argmax_ids)?,
                scratch.token_out.view(),
                LLM_VOCAB_SIZE,
            )?;
            batch.commit_and_wait()?;
            let tok = scratch.token_out.to_vec::<u32>()?[0];
            Ok(tok)
        } else {
            ops::logits_bf16_to_f32(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.logits_bf16)?,
                scratch.logits_f32.view(),
                LLM_VOCAB_SIZE,
            )?;
            batch.commit_and_wait()?;
            let logits = scratch.logits_f32.to_vec::<f32>()?;
            Ok(sample_top_p(&logits, temperature, top_p, rng))
        }
    }

    /// Executes ONE autoregressive decode step (`S == 1`) across all 12 layers + `lm_head` +
    /// sampler inside a **single `MTLCommandBuffer`** with zero dynamic GPU allocations.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ContextOverflow`] or propagates Metal execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step(
        &self,
        ctx: &MetalContext,
        token_id: u32,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        temperature: f32,
        top_p: f32,
        rng: &mut StdRng,
    ) -> Result<u32> {
        let pos = kv.cur_len;
        if pos >= kv.capacity() {
            return Err(EngineError::ContextOverflow {
                needed: pos + 1,
                capacity: kv.capacity(),
            });
        }
        scratch.token_in.write_slice(&[token_id])?;

        let kv_len = pos + 1;
        let mut batch = ctx.begin_batch()?;

        ops::embed_lookup(
            ctx,
            &mut batch,
            scratch.token_in.view(),
            self.embed_tokens.view(),
            scratch.arena.view(scratch.hidden)?,
            1,
            LLM_DIM,
        )?;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            ops::rms_norm_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.hidden)?,
                layer.input_ln.view(),
                scratch.arena.view(scratch.normed)?,
                1,
                LLM_DIM,
                LLM_RMS_EPS,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.normed)?,
                layer.q_proj.view(),
                None,
                scratch.arena.view(scratch.q)?,
                1,
                LLM_DIM,
                LLM_DIM,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.normed)?,
                layer.k_proj.view(),
                None,
                scratch.arena.view(scratch.k)?,
                1,
                LLM_DIM,
                LLM_DIM,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.normed)?,
                layer.v_proj.view(),
                None,
                scratch.arena.view(scratch.v)?,
                1,
                LLM_DIM,
                LLM_DIM,
            )?;
            ops::rope_and_kv_write(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.q)?,
                scratch.arena.view(scratch.k)?,
                scratch.arena.view(scratch.v)?,
                kv.k_caches[l_idx].view(),
                kv.v_caches[l_idx].view(),
                1,
                pos,
                LLM_HEADS,
                LLM_HEAD_DIM,
                LLM_ROPE_THETA,
            )?;
            ops::decode_flash_attn_split_kv(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.q)?,
                kv.k_caches[l_idx].view(),
                kv.v_caches[l_idx].view(),
                scratch.arena.view(scratch.partial_o)?,
                scratch.arena.view(scratch.partial_m)?,
                scratch.arena.view(scratch.partial_l)?,
                scratch.arena.view(scratch.attn_out)?,
                kv_len,
                LLM_HEADS,
                LLM_HEAD_DIM,
                SPLIT_KV_PARTITIONS,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.attn_out)?,
                layer.o_proj.view(),
                None,
                scratch.arena.view(scratch.o_out)?,
                1,
                LLM_DIM,
                LLM_DIM,
            )?;
            ops::residual_add_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.hidden)?,
                scratch.arena.view(scratch.o_out)?,
                LLM_DIM,
            )?;

            ops::rms_norm_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.hidden)?,
                layer.post_attn_ln.view(),
                scratch.arena.view(scratch.normed)?,
                1,
                LLM_DIM,
                LLM_RMS_EPS,
            )?;

            match &layer.mlp {
                LayerMlp::Dense(d) => {
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.normed)?,
                        d.gate_w.view(),
                        None,
                        scratch.arena.view(scratch.dense_gate)?,
                        1,
                        LLM_DENSE_INTER,
                        LLM_DIM,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.normed)?,
                        d.up_w.view(),
                        None,
                        scratch.arena.view(scratch.dense_up)?,
                        1,
                        LLM_DENSE_INTER,
                        LLM_DIM,
                    )?;
                    ops::swiglu_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.dense_gate)?,
                        scratch.arena.view(scratch.dense_up)?,
                        scratch.arena.view(scratch.dense_gate)?,
                        LLM_DENSE_INTER,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.dense_gate)?,
                        d.down_w.view(),
                        None,
                        scratch.arena.view(scratch.o_out)?,
                        1,
                        LLM_DIM,
                        LLM_DENSE_INTER,
                    )?;
                    ops::residual_add_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.hidden)?,
                        scratch.arena.view(scratch.o_out)?,
                        LLM_DIM,
                    )?;
                }
                LayerMlp::Moe(m) => {
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.normed)?,
                        m.shared_gate.view(),
                        None,
                        scratch.arena.view(scratch.shared_gate)?,
                        1,
                        LLM_SHARED_INTER,
                        LLM_DIM,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.normed)?,
                        m.shared_up.view(),
                        None,
                        scratch.arena.view(scratch.shared_up)?,
                        1,
                        LLM_SHARED_INTER,
                        LLM_DIM,
                    )?;
                    ops::swiglu_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.shared_gate)?,
                        scratch.arena.view(scratch.shared_up)?,
                        scratch.arena.view(scratch.shared_gate)?,
                        LLM_SHARED_INTER,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.shared_gate)?,
                        m.shared_down.view(),
                        None,
                        scratch.arena.view(scratch.shared_out)?,
                        1,
                        LLM_DIM,
                        LLM_SHARED_INTER,
                    )?;

                    ops::moe_router_topk6(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.normed)?,
                        m.router_w.view(),
                        scratch.arena.view(scratch.topk_idx)?,
                        scratch.arena.view(scratch.topk_w)?,
                        1,
                        LLM_DIM,
                        LLM_NUM_EXPERTS,
                        LLM_TOP_K,
                    )?;
                    ops::moe_gate_up_swiglu(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.normed)?,
                        &m.experts_gate,
                        &m.experts_up,
                        scratch.arena.view(scratch.topk_idx)?,
                        scratch.arena.view(scratch.moe_inter)?,
                        1,
                        LLM_DIM,
                        LLM_MOE_INTER,
                        LLM_NUM_EXPERTS,
                        LLM_TOP_K,
                    )?;
                    ops::moe_down_combine(
                        ctx,
                        &mut batch,
                        scratch.arena.view(scratch.moe_inter)?,
                        &m.experts_down,
                        scratch.arena.view(scratch.topk_idx)?,
                        scratch.arena.view(scratch.topk_w)?,
                        scratch.arena.view(scratch.shared_out)?,
                        scratch.arena.view(scratch.hidden)?,
                        1,
                        LLM_DIM,
                        LLM_MOE_INTER,
                        LLM_NUM_EXPERTS,
                        LLM_TOP_K,
                    )?;
                }
            }
        }

        // Final norm + lm_head + sampler in the exact same single CommandBuffer!
        ops::rms_norm_bf16(
            ctx,
            &mut batch,
            scratch.arena.view(scratch.hidden)?,
            self.final_norm.view(),
            scratch.arena.view(scratch.normed)?,
            1,
            LLM_DIM,
            LLM_RMS_EPS,
        )?;
        ops::linear_weight(
            ctx,
            &mut batch,
            scratch.arena.view(scratch.normed)?,
            &self.lm_head,
            scratch.arena.view(scratch.logits_bf16)?,
            1,
        )?;

        kv.cur_len = kv_len;

        if temperature <= 0.0 {
            ops::argmax_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.logits_bf16)?,
                scratch.arena.view(scratch.argmax_vals)?,
                scratch.arena.view(scratch.argmax_ids)?,
                scratch.token_out.view(),
                LLM_VOCAB_SIZE,
            )?;
            batch.commit_and_wait()?;
            Ok(scratch.token_out.to_vec::<u32>()?[0])
        } else {
            ops::logits_bf16_to_f32(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.logits_bf16)?,
                scratch.logits_f32.view(),
                LLM_VOCAB_SIZE,
            )?;
            batch.commit_and_wait()?;
            let logits = scratch.logits_f32.to_vec::<f32>()?;
            Ok(sample_top_p(&logits, temperature, top_p, rng))
        }
    }

    /// Reads the `f32` logits from the most recent `prefill` / `decode_step` when needed for tests.
    ///
    /// # Errors
    ///
    /// Propagates Metal execution or read errors.
    pub fn read_last_logits_f32(
        &self,
        ctx: &MetalContext,
        scratch: &DecodeScratch,
    ) -> Result<Vec<f32>> {
        let mut batch = ctx.begin_batch()?;
        ops::logits_bf16_to_f32(
            ctx,
            &mut batch,
            scratch.arena.view(scratch.logits_bf16)?,
            scratch.logits_f32.view(),
            LLM_VOCAB_SIZE,
        )?;
        batch.commit_and_wait()?;
        Ok(scratch.logits_f32.to_vec::<f32>()?)
    }
}

/// Builds a deterministic RNG for sampling.
#[must_use]
pub fn make_rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_os_rng(),
    }
}

fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng: &mut StdRng) -> u32 {
    let inv_t = 1.0 / temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    // Filter to top-256 candidates before sorting to keep CPU sampling < 0.2 ms.
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    let threshold = max_l - 20.0 * temperature;
    for (idx, &v) in logits.iter().enumerate() {
        if v >= threshold {
            cands.push((idx as u32, ((v - max_l) * inv_t).exp()));
        }
    }
    if cands.is_empty() {
        return 0;
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let total_prob: f32 = cands.iter().map(|c| c.1).sum();
    let cutoff = total_prob * top_p;
    let mut cum = 0.0f32;
    let mut kept = 0usize;
    for c in &cands {
        cum += c.1;
        kept += 1;
        if cum >= cutoff {
            break;
        }
    }
    let slice = &cands[..kept.max(1)];
    let norm: f32 = slice.iter().map(|c| c.1).sum();
    let mut r = rng.random::<f32>() * norm;
    for &(id, p) in slice {
        r -= p;
        if r <= 0.0 {
            return id;
        }
    }
    slice[0].0
}
