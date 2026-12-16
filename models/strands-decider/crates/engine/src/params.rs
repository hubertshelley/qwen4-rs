//! `#[repr(C)]` parameter structs shared identically across Rust, Metal (`gemma4_decider.metal`),
//! and CUDA (`gemma4_decider.cu`) (`clade:RFC-135`).

/// Parameters for BF16 linear / GEMM (`out[m, n] = x[m, k] @ w[n, k]^T`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GemmParams {
    /// Input rows `M`.
    pub m: u32,
    /// Output columns `N`.
    pub n: u32,
    /// Inner dimension `K`.
    pub k: u32,
    /// Optional output multiplier (set to `1.0` normally, or `D^-0.5` for PLE model projection).
    pub scale: f32,
}

/// Parameters for Gemma 4 RMSNorm (`with_weight = 1` or parameter-free `0` for `v_norm`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// `1` if multiplying by weight `w`, `0` for parameter-free `v_norm`.
    pub has_weight: u32,
    /// Epsilon (`1e-6`).
    pub eps: f32,
}

/// Parameters for scaled BF16 embedding gather (`out[s, d] = table[ids[s], d] * scale`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedGatherParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Row width `D` (`hidden_size` or `num_layers * ple_dim`).
    pub d: u32,
    /// Vocabulary size `V`.
    pub vocab: u32,
    /// Scaling factor (`sqrt(hidden_size)` or `sqrt(ple_dim)`).
    pub scale: f32,
}

/// Parameters for fused PLE combine + layer-major transpose:
/// `out[l, s, p] = (RMSNorm(ctx[s, l*P + p], norm_w) + tok[s, l*P + p]) * inv_sqrt2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleCombineParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Number of layers `L`.
    pub num_layers: u32,
    /// Per-layer embedding width `P` (`256`).
    pub ple_dim: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Parameters for in-place half-rotated RoPE (`rotate_half`) on `[S, H, D]` using `pos_ids[s]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RopeParamsGpu {
    /// Number of token rows `S`.
    pub s: u32,
    /// Number of heads `H`.
    pub heads: u32,
    /// Head dimension `D` (`256` or `512`).
    pub head_dim: u32,
    /// Unused padding for 16-byte alignment.
    pub _pad: u32,
}

/// Parameters for single-pass `prefix_bidir` SDPA (`scale = 1.0`, no causal mask, no window):
/// - If `split == 0`: every query `[0..q_len)` attends to every key `[0..kv_len)` (used for
///   state-only pass AND sliced single-question KV-shared layers where `q_len = 1`).
/// - If `split > 0`: queries `< split` attend to keys `[0..split)`; queries `>= split` attend to
///   keys `[0..kv_len)` (`StateSplit`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrefixBidirSdpaParams {
    /// Number of query positions `q_len`.
    pub q_len: u32,
    /// Number of key/value positions `kv_len`.
    pub kv_len: u32,
    /// Number of query heads `H_q`.
    pub n_heads: u32,
    /// Number of KV heads `H_kv`.
    pub kv_heads: u32,
    /// Head dimension (`256` or `512`).
    pub head_dim: u32,
    /// `StateSplit` boundary (`0` = full bidirectional over `[0..kv_len)`).
    pub split: u32,
    /// Softmax attention scale (`1.0` for Gemma 4).
    pub scale: f32,
    /// Unused padding for 16-byte alignment.
    pub _pad: u32,
}

/// Parameters for zero-copy multi-question shared-prefix bidirectional SDPA:
/// Each query `t in 0..total_q_tokens` belongs to question `r = q_owner[t]` whose question tokens
/// occupy `[q_start[r] .. q_start[r] + q_len[r])` in `(k_q, v_q)`.
/// Every query attends bidirectionally to BOTH `k_state[0..state_len)` AND its own question's
/// `k_q[q_start[r]..q_start[r] + q_len[r])` with ZERO state KV duplication and ZERO cross-question
/// leakage!
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SharedPrefixSdpaParams {
    /// Total query tokens (`sum(q_len)` before KV-shared slice, or `Q` after slice).
    pub total_q_tokens: u32,
    /// Shared state prefix length `S_state`.
    pub state_len: u32,
    /// Number of query heads `H_q`.
    pub n_heads: u32,
    /// Number of KV heads `H_kv`.
    pub kv_heads: u32,
    /// Head dimension (`256` or `512`).
    pub head_dim: u32,
    /// Softmax attention scale (`1.0` for Gemma 4).
    pub scale: f32,
    /// Padding for 16-byte alignment.
    pub _pad0: u32,
    /// Padding for 16-byte alignment.
    pub _pad1: u32,
}

/// Parameters for elementwise kernels (`geglu_mul`, `residual_add`, `scale_inplace`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ElemParams {
    /// Total element count.
    pub count: u32,
    /// Optional scalar factor (e.g., `layer_scalar`).
    pub scalar: f32,
    /// Padding for 16-byte alignment.
    pub _pad0: u32,
    /// Padding for 16-byte alignment.
    pub _pad1: u32,
}

/// Parameters for row gather (`out[i, d] = src[row_indices[i], d]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GatherRowsParams {
    /// Number of rows to extract (`Q`).
    pub num_rows: u32,
    /// Row width `D`.
    pub width: u32,
    /// Layer stride in elements when gathering `[L, S, P]` -> `[L, Q, P]` (`src_s * width`).
    pub src_layer_stride: u32,
    /// Destination layer stride (`num_rows * width`).
    pub dst_layer_stride: u32,
}
