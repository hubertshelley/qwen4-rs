//! Wan 2.2 3D Diffusion Transformer (`Wan2.2-I2V-A14B`, `Wan2.2-T2V-A14B`, `Wan2.2-TI2V-5B`) with
//! native FP8 (`F8E4M3`) projections, 3D Factorized RoPE, AdaLN-Zero modulation, Cross-Attention,
//! and MoE high-noise / low-noise expert switching (`specs/wan-2.2-fp8-design.md`, §2.2).
#![forbid(unsafe_code)]

use std::path::PathBuf;

use half::bf16;
use tensa_core::SafetensorsRepo;
use wan_core::{
    Result, SharedBuffer, WanDitConfig, WanError, WanExpertSlot, WanGpu, WanLinear, WanLoraSet,
    build_wan_rope_3d_tables, select_moe_expert, sinusoidal_timestep_embedding,
};

#[allow(clippy::too_many_arguments)]
fn encode_split_adaln(
    gpu: &WanGpu,
    batch: &wan_core::ScopedBatch,
    x_buf: &SharedBuffer,
    out_buf: &SharedBuffer,
    mod_t: &SharedBuffer,
    mod_zero: Option<&SharedBuffer>,
    shift_slot: usize,
    scale_slot: usize,
    seq_len: usize,
    zero_prefix: usize,
    d: usize,
    eps: f32,
) -> Result<()> {
    let shift_t = mod_t.subslice(shift_slot * d * 4, d * 4)?;
    let scale_t = mod_t.subslice(scale_slot * d * 4, d * 4)?;
    if let Some(mz) = mod_zero
        && zero_prefix > 0
        && zero_prefix < seq_len
    {
        let shift_z = mz.subslice(shift_slot * d * 4, d * 4)?;
        let scale_z = mz.subslice(scale_slot * d * 4, d * 4)?;
        let z_bytes = zero_prefix * d * 2;
        let r_bytes = (seq_len - zero_prefix) * d * 2;
        gpu.adaln_modulate_bf16(
            batch,
            x_buf.subslice(0, z_bytes)?,
            shift_z,
            scale_z,
            out_buf.subslice(0, z_bytes)?,
            zero_prefix,
            d,
            eps,
        )?;
        gpu.adaln_modulate_bf16(
            batch,
            x_buf.subslice(z_bytes, r_bytes)?,
            shift_t,
            scale_t,
            out_buf.subslice(z_bytes, r_bytes)?,
            seq_len - zero_prefix,
            d,
            eps,
        )?;
    } else {
        gpu.adaln_modulate_bf16(
            batch,
            x_buf.as_slice(),
            shift_t,
            scale_t,
            out_buf.as_slice(),
            seq_len,
            d,
            eps,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_split_gate(
    gpu: &WanGpu,
    batch: &wan_core::ScopedBatch,
    x_buf: &SharedBuffer,
    h_buf: &SharedBuffer,
    mod_t: &SharedBuffer,
    mod_zero: Option<&SharedBuffer>,
    gate_slot: usize,
    seq_len: usize,
    zero_prefix: usize,
    d: usize,
) -> Result<()> {
    let gate_t = mod_t.subslice(gate_slot * d * 4, d * 4)?;
    if let Some(mz) = mod_zero
        && zero_prefix > 0
        && zero_prefix < seq_len
    {
        let gate_z = mz.subslice(gate_slot * d * 4, d * 4)?;
        let z_bytes = zero_prefix * d * 2;
        let r_bytes = (seq_len - zero_prefix) * d * 2;
        gpu.gate_residual_bf16(
            batch,
            x_buf.subslice(0, z_bytes)?,
            h_buf.subslice(0, z_bytes)?,
            gate_z,
            zero_prefix,
            d,
        )?;
        gpu.gate_residual_bf16(
            batch,
            x_buf.subslice(z_bytes, r_bytes)?,
            h_buf.subslice(z_bytes, r_bytes)?,
            gate_t,
            seq_len - zero_prefix,
            d,
        )?;
    } else {
        gpu.gate_residual_bf16(
            batch,
            x_buf.as_slice(),
            h_buf.as_slice(),
            gate_t,
            seq_len,
            d,
        )?;
    }
    Ok(())
}

/// One Wan 2.2 transformer block (`blocks.{i}`).
#[derive(Debug)]
pub struct WanDitBlock {
    /// Block modulation parameter `[6, dim]` in `f32` (`shift_msa, scale_msa, gate_msa, shift_mlp,
    /// scale_mlp, gate_mlp`).
    pub modulation: Vec<f32>,
    /// Self-attention projections & full-dim Q/K RMSNorms.
    pub self_q: WanLinear,
    /// Self-attention K projection.
    pub self_k: WanLinear,
    /// Self-attention V projection.
    pub self_v: WanLinear,
    /// Self-attention O projection.
    pub self_o: WanLinear,
    /// Self-attention Q RMSNorm weight `[dim]` (BF16).
    pub self_norm_q: SharedBuffer,
    /// Self-attention K RMSNorm weight `[dim]` (BF16).
    pub self_norm_k: SharedBuffer,
    /// Cross-attention affine LayerNorm weight `[dim]` (BF16).
    pub norm3_weight: SharedBuffer,
    /// Cross-attention affine LayerNorm bias `[dim]` (BF16).
    pub norm3_bias: SharedBuffer,
    /// Cross-attention Q projection.
    pub cross_q: WanLinear,
    /// Cross-attention K projection.
    pub cross_k: WanLinear,
    /// Cross-attention V projection.
    pub cross_v: WanLinear,
    /// Cross-attention O projection.
    pub cross_o: WanLinear,
    /// Cross-attention Q RMSNorm weight `[dim]` (BF16).
    pub cross_norm_q: SharedBuffer,
    /// Cross-attention K RMSNorm weight `[dim]` (BF16).
    pub cross_norm_k: SharedBuffer,
    /// FFN expansion (`dim -> ffn_dim`).
    pub ffn_0: WanLinear,
    /// FFN projection (`ffn_dim -> dim`).
    pub ffn_2: WanLinear,
}

impl WanDitBlock {
    /// Loads block `layer_idx` from a ComfyUI/official Wan 2.2 safetensors repo.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] if any required tensor is missing.
    pub fn load(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        layer_idx: usize,
        lora: Option<&WanLoraSet>,
    ) -> Result<Self> {
        let p = format!("blocks.{layer_idx}");
        let modulation = repo.load_f32_vec(&format!("{p}.modulation"))?;
        let self_q = WanLinear::load(gpu, repo, &format!("{p}.self_attn.q"), lora)?;
        let self_k = WanLinear::load(gpu, repo, &format!("{p}.self_attn.k"), lora)?;
        let self_v = WanLinear::load(gpu, repo, &format!("{p}.self_attn.v"), lora)?;
        let self_o = WanLinear::load(gpu, repo, &format!("{p}.self_attn.o"), lora)?;
        let self_norm_q = gpu.buffer_from_f32_as_bf16(
            &repo.load_f32_vec(&format!("{p}.self_attn.norm_q.weight"))?,
        )?;
        let self_norm_k = gpu.buffer_from_f32_as_bf16(
            &repo.load_f32_vec(&format!("{p}.self_attn.norm_k.weight"))?,
        )?;

        let norm3_weight =
            gpu.buffer_from_f32_as_bf16(&repo.load_f32_vec(&format!("{p}.norm3.weight"))?)?;
        let norm3_bias =
            gpu.buffer_from_f32_as_bf16(&repo.load_f32_vec(&format!("{p}.norm3.bias"))?)?;

        let cross_q = WanLinear::load(gpu, repo, &format!("{p}.cross_attn.q"), lora)?;
        let cross_k = WanLinear::load(gpu, repo, &format!("{p}.cross_attn.k"), lora)?;
        let cross_v = WanLinear::load(gpu, repo, &format!("{p}.cross_attn.v"), lora)?;
        let cross_o = WanLinear::load(gpu, repo, &format!("{p}.cross_attn.o"), lora)?;
        let cross_norm_q = gpu.buffer_from_f32_as_bf16(
            &repo.load_f32_vec(&format!("{p}.cross_attn.norm_q.weight"))?,
        )?;
        let cross_norm_k = gpu.buffer_from_f32_as_bf16(
            &repo.load_f32_vec(&format!("{p}.cross_attn.norm_k.weight"))?,
        )?;

        let ffn_0 = WanLinear::load(gpu, repo, &format!("{p}.ffn.0"), lora)?;
        let ffn_2 = WanLinear::load(gpu, repo, &format!("{p}.ffn.2"), lora)?;

        Ok(Self {
            modulation,
            self_q,
            self_k,
            self_v,
            self_o,
            self_norm_q,
            self_norm_k,
            norm3_weight,
            norm3_bias,
            cross_q,
            cross_k,
            cross_v,
            cross_o,
            cross_norm_q,
            cross_norm_k,
            ffn_0,
            ffn_2,
        })
    }

    /// Runs one Wan 2.2 transformer block in-place on `x_buf` (`[seq_len, dim]` BF16) given
    /// `ctx_buf` (`[text_len, dim]` BF16), precomputed 3D RoPE tables, and `e0` (`[6, dim]` FP32
    /// timestep projection).
    ///
    /// # Errors
    /// Returns [`WanError`] on GPU execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_place(
        &self,
        gpu: &WanGpu,
        cfg: &WanDitConfig,
        x_buf: &SharedBuffer,
        ctx_buf: &SharedBuffer,
        cos_buf: &SharedBuffer,
        sin_buf: &SharedBuffer,
        e0_f32: &[f32],
        e0_zero_f32: Option<&[f32]>,
        zero_prefix: usize,
        seq_len: usize,
        text_len: usize,
        scratch: &WanDitScratch,
    ) -> Result<()> {
        let d = cfg.dim;
        let ffn_d = cfg.ffn_dim;
        let scale = (cfg.head_dim as f32).sqrt().recip();

        // Compute block modulation vectors `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
        // gate_mlp)` = `self.modulation + e0` in FP32 and upload `[6, dim]` once.
        let mut mod_vecs = vec![0.0_f32; 6 * d];
        for i in 0..6 * d {
            mod_vecs[i] = self.modulation[i] + e0_f32[i];
        }
        let mod_buf = gpu.buffer_from_slice(&mod_vecs)?;
        let mod_zero_buf = match e0_zero_f32 {
            Some(ez) if zero_prefix > 0 && zero_prefix < seq_len => {
                let mut mz = vec![0.0_f32; 6 * d];
                for i in 0..6 * d {
                    mz[i] = self.modulation[i] + ez[i];
                }
                Some(gpu.buffer_from_slice(&mz)?)
            }
            _ => None,
        };

        #[cfg(feature = "cuda")]
        if gpu.has_native_fp8_tensor_cores() {
            return self.forward_in_place_cuda_fp8(
                gpu,
                cfg,
                x_buf,
                ctx_buf,
                cos_buf,
                sin_buf,
                &mod_buf,
                mod_zero_buf.as_ref(),
                zero_prefix,
                seq_len,
                text_len,
                scratch,
            );
        }

        let batch = gpu.begin_batch()?;

        // 1. Self-Attention: AdaLN(x) -> Q/K/V -> RMSNorm(Q,K) -> 3D RoPE(Q,K) -> SDPA -> O -> gate
        //    residual
        encode_split_adaln(
            gpu,
            &batch,
            x_buf,
            &scratch.norm,
            &mod_buf,
            mod_zero_buf.as_ref(),
            0,
            1,
            seq_len,
            zero_prefix,
            d,
            cfg.eps,
        )?;
        self.self_q.forward(
            gpu,
            &batch,
            scratch.norm.as_slice(),
            scratch.q.as_slice(),
            seq_len,
        )?;
        self.self_k.forward(
            gpu,
            &batch,
            scratch.norm.as_slice(),
            scratch.k.as_slice(),
            seq_len,
        )?;
        self.self_v.forward(
            gpu,
            &batch,
            scratch.norm.as_slice(),
            scratch.v.as_slice(),
            seq_len,
        )?;
        gpu.rmsnorm_bf16(
            &batch,
            scratch.q.as_slice(),
            &self.self_norm_q,
            scratch.q.as_slice(),
            seq_len,
            d,
            cfg.eps,
        )?;
        gpu.rmsnorm_bf16(
            &batch,
            scratch.k.as_slice(),
            &self.self_norm_k,
            scratch.k.as_slice(),
            seq_len,
            d,
            cfg.eps,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            scratch.q.as_slice(),
            cos_buf,
            sin_buf,
            seq_len,
            cfg.num_heads,
            cfg.head_dim,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            scratch.k.as_slice(),
            cos_buf,
            sin_buf,
            seq_len,
            cfg.num_heads,
            cfg.head_dim,
        )?;
        gpu.sdpa_bf16(
            &batch,
            scratch.q.as_slice(),
            scratch.k.as_slice(),
            scratch.v.as_slice(),
            None,
            None,
            scratch.attn.as_slice(),
            seq_len,
            seq_len,
            cfg.num_heads,
            cfg.head_dim,
            scale,
        )?;
        self.self_o.forward(
            gpu,
            &batch,
            scratch.attn.as_slice(),
            scratch.proj.as_slice(),
            seq_len,
        )?;
        encode_split_gate(
            gpu,
            &batch,
            x_buf,
            &scratch.proj,
            &mod_buf,
            mod_zero_buf.as_ref(),
            2,
            seq_len,
            zero_prefix,
            d,
        )?;

        // 2. Cross-Attention: norm3(x) -> Q(x), K/V(ctx) -> RMSNorm(Q,K) -> SDPA -> O -> residual
        gpu.layernorm_bf16(
            &batch,
            x_buf.as_slice(),
            Some(&self.norm3_weight),
            Some(&self.norm3_bias),
            scratch.norm.as_slice(),
            seq_len,
            d,
            cfg.eps,
        )?;
        self.cross_q.forward(
            gpu,
            &batch,
            scratch.norm.as_slice(),
            scratch.q.as_slice(),
            seq_len,
        )?;
        self.cross_k.forward(
            gpu,
            &batch,
            ctx_buf.as_slice(),
            scratch.ctx_k.as_slice(),
            text_len,
        )?;
        self.cross_v.forward(
            gpu,
            &batch,
            ctx_buf.as_slice(),
            scratch.ctx_v.as_slice(),
            text_len,
        )?;
        gpu.rmsnorm_bf16(
            &batch,
            scratch.q.as_slice(),
            &self.cross_norm_q,
            scratch.q.as_slice(),
            seq_len,
            d,
            cfg.eps,
        )?;
        gpu.rmsnorm_bf16(
            &batch,
            scratch.ctx_k.as_slice(),
            &self.cross_norm_k,
            scratch.ctx_k.as_slice(),
            text_len,
            d,
            cfg.eps,
        )?;
        gpu.sdpa_bf16(
            &batch,
            scratch.q.as_slice(),
            scratch.ctx_k.as_slice(),
            scratch.ctx_v.as_slice(),
            None,
            None,
            scratch.attn.as_slice(),
            seq_len,
            text_len,
            cfg.num_heads,
            cfg.head_dim,
            scale,
        )?;
        self.cross_o.forward(
            gpu,
            &batch,
            scratch.attn.as_slice(),
            scratch.proj.as_slice(),
            seq_len,
        )?;
        gpu.add_bf16(
            &batch,
            x_buf.as_slice(),
            scratch.proj.as_slice(),
            x_buf.as_slice(),
            seq_len * d,
        )?;

        // 3. Feed-Forward: AdaLN(x) -> ffn.0 -> GELU(tanh) -> ffn.2 -> gate residual
        encode_split_adaln(
            gpu,
            &batch,
            x_buf,
            &scratch.norm,
            &mod_buf,
            mod_zero_buf.as_ref(),
            3,
            4,
            seq_len,
            zero_prefix,
            d,
            cfg.eps,
        )?;
        self.ffn_0.forward(
            gpu,
            &batch,
            scratch.norm.as_slice(),
            scratch.ffn.as_slice(),
            seq_len,
        )?;
        gpu.gelu_tanh_bf16(
            &batch,
            scratch.ffn.as_slice(),
            scratch.ffn.as_slice(),
            seq_len * ffn_d,
        )?;
        self.ffn_2.forward(
            gpu,
            &batch,
            scratch.ffn.as_slice(),
            scratch.proj.as_slice(),
            seq_len,
        )?;
        encode_split_gate(
            gpu,
            &batch,
            x_buf,
            &scratch.proj,
            &mod_buf,
            mod_zero_buf.as_ref(),
            5,
            seq_len,
            zero_prefix,
            d,
        )?;

        batch.commit_and_wait()?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_in_place_cuda_fp8(
        &self,
        gpu: &WanGpu,
        cfg: &WanDitConfig,
        x_buf: &SharedBuffer,
        ctx_buf: &SharedBuffer,
        cos_buf: &SharedBuffer,
        sin_buf: &SharedBuffer,
        mod_buf: &SharedBuffer,
        mod_zero_buf: Option<&SharedBuffer>,
        zero_prefix: usize,
        seq_len: usize,
        text_len: usize,
        scratch: &WanDitScratch,
    ) -> Result<()> {
        let d = cfg.dim;
        let ffn_d = cfg.ffn_dim;
        let scale = (cfg.head_dim as f32).sqrt().recip();

        // 1. Self-Attention: AdaLN(x) + dynamic FP8 quant once -> Q/K/V via cuBLASLt FP8 Tensor
        //    Cores
        let batch = gpu.begin_batch()?;
        encode_split_adaln(
            gpu,
            &batch,
            x_buf,
            &scratch.norm,
            mod_buf,
            mod_zero_buf,
            0,
            1,
            seq_len,
            zero_prefix,
            d,
            cfg.eps,
        )?;
        gpu.ops().bf16_quant_to_fp8_dynamic(
            &batch,
            scratch.norm.as_slice(),
            scratch.x_scale.as_slice(),
            scratch.x_fp8.as_slice(),
            seq_len * d,
        )?;
        let _ = batch.commit_async();

        self.self_q.forward_fast_fp8_prequantized(
            gpu,
            &scratch.norm,
            &scratch.x_fp8,
            &scratch.x_scale,
            &scratch.q,
            seq_len,
        )?;
        self.self_k.forward_fast_fp8_prequantized(
            gpu,
            &scratch.norm,
            &scratch.x_fp8,
            &scratch.x_scale,
            &scratch.k,
            seq_len,
        )?;
        self.self_v.forward_fast_fp8_prequantized(
            gpu,
            &scratch.norm,
            &scratch.x_fp8,
            &scratch.x_scale,
            &scratch.v,
            seq_len,
        )?;

        let batch = gpu.begin_batch()?;
        gpu.rmsnorm_bf16(
            &batch,
            scratch.q.as_slice(),
            &self.self_norm_q,
            scratch.q.as_slice(),
            seq_len,
            d,
            cfg.eps,
        )?;
        gpu.rmsnorm_bf16(
            &batch,
            scratch.k.as_slice(),
            &self.self_norm_k,
            scratch.k.as_slice(),
            seq_len,
            d,
            cfg.eps,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            scratch.q.as_slice(),
            cos_buf,
            sin_buf,
            seq_len,
            cfg.num_heads,
            cfg.head_dim,
        )?;
        gpu.rope_3d_bf16(
            &batch,
            scratch.k.as_slice(),
            cos_buf,
            sin_buf,
            seq_len,
            cfg.num_heads,
            cfg.head_dim,
        )?;
        gpu.sdpa_bf16(
            &batch,
            scratch.q.as_slice(),
            scratch.k.as_slice(),
            scratch.v.as_slice(),
            None,
            None,
            scratch.attn.as_slice(),
            seq_len,
            seq_len,
            cfg.num_heads,
            cfg.head_dim,
            scale,
        )?;
        let _ = batch.commit_async();

        self.self_o.forward_fast_fp8_stream(
            gpu,
            &scratch.attn,
            &scratch.proj,
            &scratch.x_fp8,
            &scratch.x_scale,
            seq_len,
        )?;

        // 2. Cross-Attention: gate residual + norm3(x) -> Q(x), K/V(ctx)
        let batch = gpu.begin_batch()?;
        encode_split_gate(
            gpu,
            &batch,
            x_buf,
            &scratch.proj,
            mod_buf,
            mod_zero_buf,
            2,
            seq_len,
            zero_prefix,
            d,
        )?;
        gpu.layernorm_bf16(
            &batch,
            x_buf.as_slice(),
            Some(&self.norm3_weight),
            Some(&self.norm3_bias),
            scratch.norm.as_slice(),
            seq_len,
            d,
            cfg.eps,
        )?;
        let _ = batch.commit_async();

        self.cross_q.forward_fast_fp8_stream(
            gpu,
            &scratch.norm,
            &scratch.q,
            &scratch.x_fp8,
            &scratch.x_scale,
            seq_len,
        )?;

        let batch = gpu.begin_batch()?;
        gpu.ops().bf16_quant_to_fp8_dynamic(
            &batch,
            ctx_buf.as_slice(),
            scratch.x_scale.as_slice(),
            scratch.x_fp8.as_slice(),
            text_len * d,
        )?;
        let _ = batch.commit_async();

        self.cross_k.forward_fast_fp8_prequantized(
            gpu,
            ctx_buf,
            &scratch.x_fp8,
            &scratch.x_scale,
            &scratch.ctx_k,
            text_len,
        )?;
        self.cross_v.forward_fast_fp8_prequantized(
            gpu,
            ctx_buf,
            &scratch.x_fp8,
            &scratch.x_scale,
            &scratch.ctx_v,
            text_len,
        )?;

        let batch = gpu.begin_batch()?;
        gpu.rmsnorm_bf16(
            &batch,
            scratch.q.as_slice(),
            &self.cross_norm_q,
            scratch.q.as_slice(),
            seq_len,
            d,
            cfg.eps,
        )?;
        gpu.rmsnorm_bf16(
            &batch,
            scratch.ctx_k.as_slice(),
            &self.cross_norm_k,
            scratch.ctx_k.as_slice(),
            text_len,
            d,
            cfg.eps,
        )?;
        gpu.sdpa_bf16(
            &batch,
            scratch.q.as_slice(),
            scratch.ctx_k.as_slice(),
            scratch.ctx_v.as_slice(),
            None,
            None,
            scratch.attn.as_slice(),
            seq_len,
            text_len,
            cfg.num_heads,
            cfg.head_dim,
            scale,
        )?;
        let _ = batch.commit_async();

        self.cross_o.forward_fast_fp8_stream(
            gpu,
            &scratch.attn,
            &scratch.proj,
            &scratch.x_fp8,
            &scratch.x_scale,
            seq_len,
        )?;

        // 3. Feed-Forward: residual + AdaLN -> ffn.0 -> GELU -> ffn.2 -> gate residual
        let batch = gpu.begin_batch()?;
        gpu.add_bf16(
            &batch,
            x_buf.as_slice(),
            scratch.proj.as_slice(),
            x_buf.as_slice(),
            seq_len * d,
        )?;
        encode_split_adaln(
            gpu,
            &batch,
            x_buf,
            &scratch.norm,
            mod_buf,
            mod_zero_buf,
            3,
            4,
            seq_len,
            zero_prefix,
            d,
            cfg.eps,
        )?;
        let _ = batch.commit_async();

        self.ffn_0.forward_fast_fp8_stream(
            gpu,
            &scratch.norm,
            &scratch.ffn,
            &scratch.x_fp8,
            &scratch.x_scale,
            seq_len,
        )?;

        let batch = gpu.begin_batch()?;
        gpu.gelu_tanh_bf16(
            &batch,
            scratch.ffn.as_slice(),
            scratch.ffn.as_slice(),
            seq_len * ffn_d,
        )?;
        let _ = batch.commit_async();

        self.ffn_2.forward_fast_fp8_stream(
            gpu,
            &scratch.ffn,
            &scratch.proj,
            &scratch.x_fp8,
            &scratch.x_scale,
            seq_len,
        )?;

        let batch = gpu.begin_batch()?;
        encode_split_gate(
            gpu,
            &batch,
            x_buf,
            &scratch.proj,
            mod_buf,
            mod_zero_buf,
            5,
            seq_len,
            zero_prefix,
            d,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Total GPU memory bytes held by this block.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.self_q.memory_bytes()
            + self.self_k.memory_bytes()
            + self.self_v.memory_bytes()
            + self.self_o.memory_bytes()
            + self.self_norm_q.byte_len()
            + self.self_norm_k.byte_len()
            + self.norm3_weight.byte_len()
            + self.norm3_bias.byte_len()
            + self.cross_q.memory_bytes()
            + self.cross_k.memory_bytes()
            + self.cross_v.memory_bytes()
            + self.cross_o.memory_bytes()
            + self.cross_norm_q.byte_len()
            + self.cross_norm_k.byte_len()
            + self.ffn_0.memory_bytes()
            + self.ffn_2.memory_bytes()
    }
}

/// Reusable GPU scratch buffers shared across all 30/40 Wan DiT blocks during one forward pass.
#[derive(Debug)]
pub struct WanDitScratch {
    /// `[seq_len, dim]` BF16 normalized hidden state.
    pub norm: SharedBuffer,
    /// `[seq_len, dim]` BF16 Q buffer.
    pub q: SharedBuffer,
    /// `[seq_len, dim]` BF16 K buffer.
    pub k: SharedBuffer,
    /// `[seq_len, dim]` BF16 V buffer.
    pub v: SharedBuffer,
    /// `[seq_len, dim]` BF16 attention output buffer.
    pub attn: SharedBuffer,
    /// `[seq_len, dim]` BF16 projection output buffer.
    pub proj: SharedBuffer,
    /// `[text_len, dim]` BF16 cross-attention K buffer.
    pub ctx_k: SharedBuffer,
    /// `[text_len, dim]` BF16 cross-attention V buffer.
    pub ctx_v: SharedBuffer,
    /// `[seq_len, ffn_dim]` BF16 FFN intermediate buffer.
    pub ffn: SharedBuffer,
    /// Dynamic FP8 activation scratch buffer for native SM89+ `cublasLtMatmul`.
    #[cfg(feature = "cuda")]
    pub x_fp8: SharedBuffer,
    /// Dynamic FP8 activation scale scratch buffer (`[1]` f32).
    #[cfg(feature = "cuda")]
    pub x_scale: SharedBuffer,
}

impl WanDitScratch {
    /// Allocates reusable scratch buffers for a forward pass of `(seq_len, text_len)`.
    ///
    /// # Errors
    /// Returns [`WanError::Backend`] on GPU allocation failure.
    pub fn alloc(
        gpu: &WanGpu,
        cfg: &WanDitConfig,
        seq_len: usize,
        text_len: usize,
    ) -> Result<Self> {
        let d = cfg.dim;
        Ok(Self {
            norm: gpu.alloc_buffer(seq_len * d * 2)?,
            q: gpu.alloc_buffer(seq_len * d * 2)?,
            k: gpu.alloc_buffer(seq_len * d * 2)?,
            v: gpu.alloc_buffer(seq_len * d * 2)?,
            attn: gpu.alloc_buffer(seq_len * d * 2)?,
            proj: gpu.alloc_buffer(seq_len * d * 2)?,
            ctx_k: gpu.alloc_buffer(text_len * d * 2)?,
            ctx_v: gpu.alloc_buffer(text_len * d * 2)?,
            ffn: gpu.alloc_buffer(seq_len * cfg.ffn_dim * 2)?,
            #[cfg(feature = "cuda")]
            x_fp8: gpu.alloc_buffer(seq_len.max(text_len) * d.max(cfg.ffn_dim))?,
            #[cfg(feature = "cuda")]
            x_scale: gpu.alloc_buffer(16)?,
        })
    }
}

/// Complete single-expert Wan 2.2 DiT model (either high-noise expert, low-noise expert, or
/// unified TI2V-5B model).
#[derive(Debug)]
pub struct WanDitModel {
    cfg: WanDitConfig,
    /// Patchify projection reshaped from `[dim, in_dim, p_t, p_h, p_w]` -> `[dim, in_dim * p_t *
    /// p_h * p_w]`.
    patch_proj: WanLinear,
    time_embed_0: WanLinear,
    time_embed_2: WanLinear,
    time_proj: WanLinear,
    text_embed_0: WanLinear,
    text_embed_2: WanLinear,
    blocks: Vec<WanDitBlock>,
    /// Final head modulation `[2, dim]` (`shift, scale`).
    head_modulation: Vec<f32>,
    head_proj: WanLinear,
}

impl WanDitModel {
    /// Loads a Wan 2.2 DiT checkpoint from safetensors shard(s), optionally merging a distilled
    /// LoRA (`LightX2V` / `CausVid`) directly into the GPU weights.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] on missing or malformed tensors.
    pub fn load(
        gpu: &WanGpu,
        cfg: WanDitConfig,
        paths: &[PathBuf],
        lora: Option<&WanLoraSet>,
    ) -> Result<Self> {
        cfg.validate()?;
        let repo = SafetensorsRepo::open_files(paths)?;

        // Patch embedding: `[dim, in_dim, p_t, p_h, p_w]` -> 2D `[dim, patch_in_features]`.
        let patch_w_f32 = repo.load_f32_vec("patch_embedding.weight")?;
        let patch_b_f32 = repo.load_f32_vec("patch_embedding.bias")?;
        let patch_in = cfg.in_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
        let patch_proj =
            WanLinear::from_f32_as_bf16(gpu, &patch_w_f32, Some(&patch_b_f32), cfg.dim, patch_in)?;

        let time_embed_0 = WanLinear::load(gpu, &repo, "time_embedding.0", lora)?;
        let time_embed_2 = WanLinear::load(gpu, &repo, "time_embedding.2", lora)?;
        let time_proj = WanLinear::load(gpu, &repo, "time_projection.1", lora)?;
        let text_embed_0 = WanLinear::load(gpu, &repo, "text_embedding.0", lora)?;
        let text_embed_2 = WanLinear::load(gpu, &repo, "text_embedding.2", lora)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(WanDitBlock::load(gpu, &repo, i, lora)?);
        }

        let head_modulation = repo.load_f32_vec("head.modulation")?;
        let head_proj = WanLinear::load(gpu, &repo, "head.head", lora)?;

        tracing::info!(
            variant = ?cfg.variant,
            layers = blocks.len(),
            dim = cfg.dim,
            gpu_mib = (patch_proj.memory_bytes()
                + blocks.iter().map(WanDitBlock::memory_bytes).sum::<usize>())
                / (1024 * 1024),
            "loaded Wan 2.2 DiT expert"
        );
        Ok(Self {
            cfg,
            patch_proj,
            time_embed_0,
            time_embed_2,
            time_proj,
            text_embed_0,
            text_embed_2,
            blocks,
            head_modulation,
            head_proj,
        })
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &WanDitConfig {
        &self.cfg
    }

    /// Total GPU memory bytes held by this DiT expert.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.patch_proj.memory_bytes()
            + self.time_embed_0.memory_bytes()
            + self.time_embed_2.memory_bytes()
            + self.time_proj.memory_bytes()
            + self.text_embed_0.memory_bytes()
            + self.text_embed_2.memory_bytes()
            + self.head_proj.memory_bytes()
            + self
                .blocks
                .iter()
                .map(WanDitBlock::memory_bytes)
                .sum::<usize>()
    }

    /// Runs one DiT forward pass predicting flow velocity `[out_dim, t_lat, h_lat, w_lat]` from
    /// input latent `[in_dim, t_lat, h_lat, w_lat]`, continuous timestep `t ∈ [0, 1000]`, and
    /// UMT5 text embeddings `[text_len, 4096]` (BF16 on GPU).
    ///
    /// # Errors
    /// Returns [`WanError`] on shape mismatch or GPU failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        gpu: &WanGpu,
        latent_in: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        timestep: f32,
        text_embeds_bf16: &SharedBuffer,
        text_len: usize,
    ) -> Result<Vec<f32>> {
        self.forward_with_options(
            gpu,
            latent_in,
            t_lat,
            h_lat,
            w_lat,
            timestep,
            text_embeds_bf16,
            text_len,
            false,
        )
    }

    /// Runs one DiT forward pass with optional `first_frame_zero_t` (`true` for `Wan2.2-TI2V-5B`
    /// I2V mode, where latent frame `0` tokens receive `t = 0.0` while frames `1..` receive
    /// `timestep`, matching `WanTI2V.i2v`).
    ///
    /// # Errors
    /// Returns [`WanError`] on shape mismatch or GPU failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_options(
        &self,
        gpu: &WanGpu,
        latent_in: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        timestep: f32,
        text_embeds_bf16: &SharedBuffer,
        text_len: usize,
        first_frame_zero_t: bool,
    ) -> Result<Vec<f32>> {
        let [pt, ph, pw] = self.cfg.patch_size;
        if !t_lat.is_multiple_of(pt) || !h_lat.is_multiple_of(ph) || !w_lat.is_multiple_of(pw) {
            return Err(WanError::InvalidInput(format!(
                "latent grid ({t_lat}, {h_lat}, {w_lat}) not divisible by patch_size ({pt}, {ph}, \
                 {pw})"
            )));
        }
        let expected_in = self.cfg.in_dim * t_lat * h_lat * w_lat;
        if latent_in.len() != expected_in {
            return Err(WanError::InvalidInput(format!(
                "latent_in len {} != expected {}",
                latent_in.len(),
                expected_in
            )));
        }

        let gt = t_lat / pt;
        let gh = h_lat / ph;
        let gw = w_lat / pw;
        let seq_len = gt * gh * gw;
        let d = self.cfg.dim;
        let patch_in = self.cfg.in_dim * pt * ph * pw;

        // 1. Patchify `[in_dim, t_lat, h_lat, w_lat]` -> `[seq_len, patch_in]` in BF16.
        let mut patches_bf16 = vec![0u16; seq_len * patch_in];
        for ti in 0..gt {
            for hi in 0..gh {
                for wi in 0..gw {
                    let tok = (ti * gh + hi) * gw + wi;
                    let dst = &mut patches_bf16[tok * patch_in..(tok + 1) * patch_in];
                    let mut idx = 0;
                    for c in 0..self.cfg.in_dim {
                        for dt in 0..pt {
                            let tt = ti * pt + dt;
                            for dh in 0..ph {
                                let hh = hi * ph + dh;
                                for dw in 0..pw {
                                    let ww = wi * pw + dw;
                                    let src_idx = ((c * t_lat + tt) * h_lat + hh) * w_lat + ww;
                                    dst[idx] = bf16::from_f32(latent_in[src_idx]).to_bits();
                                    idx += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        let patches_buf = gpu.buffer_from_slice(&patches_bf16)?;
        let x_buf = gpu.alloc_buffer(seq_len * d * 2)?;

        // 2. Time embedding: sinusoidal(256) -> Linear(256, d) -> SiLU -> Linear(d, d) (= e) ->
        //    SiLU -> Linear(d, 6*d) (= e0).
        let t_sin = sinusoidal_timestep_embedding(timestep, self.cfg.freq_dim);
        let t_sin_buf = gpu.buffer_from_f32_as_bf16(&t_sin)?;
        let t_mid_buf = gpu.alloc_buffer(d * 2)?;
        let t_emb_buf = gpu.alloc_buffer(d * 2)?;
        let t_act_buf = gpu.alloc_buffer(d * 2)?;
        let e0_buf = gpu.alloc_buffer(6 * d * 2)?;

        // 3. Text embedding: `[text_len, 4096]` -> Linear -> GELU(tanh) -> Linear -> `[text_len,
        //    d]`.
        let ctx_mid_buf = gpu.alloc_buffer(text_len * d * 2)?;
        let ctx_buf = gpu.alloc_buffer(text_len * d * 2)?;

        let batch = gpu.begin_batch()?;
        self.patch_proj.forward(
            gpu,
            &batch,
            patches_buf.as_slice(),
            x_buf.as_slice(),
            seq_len,
        )?;

        self.time_embed_0
            .forward(gpu, &batch, t_sin_buf.as_slice(), t_mid_buf.as_slice(), 1)?;
        gpu.ops()
            .silu_bf16(&batch, t_mid_buf.as_slice(), t_mid_buf.as_slice(), d)?;
        self.time_embed_2
            .forward(gpu, &batch, t_mid_buf.as_slice(), t_emb_buf.as_slice(), 1)?;
        gpu.ops()
            .silu_bf16(&batch, t_emb_buf.as_slice(), t_act_buf.as_slice(), d)?;
        self.time_proj
            .forward(gpu, &batch, t_act_buf.as_slice(), e0_buf.as_slice(), 1)?;

        self.text_embed_0.forward(
            gpu,
            &batch,
            text_embeds_bf16.as_slice(),
            ctx_mid_buf.as_slice(),
            text_len,
        )?;
        gpu.gelu_tanh_bf16(
            &batch,
            ctx_mid_buf.as_slice(),
            ctx_mid_buf.as_slice(),
            text_len * d,
        )?;
        self.text_embed_2.forward(
            gpu,
            &batch,
            ctx_mid_buf.as_slice(),
            ctx_buf.as_slice(),
            text_len,
        )?;
        batch.commit_and_wait()?;

        let e_f32 = gpu.read_bf16_as_f32(&t_emb_buf, d)?;
        let e0_f32 = gpu.read_bf16_as_f32(&e0_buf, 6 * d)?;

        let zero_prefix = if first_frame_zero_t && gt > 1 {
            gh * gw
        } else {
            0
        };
        let (e_zero_f32, e0_zero_f32) = if zero_prefix > 0 {
            let t0_sin = sinusoidal_timestep_embedding(0.0, self.cfg.freq_dim);
            let t0_sin_buf = gpu.buffer_from_f32_as_bf16(&t0_sin)?;
            let batch0 = gpu.begin_batch()?;
            self.time_embed_0.forward(
                gpu,
                &batch0,
                t0_sin_buf.as_slice(),
                t_mid_buf.as_slice(),
                1,
            )?;
            gpu.ops()
                .silu_bf16(&batch0, t_mid_buf.as_slice(), t_mid_buf.as_slice(), d)?;
            self.time_embed_2.forward(
                gpu,
                &batch0,
                t_mid_buf.as_slice(),
                t_emb_buf.as_slice(),
                1,
            )?;
            gpu.ops()
                .silu_bf16(&batch0, t_emb_buf.as_slice(), t_act_buf.as_slice(), d)?;
            self.time_proj
                .forward(gpu, &batch0, t_act_buf.as_slice(), e0_buf.as_slice(), 1)?;
            batch0.commit_and_wait()?;
            (
                Some(gpu.read_bf16_as_f32(&t_emb_buf, d)?),
                Some(gpu.read_bf16_as_f32(&e0_buf, 6 * d)?),
            )
        } else {
            (None, None)
        };

        // 4. 3D Factorized RoPE tables `[seq_len, head_dim / 2]`.
        let (cos_tbl, sin_tbl) =
            build_wan_rope_3d_tables(gt, gh, gw, self.cfg.head_dim, self.cfg.rope_theta)?;
        let cos_buf = gpu.buffer_from_slice(&cos_tbl)?;
        let sin_buf = gpu.buffer_from_slice(&sin_tbl)?;

        // 5. Run all 30/40 Wan transformer blocks.
        let scratch = WanDitScratch::alloc(gpu, &self.cfg, seq_len, text_len)?;
        for block in &self.blocks {
            block.forward_in_place(
                gpu,
                &self.cfg,
                &x_buf,
                &ctx_buf,
                &cos_buf,
                &sin_buf,
                &e0_f32,
                e0_zero_f32.as_deref(),
                zero_prefix,
                seq_len,
                text_len,
                &scratch,
            )?;
        }

        // 6. Final head: AdaLN(x, head_modulation + e) -> head.head -> unpatchify.
        let mut head_mod_t = vec![0.0_f32; 2 * d];
        for i in 0..d {
            head_mod_t[i] = self.head_modulation[i] + e_f32[i];
            head_mod_t[d + i] = self.head_modulation[d + i] + e_f32[i];
        }
        let head_mod_buf = gpu.buffer_from_slice(&head_mod_t)?;
        let head_mod_zero_buf = match &e_zero_f32 {
            Some(ez) if zero_prefix > 0 => {
                let mut hmz = vec![0.0_f32; 2 * d];
                for i in 0..d {
                    hmz[i] = self.head_modulation[i] + ez[i];
                    hmz[d + i] = self.head_modulation[d + i] + ez[i];
                }
                Some(gpu.buffer_from_slice(&hmz)?)
            }
            _ => None,
        };

        let patch_out = self.cfg.out_dim * pt * ph * pw;
        let out_patches_buf = gpu.alloc_buffer(seq_len * patch_out * 2)?;

        let batch = gpu.begin_batch()?;
        encode_split_adaln(
            gpu,
            &batch,
            &x_buf,
            &scratch.norm,
            &head_mod_buf,
            head_mod_zero_buf.as_ref(),
            0,
            1,
            seq_len,
            zero_prefix,
            d,
            self.cfg.eps,
        )?;
        self.head_proj.forward(
            gpu,
            &batch,
            scratch.norm.as_slice(),
            out_patches_buf.as_slice(),
            seq_len,
        )?;
        batch.commit_and_wait()?;

        // Unpatchify `[seq_len, pt * ph * pw * out_dim]` -> `[out_dim, t_lat, h_lat, w_lat]`,
        // matching upstream `u.view(f, h, w, pt, ph, pw, c)` + `einsum('fhwpqrc->cfphqwr', u)`.
        let out_patches = gpu.read_bf16_as_f32(&out_patches_buf, seq_len * patch_out)?;
        let mut out_vol = vec![0.0_f32; self.cfg.out_dim * t_lat * h_lat * w_lat];
        for ti in 0..gt {
            for hi in 0..gh {
                for wi in 0..gw {
                    let tok = (ti * gh + hi) * gw + wi;
                    let src = &out_patches[tok * patch_out..(tok + 1) * patch_out];
                    let mut idx = 0;
                    for dt in 0..pt {
                        let tt = ti * pt + dt;
                        for dh in 0..ph {
                            let hh = hi * ph + dh;
                            for dw in 0..pw {
                                let ww = wi * pw + dw;
                                for c in 0..self.cfg.out_dim {
                                    let dst_idx = ((c * t_lat + tt) * h_lat + hh) * w_lat + ww;
                                    out_vol[dst_idx] = src[idx];
                                    idx += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out_vol)
    }
}

/// MoE Dual-Expert manager for Wan 2.2 A14B (`HighNoise` + `LowNoise` switching at `t_switch`),
/// keeping at most ONE 14B FP8 expert (~14 GB) resident in GPU VRAM at a time so the full pipeline
/// fits comfortably inside a single 48 GB NVIDIA L40S GPU.
#[derive(Debug)]
pub struct WanDualExpertDit {
    cfg: WanDitConfig,
    high_paths: Vec<PathBuf>,
    low_paths: Vec<PathBuf>,
    lora_high_path: Option<PathBuf>,
    lora_low_path: Option<PathBuf>,
    lora_strength: f32,
    active_slot: Option<WanExpertSlot>,
    active_model: Option<WanDitModel>,
}

impl WanDualExpertDit {
    /// Creates a lazy dual-expert manager (weights load on demand and swap cleanly at `t_switch`).
    #[must_use]
    pub const fn new(
        cfg: WanDitConfig,
        high_paths: Vec<PathBuf>,
        low_paths: Vec<PathBuf>,
        lora_high_path: Option<PathBuf>,
        lora_low_path: Option<PathBuf>,
        lora_strength: f32,
    ) -> Self {
        Self {
            cfg,
            high_paths,
            low_paths,
            lora_high_path,
            lora_low_path,
            lora_strength,
            active_slot: None,
            active_model: None,
        }
    }

    /// Selects the required expert for `timestep`, swapping GPU residency cleanly when crossing
    /// `boundary_ratio * 1000.0`, and runs one DiT forward pass.
    ///
    /// # Errors
    /// Returns [`WanError`] if loading or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_for_timestep(
        &mut self,
        gpu: &WanGpu,
        latent_in: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        timestep: f32,
        text_embeds_bf16: &SharedBuffer,
        text_len: usize,
    ) -> Result<Vec<f32>> {
        self.forward_for_timestep_with_options(
            gpu,
            latent_in,
            t_lat,
            h_lat,
            w_lat,
            timestep,
            text_embeds_bf16,
            text_len,
            false,
        )
    }

    /// Selects the required expert for `timestep` and runs one DiT forward pass with optional
    /// `first_frame_zero_t` (`true` for `Wan2.2-TI2V-5B` I2V conditioning).
    ///
    /// # Errors
    /// Returns [`WanError`] if loading or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_for_timestep_with_options(
        &mut self,
        gpu: &WanGpu,
        latent_in: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        timestep: f32,
        text_embeds_bf16: &SharedBuffer,
        text_len: usize,
        first_frame_zero_t: bool,
    ) -> Result<Vec<f32>> {
        let wanted = select_moe_expert(timestep, self.cfg.boundary_ratio);
        let effective = if wanted == WanExpertSlot::LowNoise && self.low_paths.is_empty() {
            WanExpertSlot::HighNoise
        } else {
            wanted
        };
        if self.active_slot != Some(effective) || self.active_model.is_none() {
            // Drop the outgoing expert FIRST so peak GPU VRAM never doubles during swap!
            self.active_model = None;
            self.active_slot = None;

            let (paths, lora_path) = match effective {
                WanExpertSlot::HighNoise => (&self.high_paths, self.lora_high_path.as_deref()),
                WanExpertSlot::LowNoise => (&self.low_paths, self.lora_low_path.as_deref()),
            };
            let lora = match lora_path {
                Some(p) if self.lora_strength != 0.0 => {
                    Some(WanLoraSet::load(p, self.lora_strength)?)
                }
                _ => None,
            };
            tracing::info!(
                expert = ?effective,
                timestep,
                "loading Wan 2.2 DiT expert onto GPU"
            );
            let loaded = WanDitModel::load(gpu, self.cfg.clone(), paths, lora.as_ref())?;
            self.active_model = Some(loaded);
            self.active_slot = Some(effective);
        }

        let model = self
            .active_model
            .as_ref()
            .ok_or_else(|| WanError::Weight("active DiT expert unexpectedly missing".to_owned()))?;
        model.forward_with_options(
            gpu,
            latent_in,
            t_lat,
            h_lat,
            w_lat,
            timestep,
            text_embeds_bf16,
            text_len,
            first_frame_zero_t,
        )
    }

    /// Drops the currently resident expert to immediately release GPU memory.
    pub fn evict(&mut self) {
        self.active_model = None;
        self.active_slot = None;
    }

    /// Currently resident GPU memory bytes (`0` when evicted).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.active_model
            .as_ref()
            .map_or(0, WanDitModel::memory_bytes)
    }
}
