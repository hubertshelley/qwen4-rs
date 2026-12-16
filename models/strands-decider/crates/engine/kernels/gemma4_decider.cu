// Native CUDA SM80+ compute kernels for Gemma 4 Strands Decider v2 (E2B / E4B / 12B / 31B)
// (`clade:RFC-135`). Parity-matched with `shaders/gemma4_decider.metal`.

#include <cuda_bf16.h>
#include <stdint.h>

struct GemmParams {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    float scale;
};

struct RmsNormParams {
    uint32_t s;
    uint32_t d;
    uint32_t has_weight;
    float eps;
};

struct EmbedGatherParams {
    uint32_t s;
    uint32_t d;
    uint32_t vocab;
    float scale;
};

struct PleCombineParams {
    uint32_t s;
    uint32_t num_layers;
    uint32_t ple_dim;
    float eps;
};

struct RopeParamsGpu {
    uint32_t s;
    uint32_t heads;
    uint32_t head_dim;
    uint32_t _pad;
};

struct PrefixBidirSdpaParams {
    uint32_t q_len;
    uint32_t kv_len;
    uint32_t n_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t split;
    float scale;
    uint32_t _pad;
};

struct SharedPrefixSdpaParams {
    uint32_t total_q_tokens;
    uint32_t state_len;
    uint32_t n_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    float scale;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct ElemParams {
    uint32_t count;
    float scalar;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct GatherRowsParams {
    uint32_t num_rows;
    uint32_t width;
    uint32_t src_layer_stride;
    uint32_t dst_layer_stride;
};

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ float gelu_pytorch_tanh(float x) {
    float x3 = x * x * x;
    float inner = fmaf(0.044715f, x3, x) * 0.7978845608028654f;
    inner = fminf(fmaxf(inner, -15.0f), 15.0f);
    return 0.5f * x * (1.0f + tanhf(inner));
}

extern "C" __global__ void bf16_gemm_sg(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    GemmParams p
) {
    constexpr uint32_t BM = 32u;
    constexpr uint32_t BN = 32u;
    constexpr uint32_t BK = 32u;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    uint32_t tid = threadIdx.x;
    uint32_t row0 = blockIdx.y * BM;
    uint32_t col0 = blockIdx.x * BN;
    uint32_t tr = tid / 16u;       // 0..7 (each handles 4 rows)
    uint32_t tc = (tid % 16u) * 2u; // 0..30 (each handles 2 cols)

    float acc[4][2] = {{0.0f}};
    for (uint32_t k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint32_t idx = tid; idx < BM * BK; idx += 128u) {
            uint32_t r = idx / BK;
            uint32_t c = idx % BK;
            uint32_t gr = row0 + r;
            uint32_t gc = col0 + r;
            uint32_t gk = k0 + c;
            sA[r][c] = (gr < p.m && gk < p.k) ? __bfloat162float(x[size_t(gr) * p.k + gk]) : 0.0f;
            sB[r][c] = (gc < p.n && gk < p.k) ? __bfloat162float(w[size_t(gc) * p.k + gk]) : 0.0f;
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < BK; ++kk) {
            float b0 = sB[tc + 0u][kk];
            float b1 = sB[tc + 1u][kk];
            for (uint32_t rm = 0u; rm < 4u; ++rm) {
                float av = sA[tr * 4u + rm][kk];
                acc[rm][0] = fmaf(av, b0, acc[rm][0]);
                acc[rm][1] = fmaf(av, b1, acc[rm][1]);
            }
        }
        __syncthreads();
    }

    for (uint32_t rm = 0u; rm < 4u; ++rm) {
        uint32_t gr = row0 + tr * 4u + rm;
        if (gr < p.m) {
            if (col0 + tc < p.n) {
                out[size_t(gr) * p.n + col0 + tc] = __float2bfloat16(acc[rm][0] * p.scale);
            }
            if (col0 + tc + 1u < p.n) {
                out[size_t(gr) * p.n + col0 + tc + 1u] = __float2bfloat16(acc[rm][1] * p.scale);
            }
        }
    }
}

extern "C" __global__ void bf16_gemv(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    GemmParams p
) {
    uint32_t lane = threadIdx.x;
    uint32_t sg_id = threadIdx.y;
    uint32_t n = blockIdx.x * 4u + sg_id;
    uint32_t m0 = blockIdx.y * 8u;
    if (n >= p.n || m0 >= p.m) {
        return;
    }
    uint32_t bm = (p.m - m0 < 8u) ? (p.m - m0) : 8u;
    const __nv_bfloat16* w_row = w + size_t(n) * size_t(p.k);
    float acc[8] = {0.0f};
    for (uint32_t i = lane; i < p.k; i += 32u) {
        float wv = __bfloat162float(w_row[i]);
        for (uint32_t r = 0u; r < bm; ++r) {
            float xv = __bfloat162float(x[size_t(m0 + r) * size_t(p.k) + i]);
            acc[r] = fmaf(xv, wv, acc[r]);
        }
    }
    for (uint32_t r = 0u; r < bm; ++r) {
        float total = warp_sum(acc[r]);
        if (lane == 0u) {
            out[size_t(m0 + r) * size_t(p.n) + size_t(n)] = __float2bfloat16(total * p.scale);
        }
    }
}

extern "C" __global__ void rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    RmsNormParams p
) {
    uint32_t s = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (s >= p.s) {
        return;
    }
    size_t base = size_t(s) * size_t(p.d);
    float sq = 0.0f;
    for (uint32_t i = tid; i < p.d; i += 256u) {
        float v = __bfloat162float(x[base + i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float sg_sums[8];
    uint32_t lane = tid & 31u;
    uint32_t sg = tid >> 5;
    float ssum = warp_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    __syncthreads();
    __shared__ float inv_rms;
    if (sg == 0u) {
        float tot = warp_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrtf(tot / float(p.d) + p.eps);
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < p.d; i += 256u) {
        float v = __bfloat162float(x[base + i]) * inv_rms;
        if (p.has_weight != 0u) {
            v *= __bfloat162float(w[i]);
        }
        out[base + i] = __float2bfloat16(v);
    }
}

extern "C" __global__ void embed_gather_scaled_bf16(
    const uint32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    EmbedGatherParams p
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint32_t tok = token_ids[s];
    float v = (tok < p.vocab) ? (__bfloat162float(table[size_t(tok) * size_t(p.d) + size_t(d)]) * p.scale) : 0.0f;
    out[size_t(s) * size_t(p.d) + size_t(d)] = __float2bfloat16(v);
}

extern "C" __global__ void ple_combine_bf16(
    const __nv_bfloat16* __restrict__ ctx_ple,
    const __nv_bfloat16* __restrict__ tok_ple,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_layer_major,
    PleCombineParams p
) {
    uint32_t l = blockIdx.y;
    uint32_t s = blockIdx.z;
    uint32_t tid = threadIdx.x;
    if (l >= p.num_layers || s >= p.s) {
        return;
    }
    size_t in_base = (size_t(s) * size_t(p.num_layers) + size_t(l)) * size_t(p.ple_dim);
    size_t out_base = (size_t(l) * size_t(p.s) + size_t(s)) * size_t(p.ple_dim);
    float sq = 0.0f;
    for (uint32_t i = tid; i < p.ple_dim; i += 256u) {
        float c = __bfloat162float(ctx_ple[in_base + i]);
        sq = fmaf(c, c, sq);
    }
    __shared__ float sg_sums[8];
    uint32_t lane = tid & 31u;
    uint32_t sg = tid >> 5;
    float ssum = warp_sum(sq);
    if (lane == 0u) {
        sg_sums[sg] = ssum;
    }
    __syncthreads();
    __shared__ float inv_rms;
    if (sg == 0u) {
        float tot = warp_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms = rsqrtf(tot / float(p.ple_dim) + p.eps);
        }
    }
    __syncthreads();
    constexpr float INV_SQRT2 = 0.7071067811865476f;
    for (uint32_t i = tid; i < p.ple_dim; i += 256u) {
        __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(ctx_ple[in_base + i]) * inv_rms * __bfloat162float(norm_w[i]));
        float combined = (__bfloat162float(normed) + __bfloat162float(tok_ple[in_base + i])) * INV_SQRT2;
        out_layer_major[out_base + i] = __float2bfloat16(combined);
    }
}

extern "C" __global__ void rope_half_bf16(
    __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    RopeParamsGpu p
) {
    uint32_t half_d = p.head_dim >> 1;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t s = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= half_d || h >= p.heads || s >= p.s) {
        return;
    }
    uint32_t pos = pos_ids[s];
    float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    size_t base = (size_t(s) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    float x0 = __bfloat162float(x[base + i]);
    float x1 = __bfloat162float(x[base + half_d + i]);
    x[base + i] = __float2bfloat16(x0 * c - x1 * sn);
    x[base + half_d + i] = __float2bfloat16(x1 * c + x0 * sn);
}

extern "C" __global__ void geglu_mul_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    ElemParams p
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) {
        return;
    }
    out[gid] = __float2bfloat16(gelu_pytorch_tanh(__bfloat162float(gate[gid])) * __bfloat162float(up[gid]));
}

extern "C" __global__ void residual_add_scaled_bf16(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ delta,
    ElemParams p
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) {
        return;
    }
    hidden[gid] = __float2bfloat16((__bfloat162float(hidden[gid]) + __bfloat162float(delta[gid])) * p.scalar);
}

extern "C" __global__ void scale_inplace_bf16(
    __nv_bfloat16* __restrict__ x,
    ElemParams p
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) {
        return;
    }
    x[gid] = __float2bfloat16(__bfloat162float(x[gid]) * p.scalar);
}

extern "C" __global__ void gather_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ row_indices,
    __nv_bfloat16* __restrict__ dst,
    GatherRowsParams p
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slice = blockIdx.z * blockDim.z + threadIdx.z;
    if (col >= p.width || r >= p.num_rows) {
        return;
    }
    uint32_t src_row = row_indices[r];
    size_t src_idx = size_t(slice) * size_t(p.src_layer_stride) + size_t(src_row) * size_t(p.width) + size_t(col);
    size_t dst_idx = size_t(slice) * size_t(p.dst_layer_stride) + size_t(r) * size_t(p.width) + size_t(col);
    dst[dst_idx] = src[src_idx];
}

extern "C" __global__ void prefix_bidir_sdpa_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    PrefixBidirSdpaParams p
) {
    uint32_t lane = threadIdx.x;
    uint32_t sg_id = threadIdx.y;
    uint32_t q_idx = blockIdx.y * 4u + sg_id;
    uint32_t h = blockIdx.z;
    if (q_idx >= p.q_len || h >= p.n_heads) {
        return;
    }
    uint32_t gqa_ratio = p.n_heads / p.kv_heads;
    uint32_t kvh = h / gqa_ratio;
    uint32_t elems = p.head_dim >> 5; // 8 for 256, 16 for 512

    const __nv_bfloat16* q_ptr = q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim);
    float q_reg[16];
    float acc[16];
    for (uint32_t j = 0u; j < elems; ++j) {
        q_reg[j] = __bfloat162float(q_ptr[lane + j * 32u]);
        acc[j] = 0.0f;
    }

    uint32_t k_end = (p.split > 0u && q_idx < p.split) ? p.split : p.kv_len;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint32_t ki = 0u; ki < k_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const __nv_bfloat16* k_ptr = k + kv_off;
        const __nv_bfloat16* v_ptr = v + kv_off;
        float dot_val = 0.0f;
        for (uint32_t j = 0u; j < elems; ++j) {
            dot_val = fmaf(q_reg[j], __bfloat162float(k_ptr[lane + j * 32u]), dot_val);
        }
        float score = warp_sum(dot_val) * p.scale;
        float m_new = (score > m_max) ? score : m_max;
        float alpha = expf(m_max - m_new);
        float w = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = m_new;
        for (uint32_t j = 0u; j < elems; ++j) {
            acc[j] = fmaf(acc[j], alpha, w * __bfloat162float(v_ptr[lane + j * 32u]));
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* o_ptr = out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim);
    for (uint32_t j = 0u; j < elems; ++j) {
        o_ptr[lane + j * 32u] = __float2bfloat16(acc[j] * inv_l);
    }
}

extern "C" __global__ void shared_prefix_sdpa_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_state,
    const __nv_bfloat16* __restrict__ v_state,
    const __nv_bfloat16* __restrict__ k_q,
    const __nv_bfloat16* __restrict__ v_q,
    const uint32_t* __restrict__ q_owner,
    const uint32_t* __restrict__ q_starts,
    const uint32_t* __restrict__ q_lens,
    __nv_bfloat16* __restrict__ out,
    SharedPrefixSdpaParams p
) {
    uint32_t lane = threadIdx.x;
    uint32_t sg_id = threadIdx.y;
    uint32_t q_idx = blockIdx.y * 4u + sg_id;
    uint32_t h = blockIdx.z;
    if (q_idx >= p.total_q_tokens || h >= p.n_heads) {
        return;
    }
    uint32_t gqa_ratio = p.n_heads / p.kv_heads;
    uint32_t kvh = h / gqa_ratio;
    uint32_t elems = p.head_dim >> 5;

    const __nv_bfloat16* q_ptr = q + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim);
    float q_reg[16];
    float acc[16];
    for (uint32_t j = 0u; j < elems; ++j) {
        q_reg[j] = __bfloat162float(q_ptr[lane + j * 32u]);
        acc[j] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint32_t ki = 0u; ki < p.state_len; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const __nv_bfloat16* k_ptr = k_state + kv_off;
        const __nv_bfloat16* v_ptr = v_state + kv_off;
        float dot_val = 0.0f;
        for (uint32_t j = 0u; j < elems; ++j) {
            dot_val = fmaf(q_reg[j], __bfloat162float(k_ptr[lane + j * 32u]), dot_val);
        }
        float score = warp_sum(dot_val) * p.scale;
        float m_new = (score > m_max) ? score : m_max;
        float alpha = expf(m_max - m_new);
        float w = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = m_new;
        for (uint32_t j = 0u; j < elems; ++j) {
            acc[j] = fmaf(acc[j], alpha, w * __bfloat162float(v_ptr[lane + j * 32u]));
        }
    }

    uint32_t owner = q_owner[q_idx];
    uint32_t q_start = q_starts[owner];
    uint32_t q_end = q_start + q_lens[owner];
    for (uint32_t ki = q_start; ki < q_end; ++ki) {
        size_t kv_off = (size_t(ki) * size_t(p.kv_heads) + size_t(kvh)) * size_t(p.head_dim);
        const __nv_bfloat16* k_ptr = k_q + kv_off;
        const __nv_bfloat16* v_ptr = v_q + kv_off;
        float dot_val = 0.0f;
        for (uint32_t j = 0u; j < elems; ++j) {
            dot_val = fmaf(q_reg[j], __bfloat162float(k_ptr[lane + j * 32u]), dot_val);
        }
        float score = warp_sum(dot_val) * p.scale;
        float m_new = (score > m_max) ? score : m_max;
        float alpha = expf(m_max - m_new);
        float w = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = m_new;
        for (uint32_t j = 0u; j < elems; ++j) {
            acc[j] = fmaf(acc[j], alpha, w * __bfloat162float(v_ptr[lane + j * 32u]));
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* o_ptr = out + (size_t(q_idx) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim);
    for (uint32_t j = 0u; j < elems; ++j) {
        o_ptr[lane + j * 32u] = __float2bfloat16(acc[j] * inv_l);
    }
}
