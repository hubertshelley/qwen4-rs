// CUDA port of crates/metal-runtime/shaders/sampler.metal.
//   1. logits_bf16_to_f32_mask_native / logits_apply_penalties_native: bf16 -> f32 logits with the
//      optional grammar bitmask, then repetition / presence / frequency penalties.
//   2. gpu_sample_top_p_native: single-kernel temperature / top-k / top-p / min-p categorical
//      sampler (256-bin histogram over delta = (max - logit) * inv_temp) that also returns the
//      softmax probability of the drawn token.
//   3. gpu_target_prob_of_token_native: exact truncated target probability of a drafted token.
// The RNG (SplitMix32-style integer hash) and the per-thread element partition are identical to
// Metal, so seeded sampling draws the same uniform number and walks the same candidates.
#include "common.cuh"

namespace sampler_detail {

typedef unsigned long long usize;

// Matches the launcher-local #[repr(C)] PenaltyMaskParams.
struct PenaltyMaskParams {
    uint S;
    uint V;
    uint has_mask;
    uint mask_words;
    uint use_vocab_map;
};

// Matches the launcher-local #[repr(C)] PenaltyApplyParams.
struct PenaltyApplyParams {
    uint S;
    uint V;
    uint unique_count;
    float rep_penalty;
    float presence_penalty;
    float frequency_penalty;
};

// Byte-identical to the Rust #[repr(C)] SampleParams (crates/backend/src/params.rs).
struct SampleParams {
    uint S;
    uint V;
    uint src_is_f32;
    uint top_k;
    float inv_temp;
    float top_p;
    float min_p;
    uint rng_seed;
    uint use_vocab_map;
    uint full_vocab;
};

constexpr uint THREADS = 256;
constexpr uint NSG = THREADS / 32;
constexpr uint NBINS = 256;
constexpr float MAX_DELTA = 16.0f;
constexpr float BIN_SCALE = float(NBINS - 1) / MAX_DELTA;

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }
__device__ __forceinline__ bool is_finite(float v) {
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

// SplitMix32 hash -> uniform float in [0, 1). Pure integer arithmetic: bit-identical to Metal.
__device__ __forceinline__ float u01_from_seed(uint seed, uint row) {
    uint z = seed + row * 0x9E3779B9u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return float(z >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float read_logit(const uchar* raw, usize idx, uint is_f32) {
    if (is_f32 != 0u) {
        return reinterpret_cast<const float*>(raw)[idx];
    }
    return reinterpret_cast<const bfloat*>(raw)[idx];
}

// Metal read_logit4 (float4 / bfloat4 load of group idx4). Falls back to scalar loads when the
// buffer view offset leaves the address under-aligned; the values are the same either way.
__device__ __forceinline__ void read_logit4(const uchar* raw, usize idx4, uint is_f32, float* f) {
    if (is_f32 != 0u) {
        const float* ptr = reinterpret_cast<const float*>(raw) + idx4 * 4u;
        if ((reinterpret_cast<usize>(ptr) & 15u) == 0u) {
            const float4 v = *reinterpret_cast<const float4*>(ptr);
            f[0] = v.x;
            f[1] = v.y;
            f[2] = v.z;
            f[3] = v.w;
        } else {
            f[0] = ptr[0];
            f[1] = ptr[1];
            f[2] = ptr[2];
            f[3] = ptr[3];
        }
        return;
    }
    const bfloat* ptr = reinterpret_cast<const bfloat*>(raw) + idx4 * 4u;
    if ((reinterpret_cast<usize>(ptr) & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(ptr);
        f[0] = __uint_as_float(u.x << 16);
        f[1] = __uint_as_float(u.x & 0xffff0000u);
        f[2] = __uint_as_float(u.y << 16);
        f[3] = __uint_as_float(u.y & 0xffff0000u);
    } else {
        f[0] = ptr[0];
        f[1] = ptr[1];
        f[2] = ptr[2];
        f[3] = ptr[3];
    }
}

// Visits this thread's logits of row s in exactly the Metal order: when the row starts on a
// 4-element boundary, 4-wide groups at i = tid * 4 (stride 1024) followed by the scalar tail at
// v4 + tid (stride 256); otherwise scalar elements at tid (stride 256). visit(i, v) returns true
// to stop the scan.
template <typename Visit>
__device__ __forceinline__ void scan_row(const uchar* raw, usize row_base, uint V, uint is_f32,
                                         uint tid, Visit visit) {
    const uint v4 = V & ~3u;
    const bool aligned4 = (row_base & 3u) == 0u;
    if (aligned4) {
        const usize base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += THREADS * 4) {
            float vals[4];
            read_logit4(raw, base4 + (i >> 2), is_f32, vals);
#pragma unroll
            for (uint k = 0; k < 4; ++k) {
                if (visit(i + k, vals[k])) {
                    return;
                }
            }
        }
        for (uint i = v4 + tid; i < V; i += THREADS) {
            if (visit(i, read_logit(raw, row_base + i, is_f32))) {
                return;
            }
        }
    } else {
        for (uint i = tid; i < V; i += THREADS) {
            if (visit(i, read_logit(raw, row_base + i, is_f32))) {
                return;
            }
        }
    }
}

__device__ __forceinline__ float min_p_cutoff(float min_p) {
    return (min_p > 0.0f && min_p < 1.0f) ? (-logf(min_p)) : 1e9f;
}

// Block-wide sum of one float per thread, broadcast to every thread.
__device__ __forceinline__ float block_sum(float v, float* sg_buf, uint lane, uint sg_id) {
    const float ss = simd_sum(v);
    if (lane == 0) {
        sg_buf[sg_id] = ss;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float tot = simd_sum((lane < NSG) ? sg_buf[lane] : 0.0f);
        if (lane == 0) {
            sg_buf[0] = tot;
        }
    }
    threadgroup_barrier_all();
    return sg_buf[0];
}

__device__ __forceinline__ void bf16_to_f32_mask(const bfloat* __restrict__ logits_bf16,
                                                 const uint* __restrict__ grammar_mask,
                                                 float* __restrict__ logits_f32,
                                                 const uint* __restrict__ vocab_map,
                                                 const PenaltyMaskParams& p, uint v, uint s) {
    const usize idx = usize(s) * usize(p.V) + v;
    float val = logits_bf16[idx];
    if (p.has_mask != 0) {
        const uint orig_v = (p.use_vocab_map != 0u) ? vocab_map[v] : v;
        const uint word = orig_v >> 5;
        const uint bit = orig_v & 31u;
        const bool allowed = (word < p.mask_words) && (((grammar_mask[word] >> bit) & 1u) != 0u);
        if (!allowed) {
            val = neg_inf();
        }
    }
    logits_f32[idx] = val;
}

__device__ __forceinline__ void apply_penalties(float* __restrict__ logits_f32,
                                                const uint* __restrict__ tok_ids,
                                                const uint* __restrict__ tok_counts,
                                                const PenaltyApplyParams& p, uint i, uint s) {
    const uint tok = tok_ids[i];
    if (tok >= p.V) {
        return;
    }
    const uint cnt = tok_counts[i];
    const usize idx = usize(s) * usize(p.V) + tok;
    float l = logits_f32[idx];
    if (!is_finite(l)) {
        return;
    }
    if (p.rep_penalty != 1.0f && p.rep_penalty > 0.0f) {
        l = (l > 0.0f) ? (l / p.rep_penalty) : (l * p.rep_penalty);
    }
    if (p.presence_penalty != 0.0f && cnt > 0u) {
        l -= p.presence_penalty;
    }
    if (p.frequency_penalty != 0.0f && cnt > 0u) {
        l -= p.frequency_penalty * float(cnt);
    }
    logits_f32[idx] = l;
}

// Row max + argmax (lowest index among the maxima), broadcast to every thread.
__device__ __forceinline__ void row_argmax(const uchar* raw, usize row_base, const SampleParams& p,
                                           uint tid, uint lane, uint sg_id, float* sg_max,
                                           uint* sg_idx, float& max_logit, uint& argmax_id) {
    float best_v = neg_inf();
    uint best_i = 0u;
    scan_row(raw, row_base, p.V, p.src_is_f32, tid, [&](uint i, float v) {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
        return false;
    });

    const float sm = simd_max(best_v);
    const uint cand = (best_v == sm) ? best_i : p.V;
    const uint si = simd_min(cand);
    if (lane == 0) {
        sg_max[sg_id] = sm;
        sg_idx[sg_id] = si;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float v = (lane < NSG) ? sg_max[lane] : neg_inf();
        const uint ix = (lane < NSG) ? sg_idx[lane] : p.V;
        const float gm = simd_max(v);
        const uint c2 = (v == gm) ? ix : p.V;
        const uint gi = simd_min(c2);
        if (lane == 0) {
            sg_max[0] = gm;
            sg_idx[0] = gi;
        }
    }
    threadgroup_barrier_all();
    max_logit = sg_max[0];
    argmax_id = sg_idx[0];
}

// Thread 0: walks the histogram to the top-k / top-p cutoff delta.
__device__ __forceinline__ float histogram_cutoff(const uint* hist_cnt, const float* hist_prob,
                                                  const SampleParams& p, float total_sum,
                                                  float min_p_cut) {
    const float target_mass = p.top_p * total_sum;
    float cum_mass = 0.0f;
    uint cum_cnt = 0u;
    float cut = fminf(MAX_DELTA, min_p_cut);
    for (uint b = 0; b < NBINS; ++b) {
        const uint c = hist_cnt[b];
        if (c == 0u) {
            continue;
        }
        cum_cnt += c;
        cum_mass += hist_prob[b];
        const float b_hi = float(b + 1) / BIN_SCALE;
        if ((p.top_k > 0u && cum_cnt >= p.top_k) || (p.top_p < 1.0f && cum_mass >= target_mass)) {
            cut = fminf(b_hi, min_p_cut);
            break;
        }
    }
    return fmaxf(cut, 0.0f);
}

__device__ __forceinline__ void sample_top_p(const uchar* __restrict__ logits_raw,
                                             uint* __restrict__ out_ids,
                                             float* __restrict__ out_probs,
                                             const uint* __restrict__ vocab_map,
                                             const SampleParams& p, uint s) {
    __shared__ float sg_max[NSG];
    __shared__ uint sg_idx[NSG];
    __shared__ uint hist_cnt[NBINS];
    __shared__ float hist_prob_sg[NBINS];
    __shared__ float tg_delta_cut;
    __shared__ float thread_mass[THREADS];
    __shared__ uint win_tid;
    __shared__ float win_rem;
    __shared__ float kept_total;

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    if (s >= p.S) {
        return;  // uniform across the block
    }
    const usize row_base = usize(s) * usize(p.V);

    // Pass 1: row max logit and argmax.
    float max_logit;
    uint argmax_id;
    row_argmax(logits_raw, row_base, p, tid, lane, sg_id, sg_max, sg_idx, max_logit, argmax_id);

    // Greedy path (uniform across the block: every thread reads the same shared values).
    if (p.inv_temp <= 0.0f || !is_finite(max_logit)) {
        if (tid == 0) {
            out_ids[s] =
                (p.use_vocab_map != 0u && argmax_id < p.V) ? vocab_map[argmax_id] : argmax_id;
            out_probs[s] = 1.0f;
        }
        return;
    }

    // Pass 2: 256-bin histogram over delta in [0, 16] plus the exact sum of exp(-delta).
    hist_prob_sg[tid] = 0.0f;
    hist_cnt[tid] = 0u;
    threadgroup_barrier_all();

    const float min_p_cut = min_p_cutoff(p.min_p);
    float local_sum = 0.0f;
    scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * p.inv_temp;
            local_sum += expf(-delta);
            if (delta <= min_p_cut) {
                const uint bin = (delta >= MAX_DELTA) ? (NBINS - 1) : static_cast<uint>(delta * BIN_SCALE);
                atomicAdd(&hist_cnt[bin], 1u);
            }
        }
        return false;
    });
    const float total_sum = fmaxf(block_sum(local_sum, sg_max, lane, sg_id), 1e-30f);

    // Per-bin mass estimate from the bin centre.
    const uint bin_c = hist_cnt[tid];
    const float bin_delta_mid = (float(tid) + 0.5f) / BIN_SCALE;
    hist_prob_sg[tid] = float(bin_c) * expf(-bin_delta_mid);
    threadgroup_barrier_all();

    if (tid == 0) {
        tg_delta_cut = histogram_cutoff(hist_cnt, hist_prob_sg, p, total_sum, min_p_cut);
    }
    threadgroup_barrier_all();
    const float delta_cut = tg_delta_cut;

    // Pass 3a: exact kept mass per thread.
    float my_mass = 0.0f;
    scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * p.inv_temp;
            if (delta <= delta_cut) {
                my_mass += expf(-delta);
            }
        }
        return false;
    });
    thread_mass[tid] = my_mass;
    threadgroup_barrier_all();

    // Sequential prefix over the 256 thread masses picks the winning thread (same order as Metal).
    if (tid == 0) {
        float total_kept = 0.0f;
        for (uint t = 0; t < THREADS; ++t) {
            total_kept += thread_mass[t];
        }
        kept_total = fmaxf(total_kept, 1e-30f);
        const float draw = u01_from_seed(p.rng_seed, s) * total_kept;
        float acc = 0.0f;
        uint wt = 0u;
        float rem = draw;
        for (uint t = 0; t < THREADS; ++t) {
            if (acc + thread_mass[t] > draw) {
                wt = t;
                rem = draw - acc;
                break;
            }
            acc += thread_mass[t];
            wt = t;
            rem = 0.0f;
        }
        win_tid = wt;
        win_rem = rem;
    }
    threadgroup_barrier_all();

    // Pass 3b: the winning thread rescans its own elements to locate the drawn token.
    if (tid == win_tid) {
        const float target = win_rem;
        float acc = 0.0f;
        uint chosen = argmax_id;
        float chosen_w = 1.0f;
        scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint i, float v) {
            if (!is_finite(v)) {
                return false;
            }
            const float delta = (max_logit - v) * p.inv_temp;
            if (delta > delta_cut) {
                return false;
            }
            const float w = expf(-delta);
            chosen = i;
            chosen_w = w;
            acc += w;
            return acc >= target;
        });
        out_ids[s] = (p.use_vocab_map != 0u && chosen < p.V) ? vocab_map[chosen] : chosen;
        out_probs[s] = chosen_w / kept_total;
    }
}

__device__ __forceinline__ void target_prob_of_token(const uchar* __restrict__ logits_raw,
                                                     const int* __restrict__ draft_ids,
                                                     float* __restrict__ out_target_probs,
                                                     const int* __restrict__ orig_to_compact,
                                                     const SampleParams& p, uint s) {
    __shared__ float sg_buf[NSG];

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    if (s >= p.S) {
        return;  // uniform across the block
    }
    const usize row_base = usize(s) * usize(p.V);
    const int raw_tok = draft_ids[s];
    int mapped_tok = raw_tok;
    if (p.use_vocab_map != 0u) {
        mapped_tok = (raw_tok >= 0 && uint(raw_tok) < p.full_vocab)
            ? orig_to_compact[uint(raw_tok)]
            : -1;
    }
    const uint tok = (mapped_tok >= 0) ? uint(mapped_tok) : p.V;

    // Row max: Metal reduces each 4-wide group with max(max(x, y), max(z, w)); max is exact, so
    // the per-element visit below gives the same value.
    float best_v = neg_inf();
    scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint, float v) {
        best_v = fmaxf(best_v, v);
        return false;
    });
    const float sm = simd_max(best_v);
    if (lane == 0) {
        sg_buf[sg_id] = sm;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float gm = simd_max((lane < NSG) ? sg_buf[lane] : neg_inf());
        if (lane == 0) {
            sg_buf[0] = gm;
        }
    }
    threadgroup_barrier_all();
    const float max_logit = sg_buf[0];
    // Every thread has read max_logit before sg_buf is reused by the sum below.
    threadgroup_barrier_all();

    const float min_p_cut = min_p_cutoff(p.min_p);
    float local_sum = 0.0f;
    scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * p.inv_temp;
            if (delta <= min_p_cut) {
                local_sum += expf(-delta);
            }
        }
        return false;
    });
    const float ss = simd_sum(local_sum);
    if (lane == 0) {
        sg_buf[sg_id] = ss;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float tot = simd_sum((lane < NSG) ? sg_buf[lane] : 0.0f);
        if (lane == 0) {
            const float tv = (tok < p.V) ? read_logit(logits_raw, row_base + tok, p.src_is_f32)
                                         : neg_inf();
            const float td = is_finite(tv) ? ((max_logit - tv) * p.inv_temp) : 1e9f;
            const float prob = (td <= min_p_cut && tot > 0.0f) ? (expf(-td) / tot) : 0.0f;
            out_target_probs[s] = prob;
        }
    }
}

}  // namespace sampler_detail

// Grid: (V, S, 1) threads, block (256, 1, 1).
Q4_KERNEL logits_bf16_to_f32_mask_native(Q4_GRID_PARAM, const bfloat* __restrict__ logits_bf16,
                                         const uint* __restrict__ grammar_mask,
                                         float* __restrict__ logits_f32,
                                         const uint* __restrict__ vocab_map,
                                         const sampler_detail::PenaltyMaskParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.V || gid.y >= p.S) {
        return;
    }
    sampler_detail::bf16_to_f32_mask(logits_bf16, grammar_mask, logits_f32, vocab_map, p, gid.x,
                                     gid.y);
}

// Grid: (unique_count, S, 1) threads, block (min(unique_count, 256), 1, 1).
Q4_KERNEL logits_apply_penalties_native(Q4_GRID_PARAM, float* __restrict__ logits_f32,
                                        const uint* __restrict__ tok_ids,
                                        const uint* __restrict__ tok_counts,
                                        const sampler_detail::PenaltyApplyParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.unique_count || gid.y >= p.S) {
        return;
    }
    sampler_detail::apply_penalties(logits_f32, tok_ids, tok_counts, p, gid.x, gid.y);
}

// Grid (threadgroups): (S, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_sample_top_p_native(Q4_GRID_PARAM, const uchar* __restrict__ logits_raw,
                                  uint* __restrict__ out_ids, float* __restrict__ out_probs,
                                  const uint* __restrict__ vocab_map,
                                  const sampler_detail::SampleParams p) {
    (void)q4_threads_per_grid;
    sampler_detail::sample_top_p(logits_raw, out_ids, out_probs, vocab_map, p,
                                 threadgroup_position_in_grid().x);
}

// Grid (threadgroups): (K, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_target_prob_of_token_native(Q4_GRID_PARAM, const uchar* __restrict__ logits_raw,
                                          const int* __restrict__ draft_ids,
                                          float* __restrict__ out_target_probs,
                                          const int* __restrict__ orig_to_compact,
                                          const sampler_detail::SampleParams p) {
    (void)q4_threads_per_grid;
    sampler_detail::target_prob_of_token(logits_raw, draft_ids, out_target_probs, orig_to_compact,
                                         p, threadgroup_position_in_grid().x);
}
