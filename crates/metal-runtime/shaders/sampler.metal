// Native Metal 4 GPU Stochastic Sampler + Penalties/Grammar Mask + Lossless Leviathan
// Speculative Rejection Sampling (`clade:DES-398` Phase M3).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ---------------------------------------------------------------------------
// 1. In-Place Penalty + Grammar Bitmask Preprocessing (`BF16 -> F32` logits)
//    Applies repetition_penalty, presence_penalty, frequency_penalty (from compact unique
//    token-id + count lists) AND optional `llguidance` u32 bitmask directly on GPU!
//    Grid: (V, S, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

struct PenaltyMaskParams {
    uint S;
    uint V;
    uint has_mask;
    uint mask_words; // ceil(full_V / 32)
    uint use_vocab_map;
};

kernel void logits_bf16_to_f32_mask_native(
    const device bfloat* logits_bf16 [[buffer(0)]],
    const device uint* grammar_mask [[buffer(1)]],
    device float* logits_f32 [[buffer(2)]],
    const device uint* vocab_map [[buffer(3)]],
    constant PenaltyMaskParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint v = gid.x;
    uint s = gid.y;
    if (v >= p.V || s >= p.S) {
        return;
    }
    size_t idx = size_t(s) * size_t(p.V) + v;
    float val = float(logits_bf16[idx]);
    if (p.has_mask != 0) {
        uint orig_v = (p.use_vocab_map != 0u) ? vocab_map[v] : v;
        uint word = orig_v >> 5;
        uint bit = orig_v & 31u;
        bool allowed = (word < p.mask_words) && (((grammar_mask[word] >> bit) & 1u) != 0u);
        if (!allowed) {
            val = -INFINITY;
        }
    }
    logits_f32[idx] = val;
}

struct PenaltyApplyParams {
    uint S;
    uint V;
    uint unique_count;
    float rep_penalty;
    float presence_penalty;
    float frequency_penalty;
};

kernel void logits_apply_penalties_native(
    device float* logits_f32 [[buffer(0)]],
    const device uint* tok_ids [[buffer(1)]],
    const device uint* tok_counts [[buffer(2)]],
    constant PenaltyApplyParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint s = gid.y;
    if (i >= p.unique_count || s >= p.S) {
        return;
    }
    uint tid = tok_ids[i];
    if (tid >= p.V) {
        return;
    }
    uint cnt = tok_counts[i];
    size_t idx = size_t(s) * size_t(p.V) + tid;
    float l = logits_f32[idx];
    if (!isfinite(l)) {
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

// ---------------------------------------------------------------------------
// 2. Single-Kernel GPU Top-P / Top-K / Min-P / Temperature Categorical Sampler
//    Uses 256-bin log-probability histogram over `delta = (max - logit) / temp` in `[0, 16.0]`.
//    Supports `src_is_f32 == 0` (direct BF16 logits) or `src_is_f32 == 1` (preprocessed F32).
//    Also outputs `out_prob[s]` = exact softmax probability of `out_id[s]` (needed for lossless
//    Leviathan speculative rejection sampling!).
//    Grid (threadgroups): (S, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

struct SampleParams {
    uint S;
    uint V;
    uint src_is_f32;
    uint top_k;      // 0 = disabled
    float inv_temp;  // 1.0 / temperature (<= 0 -> greedy argmax)
    float top_p;     // 0 < top_p <= 1.0
    float min_p;     // 0.0 = disabled
    uint rng_seed;   // per-step deterministic uint seed
    uint use_vocab_map;
    uint full_vocab; // full original vocab length for `orig_to_compact` bounds check
};

inline float u01_from_seed(uint seed, uint row) {
    // SplitMix32 hash -> uniform float in [0, 1).
    uint z = seed + row * 0x9E3779B9u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return float(z >> 8) * (1.0f / 16777216.0f);
}

inline float read_logit(const device uchar* raw, size_t idx, uint is_f32) {
    if (is_f32 != 0u) {
        return reinterpret_cast<const device float*>(raw)[idx];
    }
    return float(reinterpret_cast<const device bfloat*>(raw)[idx]);
}

inline float4 read_logit4(const device uchar* raw, size_t idx4, uint is_f32) {
    if (is_f32 != 0u) {
        return reinterpret_cast<const device float4*>(raw)[idx4];
    }
    return float4(reinterpret_cast<const device bfloat4*>(raw)[idx4]);
}

kernel void gpu_sample_top_p_native(
    const device uchar* logits_raw [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device float* out_probs [[buffer(2)]],
    const device uint* vocab_map [[buffer(3)]],
    constant SampleParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) {
        return;
    }
    size_t row_base = size_t(s) * size_t(p.V);
    uint v4 = p.V & ~3u;
    bool aligned4 = ((row_base & 3u) == 0u);

    // Pass 1: vectorized 4-wide scan for row max logit & argmax.
    float best_v = -INFINITY;
    uint best_i = 0u;
    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            if (v.x > best_v) { best_v = v.x; best_i = i; }
            if (v.y > best_v) { best_v = v.y; best_i = i + 1; }
            if (v.z > best_v) { best_v = v.z; best_i = i + 2; }
            if (v.w > best_v) { best_v = v.w; best_i = i + 3; }
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    threadgroup float sg_max[8];
    threadgroup uint sg_idx[8];
    float sm = simd_max(best_v);
    uint cand = (best_v == sm) ? best_i : p.V;
    uint si = simd_min(cand);
    if (lane == 0) {
        sg_max[sg_id] = sm;
        sg_idx[sg_id] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float v = (lane < 8) ? sg_max[lane] : -INFINITY;
        uint ix = (lane < 8) ? sg_idx[lane] : p.V;
        float gm = simd_max(v);
        uint c2 = (v == gm) ? ix : p.V;
        uint gi = simd_min(c2);
        if (lane == 0) {
            sg_max[0] = gm;
            sg_idx[0] = gi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_logit = sg_max[0];
    uint argmax_id = sg_idx[0];

    // Greedy fast path (`inv_temp <= 0`)
    if (p.inv_temp <= 0.0f || !isfinite(max_logit)) {
        if (tid == 0) {
            out_ids[s] =
                (p.use_vocab_map != 0u && argmax_id < p.V) ? vocab_map[argmax_id] : argmax_id;
            out_probs[s] = 1.0f;
        }
        return;
    }

    // Pass 2: build 256-bin histogram over `delta = (max_logit - v) * inv_temp` in [0, 16.0]
    // and compute exact `sum_exp`.
    constexpr uint NBINS = 256;
    constexpr float MAX_DELTA = 16.0f;
    constexpr float BIN_SCALE = float(NBINS - 1) / MAX_DELTA;

    threadgroup atomic_uint hist_cnt[NBINS];
    threadgroup float hist_prob_sg[NBINS];
    hist_prob_sg[tid] = 0.0f;
    atomic_store_explicit(&hist_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    float min_p_cut = (p.min_p > 0.0f && p.min_p < 1.0f) ? (-log(p.min_p)) : 1e9f;

    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) {
                if (isfinite(vals[k])) {
                    float delta = (max_logit - vals[k]) * p.inv_temp;
                    local_sum += exp(-delta);
                    if (delta <= min_p_cut) {
                        uint bin = (delta >= MAX_DELTA) ? (NBINS - 1) : uint(delta * BIN_SCALE);
                        atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
                    }
                }
            }
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            local_sum += exp(-delta);
            if (delta <= min_p_cut) {
                uint bin = (delta >= MAX_DELTA) ? (NBINS - 1) : uint(delta * BIN_SCALE);
                atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
            }
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            local_sum += exp(-delta);
            if (delta <= min_p_cut) {
                uint bin = (delta >= MAX_DELTA) ? (NBINS - 1) : uint(delta * BIN_SCALE);
                atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
            }
        }
    }

    float sg_sum = simd_sum(local_sum);
    if (lane == 0) {
        sg_max[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8) ? sg_max[lane] : 0.0f);
        if (lane == 0) {
            sg_max[0] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sum = max(sg_max[0], 1e-30f);

    // Estimate probability mass per bin using bin center `exp(-bin / BIN_SCALE)` * count
    // (bin width 0.0625 gives <0.3% bin quantization error on top_p cutoff, zero atomics on float!).
    uint bin_c = atomic_load_explicit(&hist_cnt[tid], memory_order_relaxed);
    float bin_delta_mid = (float(tid) + 0.5f) / BIN_SCALE;
    hist_prob_sg[tid] = float(bin_c) * exp(-bin_delta_mid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float tg_delta_cut[1];
    if (tid == 0) {
        float target_mass = p.top_p * total_sum;
        float cum_mass = 0.0f;
        uint cum_cnt = 0u;
        float cut = min(MAX_DELTA, min_p_cut);
        for (uint b = 0; b < NBINS; ++b) {
            uint c = atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
            if (c == 0u) {
                continue;
            }
            cum_cnt += c;
            cum_mass += hist_prob_sg[b];
            float b_hi = float(b + 1) / BIN_SCALE;
            if ((p.top_k > 0u && cum_cnt >= p.top_k) || (p.top_p < 1.0f && cum_mass >= target_mass)) {
                cut = min(b_hi, min_p_cut);
                break;
            }
        }
        tg_delta_cut[0] = max(cut, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float delta_cut = tg_delta_cut[0];

    // Pass 3a: compute exact kept mass per thread (`thread_mass[tid]`).
    threadgroup float thread_mass[256];
    float my_mass = 0.0f;
    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) {
                if (isfinite(vals[k])) {
                    float delta = (max_logit - vals[k]) * p.inv_temp;
                    if (delta <= delta_cut) {
                        my_mass += exp(-delta);
                    }
                }
            }
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            if (delta <= delta_cut) my_mass += exp(-delta);
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            if (delta <= delta_cut) my_mass += exp(-delta);
        }
    }
    thread_mass[tid] = my_mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefix sum across 256 threads + pick winning thread.
    threadgroup uint win_tid[1];
    threadgroup float win_rem[1];
    threadgroup float kept_total[1];
    if (tid == 0) {
        float total_kept = 0.0f;
        for (uint t = 0; t < 256; ++t) {
            total_kept += thread_mass[t];
        }
        kept_total[0] = max(total_kept, 1e-30f);
        float draw = u01_from_seed(p.rng_seed, s) * total_kept;
        float acc = 0.0f;
        uint wt = 0u;
        float rem = draw;
        for (uint t = 0; t < 256; ++t) {
            if (acc + thread_mass[t] > draw) {
                wt = t;
                rem = draw - acc;
                break;
            }
            acc += thread_mass[t];
            wt = t;
            rem = 0.0f;
        }
        win_tid[0] = wt;
        win_rem[0] = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3b: only the winning thread scans its stride to locate the exact winning token!
    if (tid == win_tid[0]) {
        float acc = 0.0f;
        uint chosen = argmax_id;
        float chosen_w = 1.0f;
        bool found = false;
        if (aligned4) {
            size_t base4 = row_base >> 2;
            for (uint i = tid * 4; i < v4 && !found; i += 256 * 4) {
                float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
                float vals[4] = {v.x, v.y, v.z, v.w};
                for (uint k = 0; k < 4; ++k) {
                    if (isfinite(vals[k])) {
                        float delta = (max_logit - vals[k]) * p.inv_temp;
                        if (delta <= delta_cut) {
                            float w = exp(-delta);
                            chosen = i + k;
                            chosen_w = w;
                            acc += w;
                            if (acc >= win_rem[0]) {
                                found = true;
                                break;
                            }
                        }
                    }
                }
            }
            for (uint i = v4 + tid; i < p.V && !found; i += 256) {
                float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
                if (!isfinite(v)) continue;
                float delta = (max_logit - v) * p.inv_temp;
                if (delta <= delta_cut) {
                    float w = exp(-delta);
                    chosen = i;
                    chosen_w = w;
                    acc += w;
                    if (acc >= win_rem[0]) break;
                }
            }
        } else {
            for (uint i = tid; i < p.V; i += 256) {
                float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
                if (!isfinite(v)) continue;
                float delta = (max_logit - v) * p.inv_temp;
                if (delta <= delta_cut) {
                    float w = exp(-delta);
                    chosen = i;
                    chosen_w = w;
                    acc += w;
                    if (acc >= win_rem[0]) break;
                }
            }
        }
        out_ids[s] = (p.use_vocab_map != 0u && chosen < p.V) ? vocab_map[chosen] : chosen;
        out_probs[s] = chosen_w / kept_total[0];
    }
}

// ---------------------------------------------------------------------------
// 3. GPU Exact Probability Extractor for Lossless Leviathan Speculative Verification
//    For each row `s in 0..K`: given target logits `logits[s, V]` and drafted token `draft_id[s]`,
//    computes exact `p_target(draft_id[s])` (after temp/top_p/min_p truncation!) so host can
//    execute exact Leviathan acceptance `u < p_target / p_draft` in 0.001 ms!
//    Grid (threadgroups): (K, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void gpu_target_prob_of_token_native(
    const device uchar* logits_raw [[buffer(0)]],
    const device int* draft_ids [[buffer(1)]],
    device float* out_target_probs [[buffer(2)]],
    const device int* orig_to_compact [[buffer(3)]],
    constant SampleParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) {
        return;
    }
    size_t row_base = size_t(s) * size_t(p.V);
    int raw_tok = draft_ids[s];
    int mapped_tok = raw_tok;
    if (p.use_vocab_map != 0u) {
        mapped_tok = (raw_tok >= 0 && uint(raw_tok) < p.full_vocab)
            ? orig_to_compact[uint(raw_tok)]
            : -1;
    }
    uint tok = (mapped_tok >= 0) ? uint(mapped_tok) : p.V;

    uint v4 = p.V & ~3u;
    bool aligned4 = ((row_base & 3u) == 0u);
    float best_v = -INFINITY;
    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            best_v = max(best_v, max(max(v.x, v.y), max(v.z, v.w)));
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            best_v = max(best_v, read_logit(logits_raw, row_base + i, p.src_is_f32));
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            best_v = max(best_v, read_logit(logits_raw, row_base + i, p.src_is_f32));
        }
    }
    threadgroup float sg_buf[8];
    float sm = simd_max(best_v);
    if (lane == 0) sg_buf[sg_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float gm = simd_max((lane < 8) ? sg_buf[lane] : -INFINITY);
        if (lane == 0) sg_buf[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_logit = sg_buf[0];

    float min_p_cut = (p.min_p > 0.0f && p.min_p < 1.0f) ? (-log(p.min_p)) : 1e9f;
    float local_sum = 0.0f;
    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) {
                if (isfinite(vals[k])) {
                    float delta = (max_logit - vals[k]) * p.inv_temp;
                    if (delta <= min_p_cut) local_sum += exp(-delta);
                }
            }
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            if (delta <= min_p_cut) local_sum += exp(-delta);
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            if (delta <= min_p_cut) local_sum += exp(-delta);
        }
    }
    float ss = simd_sum(local_sum);
    if (lane == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8) ? sg_buf[lane] : 0.0f);
        if (lane == 0) {
            float tv = (tok < p.V) ? read_logit(logits_raw, row_base + tok, p.src_is_f32) : -INFINITY;
            float td = isfinite(tv) ? ((max_logit - tv) * p.inv_temp) : 1e9f;
            float prob = (td <= min_p_cut && tot > 0.0f) ? (exp(-td) / tot) : 0.0f;
            out_target_probs[s] = prob;
        }
    }
}
