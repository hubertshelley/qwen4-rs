// Native Metal 4 GPU-side argmax & logits helper kernels (`clade:DES-401`).
// Avoids copying 129,280 logits to CPU on greedy decode steps (copies only 4 bytes!).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct ArgmaxParams {
    uint vocab_size;
    uint num_blocks;
};

// Pass 1: Grid (threadgroups): (num_blocks = 256, 1, 1), TG: (256, 1, 1).
kernel void argmax_pass1_bf16(
    const device bfloat* logits [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_ids [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint stride = p.num_blocks * 256;
    uint start = tgid * 256 + tid;

    float best_v = -1e30f;
    uint best_i = 0;
    for (uint i = start; i < p.vocab_size; i += stride) {
        float v = float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Intra-simdgroup reduction
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float s_vals[8];
    threadgroup uint s_ids[8];
    if (lane == 0) {
        s_vals[sgitg] = best_v;
        s_ids[sgitg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? s_vals[lane] : -1e30f;
        uint id = (lane < 8) ? s_ids[lane] : 0u;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(id, offset);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            block_vals[tgid] = v;
            block_ids[tgid] = id;
        }
    }
}

// Pass 2: Grid (threadgroups): (1, 1, 1), TG: (256, 1, 1).
kernel void argmax_pass2_f32(
    const device float* block_vals [[buffer(0)]],
    const device uint* block_ids [[buffer(1)]],
    device uint* out_token [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float v = (tid < p.num_blocks) ? block_vals[tid] : -1e30f;
    uint id = (tid < p.num_blocks) ? block_ids[tid] : 0u;

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(v, offset);
        uint oi = simd_shuffle_down(id, offset);
        if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
        }
    }

    threadgroup float s_vals[8];
    threadgroup uint s_ids[8];
    if (lane == 0) {
        s_vals[sgitg] = v;
        s_ids[sgitg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float bv = (lane < 8) ? s_vals[lane] : -1e30f;
        uint bid = (lane < 8) ? s_ids[lane] : 0u;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(bv, offset);
            uint oi = simd_shuffle_down(bid, offset);
            if (ov > bv || (ov == bv && oi < bid)) {
                bv = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            out_token[0] = bid;
        }
    }
}

kernel void logits_bf16_to_f32(
    const device bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    dst[gid] = float(src[gid]);
}
