#include "common.cuh"

// CUDA port of crates/metal-runtime/shaders/requantize.metal: on-GPU load-time affine
// requantization of (src_bits, src_g) weights to (dst_bits in {3, 4, 6}, dst_g = 64).

namespace requantize_detail {

// Byte-identical to RequantParams in crates/backend/src/params.rs.
struct RequantParams {
    uint N;
    uint K;
    uint src_bits;
    uint src_g;
    uint dst_bits;  // 3, 4, or 6
};

__device__ __forceinline__ float dequant_one(const uchar* row_bytes, const bfloat* s_row, const bfloat* b_row, uint k,
                                             uint src_bits, uint src_g) {
    uint q = 0;
    if (src_bits == 8) {
        q = static_cast<uint>(row_bytes[k]);
    } else if (src_bits == 6) {
        const uint rem = k & 3u;
        const uchar* p = row_bytes + (k >> 2) * 3;
        const uint b0 = p[0];
        const uint b1 = p[1];
        const uint b2 = p[2];
        if (rem == 0) {
            q = b0 & 0x3Fu;
        } else if (rem == 1) {
            q = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
        } else if (rem == 2) {
            q = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
        } else {
            q = (b2 >> 2) & 0x3Fu;
        }
    } else if (src_bits == 4) {
        const uint byte_v = row_bytes[k >> 1];
        q = (k & 1u) ? ((byte_v >> 4) & 0xFu) : (byte_v & 0xFu);
    } else {
        const uchar* p = row_bytes + (k >> 3) * 3;
        const uint bits24 = static_cast<uint>(p[0]) | (static_cast<uint>(p[1]) << 8) | (static_cast<uint>(p[2]) << 16);
        q = (bits24 >> ((k & 7u) * 3)) & 0x7u;
    }
    const uint g_idx = k / src_g;
    return fmaf(static_cast<float>(q), static_cast<float>(s_row[g_idx]), static_cast<float>(b_row[g_idx]));
}

}  // namespace requantize_detail

// One warp quantizes one 64-element output group (2 elements per lane).
// dispatch_threads((32, K / 64, N), (32, 1, 1)): every block is a single warp sharing (g_out, row),
// so the early returns are warp-uniform and the shuffles below stay convergent.
Q4_KERNEL requantize_affine_g64(Q4_GRID_PARAM, const uchar* __restrict__ src_w, const bfloat* __restrict__ src_s,
                                const bfloat* __restrict__ src_b, uchar* __restrict__ dst_w,
                                bfloat* __restrict__ dst_s, bfloat* __restrict__ dst_b,
                                const requantize_detail::RequantParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint g_out = gid.y;
    const uint row = gid.z;
    if (row >= p.N || g_out * 64 >= p.K) {
        return;
    }

    const size_t src_stride = (static_cast<size_t>(p.K) * static_cast<size_t>(p.src_bits)) >> 3;
    const size_t dst_stride = (static_cast<size_t>(p.K) * static_cast<size_t>(p.dst_bits)) >> 3;
    const uint src_groups = p.K / p.src_g;
    const uint dst_groups = p.K / 64;

    const uchar* sw = src_w + static_cast<size_t>(row) * src_stride;
    const bfloat* ss = src_s + static_cast<size_t>(row) * static_cast<size_t>(src_groups);
    const bfloat* sb = src_b + static_cast<size_t>(row) * static_cast<size_t>(src_groups);

    const uint k0 = g_out * 64 + lane * 2;
    const float v0 = requantize_detail::dequant_one(sw, ss, sb, k0, p.src_bits, p.src_g);
    const float v1 = requantize_detail::dequant_one(sw, ss, sb, k0 + 1, p.src_bits, p.src_g);

    const float mn = simd_min(fminf(v0, v1));
    const float mx = simd_max(fmaxf(v0, v1));
    const float qmax = static_cast<float>((1u << p.dst_bits) - 1u);
    const float scale = (mx > mn) ? ((mx - mn) / qmax) : 1.0f;
    const float inv_scale = (mx > mn) ? (qmax / (mx - mn)) : 0.0f;
    const float bias = mn;

    if (lane == 0) {
        dst_s[static_cast<size_t>(row) * static_cast<size_t>(dst_groups) + g_out] = bfloat(scale);
        dst_b[static_cast<size_t>(row) * static_cast<size_t>(dst_groups) + g_out] = bfloat(bias);
    }

    const uint q0 = static_cast<uint>(fminf(fmaxf(rintf((v0 - bias) * inv_scale), 0.0f), qmax));
    const uint q1 = static_cast<uint>(fminf(fmaxf(rintf((v1 - bias) * inv_scale), 0.0f), qmax));

    uchar* dw = dst_w + static_cast<size_t>(row) * dst_stride;
    if (p.dst_bits == 4) {
        // 2 weights -> 1 byte per lane (32 bytes for the 64-element group).
        dw[g_out * 32 + lane] = static_cast<uchar>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
    } else if (p.dst_bits == 6) {
        // Pair adjacent lanes (even lane packs 4 weights into 3 bytes).
        const uint q2 = simd_shuffle_down(q0, 1u);
        const uint q3 = simd_shuffle_down(q1, 1u);
        if ((lane & 1u) == 0) {
            uchar* outp = dw + (g_out * 16 + (lane >> 1)) * 3;
            outp[0] = static_cast<uchar>((q0 & 0x3Fu) | ((q1 & 0x3u) << 6));
            outp[1] = static_cast<uchar>(((q1 >> 2) & 0xFu) | ((q2 & 0xFu) << 4));
            outp[2] = static_cast<uchar>(((q2 >> 4) & 0x3u) | ((q3 & 0x3Fu) << 2));
        }
    } else if (p.dst_bits == 3) {
        // Groups of 4 lanes (8 weights -> 3 bytes).
        const uint q2 = simd_shuffle_down(q0, 1u);
        const uint q3 = simd_shuffle_down(q1, 1u);
        const uint q4 = simd_shuffle_down(q0, 2u);
        const uint q5 = simd_shuffle_down(q1, 2u);
        const uint q6 = simd_shuffle_down(q0, 3u);
        const uint q7 = simd_shuffle_down(q1, 3u);
        if ((lane & 3u) == 0) {
            const uint bits24 = (q0 & 7u) | ((q1 & 7u) << 3) | ((q2 & 7u) << 6) | ((q3 & 7u) << 9) |
                                ((q4 & 7u) << 12) | ((q5 & 7u) << 15) | ((q6 & 7u) << 18) | ((q7 & 7u) << 21);
            uchar* outp = dw + (g_out * 8 + (lane >> 2)) * 3;
            outp[0] = static_cast<uchar>(bits24 & 0xFFu);
            outp[1] = static_cast<uchar>((bits24 >> 8) & 0xFFu);
            outp[2] = static_cast<uchar>((bits24 >> 16) & 0xFFu);
        }
    }
}
