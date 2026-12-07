// On-GPU load-time affine requantization kernel (`clade:DES-398` Phase M0/M4):
// Converts affine quantized weights (e.g. 8-bit g64/g128 or 6-bit g64) directly to target
// `(dst_bits in {3, 4, 6}, dst_g = 64)` on Apple M5 GPU without round-tripping through host CPU.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct RequantParams {
    uint N;
    uint K;
    uint src_bits;
    uint src_g;
    uint dst_bits; // 3, 4, or 6
};

inline float dequant_one(
    const device uchar* row_bytes,
    const device bfloat* s_row,
    const device bfloat* b_row,
    uint k,
    uint src_bits,
    uint src_g
) {
    uint q = 0;
    if (src_bits == 8) {
        q = uint(row_bytes[k]);
    } else if (src_bits == 6) {
        uint grp = k >> 2;
        uint rem = k & 3;
        const device uchar* p = row_bytes + grp * 3;
        uint b0 = uint(p[0]), b1 = uint(p[1]), b2 = uint(p[2]);
        if (rem == 0) q = b0 & 0x3Fu;
        else if (rem == 1) q = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
        else if (rem == 2) q = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
        else q = (b2 >> 2) & 0x3Fu;
    } else if (src_bits == 4) {
        uchar byte_v = row_bytes[k >> 1];
        q = (k & 1) ? ((byte_v >> 4) & 0xFu) : (byte_v & 0xFu);
    } else {
        uint grp = k >> 3;
        uint rem = k & 7;
        const device uchar* p = row_bytes + grp * 3;
        uint bits24 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
        q = (bits24 >> (rem * 3)) & 0x7u;
    }
    uint g_idx = k / src_g;
    return fma(float(q), float(s_row[g_idx]), float(b_row[g_idx]));
}

// One simdgroup (32 lanes) quantizes one 64-element output group (2 elements per lane).
// Grid: (32, K / 64, N), Threadgroup: (32, 1, 1).
kernel void requantize_affine_g64(
    const device uchar* src_w [[buffer(0)]],
    const device bfloat* src_s [[buffer(1)]],
    const device bfloat* src_b [[buffer(2)]],
    device uchar* dst_w [[buffer(3)]],
    device bfloat* dst_s [[buffer(4)]],
    device bfloat* dst_b [[buffer(5)]],
    constant RequantParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint g_out = gid.y;
    uint row = gid.z;
    if (row >= p.N || g_out * 64 >= p.K) {
        return;
    }

    size_t src_stride = (size_t(p.K) * size_t(p.src_bits)) >> 3;
    size_t dst_stride = (size_t(p.K) * size_t(p.dst_bits)) >> 3;
    uint src_groups = p.K / p.src_g;
    uint dst_groups = p.K / 64;

    const device uchar* sw = src_w + size_t(row) * src_stride;
    const device bfloat* ss = src_s + size_t(row) * size_t(src_groups);
    const device bfloat* sb = src_b + size_t(row) * size_t(src_groups);

    uint k0 = g_out * 64 + lane * 2;
    float v0 = dequant_one(sw, ss, sb, k0, p.src_bits, p.src_g);
    float v1 = dequant_one(sw, ss, sb, k0 + 1, p.src_bits, p.src_g);

    float mn = simd_min(min(v0, v1));
    float mx = simd_max(max(v0, v1));
    float qmax = float((1u << p.dst_bits) - 1u);
    float scale = (mx > mn) ? ((mx - mn) / qmax) : 1.0f;
    float inv_scale = (mx > mn) ? (qmax / (mx - mn)) : 0.0f;
    float bias = mn;

    if (lane == 0) {
        dst_s[size_t(row) * size_t(dst_groups) + g_out] = bfloat(scale);
        dst_b[size_t(row) * size_t(dst_groups) + g_out] = bfloat(bias);
    }

    uint q0 = uint(clamp(rint((v0 - bias) * inv_scale), 0.0f, qmax));
    uint q1 = uint(clamp(rint((v1 - bias) * inv_scale), 0.0f, qmax));

    device uchar* dw = dst_w + size_t(row) * dst_stride;
    if (p.dst_bits == 4) {
        // 2 weights -> 1 byte per lane (32 bytes for the 64-element group).
        dw[g_out * 32 + lane] = uchar((q0 & 0xFu) | ((q1 & 0xFu) << 4));
    } else if (p.dst_bits == 6) {
        // Pair adjacent lanes (even lane packs 4 weights into 3 bytes).
        uint q2 = simd_shuffle_down(q0, 1);
        uint q3 = simd_shuffle_down(q1, 1);
        if ((lane & 1) == 0) {
            uint grp4 = g_out * 16 + (lane >> 1);
            device uchar* outp = dw + grp4 * 3;
            outp[0] = uchar((q0 & 0x3Fu) | ((q1 & 0x3u) << 6));
            outp[1] = uchar(((q1 >> 2) & 0xFu) | ((q2 & 0xFu) << 4));
            outp[2] = uchar(((q2 >> 4) & 0x3u) | ((q3 & 0x3Fu) << 2));
        }
    } else if (p.dst_bits == 3) {
        // Groups of 4 lanes (8 weights -> 3 bytes).
        uint q2 = simd_shuffle_down(q0, 1);
        uint q3 = simd_shuffle_down(q1, 1);
        uint q4 = simd_shuffle_down(q0, 2);
        uint q5 = simd_shuffle_down(q1, 2);
        uint q6 = simd_shuffle_down(q0, 3);
        uint q7 = simd_shuffle_down(q1, 3);
        if ((lane & 3) == 0) {
            uint grp8 = g_out * 8 + (lane >> 2);
            uint bits24 = (q0 & 7u)
                        | ((q1 & 7u) << 3)
                        | ((q2 & 7u) << 6)
                        | ((q3 & 7u) << 9)
                        | ((q4 & 7u) << 12)
                        | ((q5 & 7u) << 15)
                        | ((q6 & 7u) << 18)
                        | ((q7 & 7u) << 21);
            device uchar* outp = dw + grp8 * 3;
            outp[0] = uchar(bits24 & 0xFFu);
            outp[1] = uchar((bits24 >> 8) & 0xFFu);
            outp[2] = uchar((bits24 >> 16) & 0xFFu);
        }
    }
}
