#pragma once

#include <metal_stdlib>
using namespace metal;

// Portable BF16 storage and conversion helpers across all Apple Silicon Metal tiers:
// - Metal 3.1+ / Metal 4.0 (macOS 14.0+): zero-overhead native hardware `bfloat` / `bfloat4`.
// - Metal 2.4 / 3.0 (macOS 12.0–13.x): exact IEEE-754 RNE software conversion over `ushort`.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310

typedef bfloat bf16_t;

inline float bf16_to_f32(bf16_t v) {
    return float(v);
}

inline bf16_t f32_to_bf16(float v) {
    return bfloat(v);
}

inline float4 bf16x4_to_f32x4(device const bf16_t* p) {
    return float4(*reinterpret_cast<device const bfloat4*>(p));
}

#else

typedef ushort bf16_t;

inline float bf16_to_f32(bf16_t v) {
    return as_type<float>(uint(v) << 16);
}

inline bf16_t f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    uint rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return ushort((u + rounding_bias) >> 16);
}

inline float4 bf16x4_to_f32x4(device const bf16_t* p) {
    ushort4 q = *reinterpret_cast<device const ushort4*>(p);
    return float4(
        as_type<float>(uint(q.x) << 16),
        as_type<float>(uint(q.y) << 16),
        as_type<float>(uint(q.z) << 16),
        as_type<float>(uint(q.w) << 16)
    );
}

#endif
