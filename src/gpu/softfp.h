// softfp.h - the small-float conversions the kernels need and compute capability 8.0 (GA100: CMP 170HX) has no
// instructions for: E2M1 and E4M3 to f16 (cvt.rn.f16x2.e2m1x2 / .e4m3x2 are sm_100+) and f32 to E4M3 / E2M1 with
// rounding to nearest even and saturation to the largest finite value. Integer code only, for the host and the
// device alike: tests/gpu/softfp_tests.cpp checks every code and every rounding boundary without a GPU.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define FP4_HD __host__ __device__ __forceinline__
#else
#define FP4_HD inline
#endif

namespace fp4::softfp {

// f16 bits of one E2M1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6. Their f16 forms have a zero low byte, so
// the high bytes fit two registers (the device form below is one byte permute).
inline constexpr uint32_t kE2m1Lo = 0x3E3C3800u, kE2m1Hi = 0x46444240u;

// prmt.b32 without the sign-replicate mode: byte i of the result is byte (nibble i of s) & 7 of {b, a}.
FP4_HD uint32_t pick_bytes(uint32_t a, uint32_t b, uint32_t s) {
#ifdef __CUDA_ARCH__
    return __byte_perm(a, b, s);
#else
    const uint64_t v = (static_cast<uint64_t>(b) << 32) | a;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= static_cast<uint32_t>((v >> (8 * ((s >> (4 * i)) & 7u))) & 0xffu) << (8 * i);
    return r;
#endif
}

// One code byte (the low byte of `c`; higher bits are ignored) to two f16, low nibble -> low half. Exact, -0 kept.
FP4_HD uint32_t e2m1x2_to_f16x2(uint32_t c) {
    // nibbles 0 and 2 of the selector are 0: byte 0 of the table is zero, the low bytes of both halves
    const uint32_t sel = ((c & 0x07u) << 4) | ((c & 0x70u) << 8);
    return pick_bytes(kE2m1Lo, kE2m1Hi, sel) | ((c & 0x08u) << 12) | ((c & 0x80u) << 24);
}

// prmt.b32 with its sign-replicate mode: nibble i of s with bit 3 set gives byte i = 0xff or 0x00, the sign of the byte picked.
FP4_HD uint32_t pick_signs(uint32_t a, uint32_t b, uint32_t s) {
#ifdef __CUDA_ARCH__
    uint32_t r;   // not __byte_perm: it clears bit 3 of every nibble of s (& 0x7777), and all weights came out positive
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
#else
    const uint64_t v = (static_cast<uint64_t>(b) << 32) | a;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (s >> (4 * i)) & 15u, y = static_cast<uint32_t>(v >> (8 * (n & 7u))) & 0xffu;
        r |= (n & 8u ? (y & 0x80u ? 0xffu : 0u) : y) << (8 * i);
    }
    return r;
#endif
}
// The 8 codes of a word to 4 f16x2, the values of e2m1x2_to_f16x2(c >> 8 p): the codes themselves are the selector of the byte
// permute, four at a time, instead of one selector built per pair.
FP4_HD void e2m1x8_to_f16x8(uint32_t c, uint32_t (&o)[4]) {
    const uint32_t m = c & 0x77777777u;
    for (int i = 0; i < 2; ++i) {
        const uint32_t hi = pick_bytes(kE2m1Lo, kE2m1Hi, i ? m >> 16 : m);                      // the high bytes, unsigned
        const uint32_t sg = pick_signs(0x80808080u, 0x80808080u, i ? c >> 16 : c);              // 0x80, or 0xff where negative
        const uint32_t b = hi | ((sg << 1) & 0x80808080u);
        o[2 * i] = pick_bytes(b, 0u, 0x1404u), o[2 * i + 1] = pick_bytes(b, 0u, 0x3424u);
    }
}

// One E4M3 byte to f16 bits. Exact, subnormals included; NaN (0x7f / 0xff) becomes the f16 NaN.
FP4_HD uint32_t e4m3_to_f16(uint32_t v) {
    const uint32_t s = (v & 0x80u) << 8, m = v & 0x7fu;
    if (m == 0x7fu) return s | 0x7e00u;
    if (m >= 8u) return s | ((m << 7) + 0x2000u);   // exponent bias 7 -> 15
    // m 2^-9, m = 0 .. 7: normal in f16
    if (m == 0u) return s;
    const uint32_t l = m >= 4u ? 2u : m >= 2u ? 1u : 0u;
    return s | ((6u + l) << 10) | (((m << (3u - l)) & 7u) << 7);
}
// Two E4M3 bytes (the low 16 bits of `v`) to two f16, low byte -> low half.
FP4_HD uint32_t e4m3x2_to_f16x2(uint32_t v) { return e4m3_to_f16(v & 0xffu) | (e4m3_to_f16((v >> 8) & 0xffu) << 16); }

// The same two values / 256, by a shift alone: f16 has 8 more exponent bias, and both formats' subnormals count in steps of their
// smallest. times 256 is exact in f16. Only the NaN codes (0x7f, 0xff; no scale is one) become +-480.
FP4_HD uint32_t e4m3x2_to_f16x2_256th(uint32_t v) {
    const uint32_t t = pick_bytes(v, 0u, 0x1404u);   // {0, byte 0, 0, byte 1}
    return ((t >> 1) & 0x3f803f80u) | (t & 0x80008000u);
}

FP4_HD uint32_t f32_bits(float v) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(v);
#else
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    return u;
#endif
}

// Round to nearest even into a format with MB mantissa bits and exponent bias B, saturating at code MAXC. The codes
// of the positive values are consecutive integers in value order, so one integer rounding does normals and subnormals.
template <int MB, int B, uint32_t MAXC>
FP4_HD uint32_t round_code(uint32_t mag) {   // mag: f32 bits without the sign, not NaN
    const int e = static_cast<int>(mag >> 23) - 127;
    const int emin = 1 - B;
    uint32_t sig, shift, base;
    if (e >= emin) {
        if (e > 127 - B) return MAXC;
        sig = mag & 0x7fffffu, shift = 23 - MB, base = static_cast<uint32_t>(e + B) << MB;
    } else {
        const int d = emin - e;
        if (d > MB + 1) return 0;   // below half of the smallest subnormal
        sig = (mag & 0x7fffffu) | 0x800000u, shift = static_cast<uint32_t>(23 - MB + d), base = 0;
    }
    const uint32_t q = sig >> shift, r = sig & ((1u << shift) - 1u), half = 1u << (shift - 1);
    const uint32_t c = base + q + ((r > half || (r == half && (q & 1u))) ? 1u : 0u);
    return c > MAXC ? MAXC : c;
}
// f32 -> E4M3, RN, satfinite (largest 448 = 0x7e). NaN -> 0x7f.
FP4_HD uint32_t f32_to_e4m3(float v) {
    const uint32_t u = f32_bits(v), s = (u >> 24) & 0x80u, m = u & 0x7fffffffu;
    if (m > 0x7f800000u) return s | 0x7fu;
    return s | round_code<3, 7, 0x7eu>(m);
}
// f32 -> E2M1, RN, satfinite (largest 6 = code 7). NaN has no code: the largest.
FP4_HD uint32_t f32_to_e2m1(float v) {
    const uint32_t u = f32_bits(v), s = (u >> 28) & 0x8u, m = u & 0x7fffffffu;
    if (m > 0x7f800000u) return s | 7u;
    return s | round_code<1, 1, 7u>(m);
}

}  // namespace fp4::softfp
