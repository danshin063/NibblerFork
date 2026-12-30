// vec16.h - the sixteen-byte vector operations of the JSON reader, the escaper and the UTF-8 check, under their NEON
// names, for processors without NEON (x86-64). They are written with GCC's vector extensions, so the compiler picks
// the instructions (with -march=x86-64-v2 and later pshufb, psubusb and the like) and the same text compiles on Arm,
// where tests/json/vec16_tests.cpp compares every operation with the real intrinsic.
#pragma once

#include <cstdint>
#include <cstring>

#ifdef FP4_VEC16_TEST
namespace fp4::vec16 {
#endif

typedef uint8_t uint8x16_t __attribute__((vector_size(16)));
typedef int8_t int8x16_t __attribute__((vector_size(16)));

inline uint8x16_t vld1q_u8(const uint8_t* p) noexcept {
    uint8x16_t v;
    std::memcpy(&v, p, 16);
    return v;
}
inline void vst1q_u8(uint8_t* p, uint8x16_t v) noexcept { std::memcpy(p, &v, 16); }
inline uint8x16_t vdupq_n_u8(uint8_t x) noexcept { return uint8x16_t{} + x; }
inline int8x16_t vdupq_n_s8(int8_t x) noexcept { return int8x16_t{} + x; }
inline int8x16_t vreinterpretq_s8_u8(uint8x16_t a) noexcept { return reinterpret_cast<int8x16_t>(a); }
inline uint8x16_t vaddq_u8(uint8x16_t a, uint8x16_t b) noexcept { return a + b; }
inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) noexcept { return a & b; }
inline uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) noexcept { return a | b; }
inline uint8x16_t veorq_u8(uint8x16_t a, uint8x16_t b) noexcept { return a ^ b; }
inline uint8x16_t vceqq_u8(uint8x16_t a, uint8x16_t b) noexcept { return reinterpret_cast<uint8x16_t>(a == b); }
inline uint8x16_t vcltq_u8(uint8x16_t a, uint8x16_t b) noexcept { return reinterpret_cast<uint8x16_t>(a < b); }
inline uint8x16_t vcltq_s8(int8x16_t a, int8x16_t b) noexcept { return reinterpret_cast<uint8x16_t>(a < b); }
inline uint8x16_t vshrq_n_u8(uint8x16_t a, int n) noexcept { return a >> n; }
// a - b, not below zero
inline uint8x16_t vqsubq_u8(uint8x16_t a, uint8x16_t b) noexcept { return (a - b) & reinterpret_cast<uint8x16_t>(a >= b); }
// Table lookup: index 16 and up gives zero.
inline uint8x16_t vqtbl1q_u8(uint8x16_t table, uint8x16_t index) noexcept {
    return __builtin_shuffle(table, index) & reinterpret_cast<uint8x16_t>(index < vdupq_n_u8(16));
}
// Bytes n .. n + 15 of a followed by b (n = 0 .. 15).
inline uint8x16_t vextq_u8(uint8x16_t a, uint8x16_t b, int n) noexcept {
    constexpr uint8x16_t up = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    return __builtin_shuffle(a, b, up + static_cast<uint8_t>(n));
}
// The largest byte.
inline uint8_t vmaxvq_u8(uint8x16_t v) noexcept {
    auto top = [](uint8x16_t a, uint8x16_t b) {
        const uint8x16_t m = reinterpret_cast<uint8x16_t>(a > b);
        return (a & m) | (b & ~m);
    };
    v = top(v, vextq_u8(v, v, 8));
    v = top(v, vextq_u8(v, v, 4));
    v = top(v, vextq_u8(v, v, 2));
    v = top(v, vextq_u8(v, v, 1));
    return v[0];
}
// A byte-wise comparison result as 64 bits, four per byte, lowest byte first (simd.h nibbles).
inline uint64_t nibbles_of(uint8x16_t mask) noexcept {
    constexpr uint8x16_t even = {0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14};
    const uint8x16_t odd = even + static_cast<uint8_t>(1);
    const uint8x16_t n = (__builtin_shuffle(mask, even) & 0x0F) | (__builtin_shuffle(mask, odd) & 0xF0);
    uint64_t r;
    std::memcpy(&r, &n, 8);
    return r;
}

#ifdef FP4_VEC16_TEST
}  // namespace fp4::vec16
#endif
