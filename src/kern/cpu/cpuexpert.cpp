// cpuexpert.cpp - see cpuexpert.h. Compiled several times with other -march values, NIBBLER_CPU_ISA naming the copy: so no inline
// function of the standard library may be used here (the linker keeps one copy of it, perhaps the one with AVX-512).
//
// A step of a tile is 64 columns of 16 rows: 512 bytes, 8 vectors of 16 words. Vector g holds rows g and g + 8: word 4 t + 2 half + hi
// has the 8 codes of columns 8 t + 32 half + 0..7 of row g + 8 hi, lowest nibble first. So nibble i of all words is one vector of 16
// weights, whose columns are the same in every vector of every tile: x is laid out once for them (expand), 8 vectors per step.
#include <stdint.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "src/kern/cpu/cpuexpert.h"

#ifndef NIBBLER_CPU_ISA
#define NIBBLER_CPU_ISA base
#endif
#define FP4_CAT2(a, b) a##b
#define FP4_CAT(a, b) FP4_CAT2(a, b)

namespace fp4::kern {
namespace {

typedef float V __attribute__((vector_size(64)));
typedef uint32_t U __attribute__((vector_size(64)));
typedef int32_t I __attribute__((vector_size(64)));
typedef uint16_t H16 __attribute__((vector_size(32)));
typedef uint8_t B16 __attribute__((vector_size(16)));
#define AI static inline __attribute__((always_inline))

AI V all(float v) { return V{} + v; }
AI U allu(uint32_t v) { return U{} + v; }
AI V loadv(const void* p) { V v; __builtin_memcpy(&v, p, 64); return v; }
AI void storev(void* p, V v) { __builtin_memcpy(p, &v, 64); }

AI V fma(V a, V b, V c) {
#if defined(__AVX512F__)
    return reinterpret_cast<V>(_mm512_fmadd_ps(reinterpret_cast<__m512>(a), reinterpret_cast<__m512>(b), reinterpret_cast<__m512>(c)));
#else
    return a * b + c;
#endif
}

// E2M1: 0 0.5 1 1.5 2 3 4 6 and their negatives, by the low 4 bits of every word
AI V weight(U words) {
#if defined(__AVX512F__)
    const __m512 lut = _mm512_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
    return reinterpret_cast<V>(_mm512_permutexvar_ps(reinterpret_cast<__m512i>(words), lut));   // (reads 4 bits of each index)
#elif defined(__AVX2__)
    const __m256 lut = _mm256_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f);
    union { V v; __m256 h[2]; } o;
    union { U u; __m256i h[2]; } w{words};
    for (int k = 0; k < 2; ++k)
        o.h[k] = _mm256_xor_ps(_mm256_permutevar8x32_ps(lut, w.h[k]), _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_srli_epi32(w.h[k], 3), 31)));
    return o.v;
#else
    const V lut = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return __builtin_shuffle(lut, reinterpret_cast<I>(words & 15u));
#endif
}

// The E4M3 scales of vector g of step s, one per word: words `lo` = t >> 1 of the quad, bytes 2 hi + half (fragment.h)
AI V scale(const uint8_t* quad, int g, int s) {
    const uint8_t* p = quad + 32 * g + 4 * s;   // lo = 0; lo = 1 lies 16 bytes on
    uint32_t a, b;
    __builtin_memcpy(&a, p, 4), __builtin_memcpy(&b, p + 16, 4);
    typedef uint64_t D2 __attribute__((vector_size(16)));
    const B16 raw = reinterpret_cast<B16>(D2{a | static_cast<uint64_t>(b) << 32, 0});
    const B16 at = {0, 2, 1, 3, 0, 2, 1, 3, 4, 6, 5, 7, 4, 6, 5, 7};
    const U e = __builtin_convertvector(__builtin_shuffle(raw, at), U);
    const V normal = reinterpret_cast<V>((e << 20) + (120u << 23)), small = __builtin_convertvector(reinterpret_cast<I>(e), V) * (1.f / 512);
    return e < 8u ? small : normal;
}

// f16 -> f32, every value exact (no value here is infinite)
AI V widen(H16 h) {
    const U w = __builtin_convertvector(h, U), m = (w & 0x7FFFu) << 13, sign = (w & 0x8000u) << 16;
    const V normal = reinterpret_cast<V>(m + (112u << 23)), small = __builtin_convertvector(reinterpret_cast<I>(w & 0x3FFu), V) * 0x1p-24f;
    return reinterpret_cast<V>(reinterpret_cast<U>((w & 0x7C00u) != 0u ? normal : small) | sign);
}

// f32 rounded to the nearest f16, as f32. By integers: no compiler option can fold it away.
AI V round16(V v) {
    const U b = reinterpret_cast<U>(v), sign = b & 0x80000000u, a = b & 0x7FFFFFFFu;
    const U r = (a + 0xFFFu + ((a >> 13) & 1u)) & ~0x1FFFu;                                              // half to even
    const V tiny = __builtin_convertvector(__builtin_convertvector(reinterpret_cast<V>(a) * 0x1p24f + .5f, I), V);   // below 2^-14: steps of 2^-24
    const U top = r > 0x477FE000u ? allu(0x477FE000u) : r;                                                 // 65504 instead of an infinity
    const U out = a < 0x38800000u ? reinterpret_cast<U>(tiny * 0x1p-24f) : top;
    return reinterpret_cast<V>(out | sign);
}

// x / (1 + exp(-x)). exp by 2^n * a polynomial on |r| <= ln2 / 2 (Cephes expf, below 2 ulp)
AI V silu(V x) {
    V t = -x;
    t = t > 88.f ? all(88.f) : t, t = t < -87.f ? all(-87.f) : t;
    const V kf = t * 1.44269504088896341f;
    const I n = __builtin_convertvector(kf + (kf < 0.f ? all(-.5f) : all(.5f)), I);
    const V nf = __builtin_convertvector(n, V);
    const V r = fma(nf, all(2.12194440e-4f), fma(nf, all(-0.693359375f), t));
    V p = all(1.9875691500e-4f);
    p = fma(p, r, all(1.3981999507e-3f)), p = fma(p, r, all(8.3334519073e-3f)), p = fma(p, r, all(4.1665795894e-2f));
    p = fma(p, r, all(1.6666665459e-1f)), p = fma(p, r, all(5.0000001201e-1f));
    p = fma(p * r, r, r) + 1.f;
    return x / (1.f + p * reinterpret_cast<V>((n + 127) << 23));
}

void expand(const uint16_t* x, int K, float* out) {
    float w[64];
    for (int s = 0; s < K / 64; ++s, x += 64) {
        for (int k = 0; k < 4; ++k) {
            H16 h;
            __builtin_memcpy(&h, x + 16 * k, 32);
            storev(w + 16 * k, widen(h));
        }
        for (int i = 0; i < 8; ++i)
            for (int l = 0; l < 16; ++l) *out++ = w[8 * (l >> 2) + 32 * ((l >> 1) & 1) + i];
    }
}
void expand_f32(const float* w, int K, float* out) {
    for (int s = 0; s < K / 64; ++s, w += 64)
        for (int i = 0; i < 8; ++i)
            for (int l = 0; l < 16; ++l) *out++ = w[8 * (l >> 2) + 32 * ((l >> 1) & 1) + i];
}

// The 16 sums of tile t for N rows: r[c][0..15]
template <int N>
AI void tile(const uint8_t* codes, const uint8_t* scales, int K, int t, const float* const* x, float (*r)[16]) {
    const int S = K / 64, Q = (K + 255) / 256;
    const uint8_t *w = codes + static_cast<size_t>(t) * S * 512, *q = scales + static_cast<size_t>(t) * Q * 256;
    V acc[8][N] = {};
    for (int s = 0; s < S; ++s, w += 512) {
        const uint8_t* quad = q + 256 * (s >> 2);
        // Every line of the step 2 KiB on: the pinned RAM has 4 KiB pages, at whose ends the processor's own prefetching stops
        // (one line of the eight was asked for before: 20 GB/s with 9 threads, a quarter of what the memory gives)
#pragma GCC unroll 8
        for (int l = 0; l < 8; ++l) __builtin_prefetch(w + 2048 + 64 * l);
        __builtin_prefetch(quad + 512 + 64 * (s & 3));
        for (int g = 0; g < 8; ++g) {
            U code;
            __builtin_memcpy(&code, w + 64 * g, 64);
            V sum[N] = {};
#pragma GCC unroll 8
            for (int i = 0; i < 8; ++i, code >>= 4) {
                const V v = weight(code);
#pragma GCC unroll 4
                for (int c = 0; c < N; ++c) sum[c] = fma(v, loadv(x[c] + 128 * s + 16 * i), sum[c]);
            }
            const V k = scale(quad, g, s & 3);
#pragma GCC unroll 4
            for (int c = 0; c < N; ++c) acc[g][c] = fma(sum[c], k, acc[g][c]);
        }
    }
    for (int c = 0; c < N; ++c)
        for (int g = 0; g < 8; ++g) {
            const V& a = acc[g][c];
            r[c][g] = ((a[0] + a[2]) + (a[4] + a[6])) + ((a[8] + a[10]) + (a[12] + a[14]));
            r[c][g + 8] = ((a[1] + a[3]) + (a[5] + a[7])) + ((a[9] + a[11]) + (a[13] + a[15]));
        }
}

template <int N>
void gate_up_n(const uint8_t* codes, const uint8_t* scales, int K, float s, int t0, int t1, const float* const* x, float* const* h) {
    float g[N][16], u[N][16], r[N][16];
    for (int t = t0; t < t1; ++t) {
        tile<N>(codes, scales, K, t, x, r);
        const int half = 8 * ((t - t0) & 1);
        for (int c = 0; c < N; ++c) __builtin_memcpy(g[c] + half, r[c], 32), __builtin_memcpy(u[c] + half, r[c] + 8, 32);
        if (!half && t + 1 < t1) continue;
        for (int c = 0; c < N; ++c) {
            if (!half) __builtin_memset(g[c] + 8, 0, 32), __builtin_memset(u[c] + 8, 0, 32);
            const V o = round16(silu(s * loadv(g[c])) * (s * loadv(u[c])));
            __builtin_memcpy(h[c] + 8 * (t - half / 8), &o, half ? 64 : 32);
        }
    }
}
void gate_up(const uint8_t* codes, const uint8_t* scales, int K, float s, int t0, int t1, int n, const float* const* x, float* const* h) {
    for (; n >= 4; n -= 4, x += 4, h += 4) gate_up_n<4>(codes, scales, K, s, t0, t1, x, h);
    if (n == 3) gate_up_n<3>(codes, scales, K, s, t0, t1, x, h);
    if (n == 2) gate_up_n<2>(codes, scales, K, s, t0, t1, x, h);
    if (n == 1) gate_up_n<1>(codes, scales, K, s, t0, t1, x, h);
}

template <int N>
void down_n(const uint8_t* codes, const uint8_t* scales, int K, float s, int t0, int t1, const float* const* h, float* const* y) {
    alignas(64) float e[N][2 * 1024];
    const float* x[N];
    for (int c = 0; c < N; ++c) expand_f32(h[c], K, e[c]), x[c] = e[c];
    float r[N][16];
    for (int t = t0; t < t1; ++t) {
        tile<N>(codes, scales, K, t, x, r);
        for (int c = 0; c < N; ++c) storev(y[c] + 16 * t, s * loadv(r[c]));
    }
}
void down(const uint8_t* codes, const uint8_t* scales, int K, float s, int t0, int t1, int n, const float* const* h, float* const* y) {
    for (; n >= 4; n -= 4, h += 4, y += 4) down_n<4>(codes, scales, K, s, t0, t1, h, y);
    if (n == 3) down_n<3>(codes, scales, K, s, t0, t1, h, y);
    if (n == 2) down_n<2>(codes, scales, K, s, t0, t1, h, y);
    if (n == 1) down_n<1>(codes, scales, K, s, t0, t1, h, y);
}

#define FP4_STR2(a) #a
#define FP4_STR(a) FP4_STR2(a)
}  // namespace
extern const CpuExpertKernel FP4_CAT(kCpuExpert_, NIBBLER_CPU_ISA);
const CpuExpertKernel FP4_CAT(kCpuExpert_, NIBBLER_CPU_ISA) = {FP4_STR(NIBBLER_CPU_ISA), expand, gate_up, down};
}  // namespace fp4::kern
