#if FP4_SM80
// ptx.cuh - the single instructions the product kernels are built from (sm_80: what 8.0 lacks comes from src/gpu/sm80.cuh and softfp.h): tensor-core mma, the FP4/E4M3 ->
#else
// ptx.cuh - the single instructions the product kernels are built from (sm_121a): tensor-core mma, the FP4/E4M3 ->
#endif
// f16 conversions, rounding f32 pairs to f16/bf16, the streaming weight load and the PDL controls. Layouts and
// semantics are the ones proven by lab/mma (fragment table) and lab/stream (loads, PDL pattern).
#pragma once
#include <cstdint>
#if FP4_SM80

#include "src/gpu/sm80.cuh"
#endif

namespace fp4::kern::ptx {

// D = A(16x16) * B(16x8) + D, f32 accumulate. a: rows g / g+8, K 2t..2t+1 (a0, a1) and 8+2t..9+2t (a2, a3);
// b: column g, K 2t..2t+1 (b0) and 8+2t..9+2t (b1). The result is truncated (lab/mma), columns are independent.
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// One code byte (low byte of `codes`) to two f16, low nibble -> low half. Exact for all 16 codes (-0 for code 8).
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t codes) {
#if FP4_SM80
    return softfp::e2m1x2_to_f16x2(codes);
#else
    uint32_t d;
    asm("{ .reg .b8 lo, hi; .reg .b16 h; cvt.u16.u32 h, %1; mov.b16 {lo, hi}, h; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(d)
        : "r"(codes));
    return d;
#endif
}
// Two E4M3 bytes (low 16 bits of `v`) to two f16, low byte -> low half. Exact, subnormals included.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
#if FP4_SM80
    return softfp::e4m3x2_to_f16x2(v);
#else
    uint32_t d;
    asm("{ .reg .b16 h; cvt.u16.u32 h, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(v));
    return d;
#endif
}
// f16x2 product, round to nearest. Code times scale is exact here (at most 6 significant bits, S05 4.2).
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
// The 4 scales of a scale word, bytes 0, 1 -> c01, bytes 2, 3 -> c23; the 8 weights of a code word times their scales (sc = one scale
// twice). Without the FP4 instructions (sm_80) a pair at a time took most of the products' instructions: these take half as many and
// give the same bits (tests/gpu/softfp_tests.cpp; expert_speed.cu has both).
__device__ __forceinline__ void scales4(uint32_t s4, uint32_t& c01, uint32_t& c23) {
#if FP4_SM80
    c01 = hmul2(softfp::e4m3x2_to_f16x2_256th(s4), 0x5c005c00u);   // times {256, 256}
    c23 = hmul2(softfp::e4m3x2_to_f16x2_256th(s4 >> 16), 0x5c005c00u);
#else
    c01 = e4m3x2_to_f16x2(s4), c23 = e4m3x2_to_f16x2(s4 >> 16);
#endif
}
__device__ __forceinline__ void weights8(uint32_t w, uint32_t sc, uint32_t (&h)[4]) {
#if FP4_SM80
    softfp::e2m1x8_to_f16x8(w, h);
#pragma unroll
    for (int p = 0; p < 4; ++p) h[p] = hmul2(h[p], sc);
#else
#pragma unroll
    for (int p = 0; p < 4; ++p) h[p] = hmul2(e2m1x2_to_f16x2(w >> (8 * p)), sc);
#endif
}
// Two f32 to one f16x2 / bf16x2 word, round to nearest even; `lo` goes to the low half (the lower K index).
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
#if FP4_SM80
    return sm80::f16x2_rn(lo, hi);
#else
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
#endif
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

// Weight stream: 16 bytes read once, kept out of L1 so the activations stay there (lab/stream "Loads").
__device__ __forceinline__ uint4 ldw(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

// PDL (lab/graph): trigger at the start, wait before the first read of the previous kernel's output. Both are
// no-ops when the kernel was launched without the programmatic-serialization attribute.
#if FP4_SM80
__device__ __forceinline__ void pdl_trigger() { asm volatile("" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("" ::: "memory"); }
#else
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
#endif

// Named barrier for `threads` threads (a group of warps inside a CTA); id 0 is __syncthreads'.
__device__ __forceinline__ void bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
// The same with a constant id. An id in a register makes ptxas reserve all 16 barriers (EIATTR_NUM_BARRIERS 16),
// which allows only one CTA per SM whatever its size; constant ids 1..R reserve R + 1.
template <int ID>
__device__ __forceinline__ void bar_sync_c(int threads) {
    asm volatile("bar.sync %0, %1;" ::"n"(ID), "r"(threads) : "memory");
}

}  // namespace fp4::kern::ptx
