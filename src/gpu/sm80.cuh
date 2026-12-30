// sm80.cuh - what the kernels use in place of instructions that compute capability 8.0 (GA100: the CMP 170HX) does not
// have. The kernels were written for 12.1; the notes say what each stand-in costs.
//   programmatic dependent launch (griddepcontrol, 9.0+): none. Kernels of a stream run one after another, so the
//     "wait" is always satisfied and the trigger has no receiver; the launch attribute is not set.
//   CTA clusters, distributed shared memory, mbarrier, bulk copies (9.0+): the kernels that used them have other forms
//     (gdn.cu, draft.cu, hc/window.cu, qsa.cu, prod.cu).
//   FP4 / FP8 tensor products (10.0+): none (moe_a8.cuh); the routed experts run their f16 form.
//   E2M1 / E4M3 conversions (10.0+): softfp.h.
#pragma once

#if !FP4_SM80
#error "sm80.cuh is for NIBBLER_GPU=cmp170hx alone"
#endif

#include <cuda_runtime.h>

#include <cstdint>

#include "src/gpu/softfp.h"

// 1 where the mxf8f6f4 / mxf4nvf4 tensor products exist
#define FP4_MX_MMA 0

namespace fp4::gpu {

// The most shared memory a CTA may have on 8.0, static and dynamic together (static alone: 48 KB, ptxas checks it).
inline constexpr int kMaxSmem = 160 * 1024;

// SMs of the device, read once. Kernels whose CTAs wait for each other are launched with at most what is resident.
inline int sm_count() {
    static const int n = [] {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
            return 48;
        return sms;
    }();
    return n;
}

}  // namespace fp4::gpu

#ifdef __CUDACC__
namespace fp4::sm80 {

// Two f32 to f16x2, round to nearest even, `lo` in the low half (cvt.rn.f16x2.f32 is 9.0+).
__device__ __forceinline__ uint32_t f16x2_rn(float lo, float hi) {
    uint32_t d;
    asm("{ .reg .b16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(d) : "f"(lo), "f"(hi));
    return d;
}
// The same toward zero for values >= +0, at most the largest finite f16 (cvt.rz.satfinite.f16x2.f32).
__device__ __forceinline__ uint32_t f16x2_rz_pos(float lo, float hi) {
    const float l = fminf(lo, 65504.f), h = fminf(hi, 65504.f);
    uint32_t d;
    asm("{ .reg .b16 l, h; cvt.rz.f16.f32 l, %1; cvt.rz.f16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(d) : "f"(l), "f"(h));
    return d;
}

}  // namespace fp4::sm80
#endif
