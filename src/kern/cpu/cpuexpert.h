// cpuexpert.h - one routed NVFP4 expert (spec 04) on the CPU, read from its block in pinned RAM as it lies there: the fragment order
// of the card's kernels (src/load/fragment.h), no second copy. The arithmetic is that of W4A16 on the card (weights exact, h rounded to
// f16, f32 sums) in another order of summation: the results agree to about 1e-6, not in every bit.
// cpuexpert.cpp is compiled once per instruction set (CMakeLists.txt); cpu_expert_kernel() picks by what the processor has.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fp4::kern {

// Sizes of the expert a kernel is asked for (src/model/dims.h; the tests use the same).
struct CpuExpertKernel {
    const char* name;
    // x of one row (hidden f16 values) in the order the products read it: cpu_x_floats(hidden) floats, 64-byte aligned.
    void (*expand)(const uint16_t* x, int K, float* out);
    // Tiles [t0, t1) of gate+up (16 fused rows each) for n rows x[i] (expanded): h[i][8 t .. 8 t + 7] = f16(silu(s g) * (s u)), as f32.
    void (*gate_up)(const uint8_t* codes, const uint8_t* scales, int K, float s, int t0, int t1, int n, const float* const* x, float* const* h);
    // Tiles [t0, t1) of down (16 rows each) for n rows h[i] (plain order, K values): y[i][16 t .. 16 t + 15] = s * (W h).
    void (*down)(const uint8_t* codes, const uint8_t* scales, int K, float s, int t0, int t1, int n, const float* const* h, float* const* y);
};
inline constexpr size_t cpu_x_floats(int K) { return static_cast<size_t>(K) * 2; }

// `want`: "avx512", "avx2", "base" or nullptr for the best this processor has; nullptr when it is not there.
const CpuExpertKernel* cpu_expert_kernel(const char* want = nullptr);

}  // namespace fp4::kern
