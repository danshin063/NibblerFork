// gpucheck.cu - a first look at a CMP 170HX before any model is loaded, a few seconds:
//   1. the card: compute capability, SMs, memory, what CUDA says of the PCIe link's device;
//   2. the throttle: FP32 fused multiply-add, FP32 multiply then add, f16 tensor products. A locked card runs the first at
//      a small fraction of the second; the kernels use fused multiply-adds throughout, so this decides the speed;
//   3. memory: HBM read, host <-> card copies (pinned): the PCIe link as it really is;
//      and what the NVFP4 weights cost: their decoding against the time their smaller size saves in reading;
//   4. every byte of the card's memory that can be allocated, written and read back (--mem): an unlocked or re-balled card
//      with a bad region shows it here and not as a wrong token;
//   5. the stand-ins of the missing instructions (src/gpu/sm80.cuh, softfp.h) on the card against the host.
// Exit 0: 4 and 5 are right. usage: gpucheck [--mem]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/gpu/sm80.cuh"
#include "src/kern/prod/ptx.cuh"

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));     \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

constexpr int kIter = 4096;

// MODE 0: 8 fma per step; 1: 8 multiplies and 8 adds per step
template <int MODE>
__global__ void flops_kernel(float a, float b, float* out) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = static_cast<float>(threadIdx.x + i);
    for (int k = 0; k < kIter; ++k)
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = MODE == 0 ? __fmaf_rn(v[i], a, b) : __fadd_rn(__fmul_rn(v[i], a), b);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i];
    if (s == 12345.678f) *out = s;
}
// 4 m16n8k16 products per step and warp: 16 * 8 * 16 * 2 operations each
__global__ void mma_kernel(uint32_t w, float* out) {
    float d[4][4] = {};
    const uint32_t a[4] = {w, w, w, w}, b[2] = {w, w};
    for (int k = 0; k < kIter; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) fp4::kern::ptx::mma_f16(d[i], a, b);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    if (s == 12345.678f) *out = s;
}
// NVFP4 codes to scaled f16 as the product tiles do it, on registers alone: 32 weights per step. MODE 1: the same loop
// without the decoding.
template <int MODE>
__global__ void decode_kernel(uint32_t seed, uint32_t scale, uint32_t* out) {
    uint32_t w[4], x[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = seed * (threadIdx.x + 512 * i + 1);
    for (int k = 0; k < kIter; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int p = 0; p < 4; ++p)
                x[p] ^= MODE == 0 ? fp4::kern::ptx::hmul2(fp4::softfp::e2m1x2_to_f16x2(w[i] >> (8 * p)), scale) : w[i] + p;
            w[i] += 0x9E3779B9u;
        }
    if ((x[0] ^ x[1] ^ x[2] ^ x[3]) == 0x12345678u) *out = x[0];
}
__global__ void read_kernel(const uint4* p, size_t n, unsigned* out) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned x = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) {
        const uint4 v = __ldcs(p + i);
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0x9E3779B9u) *out = x;
}
__device__ __forceinline__ unsigned long long mix(unsigned long long i, unsigned long long seed) {
    i = (i + seed) * 0x9E3779B97F4A7C15ull;
    return i ^ (i >> 29);
}
__global__ void fill_kernel(unsigned long long* p, size_t n, unsigned long long base, unsigned long long seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) p[i] = mix(base + i, seed);
}
__global__ void verify_kernel(const unsigned long long* p, size_t n, unsigned long long base, unsigned long long seed,
                              unsigned long long* bad) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) c += p[i] != mix(base + i, seed);
    if (c) atomicAdd(bad, c);
}
// per index i: the conversions of the 16-bit value i, and f32 pairs to f16 and back to the two 8-bit formats
__global__ void conv_kernel(uint32_t* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = __half2float(__ushort_as_half(static_cast<unsigned short>(i))) * 1.0007f;
    out[4 * i] = fp4::softfp::e2m1x2_to_f16x2(i);
    out[4 * i + 1] = fp4::softfp::e4m3x2_to_f16x2(i);
    out[4 * i + 2] = fp4::softfp::f32_to_e4m3(v) | fp4::softfp::f32_to_e2m1(v) << 8;
    // the asm pair against the one-value conversion of CUDA's header: 0 where they agree
    const uint32_t a = fp4::sm80::f16x2_rn(v, -v);
    const uint32_t lo = __half_as_ushort(__float2half_rn(v)), hi = __half_as_ushort(__float2half_rn(-v));
    const float p = fabsf(v);
    const uint32_t z = fp4::sm80::f16x2_rz_pos(p, p) & 0xffffu, zw = __half_as_ushort(__float2half_rz(fminf(p, 65504.f)));
    out[4 * i + 3] = v != v ? 0u : (a ^ (lo | hi << 16)) | (z ^ zw);
}

// The host's f16 value of bits h (as __half2float).
static float half_value(uint32_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1024.f + static_cast<float>(m), e - 25) : std::ldexp(static_cast<float>(m), -24);
    return (h >> 15) ? -v : v;
}

static cudaStream_t g_st;
template <class F>
static double ms_of(F&& f) {   // best of 3 after a warm-up
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int r = 0; r < 4; ++r) {
        CK(cudaEventRecord(a, g_st));
        f();
        CK(cudaGetLastError());
        CK(cudaEventRecord(b, g_st));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        if (r) best = std::min(best, static_cast<double>(ms));
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return best;
}

int main(int argc, char** argv) {
    const bool mem = argc > 1 && !std::strcmp(argv[1], "--mem");
    int failures = 0, sms = 0, driver = 0, runtime = 0;
    cudaDeviceProp prop{};
    CK(cudaDriverGetVersion(&driver));
    CK(cudaRuntimeGetVersion(&runtime));
    CK(cudaGetDeviceProperties(&prop, 0));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaStreamCreate(&g_st));
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("card: %s, compute capability %d.%d, %d SMs, %.2f GiB (%.2f free), driver CUDA %d, runtime %d\n", prop.name,
                prop.major, prop.minor, sms, total_b / 1073741824.0, free_b / 1073741824.0, driver, runtime);
    if (prop.major != 8 || prop.minor != 0) std::printf("WARN this build is for compute capability 8.0\n");

    float* out;
    CK(cudaMalloc(&out, 4096));
    const dim3 grid(sms * 4), block(512);
    const double threads = sms * 4.0 * 512;
    const double tf = ms_of([&] { flops_kernel<0><<<grid, block, 0, g_st>>>(0.999f, 0.001f, out); });
    const double tm = ms_of([&] { flops_kernel<1><<<grid, block, 0, g_st>>>(0.999f, 0.001f, out); });
    const double tt = ms_of([&] { mma_kernel<<<grid, block, 0, g_st>>>(0x3c003c00u, out); });
    const double fma = threads * kIter * 16 / tf / 1e9, muladd = threads * kIter * 16 / tm / 1e9;
    const double tensor = threads / 32 * kIter * 4 * 4096 / tt / 1e9;
    std::printf("fp32 fused multiply-add   %8.2f TFLOPS\nfp32 multiply, then add   %8.2f TFLOPS\nf16 tensor products       %8.2f TFLOPS\n",
                fma, muladd, tensor);
    std::printf("%s\n", fma < muladd ? "THROTTLED: fused multiply-adds run slower than separate ones: the card's FMA limit is in force"
                                     : "fused multiply-adds are not throttled");

    const size_t kB = size_t(2) << 30;
    char *dev, *host;
    CK(cudaMalloc(&dev, kB));
    CK(cudaMemsetAsync(dev, 1, kB, g_st));
    const double th = ms_of([&] { read_kernel<<<grid, block, 0, g_st>>>(reinterpret_cast<const uint4*>(dev), kB / 16, reinterpret_cast<unsigned*>(out)); });
    std::printf("HBM read                  %8.1f GB/s\n", kB / th / 1e6);
    {   // One token reads 8 experts of 3 x 512 x 2048 weights in each of 40 layers: 1.007e9 weights
        const double d0 = ms_of([&] { decode_kernel<0><<<grid, block, 0, g_st>>>(0x9E3779B1u, 0x3c003c00u, reinterpret_cast<uint32_t*>(out)); });
        const double d1 = ms_of([&] { decode_kernel<1><<<grid, block, 0, g_st>>>(0x9E3779B1u, 0x3c003c00u, reinterpret_cast<uint32_t*>(out)); });
        const double weights = 40.0 * 8 * 3 * 512 * 2048, per_ms = threads * kIter * 32 / (d0 - d1), bytes_ms = kB / th;
        std::printf("NVFP4 decoding            %8.1f G weights/s (the loop alone %.0f %% of the measured time)\n", per_ms / 1e6, 100 * d1 / d0);
        std::printf("the experts of one token: decode %.2f ms; read as NVFP4 %.2f ms, as BF16 %.2f ms: NVFP4 %s %.2f ms\n",
                    weights / per_ms, weights * 0.5625 / bytes_ms, weights * 2 / bytes_ms,
                    weights / per_ms < weights * 1.4375 / bytes_ms ? "saves" : "costs",
                    std::fabs(weights * 1.4375 / bytes_ms - weights / per_ms));
    }
    const size_t kH = size_t(512) << 20;
    CK(cudaHostAlloc(&host, kH, cudaHostAllocDefault));
    std::memset(host, 3, kH);
    const double tu = ms_of([&] { CK(cudaMemcpyAsync(dev, host, kH, cudaMemcpyHostToDevice, g_st)); });
    const double td = ms_of([&] { CK(cudaMemcpyAsync(host, dev, kH, cudaMemcpyDeviceToHost, g_st)); });
    std::printf("PCIe host -> card         %8.2f GB/s\nPCIe card -> host         %8.2f GB/s   (x16: Gen1 ~3.2, Gen2 ~6.4, Gen3 ~12.5, Gen4 ~25)\n",
                kH / tu / 1e6, kH / td / 1e6);

    // the conversions, all 65,536 inputs
    uint32_t* conv;
    CK(cudaMalloc(&conv, 65536 * 16));
    conv_kernel<<<256, 256, 0, g_st>>>(conv);
    CK(cudaGetLastError());
    std::vector<uint32_t> h(65536 * 4);
    CK(cudaMemcpyAsync(h.data(), conv, h.size() * 4, cudaMemcpyDeviceToHost, g_st));
    CK(cudaStreamSynchronize(g_st));
    int wrong[4] = {};
    for (uint32_t i = 0; i < 65536; ++i) {
        const float v = half_value(i) * 1.0007f;
        wrong[0] += h[4 * i] != fp4::softfp::e2m1x2_to_f16x2(i);
        wrong[1] += h[4 * i + 1] != fp4::softfp::e4m3x2_to_f16x2(i);
        wrong[2] += v == v && h[4 * i + 2] != (fp4::softfp::f32_to_e4m3(v) | fp4::softfp::f32_to_e2m1(v) << 8);
        wrong[3] += h[4 * i + 3] != 0;
    }
    const char* names[4] = {"E2M1 -> f16", "E4M3 -> f16", "f32 -> E4M3, E2M1", "f32 pairs -> f16"};
    for (int k = 0; k < 4; ++k) {
        std::printf("%s %-18s %d of 65536 differ\n", wrong[k] ? "FAIL" : "ok  ", names[k], wrong[k]);
        failures += wrong[k] != 0;
    }
    CK(cudaFree(conv));
    CK(cudaFree(dev));

    if (mem) {
        CK(cudaMemGetInfo(&free_b, &total_b));
        const size_t piece = size_t(1) << 30;
        std::vector<unsigned long long*> p;
        for (size_t left = free_b > (piece >> 1) ? free_b - (piece >> 1) : 0; left >= piece; left -= piece) {
            unsigned long long* q = nullptr;
            if (cudaMalloc(&q, piece) != cudaSuccess) break;
            p.push_back(q);
        }
        (void)cudaGetLastError();
        unsigned long long* bad;
        CK(cudaMalloc(&bad, 8));
        unsigned long long all = 0;
        const size_t n = piece / 8;
        for (unsigned long long seed : {1ull, 0x5555555555555555ull}) {
            // every piece is written before the first is read back: an address that wraps onto another one shows
            for (size_t i = 0; i < p.size(); ++i) fill_kernel<<<grid, block, 0, g_st>>>(p[i], n, i * n, seed);
            for (size_t i = 0; i < p.size(); ++i) {
                unsigned long long c = 0;
                CK(cudaMemsetAsync(bad, 0, 8, g_st));
                verify_kernel<<<grid, block, 0, g_st>>>(p[i], n, i * n, seed, bad);
                CK(cudaGetLastError());
                CK(cudaMemcpyAsync(&c, bad, 8, cudaMemcpyDeviceToHost, g_st));
                CK(cudaStreamSynchronize(g_st));
                if (c) std::printf("FAIL GiB %zu: %llu of %zu words wrong\n", i, c, n);
                all += c;
            }
        }
        std::printf("%s memory: %zu GiB written and read back twice, %llu words wrong\n", all ? "FAIL" : "ok  ", p.size(), all);
        failures += all != 0;
    }
    std::printf("gpucheck: %s\n", failures ? "FAILED" : "ok");
    return failures != 0;
}
