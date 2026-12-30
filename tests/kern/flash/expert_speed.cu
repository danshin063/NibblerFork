// expert_speed.cu - where the time of the routed experts' products goes on a card without the FP4 instructions (sm_80): the loop of
// prod_core.cuh over many experts, each with one row, as in a round of the decoder: the loads alone, and with either way of
// unpacking the weights; launch shapes beside the engine's. flash_tests.cu calls it ("moe"). Same input, same bits, or it fails.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/kern/moe/moe.h"
#include "src/kern/prod/prod_core.cuh"

#if FP4_SM80
namespace {
using namespace fp4;
using namespace fp4::kern;
using namespace fp4::kern::prodcore;

constexpr size_t kBlock = 256 * 1024 * 12;   // room for one expert's block, 256-byte aligned
static_assert(kBlock >= kMoeExpertBytes);

template <int DEC, bool DOWN>
struct Bench {
    static constexpr bool kStaticWeights = false;
    static constexpr int kDecode = DEC;
    static constexpr int kTiles = DOWN ? kMoeHidden / 16 : kMoeInner / 8, kK = DOWN ? kMoeInner : kMoeHidden;
    const uint8_t* w;
    const uint16_t* x;
    float* y;   // [jobs][16 kTiles]
    int jobs;
    __device__ void ready() {}
    __device__ int items() const { return jobs * kTiles; }
    __device__ int ncols(int) const { return 1; }
    __device__ TileRef tile(int i) const {
        const uint8_t* b = w + static_cast<size_t>(i / kTiles) * kBlock;
        if (DOWN) return tile_nvfp4(b + kMoeGuCodeBytes + kMoeGuScaleBytes, b + kMoeGuCodeBytes + kMoeGuScaleBytes + kMoeDnCodeBytes, kK, i % kTiles);
        return tile_nvfp4(b, b + kMoeGuCodeBytes, kK, i % kTiles);
    }
    __device__ const uint16_t* xrow(int, int c) const { return c ? nullptr : x; }
    __device__ void store(int i, int c, int r, float a, float b) const {
        if (c) return;
        y[static_cast<size_t>(i) * 16 + r] = a, y[static_cast<size_t>(i) * 16 + r + 8] = b;
    }
};

template <int G, int RB, class P>
__global__ void __launch_bounds__(256) bench_kernel(P p, int K, int chains) {
    extern __shared__ float sm[];
    run<kNVFP4, 1, G, uint16_t, RB>(p, K, chains, sm);
}

int g_bad = 0;
void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("  FAIL  expert_speed: %s\n", cudaGetErrorString(e)), ++g_bad;
}

struct Set {
    uint8_t* w;
    uint16_t* x;
    float* y;
    cudaStream_t st;
};
// Median time of one launch in us; `out` the sums
template <int DEC, bool DOWN, int G>
double go(const Set& s, int jobs, int chains, int cap, std::vector<float>* out) {
    using P = Bench<DEC, DOWN>;
    const P p{s.w, s.x, s.y, jobs};
    const int groups = 8 / chains, grid = std::min((jobs * P::kTiles + groups - 1) / groups, cap);
    const auto one = [&] {
        const size_t sm = smem_bytes(1, chains, 8);
        return chains == 1 ? launch(bench_kernel<G, 0, P>, grid, 256, sm, s.st, false, p, P::kK, chains)
                           : launch(bench_kernel<G, 4, P>, grid, 256, sm, s.st, false, p, P::kK, chains);
    };
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a)), ck(cudaEventCreate(&b));
    std::vector<float> t;
    for (int i = 0; i < 8; ++i) {
        ck(cudaEventRecord(a, s.st));
        for (int k = 0; k < 20; ++k) ck(one());
        ck(cudaEventRecord(b, s.st)), ck(cudaEventSynchronize(b));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, b));
        if (i) t.push_back(ms * 50);
    }
    ck(cudaEventDestroy(a)), ck(cudaEventDestroy(b));
    if (out) {
        out->resize(static_cast<size_t>(jobs) * P::kTiles * 16);
        ck(cudaMemcpy(out->data(), s.y, out->size() * 4, cudaMemcpyDeviceToHost));
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

template <bool DOWN>
void part(const Set& s, int jobs) {
    const int c = DOWN ? moe_plans().dn : moe_plans().gu;
    const double mb = (DOWN ? kMoeDnCodeBytes + kMoeDnScaleBytes : kMoeGuCodeBytes + kMoeGuScaleBytes) * 1e-6 * jobs;
    std::vector<float> a, b, d;
    const double none = go<kDecNone, DOWN, 4>(s, jobs, c, 768, nullptr), pair = go<kDecPair, DOWN, 4>(s, jobs, c, 768, &a),
                 word = go<kDecWord, DOWN, 4>(s, jobs, c, 768, &b);
    std::printf("TIME  %s of %d experts (%.0f MB): only read %.1f us (%.0f GB/s), unpacked by pairs %.1f (before), by words %.1f (now)\n",
                DOWN ? "down" : "gate+up", jobs, mb, none, mb * 1e3 / none, pair, word);
    std::printf("TIME    by words, CTAs at most 296: %.1f, 592: %.1f, 1536: %.1f, 4096: %.1f", go<kDecWord, DOWN, 4>(s, jobs, c, 296, nullptr),
                go<kDecWord, DOWN, 4>(s, jobs, c, 592, nullptr), go<kDecWord, DOWN, 4>(s, jobs, c, 1536, nullptr), go<kDecWord, DOWN, 4>(s, jobs, c, 4096, nullptr));
    std::printf("; 8 steps per load: %.1f\n", go<kDecWord, DOWN, 8>(s, jobs, c, 768, &d));
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * 4) || std::memcmp(a.data(), d.data(), a.size() * 4))
        std::printf("  FAIL  the ways to unpack give other bits\n"), ++g_bad;
}
}  // namespace

// Number of failures
int expert_speed(cudaStream_t st) {
    constexpr int kJobs = 80;   // 8 rows of 10 experts, hardly one of them twice
    Set s{};
    s.st = st;
    ck(cudaMalloc(&s.w, kJobs * kBlock)), ck(cudaMalloc(&s.x, kMoeHidden * 2)), ck(cudaMalloc(&s.y, static_cast<size_t>(kJobs) * kMoeHidden * 4));
    if (g_bad) return g_bad;
    std::mt19937_64 rng(5);
    std::vector<uint64_t> w(kJobs * kBlock / 8);
    for (uint64_t& v : w) v = rng();
    uint8_t* p = reinterpret_cast<uint8_t*>(w.data());
    for (int j = 0; j < kJobs; ++j, p += kBlock) {   // scales 2^-4 .. 2^0
        for (size_t i = 0; i < kMoeGuScaleBytes; ++i) p[kMoeGuCodeBytes + i] = 0x18 + (p[kMoeGuCodeBytes + i] & 31);
        const size_t d = kMoeGuCodeBytes + kMoeGuScaleBytes + kMoeDnCodeBytes;
        for (size_t i = 0; i < kMoeDnScaleBytes; ++i) p[d + i] = 0x18 + (p[d + i] & 31);
    }
    std::vector<uint16_t> x(kMoeHidden);
    for (uint16_t& v : x) v = static_cast<uint16_t>((rng() & 0x83ff) | (12 + rng() % 5) << 10);   // f16, up to 4
    ck(cudaMemcpy(s.w, w.data(), kJobs * kBlock, cudaMemcpyHostToDevice)), ck(cudaMemcpy(s.x, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    for (const int jobs : {10, 40, 80}) part<false>(s, jobs), part<true>(s, jobs);
    ck(cudaFree(s.w)), ck(cudaFree(s.x)), ck(cudaFree(s.y));
    return g_bad;
}
#else
int expert_speed(cudaStream_t) { return 0; }
#endif
