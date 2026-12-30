// flash_tests - the kernel families at the sizes of Qwen3.8-Flash-Next on random weights, no model files:
//   hc     hyper-connection read (src/kern/hc/flash.cu): fold, embedding, no write; mixed, injection weights, streams
//   moe    router, top 10 of 512, NVFP4 experts with K = 640 (part-filled scale quads: their unused bytes hold NaN here), shared
//          expert, combine; the same bits with half of the experts in pinned RAM (MoeLayer::where)
//   prod   the dense products as tiles for many rows
//   shapes every launch shape of the large dense products (prod.h prod_shapes): the same bits; the fastest on this card
//   gdn    linear attention, 48 value heads on 16 key heads; window, commit and prompt chunk against single rows
//   qsa    attention, 24 query heads on 2 key/value heads, with and without selection; windows against single rows
//   mtp    the draft block's own small kernels (src/engine/mtp.h): its input, the tables of a round
//   ple    n-gram rows of 160 values, the mix with its convolution
//   head   248,320 logits, argmax, log-sum-exp, top k
// Every family against its formulas (docs/spec) in double precision on the CPU, with the roundings to 16 bits that the kernels
// document, and every row alone against the same row in a window: equal bits. Prompt chunks (hundreds of rows at once) against
// windows: equal bits too.
//   dflash the DFlash 2 drafter's block and commit (dflash_test.cu), its time
//   heads  times: attention per part and what the second block of 8 query heads per key/value head costs (src/kern/qsa, HEAD0)
// usage: flash_tests [hc|moe|prod|gdn|qsa|mtp|ple|head|dflash|heads|all]      exit 0: all checks passed
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "src/engine/mtp.h"
#include "src/kern/gdn/gdn.h"
#include "src/kern/hc/hc.h"
#include "src/kern/prod/k8.h"
#include "src/kern/head/head.h"
#include "src/kern/draft/draft.h"
#include "src/kern/moe/moe.h"
#include "src/kern/ple/ple.h"
#include "src/kern/qsa/qsa.h"
#include "src/load/fragment.h"

using namespace fp4;

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));     \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

int expert_speed(cudaStream_t st);   // expert_speed.cu
int dflash_test(cudaStream_t st);    // dflash_test.cu: how many checks failed

namespace {

constexpr int H = dims::kHidden;
int g_checks = 0, g_fails = 0;
cudaStream_t g_st;
std::mt19937_64 g_rng(20261220);

void expect(bool ok, const std::string& what) {
    ++g_checks, g_fails += !ok;
    std::printf("CHECK %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    std::fflush(stdout);
}
std::string fmt(const char* f, double a, double b = 0) {
    char t[160];
    std::snprintf(t, sizeof t, f, a, b);
    return t;
}
// The relative error (rms over rms) of what the card computed, NaN counts as infinite
double err(const float* got, const double* want, size_t n) {
    double d = 0, r = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        d += (got[i] - want[i]) * (got[i] - want[i]), r += want[i] * want[i];
    }
    return r > 0 ? std::sqrt(d / r) : std::sqrt(d);
}
void near(const char* what, double e, double limit) { expect(e <= limit, std::string(what) + fmt(": error %.2e (limit %.0e)", e, limit)); }
bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

uint16_t bf(double v) {
    const __nv_bfloat16 h = __float2bfloat16_rn(static_cast<float>(v));
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
double bfv(uint16_t u) {
    const uint32_t b = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
double rb(double v) { return bfv(bf(v)); }                                                  // rounded to bf16
double rh(double v) { return __half2float(__float2half_rn(static_cast<float>(v))); }        // rounded to f16
double sig(double z) { return 1.0 / (1.0 + std::exp(-z)); }
double silu(double z) { return z / (1.0 + std::exp(-z)); }

std::vector<float> randf(size_t n, float sd) {
    std::normal_distribution<float> d(0.f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = d(g_rng);
    return v;
}
std::vector<uint16_t> randb(size_t n, float sd) {   // a table of normal values is enough for the large matrices
    std::vector<uint16_t> t(65536);
    std::normal_distribution<float> d(0.f, sd);
    for (uint16_t& x : t) x = bf(d(g_rng));
    std::vector<uint16_t> v(n);
    uint64_t r = 0;
    for (size_t i = 0; i < n; ++i) v[i] = t[(i & 3 ? r >>= 16 : r = g_rng()) & 65535];
    return v;
}

struct Mem {   // device memory of one test
    std::vector<void*> d, h;
    ~Mem() {
        cudaStreamSynchronize(g_st);
        for (void* p : d) cudaFree(p);
        for (void* p : h) cudaFreeHost(p);
    }
    template <class T>
    T* make(size_t n) {
        void* p;
        CK(cudaMalloc(&p, n * sizeof(T)));
        CK(cudaMemset(p, 0, n * sizeof(T)));
        d.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T>
    T* up(const std::vector<T>& v) {
        T* p = make<T>(v.size());
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};
template <class T>
void put(T* d, const T* s, size_t n) { CK(cudaMemcpyAsync(d, s, n * sizeof(T), cudaMemcpyHostToDevice, g_st)); CK(cudaStreamSynchronize(g_st)); }
template <class T>
std::vector<T> get(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaStreamSynchronize(g_st));
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class F>
double time_us(F&& f, int reps = 20) {   // median of 7 groups
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<float> t;
    for (int g = 0; g < 8; ++g) {
        CK(cudaEventRecord(a, g_st));
        for (int i = 0; i < reps; ++i) f();
        CK(cudaEventRecord(b, g_st));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        if (g) t.push_back(ms * 1000 / reps);
    }
    std::sort(t.begin(), t.end());
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return t[t.size() / 2];
}

// ------------------------------------------------------------------------------------------------ hyper-connections
void test_hc() {
    std::printf("hc: hidden %d, rank %d\n", H, hc::kRank);
    constexpr int W = hc::kWidth, K = hc::kRank, N = hc::kMaxWindow, kIds = 50;
    Mem m;
    const auto norm = randb(W, 0.1f), down = randb(size_t(K) * W, 0.02f), up = randb(size_t(W) * K, 0.1f), inj = randb(4 * W, 0.02f), emb = randb(size_t(kIds) * H, 1.f);
    hc::Read r{};
    r.m = {m.up(norm), m.up(down), m.up(up), m.up(inj)};
    r.R = m.make<float>(size_t(N) * W), r.emb = m.up(emb);
    float *y = m.make<float>(size_t(N) * H), *wi = m.make<float>(N * 4), *mixed = m.make<float>(size_t(N) * H), *wo = m.make<float>(N * 4);
    int32_t *nr = m.make<int32_t>(1), *ids = m.make<int32_t>(N);
    r.y = y, r.w_in = wi, r.ids = ids, r.ids_stride = 1, r.mixed = mixed, r.w_out = wo, r.nrows = nr;
    r.work = m.make<uint8_t>(hc::workspace_bytes());
    CK(hc::setup());
    const auto R0 = randf(size_t(N) * W, 2.f), y0 = randf(size_t(N) * H, 1.f), w0 = randf(N * 4, 0.5f);
    std::vector<int32_t> id0(N);
    for (int i = 0; i < N; ++i) id0[i] = static_cast<int>(g_rng() % kIds);
    struct Out { std::vector<float> R, mixed, w; };
    auto run = [&](hc::Source src, int first, int n, int cap) {
        put(r.R, &R0[size_t(first) * W], size_t(n) * W), put(y, &y0[size_t(first) * H], size_t(n) * H), put(wi, &w0[first * 4], n * 4), put(ids, &id0[first], n), put(nr, &n, 1);
        r.src = src;
        CK(hc::read_window(r, cap, g_st));
        return Out{get(r.R, size_t(n) * W), get(mixed, size_t(n) * H), get(wo, n * 4)};
    };
    for (const hc::Source src : {hc::Source::kFold, hc::Source::kEmbed, hc::Source::kStreams}) {
        const Out all = run(src, 0, N, N);
        const std::string name = src == hc::Source::kFold ? "fold" : src == hc::Source::kEmbed ? "embedding" : "as is";
        double eR = 0, eM = 0, eW = 0;
        for (const int j : {0, 13, N - 1}) {
            std::vector<double> R(W), xn(W), xb(W), lo(K), mix(H), w(4);
            for (int i = 0; i < W; ++i) {
                const int c = i / H, d = i % H;
                R[i] = src == hc::Source::kEmbed ? bfv(emb[size_t(id0[j]) * H + d]) : R0[size_t(j) * W + i] + (src == hc::Source::kFold ? double(w0[j * 4 + c]) * y0[size_t(j) * H + d] : 0.0);
            }
            for (int c = 0; c < 4; ++c) {
                double ss = 0;
                for (int d = 0; d < H; ++d) ss += R[c * H + d] * R[c * H + d];
                const double s = 1 / std::sqrt(ss / H + 1e-6);
                for (int d = 0; d < H; ++d) xn[c * H + d] = R[c * H + d] * s * (1 + bfv(norm[c * H + d])), xb[c * H + d] = rb(xn[c * H + d]);
            }
            for (int k = 0; k < K; ++k) {
                double z = 0;
                for (int i = 0; i < W; ++i) z += bfv(down[size_t(k) * W + i]) * xb[i];
                lo[k] = rb(silu(z / 4));
            }
            for (int i = 0; i < W; ++i) {
                double a = 0;
                for (int k = 0; k < K; ++k) a += bfv(up[size_t(i) * K + k]) * lo[k];
                mix[i % H] += sig(a) * xn[i] / 4;
            }
            for (int c = 0; c < 4; ++c) {
                double u = 0;
                for (int i = 0; i < W; ++i) u += bfv(inj[size_t(c) * W + i]) * xb[i];
                w[c] = 2 * sig(u / 4);
            }
            eR = std::max(eR, err(&all.R[size_t(j) * W], R.data(), W)), eM = std::max(eM, err(&all.mixed[size_t(j) * H], mix.data(), H)), eW = std::max(eW, err(&all.w[j * 4], w.data(), 4));
        }
        near((name + ", streams").c_str(), eR, 1e-6), near((name + ", block input").c_str(), eM, 1e-4), near((name + ", injection weights").c_str(), eW, 1e-3);
        bool eq = true;
        for (const int j : {0, 5, N - 1}) {
            const Out one = run(src, j, 1, 1);
            eq &= !std::memcmp(one.mixed.data(), &all.mixed[size_t(j) * H], H * 4) && !std::memcmp(one.w.data(), &all.w[j * 4], 16) && !std::memcmp(one.R.data(), &all.R[size_t(j) * W], size_t(W) * 4);
        }
        expect(eq, name + ": a row alone has the bits it has among 32");
        bool few = true;   // 1..8 rows: one launch; 32 rows: six
        for (int n = 2; n <= 8; ++n) {
            const Out some = run(src, 3 * n, n, 8);
            few &= !std::memcmp(some.mixed.data(), &all.mixed[size_t(3 * n) * H], size_t(n) * H * 4) && !std::memcmp(some.w.data(), &all.w[3 * n * 4], n * 16) &&
                   !std::memcmp(some.R.data(), &all.R[size_t(3 * n) * W], size_t(n) * W * 4);
        }
        expect(few, name + ": 2 to 8 rows have the bits they have among 32");
    }
    {   // a prompt chunk: 300 rows at once, and in windows of 32
        constexpr int C = 300;
        const auto R1 = randf(size_t(C) * W, 2.f), y1 = randf(size_t(C) * H, 1.f), w1 = randf(C * 4, 0.5f);
        hc::Read c = r;
        float *cm = m.make<float>(size_t(C) * H), *cw = m.make<float>(C * 4);
        uint16_t *cb = m.make<uint16_t>(size_t(C) * H), *ch = m.make<uint16_t>(size_t(C) * H);
        c.src = hc::Source::kFold, c.R = m.up(R1), c.y = m.up(y1), c.w_in = m.up(w1), c.mixed = cm, c.mixed_bf16 = cb, c.mixed_f16 = ch, c.w_out = cw;
        c.work = m.make<uint8_t>(hc::chunk_workspace_bytes(C));
        put(nr, &C, 1);
        CK(hc::read_chunk(c, C, g_st));
        const auto mx = get(cm, size_t(C) * H), ww = get(cw, C * 4), Rc = get(c.R, size_t(C) * W);
        const auto b16 = get(cb, size_t(C) * H), h16 = get(ch, size_t(C) * H);
        std::vector<float> wm, wwin, wR;
        for (int f = 0; f < C; f += N) {
            const int n = std::min(N, C - f);
            put(r.R, &R1[size_t(f) * W], size_t(n) * W), put(y, &y1[size_t(f) * H], size_t(n) * H), put(wi, &w1[f * 4], n * 4), put(nr, &n, 1);
            r.src = hc::Source::kFold;
            CK(hc::read_window(r, n, g_st));
            for (auto [to, from, k] : {std::tuple(&wm, mixed, H), std::tuple(&wwin, wo, 4), std::tuple(&wR, r.R, W)}) {
                const auto v = get(from, size_t(n) * k);
                to->insert(to->end(), v.begin(), v.end());
            }
        }
        expect(same(mx, wm) && same(ww, wwin) && same(Rc, wR), "a prompt chunk of 300 rows: the bits of windows");
        bool round = true;
        for (size_t i = 0; i < mx.size(); ++i) {
            const __half h = __float2half_rn(mx[i]);
            round &= b16[i] == bf(mx[i]) && !std::memcmp(&h16[i], &h, 2);
        }
        expect(round, "its 16-bit rows are the f32 rows rounded once");
        constexpr int B = 4096;
        c.R = m.make<float>(size_t(B) * W), c.y = m.make<float>(size_t(B) * H), c.w_in = m.make<float>(B * 4), c.w_out = m.make<float>(B * 4);
        c.mixed = nullptr, c.mixed_bf16 = m.make<uint16_t>(size_t(B) * H), c.mixed_f16 = nullptr, c.work = m.make<uint8_t>(hc::chunk_workspace_bytes(B));
        put(nr, &B, 1);
        std::printf("TIME  hc read, a chunk of 4096 rows: %.0f us (97 reads per chunk)\n", time_us([&] { CK(hc::read_chunk(c, B, g_st)); }, 2));
    }
    {   // the final mixer: no injection weights; and the block input written over y, the weights over the last ones, as in a round
        const int n = 8, f = 4;
        hc::Read a = r;
        a.src = hc::Source::kFold, a.m.inject = nullptr;
        const Out all = run(hc::Source::kFold, 0, N, N), few = run(hc::Source::kFold, f, n, n);
        put(r.R, &R0[size_t(f) * W], size_t(n) * W), put(y, &y0[size_t(f) * H], size_t(n) * H), put(wi, &w0[f * 4], n * 4), put(nr, &n, 1);
        CK(hc::read_window(a, n, g_st));
        expect(!std::memcmp(get(mixed, size_t(n) * H).data(), &all.mixed[size_t(f) * H], size_t(n) * H * 4), "no injection: the same block input");
        put(r.R, &R0[size_t(f) * W], size_t(n) * W);
        a.m.inject = r.m.inject, a.mixed = y, a.w_out = wi;
        CK(hc::read_window(a, n, g_st));
        expect(same(get(y, size_t(n) * H), few.mixed) && same(get(wi, n * 4), few.w), "the block input over y and the weights over the last ones");
    }
    for (const int n : {1, 2, 4, 8}) {
        put(nr, &n, 1);
        std::printf("TIME  hc read, %d row(s): %.1f us (97 reads per token)\n", n, time_us([&] { CK(hc::read_window(r, n, g_st)); }));
    }
}

// ---------------------------------------------------------------------------------------------------------- experts
double e2m1(int c) {
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -v[c & 7] : v[c & 7];
}
double e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, f = b & 7;
    const double v = e ? std::ldexp(8.0 + f, e - 10) : std::ldexp(double(f), -9);
    return b & 128 ? -v : v;
}
// W x of an NVFP4 matrix in the load-time layout (src/load/fragment.h), before weight_scale_2
std::vector<double> mul4(const uint8_t* codes, const uint8_t* scales, int M, int K, const std::vector<double>& x) {
    std::vector<double> y(M);
    for (int r = 0; r < M; ++r) {
        double s = 0;
        for (int b = 0; b < K / 16; ++b) {
            double t = 0;
            for (int i = 0; i < 16; ++i) {
                const int k = 16 * b + i, cb = k / 2;
                const uint8_t v = codes[load::frag_code_word(r, cb & ~3, K) + (cb & 3)];
                t += e2m1(k & 1 ? v >> 4 : v & 15) * x[k];
            }
            s += t * e4m3(scales[load::frag_scale_byte(r, b, K)]);
        }
        y[r] = s;
    }
    return y;
}
void test_moe() {
    using namespace kern;
    constexpr int E = kMoeExperts, T = kMoeTopK, I = kMoeInner, N = kMoeMaxRows;
    std::printf("moe: %d experts, %d per token, inner %d, %zu bytes per expert\n", E, T, I, kMoeExpertBytes);
    Mem m;
    const auto router = randb(size_t(E) * H, 0.02f), gate = randb(H, 0.02f), sgu = randb(size_t(2) * I * H, 0.02f), sdn = randb(size_t(H) * I, 0.02f);
    // The experts in pinned memory, then a copy on the card. Every byte of the codes is a valid pair of weights; scales 2^-4 .. 2^0;
    // the bytes of down's scale quads that no weight uses are NaN.
    uint8_t* ram;
    CK(cudaHostAlloc(&ram, E * kMoeExpertBytes, cudaHostAllocMapped));
    m.h.push_back(ram);
    uint8_t* ram_dev;
    CK(cudaHostGetDevicePointer(&ram_dev, ram, 0));
    constexpr size_t kS1 = kMoeGuCodeBytes, kC2 = kS1 + kMoeGuScaleBytes, kS2 = kC2 + kMoeDnCodeBytes;
    for (size_t i = 0; i < E * kMoeExpertBytes / 8; ++i) reinterpret_cast<uint64_t*>(ram)[i] = g_rng();
    std::vector<uint8_t> used(kMoeDnScaleBytes, 0);
    for (int r = 0; r < H; ++r)
        for (int b = 0; b < I / 16; ++b) used[load::frag_scale_byte(r, b, I)] = 1;
    for (int e = 0; e < E; ++e) {
        uint8_t* p = ram + e * kMoeExpertBytes;
        for (size_t i = kS1; i < kC2; ++i) p[i] = 0x18 + (p[i] & 31);
        for (size_t i = 0; i < kMoeDnScaleBytes; ++i) p[kS2 + i] = used[i] ? 0x18 + (p[kS2 + i] & 31) : 0x7F;
    }
    uint8_t* card = m.make<uint8_t>(E * kMoeExpertBytes);
    CK(cudaMemcpy(card, ram, E * kMoeExpertBytes, cudaMemcpyHostToDevice));
    std::vector<float> s2g(E), s2d(E);
    for (int e = 0; e < E; ++e) s2g[e] = 0.02f + 1e-5f * e, s2d[e] = 0.03f - 1e-5f * e;
    std::vector<uint64_t> mix(E), far(E);
    for (int e = 0; e < E; ++e) mix[e] = reinterpret_cast<uint64_t>((e & 1 ? ram_dev : card) + e * kMoeExpertBytes), far[e] = reinterpret_cast<uint64_t>(ram_dev + e * kMoeExpertBytes);
    MoeLayer L{};
    L.router = m.up(router), L.gate_vec = m.up(gate), L.sh_gu = m.up(sgu), L.sh_down = m.up(sdn), L.gu_scale2 = m.up(s2g), L.dn_scale2 = m.up(s2d);
    L.fixed = card;
    const MoeScratch s = moe_scratch(m.make<uint8_t>(moe_scratch_bytes()));
    const auto x0 = randf(size_t(N) * H, 1.f);
    float *x = m.make<float>(size_t(N) * H), *out = m.make<float>(size_t(N) * H);
    struct Out { std::vector<float> y, w; std::vector<int> idx; };
    auto run = [&](const MoeLayer& l, int first, int n) {
        put(x, &x0[size_t(first) * H], size_t(n) * H);
        CK(moe(l, x, H, out, H, n, nullptr, s, g_st));
        return Out{get(out, size_t(n) * H), get(s.w, n * T), get(s.idx, n * T)};
    };
    const Out all = run(L, 0, N);
    {   // the route copy the engine counts the experts' use from
        MoeRoute* rh;
        CK(cudaHostAlloc(&rh, N * 2 * T * sizeof(MoeRoute), cudaHostAllocMapped));
        m.h.push_back(rh);
        std::fill(rh, rh + N * 2 * T, MoeRoute{0xFFFF});
        MoeLayer R = L;
        CK(cudaHostGetDevicePointer(&R.route, rh, 0));
        R.route_ld = 2 * T;
        run(R, 0, N);
        bool right = true;
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < T; ++k) right &= rh[j * 2 * T + k] == all.idx[j * T + k] && rh[j * 2 * T + T + k] == 0xFFFF;
        expect(right, "the route copy holds every row's experts, and nothing beside them");
    }
    double eY = 0, eW = 0;
    bool idx = true;
    for (const int j : {0, 17, N - 1}) {
        std::vector<double> xb(H), xh(H), l(E), y(H), p;
        for (int d = 0; d < H; ++d) xb[d] = rb(x0[size_t(j) * H + d]), xh[d] = rh(x0[size_t(j) * H + d]);
        for (int e = 0; e < E; ++e)
            for (int d = 0; d < H; ++d) l[e] += bfv(router[size_t(e) * H + d]) * xb[d];
        double z = 0, mx = *std::max_element(l.begin(), l.end()), sum = 0;
        for (int d = 0; d < H; ++d) z += bfv(gate[d]) * xb[d];
        std::vector<int> o(E);
        std::iota(o.begin(), o.end(), 0);
        std::sort(o.begin(), o.end(), [&](int a, int b) { return l[a] > l[b]; });
        for (int k = 0; k < T; ++k) p.push_back(std::exp(l[o[k]] - mx)), sum += p[k];
        for (int k = 0; k < T; ++k) {
            const int e = o[k];
            idx &= all.idx[j * T + k] == e, p[k] /= sum;
            const uint8_t* b = ram + e * kMoeExpertBytes;
            const auto gu = mul4(b, b + kS1, 2 * I, H, xh);
            std::vector<double> h(I);
            for (int i = 0; i < I; ++i) {   // fused row 16 t + r: gate row 8 t + r, 16 t + 8 + r: up row 8 t + r
                const int t = i / 8, r = i % 8;
                h[i] = rh(silu(s2g[e] * gu[16 * t + r]) * (s2g[e] * gu[16 * t + 8 + r]));
            }
            const auto d = mul4(b + kC2, b + kS2, H, I, h);
            for (int i = 0; i < H; ++i) y[i] += p[k] * s2d[e] * d[i];
        }
        std::vector<double> hs(I);
        for (int i = 0; i < I; ++i) {
            double g = 0, u = 0;
            const size_t t = i / 8, r = i % 8;
            for (int d = 0; d < H; ++d) g += bfv(sgu[(16 * t + r) * H + d]) * xb[d], u += bfv(sgu[(16 * t + 8 + r) * H + d]) * xb[d];
            hs[i] = rb(silu(g) * u);
        }
        for (int i = 0; i < H; ++i) {
            double t = 0;
            for (int k = 0; k < I; ++k) t += bfv(sdn[size_t(i) * I + k]) * hs[k];
            y[i] += sig(z) * t;
        }
        eY = std::max(eY, err(&all.y[size_t(j) * H], y.data(), H)), eW = std::max(eW, err(&all.w[j * T], p.data(), T));
    }
    expect(idx, "the 10 experts of a token, in order");
    near("their weights", eW, 1e-5), near("output", eY, 1e-4);
    bool eq = true;
    for (const int j : {0, 9, N - 1}) eq &= !std::memcmp(run(L, j, 1).y.data(), &all.y[size_t(j) * H], H * 4);
    expect(eq, "a row alone has the bits it has among 32");
    MoeLayer M = L;
    M.fixed = nullptr, M.where = m.up(mix);
    expect(same(run(M, 0, N).y, all.y), "every second expert in RAM: the same bits");
    const double tc = time_us([&] { CK(moe(L, x, H, out, H, 1, nullptr, s, g_st)); });
    M.where = m.up(far);
    const double tr = time_us([&] { CK(moe(M, x, H, out, H, 1, nullptr, s, g_st)); }, 3);
    std::printf("TIME  experts of one layer, 1 row: on the card %.1f us, all ten in RAM %.0f us (+%.0f us per expert in RAM)\n", tc, tr, (tr - tc) / T);
    std::printf("TIME  experts of one layer, 8 rows: %.1f us\n", time_us([&] { CK(moe(L, x, H, out, H, 8, nullptr, s, g_st)); }));

    for (const int n : {1, 4, 8}) {   // where a layer's time goes: the call ended after 1, 2 .. launches, the differences
        static const char* const kName[6] = {"router", "top-k", "shared gate+up", "gate+up", "down", "shared down and sum"};
        MoeLayer S = L;
        double last = 0;
        std::printf("TIME  one layer, %d row(s), us:", n);
        for (int k = 1; k <= 6; ++k) {
            S.stages = k % 6;
            const double t = time_us([&] { CK(moe(S, x, H, out, H, n, nullptr, s, g_st)); });
            std::printf(" %s %.1f%s", kName[k - 1], t - last, k < 6 ? "," : "");
            last = t;
        }
        std::printf("; together %.1f\n", last);
    }
    if (const int bad = expert_speed(g_st)) g_checks += bad, g_fails += bad;
    else expect(true, "the products alone: every way to unpack the weights gives the same bits");

    {   // The experts in RAM on the CPU: the same but for the order of its sums (cpuexpert.h)
        MoeMail* mh;
        CK(cudaHostAlloc(&mh, sizeof(MoeMail), cudaHostAllocMapped));
        m.h.push_back(mh);
        std::memset(static_cast<void*>(mh), 0, sizeof(MoeMail));
        MoeLayer P = M;
        CK(cudaHostGetDevicePointer(&P.mail, mh, 0));
        P.mail_state = m.make<MoeMailState>(1);
        CK(cudaMemset(P.mail_state, 0, sizeof(MoeMailState)));
        P.card_lo = reinterpret_cast<uint64_t>(card), P.card_hi = P.card_lo + E * kMoeExpertBytes;
        CpuPool pool(moe_cpu_mail(mh), moe_cpu_sizes(), cpu_expert_kernel(), cpu_pool_threads(), ram_dev - ram);
        pool.start();
        auto worst = [&](const std::vector<float>& y) {
            double w = 0;
            for (int j = 0; j < N; ++j) w = std::max(w, err(&y[size_t(j) * H], std::vector<double>(&all.y[size_t(j) * H], &all.y[size_t(j) * H] + H).data(), H));
            return w;
        };
        const Out a = run(P, 0, N);
        near("all experts in RAM, computed by the CPU, against the card", worst(a.y), 1e-4);
        bool alone = true;
        for (const int j : {0, 9, N - 1}) alone &= !std::memcmp(run(P, j, 1).y.data(), &a.y[size_t(j) * H], H * 4);
        expect(alone, "  a row alone has the bits it has among 32");
        P.where = m.up(mix);
        near("every second expert by the CPU", worst(run(P, 0, N).y), 1e-4);
        P.mail_pcie = 50, P.where = m.up(far);
        near("half of the experts in RAM by the CPU, half over PCIe", worst(run(P, 0, N).y), 1e-4);
        P.mail_pcie = 0, P.where = nullptr, P.fixed = card;
        std::vector<uint64_t> on(E);
        for (int e = 0; e < E; ++e) on[e] = reinterpret_cast<uint64_t>(card + e * kMoeExpertBytes);
        P.fixed = nullptr, P.where = m.up(on);
        expect(same(run(P, 0, N).y, all.y), "all on the card, the mailbox there: the same bits");
        expect(mh->late == 0, "no answer was late");
        const double t0 = time_us([&] { CK(moe(P, x, H, out, H, 1, nullptr, s, g_st)); });
        P.where = m.up(far);
        const double t1 = time_us([&] { CK(moe(P, x, H, out, H, 1, nullptr, s, g_st)); }), t8 = time_us([&] { CK(moe(P, x, H, out, H, 8, nullptr, s, g_st)); });
        pool.stop();
        const CpuPool::Stats st = pool.stats();
        std::printf("TIME  the same with %d CPU threads (%s): on the card %.1f us, all ten on the CPU %.0f us (+%.0f us per expert), 8 rows %.0f us; %.1f GB/s of weights\n",
                    pool.threads(), cpu_expert_kernel()->name, t0, t1, (t1 - t0) / T, t8, double(st.experts) * kMoeExpertBytes / st.ms / 1e6);
    }

    // Prompt chunks: rows with a common part, so that some experts are chosen far more often than others, as in a text
    constexpr int C = 1000, B = 4096;
    auto rows = [&](int n) {
        const auto common = randf(H, 0.6f);
        auto v = randf(size_t(n) * H, 1.f);
        for (size_t i = 0; i < v.size(); ++i) v[i] += common[i % H];
        return v;
    };
    const auto c0 = rows(C);
    std::vector<float> wy, ww;
    std::vector<int> wi;
    for (int f = 0; f < C; f += N) {
        const int n = std::min(N, C - f);
        put(x, &c0[size_t(f) * H], size_t(n) * H);
        CK(moe(L, x, H, out, H, n, nullptr, s, g_st));
        const auto a = get(out, size_t(n) * H), b = get(s.w, n * T);
        const auto c = get(s.idx, n * T);
        wy.insert(wy.end(), a.begin(), a.end()), ww.insert(ww.end(), b.begin(), b.end()), wi.insert(wi.end(), c.begin(), c.end());
    }
    std::vector<int> want(E);
    for (const int e : wi) ++want[e];
    std::printf("  a chunk of %d rows: %d experts used, the most used one by %d rows\n", C, int(E - std::count(want.begin(), want.end(), 0)), *std::max_element(want.begin(), want.end()));
    const MoePromptScratch ps = moe_prompt_scratch(m.make<uint8_t>(moe_prompt_scratch_bytes(B)), B);
    float *cx = m.make<float>(size_t(B) * H), *co = m.make<float>(size_t(B) * H);
    put(cx, c0.data(), c0.size());
    int* counts;
    CK(cudaHostAlloc(&counts, E * sizeof(int), cudaHostAllocMapped));
    m.h.push_back(counts);
    MoeLayer Q = L;
    CK(cudaHostGetDevicePointer(&Q.counts, counts, 0));
    auto chunk = [&](const MoeLayer& l, const char* what) {
        std::fill(counts, counts + E, -1);
        CK(cudaMemset(co, 0x7F, size_t(C + 1) * H * 4));
        CK(moe_prompt(l, cx, H, co, H, C, nullptr, ps, g_st));
        const auto o = get(co, size_t(C) * H);
        expect(same(o, wy), std::string(what) + ": the bits of windows of 32");
        if (!same(o, wy)) {
            size_t bad = 0;
            for (size_t i = 0; i < o.size(); ++i) bad += std::memcmp(&o[i], &wy[i], 4) != 0;
            std::printf("    %zu of %zu values differ, relative error %.2e\n", bad, o.size(), err(o.data(), std::vector<double>(wy.begin(), wy.end()).data(), o.size()));
        }
    };
    chunk(Q, "a prompt chunk of 1000 rows");
    expect(get(ps.idx, C * T) == wi && same(get(ps.w, C * T), ww), "its choices and weights");
    expect(std::equal(want.begin(), want.end(), counts), "its counts per expert");
    {
        MoeLayer Qr = Q;
        auto* rt = m.make<MoeRoute>(size_t(C) * 2 * T);   // every second place, as the layers lie side by side in the engine
        Qr.route = rt + T, Qr.route_ld = 2 * T;
        CK(moe_prompt(Qr, cx, H, co, H, C, nullptr, ps, g_st));
        const auto r = get(rt, size_t(C) * 2 * T);
        bool ok = true;
        for (size_t i = 0; i < r.size(); ++i) ok &= int(r[i]) == (i / T % 2 ? wi[i / (2 * T) * T + i % T] : 0);
        expect(ok, "the copy of its choices");
    }
    const auto left = get(ps.cnt, E);
    expect(std::count(left.begin(), left.end(), 0) == E, "the counters are zero again");
    MoeLayer QM = Q;
    QM.fixed = nullptr, QM.where = m.up(mix);
    chunk(QM, "the chunk with every second expert in RAM");
    CK(cudaMemset(co, 0, size_t(C) * H * 4));
    CK(moe_prompt(Q, ps.xb, ps.xh, H, co, H, C, nullptr, ps, g_st));
    expect(same(get(co, size_t(C) * H), wy), "the chunk from rows rounded before: the same bits");
    int* live = m.make<int>(1);
    bool part = true;
    for (const int n : {1, 40, 333}) {   // fewer live rows than the graph is for
        put(live, &n, 1);
        CK(cudaMemset(co, 0, size_t(C) * H * 4));
        CK(moe_prompt(Q, ps.xb, ps.xh, H, co, H, C, live, ps, g_st));
        const auto o = get(co, size_t(n + 1) * H);
        part &= !std::memcmp(o.data(), wy.data(), size_t(n) * H * 4) && std::all_of(o.begin() + size_t(n) * H, o.end(), [](float v) { return v == 0; });
    }
    expect(part, "1, 40 and 333 live rows of 1000: the same bits, nothing written behind them");
    const auto b0 = rows(B);
    put(cx, b0.data(), b0.size());
    const double t0 = time_us([&] { CK(moe_prompt(Q, cx, H, co, H, B, nullptr, ps, g_st)); }, 2);
    const auto got = std::vector<int>(counts, counts + E);
    double read = 0;   // what the kernel reads if an expert crosses PCIe once per 32 rows, and once per chunk
    int used_e = 0;
    for (const int c : got) read += (c + 31) / 32, used_e += c > 0;
    QM.where = m.up(far);
    const double t1 = time_us([&] { CK(moe_prompt(QM, cx, H, co, H, B, nullptr, ps, g_st)); }, 1);
    std::printf("TIME  experts of one layer, a chunk of 4096 rows: on the card %.0f us, all in RAM %.0f us (%d experts used, %.0f tiles of 32 rows: %.1f GB/s if each tile reads its expert, %.1f if each expert is read once)\n",
                t0, t1, used_e, read, read * kMoeExpertBytes / t1 / 1e3, used_e * double(kMoeExpertBytes) / t1 / 1e3);

    // The shapes of the routed experts' kernel (NIBBLER_EXP_TILE) on choices as uneven as a real chunk's: 8192 rows, ten experts each;
    // all on the card, then the 20 least used in RAM, as many as a layer reads there itself in a real chunk (report 20261226-213942)
    constexpr int R = 8192;
    const MoePromptScratch pr = moe_prompt_scratch(m.make<uint8_t>(moe_prompt_scratch_bytes(R)), R);
    std::vector<double> cdf(E);
    std::normal_distribution<double> nd(0., 1.3);
    double sum = 0;
    for (double& c : cdf) sum += std::exp(nd(g_rng)), c = sum;
    std::uniform_real_distribution<double> ud(0., sum);
    std::vector<int> pick(size_t(R) * T), used_by(E);
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < T;) {
            const int e = std::min(E - 1, int(std::lower_bound(cdf.begin(), cdf.end(), ud(g_rng)) - cdf.begin()));
            if (std::find(&pick[size_t(r) * T], &pick[size_t(r) * T] + k, e) != &pick[size_t(r) * T] + k) continue;
            pick[size_t(r) * T + k++] = e, ++used_by[e];
        }
    std::vector<int> rare;
    for (int e = 0; e < E; ++e)
        if (used_by[e]) rare.push_back(e);
    std::sort(rare.begin(), rare.end(), [&](int a, int b) { return used_by[a] < used_by[b]; });
    std::vector<uint64_t> near(E), some;
    for (int e = 0; e < E; ++e) near[e] = reinterpret_cast<uint64_t>(card + e * kMoeExpertBytes);
    some = near;
    for (size_t i = 0; i < std::min<size_t>(20, rare.size()); ++i) some[rare[i]] = far[rare[i]];
    std::vector<float> r0 = randf(size_t(R) * H, 1.f);
    float *rx = m.make<float>(size_t(R) * H), *ro = m.make<float>(size_t(R) * H);
    put(rx, r0.data(), r0.size());
    MoeLayer S = L;
    S.fixed = nullptr, S.force = m.up(pick);
    const uint64_t *w_near = m.up(near), *w_some = m.up(some);
    std::printf("  a chunk of %d rows: the median expert has %d rows, the most used %d\n", R, used_by[rare[rare.size() / 2]], used_by[rare.back()]);
    std::vector<float> first;
    put(cx, c0.data(), c0.size());   // chunk() compares with the windows of these rows
    for (const char* shape : {"0", "1", "2", "3"}) {
        setenv("NIBBLER_EXP_TILE", shape, 1);
        S.where = w_some;
        CK(cudaMemset(ro, 0x7F, size_t(R) * H * 4));
        CK(moe_prompt(S, rx, H, ro, H, R, nullptr, pr, g_st));
        const auto o = get(ro, size_t(R) * H);
        if (first.empty()) first = o;
        expect(same(o, first), std::string("experts of a chunk, shape ") + shape + ": the same bits");
        chunk(Q, (std::string("shape ") + shape + ", 1000 rows").c_str());
        S.where = w_near;
        auto routed = [&] { return time_us([&] { CK(moe_prompt(S, rx, H, ro, H, R, nullptr, pr, g_st)); }, 2); };
        const double a = routed();
        S.where = w_some;
        const double b = routed();
        std::printf("TIME  experts of one layer, 8192 rows, shape %s: on the card %.0f us, 20 rare ones in RAM %.0f us\n", shape, a, b);
    }
    unsetenv("NIBBLER_EXP_TILE");
}

// ------------------------------------------------------------------------------ the dense products of a prompt chunk
void test_prod() {
    using namespace kern;
    constexpr int C = 200;
    std::printf("prod: the dense products of a chunk, %d rows\n", C);
    for (const auto [M, K, what] : {std::tuple(2 * gdn::kHeads + gdn::kQkv + gdn::kValue, H, "linear attention, in"), std::tuple(H, gdn::kValue, "linear attention, out"),
                                    std::tuple(qsa::kQg, H, "attention, queries"), std::tuple(qsa::kKv, H, "attention, keys"), std::tuple(qsa::kIk, H, "attention, index keys"),
                                    std::tuple(H, qsa::kOut, "attention, out"), std::tuple(ple::kWidth, H, "n-grams, key"), std::tuple(H, H, "n-grams, value")}) {
        Mem m;
        const ProdMatrix P{WFmt::bf16, M, K, prod_chains(WFmt::bf16, M, K), m.up(randb(size_t(M) * K, 0.02f)), nullptr, 1.f};
        const uint16_t* x = m.up(randb(size_t(C) * K, 1.f));
        float *a = m.make<float>(size_t(C) * M), *b = m.make<float>(size_t(C) * M);
        for (int f = 0; f < C; f += 32) CK(prod(P, XFmt::x16, x + size_t(f) * K, K, a + size_t(f) * M, M, std::min(32, C - f), nullptr, g_st));
        CK(prod_rows(P, XFmt::x16, x, K, b, M, C, nullptr, g_st));
        expect(same(get(a, size_t(C) * M), get(b, size_t(C) * M)), std::string(what) + ": the bits of windows");
    }
}

// What saving the other weights would cost or bring: the same matrices as BF16 (as they are), NVFP4 and 8 bits, times only (random
// weights and scales; the values do not matter). The up matrix of the hyper-connections (K = 320) has no NVFP4 form.
void test_formats() {
    using namespace kern;
    std::printf("formats: the dense products of the model by weight format\n");
    struct Mat { int M, K, n; const char* what; };
    const Mat mats[] = {{2 * gdn::kHeads + gdn::kQkv + gdn::kValue, H, 36, "linear attention, in"}, {H, gdn::kValue, 36, "linear attention, out"},
                        {qsa::kQg, H, 12, "attention, queries"}, {qsa::kKv, H, 24, "attention, keys, values"}, {H, qsa::kOut, 12, "attention, out"}, {2 * kMoeInner, H, 48, "shared expert, in"},
                        {H, kMoeInner, 48, "shared expert, out"}, {hc::kRank, hc::kWidth, 97, "hyper-connections, down"}};
    constexpr int R = 4096;
    double sum[3][3] = {}, gb[3] = {};
    std::printf("us per product, 1 / 8 / 4096 rows%-14s|          BF16           |          NVFP4          |          8 bits\n", "");
    for (const Mat& a : mats) {
        const int M = a.M / 16 * 16;
        Mem m;
        const size_t mk = size_t(M) * a.K, quads = size_t((a.K + 255) / 256) * (M / 16) * 256;
        const uint16_t* w = m.up(randb(mk, 0.02f));
        std::vector<uint8_t> codes(mk / 2), scales(quads);
        for (uint8_t& c : codes) c = static_cast<uint8_t>(g_rng());
        for (uint8_t& c : scales) c = static_cast<uint8_t>(48 + g_rng() % 16);
        const ProdMatrix bf16{WFmt::bf16, M, a.K, prod_chains(WFmt::bf16, M, a.K), w, nullptr, 1.f};
        const ProdMatrix nv{WFmt::nvfp4, M, a.K, prod_chains(WFmt::nvfp4, M, a.K), m.up(codes), m.up(scales), 1.f};
        uint8_t* w8 = m.make<uint8_t>(k8_bytes(M, a.K));
        float* s8 = reinterpret_cast<float*>(w8 + mk);
        const bool has8 = a.K % 256 == 0;   // the 8-bit form's K; else the matrix stays BF16 in that sum
        if (has8) CK(prod8_quantize(w, M, a.K, w8, s8, g_st));
        const K8Matrix k8{M, a.K, prod8_chains(M, a.K), w8, s8};
        const uint16_t* x = m.up(randb(size_t(R) * a.K, 1.f));
        float* y = m.make<float>(size_t(R) * M);
        double t[3][3];
        const int rows[3] = {1, 8, R};
        for (int r = 0; r < 3; ++r) {
            const int n = rows[r], reps = n == R ? 2 : 20;
            // a format that has no form for this shape: no time
            auto time = [&](auto&& f) { return f() == cudaSuccess ? time_us([&] { CK(f()); }, reps) : (cudaGetLastError(), -1.0); };
            t[0][r] = time([&] { return n == R ? prod_rows(bf16, XFmt::x16, x, a.K, y, M, n, nullptr, g_st) : prod(bf16, XFmt::x16, x, a.K, y, M, n, nullptr, g_st); });
            t[1][r] = time([&] { return n == R ? prod_rows(nv, XFmt::x16, x, a.K, y, M, n, nullptr, g_st) : prod(nv, XFmt::x16, x, a.K, y, M, n, nullptr, g_st); });
            t[2][r] = !has8 ? -1 : time([&] { return n == R ? prod8_rows(k8, x, a.K, y, M, n, nullptr, g_st, false, nullptr) : prod8(k8, XFmt::x16, x, a.K, y, M, n, nullptr, g_st); });
        }
        if (has8 && std::min({t[2][0], t[2][1], t[2][2]}) < 0) expect(false, std::string(a.what) + ": no 8-bit product for this shape");
        std::printf("%-24s %5d x %-5d x %2d |", a.what, M, a.K, a.n);
        for (int f = 0; f < 3; ++f) {
            for (int r = 0; r < 3; ++r) std::printf(" %7.1f", t[f][r]), sum[f][r] += a.n * (t[f][r] < 0 ? t[0][r] : t[f][r]);
            std::printf(" |");
        }
        std::printf("\n");
        gb[0] += 2e-9 * mk * a.n, gb[1] += (mk / 2 + quads) * 1e-9 * a.n, gb[2] += (has8 ? 1e-9 * k8_bytes(M, a.K) : 2e-9 * mk) * a.n;
    }
    const char* name[3] = {"BF16", "NVFP4", "8 bits"};
    for (int f = 0; f < 3; ++f)
        std::printf("RESULT formats %-6s %5.2f GB (room for %4.0f more experts); all layers: 1 row %6.2f ms, 8 rows %6.2f ms, 4096 rows %7.1f ms\n", name[f], gb[f],
                    (gb[0] - gb[f]) * 1e9 / 2785280, sum[f][0] / 1e3, sum[f][1] / 1e3, sum[f][2] / 1e3);
}

// Every launch shape of the products of the two kinds of attention gives the bits of the built-in one; which is the fastest here
void test_shapes() {
    using namespace kern;
    std::printf("shapes: how the large BF16 products are cut into thread blocks\n");
    struct Mat { int M, K; const char* what; };
    const Mat mats[] = {{2 * gdn::kHeads + gdn::kQkv + gdn::kValue, H, "linear attention, in"}, {H, gdn::kValue, "linear attention, out"}, {qsa::kQg, H, "attention, queries"}};
    for (const Mat& a : mats) {
        Mem m;
        const size_t mk = size_t(a.M) * a.K;
        ProdMatrix w[4];   // four copies in turn: no cache holds them
        {
            const std::vector<uint16_t> h = randb(mk, 0.02f);
            for (ProdMatrix& p : w) p = ProdMatrix{WFmt::bf16, a.M, a.K, prod_chains(WFmt::bf16, a.M, a.K), m.up(h), nullptr, 1.f};
        }
        const std::vector<uint16_t> xb = randb(size_t(32) * a.K, 1.f);
        std::vector<float> xf(xb.size());
        for (size_t i = 0; i < xb.size(); ++i) xf[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xb[i]));
        const uint16_t* x16 = m.up(xb);
        const float* x32 = m.up(xf);
        const size_t ny = size_t(32) * a.M;
        float* y = m.make<float>(ny);
        for (const int n : {8, 16, 32}) {
            const XFmt f = n == 8 ? XFmt::f32 : XFmt::x16;
            const void* x = n == 8 ? static_cast<const void*>(x32) : x16;
            prod_untune();
            CK(cudaMemset(y, 0, ny * 4));
            CK(prod(w[0], f, x, a.K, y, a.M, n, nullptr, g_st));
            CK(cudaStreamSynchronize(g_st));
            const auto want = get(y, ny);
            ProdLaunch L[128];
            const int shapes = prod_shapes(w[0], n, L, 128);
            int bad = 0;
            for (int i = 0; i < shapes; ++i) {
                CK(cudaMemset(y, 0, ny * 4));
                CK(prod(w[i % 4], f, x, a.K, y, a.M, n, nullptr, g_st, true, L[i]));
                CK(cudaStreamSynchronize(g_st));
                bad += !same(get(y, ny), want);
            }
            ProdTuned t;
            CK(prod_tune(w, 4, f, x, a.K, y, a.M, n, g_st, &t));
            expect(shapes > 1 && !bad, std::string(a.what) + ", " + std::to_string(n) + " rows: " + std::to_string(shapes) + " shapes, the same bits");
            std::printf("TIME  %s, %d rows: %.1f us (%.0f GB/s) -> %.1f us (%.0f GB/s) with %d chains, %d groups, %d CTAs at most, %d steps per load, %s per SM\n", a.what, n,
                        t.before_us, 2e-3 * mk / t.before_us, t.after_us, 2e-3 * mk / t.after_us, w[0].chains, t.launch.groups, t.launch.ctas, t.launch.G,
                        t.launch.sm == 1 ? "one" : "several");
        }
        prod_untune();
    }
}

// ------------------------------------------------------------------------------------------------- linear attention
void test_gdn() {
    using namespace gdn;
    constexpr int N = 9, R = kHeads / kKeyHeads;
    setenv("NIBBLER_GDN_PARTS", "1", 0);   // off for this model otherwise
    std::printf("gdn: %d value heads on %d key heads, %d channels\n", kHeads, kKeyHeads, kQkv);
    Mem m;
    const auto conv = randb(size_t(kQkv) * kTaps, 0.5f), alog = randb(kHeads, 1.f), dtb = randb(kHeads, 1.f), norm = randb(kDim, 1.f);
    const auto M = randf(size_t(N) * kQkv, 1.f), Z = randf(size_t(N) * kValue, 1.f), B = randf(size_t(N) * kHeads, 1.f), A = randf(size_t(N) * kHeads, 1.f);
    Layer L{};
    L.w = {m.up(conv), m.up(alog), m.up(dtb), m.up(norm)};
    const float *dm = m.up(M), *dz = m.up(Z), *db = m.up(B), *da = m.up(A);
    L.ld_m = kQkv, L.ld_z = kValue, L.ld_b = kHeads, L.ld_a = kHeads;
    L.state_base = m.make<float>(3 * kStateFloats), L.state_stride = kStateFloats;
    L.stage = m.make<float>(size_t(N) * kRowFloats), L.stage_b = m.make<float>(size_t(N) * kRowFloats);
    L.qs = m.make<float>(size_t(N) * kKeyHeads * kDim), L.out = m.make<float>(size_t(N) * kValue), L.ld_out = kValue;
    Slot* slots = m.make<Slot>(1);
    L.slots = slots, L.max_slots = 1;
    auto at = [&](int first) { L.m = dm + size_t(first) * kQkv, L.z = dz + size_t(first) * kValue, L.b = db + first * kHeads, L.a = da + first * kHeads; };
    auto slot = [&](int n, int state, int flags) {
        Slot s{};
        s.nrows = n, s.state = state, s.flags = flags, s.keep = n, s.palt = 1;
        put(slots, &s, 1);
    };
    std::vector<float> one;
    for (int t = 0; t < N; ++t) {   // state 0: one row at a time
        at(t), slot(1, 0, kInPlace);
        CK(prep(L, 1, g_st)); CK(window(L, g_st));
        const auto o = get(L.out, kValue);
        one.insert(one.end(), o.begin(), o.end());
    }
    const auto s1 = get(L.state_base, kStateFloats);
    // The formulas of spec 02 4.1
    std::vector<double> S(kStateS), hist(3 * kQkv), want(size_t(N) * kValue);
    for (int t = 0; t < N; ++t) {
        std::vector<double> y(kQkv);
        for (int c = 0; c < kQkv; ++c) {
            double u = 0;
            for (int k = 0; k < 4; ++k) u += bfv(conv[size_t(c) * 4 + k]) * (t - 3 + k < 0 ? 0.0 : double(M[size_t(t - 3 + k) * kQkv + c]));
            y[c] = silu(u);
        }
        for (int h = 0; h < kHeads; ++h) {
            const int kh = h / R;
            const double *q = &y[kh * kDim], *k = &y[(kKeyHeads + kh) * kDim], *v = &y[(2 * kKeyHeads + h) * kDim];
            double nq = 0, nk = 0;
            for (int i = 0; i < kDim; ++i) nq += q[i] * q[i], nk += k[i] * k[i];
            nq = 1 / std::sqrt(nq + 1e-6) / std::sqrt(128.0), nk = 1 / std::sqrt(nk + 1e-6);
            const double w = A[size_t(t) * kHeads + h] + bfv(dtb[h]), dec = std::exp(-std::exp(bfv(alog[h])) * (w > 20 ? w : std::log1p(std::exp(w)))), beta = sig(B[size_t(t) * kHeads + h]);
            double* s = &S[size_t(h) * kDim * kDim];
            double o[kDim], ms = 0;
            for (int j = 0; j < kDim; ++j) {
                double p = 0;
                for (int i = 0; i < kDim; ++i) s[i * kDim + j] *= dec, p += s[i * kDim + j] * k[i] * nk;
                const double d = (v[j] - p) * beta;
                o[j] = 0;
                for (int i = 0; i < kDim; ++i) s[i * kDim + j] += k[i] * nk * d, o[j] += s[i * kDim + j] * q[i] * nq;
                ms += o[j] * o[j] / kDim;
            }
            for (int j = 0; j < kDim; ++j)
                want[size_t(t) * kValue + h * kDim + j] = o[j] / std::sqrt(ms + 1e-6) * bfv(norm[j]) * sig(Z[size_t(t) * kValue + h * kDim + j]);
        }
    }
    near("output of 9 tokens", err(one.data(), want.data(), want.size()), 1e-4);
    near("state after them", err(s1.data(), S.data(), kStateS), 1e-4);
    bool hok = true;
    for (int i = 0; i < 3; ++i) hok &= !std::memcmp(&s1[kStateS + size_t(i) * kQkv], &M[size_t(N - 3 + i) * kQkv], size_t(kQkv) * 4);
    expect(hok, "the convolution's history: the last three rows, all channels");
    at(0), slot(N, 1, 0);
    CK(prep(L, N, g_st)); CK(window(L, g_st)); CK(commit(L, g_st));
    expect(same(get(L.out, size_t(N) * kValue), one) && same(get(L.state_base + kStateFloats, kStateFloats), s1), "a window of 9 rows and its commit: the bits of single rows");
    CK(cudaMemset(L.out, 0, size_t(N) * kValue * 4));
    slot(N, 2, 0);
    CK(chunk(L, g_st));
    expect(same(get(L.out, size_t(N) * kValue), one) && same(get(L.state_base + 2 * kStateFloats, kStateFloats), s1), "a prompt chunk of 9 rows: the bits of single rows");
#if FP4_SM80
    {   // the scan in parts (Layer::o_rows), with a snapshot after 5 rows
        Layer P = L;
        P.o_rows = m.make<float>(size_t(N) * kValue), P.ld_o = kValue, P.snap = m.make<float>(kStateFloats);
        CK(cudaMemset(L.out, 0, size_t(N) * kValue * 4));
        slot(N, 2, 0);
        CK(cudaMemsetAsync(L.state_base + 2 * kStateFloats, 0, kStateFloats * 4, g_st));
        CK(chunk(P, g_st));
        expect(same(get(L.out, size_t(N) * kValue), one) && same(get(L.state_base + 2 * kStateFloats, kStateFloats), s1), "the chunk in parts: the bits of single rows");
        std::vector<Slot> sl(1);
        sl[0].nrows = N, sl[0].state = 2, sl[0].flags = kInPlace, sl[0].snap = 5;
        P.slots = m.up(sl), P.max_slots = 1;
        CK(cudaMemsetAsync(L.state_base + 2 * kStateFloats, 0, kStateFloats * 4, g_st));
        CK(chunk(P, g_st));
        const auto part = get(P.snap, kStateFloats);
        Layer Q = P;
        Q.o_rows = nullptr, Q.snap = m.make<float>(kStateFloats);
        CK(cudaMemsetAsync(L.state_base + 2 * kStateFloats, 0, kStateFloats * 4, g_st));
        CK(chunk(Q, g_st));
        expect(same(part, get(Q.snap, kStateFloats)), "and its snapshot after 5 rows: the bits of the whole scan's");
    }
#endif
    {   // a prompt chunk of 300 rows against windows of 32, and the product that starts while the scan still runs
        constexpr int C = 300, S = 32;
        const auto M1 = randf(size_t(C) * kQkv, 1.f), Z1 = randf(size_t(C) * kValue, 1.f), B1 = randf(size_t(C) * kHeads, 1.f), A1 = randf(size_t(C) * kHeads, 1.f);
        const float *cm = m.up(M1), *cz = m.up(Z1), *cb = m.up(B1), *ca = m.up(A1);
        Layer W = L;
        W.state_base = m.make<float>(2 * kStateFloats);
        W.stage = m.make<float>(size_t(S) * kRowFloats), W.stage_b = m.make<float>(size_t(S) * kRowFloats);
        W.qs = m.make<float>(size_t(S) * kKeyHeads * kDim), W.out = m.make<float>(size_t(S) * kValue);
        std::vector<float> win;
        for (int f = 0; f < C; f += S) {
            const int n = std::min(S, C - f);
            W.m = cm + size_t(f) * kQkv, W.z = cz + size_t(f) * kValue, W.b = cb + f * kHeads, W.a = ca + f * kHeads;
            slot(n, 0, 0);
            CK(prep(W, n, g_st)); CK(window(W, g_st)); CK(commit(W, g_st));
            const auto o = get(W.out, size_t(n) * kValue);
            win.insert(win.end(), o.begin(), o.end());
        }
        Layer K = W;
        K.m = cm, K.z = cz, K.b = cb, K.a = ca, K.out = m.make<float>(size_t(C) * kValue);
        slot(C, 1, kInPlace);
        CK(chunk(K, g_st));
        expect(same(get(K.out, size_t(C) * kValue), win), "a prompt chunk of 300 rows: the bits of windows of 32");
        expect(same(get(W.state_base, kStateFloats), get(W.state_base + kStateFloats, kStateFloats)), "and the state after it");
        // as the engine runs it: bf16 rows only, out_proj behind the row gate
        uint16_t* o16 = m.make<uint16_t>(size_t(C) * kValue);
        unsigned* gate = m.make<unsigned>(64);
        const kern::ProdMatrix P{kern::WFmt::bf16, H, kValue, kern::prod_chains(kern::WFmt::bf16, H, kValue), m.up(randb(size_t(H) * kValue, 0.02f)), nullptr, 1.f};
        float *g1 = m.make<float>(size_t(C) * H), *g2 = m.make<float>(size_t(C) * H);
        K.out = nullptr, K.out16 = o16, K.ld_out16 = kValue, K.done = gate;
        for (const bool parts : {false, true}) {
        if (parts && !FP4_SM80) continue;
        if (parts) K.o_rows = m.make<float>(size_t(C) * kValue), K.ld_o = kValue;
        CK(cudaMemsetAsync(W.state_base + kStateFloats, 0, kStateFloats * 4, g_st));
        CK(chunk(K, g_st));
        CK(kern::prod_rows_gated(P, o16, kValue, g1, H, C, nullptr, g_st, true, kern::RowGate{gate, kHeads, gate + kHeads}));
        CK(kern::prod_rows(P, kern::XFmt::x16, o16, kValue, g2, H, C, nullptr, g_st));
        const auto h16 = get(o16, size_t(C) * kValue);
        bool round = true;
        for (size_t i = 0; i < win.size(); ++i) round &= h16[i] == bf(win[i]);
        const auto words = get(gate, 64);
        expect(round, "its 16-bit rows are the f32 rows rounded once");
        expect(same(get(g1, size_t(C) * H), get(g2, size_t(C) * H)) && std::count(words.begin(), words.end(), 0u) == 64, "the output product behind the gate: the same bits, the gate closed again");
        expect(same(get(W.state_base, kStateFloats), get(W.state_base + kStateFloats, kStateFloats)), parts ? "the state after the scan in parts" : "the state after it");
        }
    }
    if (FP4_SM80) {   // how long the scan of a chunk of 4096 rows takes, a value head on one SM and in parts
        constexpr int C = 4096;
        Layer K = L;
        K.m = m.make<float>(size_t(C) * kQkv), K.z = m.make<float>(size_t(C) * kValue), K.b = m.make<float>(size_t(C) * kHeads), K.a = m.make<float>(size_t(C) * kHeads);
        K.out = nullptr, K.o_debug = nullptr, K.out16 = m.make<uint16_t>(size_t(C) * kValue), K.ld_out16 = kValue;
        slot(C, 2, kInPlace);
        const double whole = time_us([&] { CK(chunk(K, g_st)); }, 3);
        K.o_rows = m.make<float>(size_t(C) * kValue), K.ld_o = kValue;
        std::printf("TIME  linear attention, the scan of 4096 rows: %.0f us, in parts %.0f us (36 layers)\n", whole, time_us([&] { CK(chunk(K, g_st)); }, 3));
    }
    slot(1, 0, kInPlace);
    std::printf("TIME  linear attention, 1 row: %.1f us (36 layers)\n", time_us([&] { CK(prep(L, 1, g_st)); CK(window(L, g_st)); }));
}

// -------------------------------------------------------------------------------------------------------- attention
struct Attn {   // one layer with room for T tokens
    Mem m;
    qsa::Layer L{};
    qsa::Commit C{};
    qsa::Slot* slots;
    const float *q, *k, *v, *ik;
    Attn(int T, int rows, const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V, const std::vector<float>& IK, const std::vector<uint16_t> (&n)[4], int budget) {
        using namespace qsa;
        const int pages = T / kPageTokens + 1;
        std::vector<int32_t> pt(2 * pages);
        for (int s = 0; s < 2; ++s)   // scattered pages, two states
            for (int p = 0; p < pages; ++p) pt[s * pages + p] = 2 * ((p * 7 + 3) % pages) + s;
        if (pages % 7 == 0)
            for (int p = 0; p < pages; ++p) pt[p] = 2 * p, pt[pages + p] = 2 * p + 1;
        L.layer = kLayers - 1, L.budget = budget;
        L.w = {m.up(n[0]), m.up(n[1]), m.up(n[2]), m.up(n[3])};
        q = m.up(Q), k = m.up(K), v = m.up(V), ik = m.up(IK);
        L.ld_q = kQg, L.ld_k = kKv, L.ld_v = kKv, L.ld_ik = kIk;
        L.pool = m.make<uint8_t>(2 * pages * kPageBytes), L.pages = m.up(pt), L.ld_pages = pages;
        L.tail = m.make<float>(2 * kTailFloats);
        L.qn = m.make<float>(scratch_qn(rows)), L.iq = m.make<float>(scratch_iq(rows));
        L.ld_scores = (T / 4 + 8) & ~7, L.scores = m.make<float>(size_t(rows) * L.ld_scores);
        L.sel = m.make<int32_t>(size_t(rows) * kBudget), L.hist = m.make<uint32_t>(scratch_hist(rows));
        L.part_o = m.make<float>(scratch_part_o(rows)), L.part_ml = m.make<float>(scratch_part_ml(rows));
        float* rwin = m.make<float>(kLayers * scratch_rwin(rows));
        L.rwin = rwin + L.layer * scratch_rwin(rows);
        L.out = m.make<float>(size_t(rows) * kOut), L.ld_out = kOut;
        slots = m.make<Slot>(1), L.slots = slots, L.max_slots = 1;
        C.slots = slots, C.max_slots = 1, C.tail = L.tail, C.rwin = rwin, C.rwin_layer_stride = scratch_rwin(rows);
        C.pool = L.pool, C.pages = L.pages, C.ld_pages = L.ld_pages;
    }
    void rows(int pos, int n, int state) {
        using namespace qsa;
        L.q = q + size_t(pos) * kQg, L.k = k + size_t(pos) * kKv, L.v = v + size_t(pos) * kKv, L.ik = ik + size_t(pos) * kIk;
        Slot s{};
        s.nrows = n, s.pos0 = pos, s.keep = n, s.state = state;
        put(slots, &s, 1);
    }
};
void norm_rot(const float* x, int n, const std::vector<uint16_t>& w, int p, double* o) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    for (int i = 0; i < n; ++i) o[i] = x[i] / std::sqrt(ss / n + 1e-6) * (1 + bfv(w[i]));
    for (int i = 0; i < 32; ++i) {
        const double a = double(float(p) * float(std::pow(1e7, -i / 32.0))), u = o[i], t = o[i + 32];
        o[i] = u * std::cos(a) - t * std::sin(a), o[i + 32] = t * std::cos(a) + u * std::sin(a);
    }
}
void test_qsa() {
    using namespace qsa;
    constexpr int T = 610, kWin = 32, B = 40;   // 40 groups: rows from token 164 on select
    std::printf("qsa: %d query heads on %d key/value heads, page of %zu bytes\n", kHeads, kKvHeads, kPageBytes);
    const auto Q = randf(size_t(T) * kQg, 1.f), K = randf(size_t(T) * kKv, 1.f), V = randf(size_t(T) * kKv, 1.f), IK = randf(size_t(T) * kIk, 1.f);
    const std::vector<uint16_t> n[4] = {randb(kDim, 0.1f), randb(kDim, 0.1f), randb(kIdxDim, 0.1f), randb(kIdxDim, 0.1f)};
    Attn A(T, kWin, Q, K, V, IK, n, B);
    auto read = [&](int win, int state, int rows_cap) {
        std::vector<float> u;
        std::vector<int32_t> sel;
        for (int t = 0; t < T; t += win) {
            const int c = std::min(win, T - t);
            A.rows(t, c, state);
            CK(forward(A.L, rows_cap, g_st));
            const auto o = get(A.L.out, size_t(c) * kOut);
            u.insert(u.end(), o.begin(), o.end());
            const auto s = get(A.L.sel, size_t(c) * kBudget);
            sel.insert(sel.end(), s.begin(), s.end());
            CK(commit(A.C, g_st));
        }
        return std::pair(u, sel);
    };
    const auto [u, sel] = read(kWin, 0, kWin);
    // Keys, values and group keys of all tokens (spec 03 4.5, 4.7), K and V as the pages hold them: bf16
    std::vector<double> k(size_t(T) * kKv), v(size_t(T) * kKv), kg(size_t(T / 4) * kIdxDim);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < kKvHeads; ++j) {
            norm_rot(&K[size_t(t) * kKv + j * kDim], kDim, n[1], t, &k[size_t(t) * kKv + j * kDim]);
            for (int d = 0; d < kDim; ++d) k[size_t(t) * kKv + j * kDim + d] = rb(k[size_t(t) * kKv + j * kDim + d]), v[size_t(t) * kKv + j * kDim + d] = rb(V[size_t(t) * kKv + j * kDim + d]);
        }
    for (int g = 0; g < T / 4; ++g) {
        float r[kIdxDim];
        for (int d = 0; d < kIdxDim; ++d) {
            double s = 0;
            for (int i = 0; i < 4; ++i) s += IK[size_t(4 * g + i) * kIk + kIdxHeads * kIdxDim + d];
            r[d] = float(s / 4);
        }
        norm_rot(r, kIdxDim, n[3], 4 * g, &kg[size_t(g) * kIdxDim]);
    }
    double worst = 0, worst_sel = 0;
    bool picks = true;
    for (int t = 0; t < T; t += t < 160 ? 13 : 29) {
        const int cg = (t + 1) / 4;
        std::vector<int> cells;
        if (cg <= B) {
            for (int c = 0; c <= t; ++c) cells.push_back(c);
        } else {
            std::vector<double> s(cg);
            for (int h = 0; h < kIdxHeads; ++h) {
                double iq[kIdxDim];
                norm_rot(&IK[size_t(t) * kIk + h * kIdxDim], kIdxDim, n[2], t, iq);
                for (int g = 0; g < cg; ++g) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += iq[i] * kg[size_t(g) * kIdxDim + i];
                    s[g] += std::max(0.0, d);
                }
            }
            std::vector<int> o(cg);
            std::iota(o.begin(), o.end(), 0);
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return s[a] > s[b]; });
            o.resize(B), std::sort(o.begin(), o.end());
            for (int i = 0; i < B; ++i) picks &= sel[size_t(t) * kBudget + i] == o[i];
            for (int g : o)
                for (int i = 0; i < 4; ++i) cells.push_back(4 * g + i);
            for (int c = 4 * cg; c <= t; ++c) cells.push_back(c);
        }
        std::vector<double> want(kOut);
        for (int h = 0; h < kHeads; ++h) {
            const int j = h / (kHeads / kKvHeads);
            double q[kDim], mx = -INFINITY, sum = 0;
            norm_rot(&Q[size_t(t) * kQg + 512 * h], kDim, n[0], t, q);
            std::vector<double> a(cells.size());
            for (size_t c = 0; c < cells.size(); ++c) {
                for (int d = 0; d < kDim; ++d) a[c] += q[d] * k[size_t(cells[c]) * kKv + j * kDim + d] / 16;
                mx = std::max(mx, a[c]);
            }
            for (double& x : a) x = std::exp(x - mx), sum += x;
            for (size_t c = 0; c < cells.size(); ++c)
                for (int d = 0; d < kDim; ++d) want[h * kDim + d] += a[c] / sum * v[size_t(cells[c]) * kKv + j * kDim + d];
            for (int d = 0; d < kDim; ++d) want[h * kDim + d] *= sig(Q[size_t(t) * kQg + 512 * h + 256 + d]);
        }
        (cg <= B ? worst : worst_sel) = std::max(cg <= B ? worst : worst_sel, err(&u[size_t(t) * kOut], want.data(), kOut));
    }
    near("output, all cells", worst, 1e-3), near("output, selected cells", worst_sel, 1e-3);
    expect(picks, "the selected groups");
    const auto [u1, sel1] = read(1, 1, 1);
    expect(same(u, u1), "610 tokens one at a time: the bits of windows of 32");
    {   // windows, a prompt chunk of 436 tokens from the middle of a page, windows again
        Attn P(T, T, Q, K, V, IK, n, B);
        std::vector<float> all;
        auto step = [&](int pos, int c, bool chunk) {
            P.rows(pos, c, 0);
            if (chunk) CK(prompt(P.L, c, 256, g_st));
            else CK(forward(P.L, c, g_st));
            const auto o = get(P.L.out, size_t(c) * kOut);
            all.insert(all.end(), o.begin(), o.end());
            CK(commit(P.C, g_st));
        };
        for (int t = 0; t < 70; t += 10) step(t, 10, false);
        step(70, 436, true);
        for (int t = 506; t < T; t += 26) step(t, 26, false);
        expect(same(u, all), "a prompt chunk of 436 tokens between windows: the same bits");
        P.L.out16 = P.m.make<uint16_t>(size_t(T) * kOut), P.L.ld_out16 = kOut;
        P.rows(0, T, 1);
        CK(prompt(P.L, T, 256, g_st));
        const auto o = get(P.L.out16, size_t(T) * kOut);
        bool round = true;
        for (size_t i = 0; i < o.size(); ++i) round &= o[i] == bf(u[i]);
        expect(round, "all 610 tokens as one chunk, 16-bit rows: the same values rounded once");
    }
    {   // int8 pages (Layer::kv8): the bits of BF16 pages whose cells hold the same rounded values (kvq), in windows and as one chunk
        std::vector<float> got[2][2];
        for (const bool k8 : {false, true}) {
            Attn P(T, T, Q, K, V, IK, n, B);
            P.L.kv8 = P.C.kv8 = k8, P.L.kvq = k8 ? 0 : kKv8Group;
            for (int t = 0; t < T; t += kWin) {
                const int c = std::min(kWin, T - t);
                P.rows(t, c, 0);
                CK(forward(P.L, kWin, g_st));
                const auto o = get(P.L.out, size_t(c) * kOut);
                got[k8][0].insert(got[k8][0].end(), o.begin(), o.end());
                CK(commit(P.C, g_st));
            }
            P.rows(0, T, 1);
            CK(prompt(P.L, T, 256, g_st));
            got[k8][1] = get(P.L.out, size_t(T) * kOut);
        }
        expect(same(got[0][0], got[1][0]), "int8 pages, windows: the bits of the same values in BF16 pages");
        double w = 0;
        for (int t = 0; t < T; ++t) w = std::max(w, err(&got[1][1][size_t(t) * kOut], std::vector<double>(&got[0][1][size_t(t) * kOut], &got[0][1][size_t(t) * kOut] + kOut).data(), kOut));
        std::printf("  int8 pages, one chunk against BF16 pages: %s, worst row %.1e\n", same(got[0][1], got[1][1]) ? "the same bits" : "other bits", w);
        near("int8 pages, one chunk", w, 1e-4);
        double loss = 0;
        for (int t = 0; t < T; ++t) loss = std::max(loss, err(&got[1][0][size_t(t) * kOut], std::vector<double>(&u[size_t(t) * kOut], &u[size_t(t) * kOut] + kOut).data(), kOut));
        std::printf("RESULT int8 KV pages of %zu bytes instead of %zu, worst row off by %.1e on random keys\n", page_bytes(true), page_bytes(false), loss);
    }
}
void time_heads() {
    using namespace qsa;
    std::printf("heads: attention of one layer, %d query heads per key/value head in blocks of 8\n", kHeads / kKvHeads);
    std::printf("%8s %5s | %7s %7s %7s %7s %7s %8s | %s\n", "context", "rows", "prep", "score", "select", "attend", "merge", "total us", "attend with one block per key/value head");
    double all = 0, less = 0;
    for (const int T : {1024, 8192, 65536, 131072})
        for (const int n : {1, 8}) {
            // Only the last rows have inputs of their own: the cells before them stay zero, the reads are the same
            const auto Q = randf(size_t(n) * kQg, 1.f), K = randf(size_t(n) * kKv, 1.f), V = randf(size_t(n) * kKv, 1.f), IK = randf(size_t(n) * kIk, 1.f);
            const std::vector<uint16_t> w[4] = {randb(kDim, 0.1f), randb(kDim, 0.1f), randb(kIdxDim, 0.1f), randb(kIdxDim, 0.1f)};
            Attn A(T, n, Q, K, V, IK, w, kBudget);
            A.rows(0, n, 0);
            Slot s{};
            s.nrows = n, s.pos0 = T - n, s.keep = n;
            put(A.slots, &s, 1);
            CK(forward(A.L, n, g_st));
            const double p = time_us([&] { CK(prep(A.L, n, g_st)); }), 
                         // prep empties the histogram that score fills and select reads: the stages repeat only from prep on
                         c = time_us([&] { CK(prep(A.L, n, g_st)); CK(score(A.L, n, g_st)); }) - p,
                         e = time_us([&] { CK(prep(A.L, n, g_st)); CK(score(A.L, n, g_st)); CK(select(A.L, n, g_st)); }) - p - c,
                         a = time_us([&] { CK(attend(A.L, n, g_st)); }), g = time_us([&] { CK(merge(A.L, n, g_st)); });
            Layer half = A.L;
            half.head_blocks = 2, half.block_step = 2;
            const double h = time_us([&] { CK(attend(half, n, g_st)); });
            all += p + c + e + a + g, less += p + c + e + h + g;
            std::printf("%8d %5d | %7.1f %7.1f %7.1f %7.1f %7.1f %8.1f | %7.1f\n", T, n, p, c, e, a, g, p + c + e + a + g, h);
        }
    std::printf("RESULT heads: a kernel that took all 12 heads at once would save at most %.0f %% of the attention's time\n", 100 * (1 - less / all));
}

// ----------------------------------------------------------------------------------------------------------- n-grams
void test_mtp() {
    std::printf("== the MTP block's small kernels\n");
    Mem m;
    constexpr int N = 5, W = 4 * H, V = 64;
    const auto h = randf(size_t(N) * W, 3.f);
    const auto wh = randb(W, 0.3f), we = randb(H, 0.3f), emb = randb(size_t(V) * H, 0.02f);
    std::vector<int32_t> next = {7, 0, 63, -1, 5}, live = {4};   // row 3: an impossible id reads row 0; row 4 is not live
    auto *xh = m.make<uint16_t>(size_t(4) * N * H), *xe = m.make<uint16_t>(size_t(N) * H);
    auto* n4 = m.make<int32_t>(1);
    CK(engine::mtp_in({m.up(h), m.up(wh), m.up(we), m.up(emb), m.up(next), m.up(live), xh, xe, n4}, N, g_st));
    const auto gh = get(xh, size_t(4) * N * H), ge = get(xe, size_t(N) * H);
    std::vector<float> fh, fe;
    std::vector<double> th, te;
    for (int r = 0; r < 4; ++r) {
        const float* p = &h[size_t(r) * W];
        const uint16_t* q = &emb[size_t(next[r] < 0 ? 0 : next[r]) * H];
        double a = 0, b = 0;
        for (int i = 0; i < W; ++i) a += double(p[i]) * p[i];
        for (int i = 0; i < H; ++i) b += bfv(q[i]) * bfv(q[i]);
        a = 1 / std::sqrt(a / W + 1e-6), b = 1 / std::sqrt(b / H + 1e-6);
        for (int i = 0; i < W; ++i) th.push_back(p[i] * a * (1 + bfv(wh[i]))), fh.push_back(float(bfv(gh[size_t(r) * W + i])));
        for (int i = 0; i < H; ++i) te.push_back(bfv(q[i]) * b * (1 + bfv(we[i]))), fe.push_back(float(bfv(ge[size_t(r) * H + i])));
    }
    near("the streams normed as one row", err(fh.data(), th.data(), th.size()), 3e-3);
    near("the embedding of the next token normed", err(fe.data(), te.data(), te.size()), 3e-3);
    expect(get(n4, 1)[0] == 16 && std::all_of(gh.begin() + size_t(4) * W, gh.end(), [](uint16_t x) { return x == 0; }), "only the live rows");

    const auto x = randf(size_t(N) * W, 1.f), e = randf(size_t(N) * H, 1.f);
    auto* dx = m.up(x);
    CK(engine::mtp_add(dx, m.up(e), m.up(live), N, g_st));
    const auto gx = get(dx, size_t(N) * W);
    bool ok = true;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < 4; ++c)
            for (int d = 0; d < H; ++d) {
                const size_t i = (size_t(r) * 4 + c) * H + d;
                ok &= gx[i] == (r < 4 ? x[i] + e[size_t(r) * H + d] : x[i]);
            }
    expect(ok, "the embedding part added to every stream");

    // A round of three slots: 4 rows of which 2 are kept, 1 row kept, 3 rows all kept but no drafts wanted
    std::vector<int32_t> ids = {10, 11, 12, 13, 20, 30, 31, 32}, nrows = {8}, nd = {2}, anchor = {5, 111, 0, 0, 6, 222, 0, 0, 7, 333, 0, 0};
    std::vector<qsa::Slot> sl(3);
    sl[0].row0 = 0, sl[0].nrows = 4, sl[0].pos0 = 100, sl[0].keep = 2, sl[0].state = 5;
    sl[1].row0 = 4, sl[1].nrows = 1, sl[1].pos0 = 200, sl[1].keep = 1, sl[1].state = 6, sl[1].delta = -9;
    sl[2].row0 = 5, sl[2].nrows = 3, sl[2].pos0 = 300, sl[2].keep = 3, sl[2].state = 7;
    auto* t = m.make<engine::MtpTables>(1);
    engine::MtpPlan p;
    p.nrows = m.up(nrows), p.ids = m.up(ids), p.slots = m.up(sl), p.max_slots = 3, p.anchor = m.up(anchor), p.drafted = 3, p.n_drafted = m.up(nd);
    CK(engine::mtp_plan(p, t, g_st));
    const engine::MtpTables T = get(t, 1)[0];
    const int32_t want[8] = {11, 111, 13, 13, 222, 31, 32, 333};
    expect(std::equal(want, want + 8, T.next), "the token after each row: the window's, after the last kept row the new one");
    expect(T.n4 == 32 && T.nd == 2 && T.nd4 == 8 && T.last[0] == 1 && T.last[1] == 4 && T.state[1] == 6, "the drafted slots and their last rows");
    expect(T.a[0].keep == 1 && T.a[1].keep == 0 && T.a[2].keep == 3 && T.a[0].nrows == 4, "the rows whose index keys are final");
    ok = true;
    for (int j = 0; j < engine::kMtpMaxDrafts; ++j)
        ok &= T.step[j][0].pos0 == 101 + j && T.step[j][1].pos0 == 200 + j && T.step[j][1].delta == -9 && T.step[j][1].row0 == 1 && T.step[j][0].nrows == 1 && T.step[j][2].nrows == 0;
    expect(ok, "every step one position further, one row per drafted slot");
}
void test_ple() {
    using namespace ple;
    constexpr int N = 24, W = kWidth, kRing = 41;
    std::printf("ple: rows of %d values, %llu rows in the model\n", kRowBytes, static_cast<unsigned long long>(kTableRows));
    Mem m;
    Gather g{};
    uint64_t rows = 0;
    const uint64_t primes[16] = {101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179};
    g.c.m[0] = 23703573157769ull, g.c.m[1] = 20109073645365ull, g.c.m[2] = 8052911324071ull, g.c.scale = 0.005126953125f;
    for (int h = 0; h < kHeads; ++h) g.c.P[h] = primes[h], g.c.O[h] = rows, rows += primes[h];
    std::vector<uint8_t> tab(rows * kRowBytes);
    for (uint8_t& b : tab) do b = static_cast<uint8_t>(g_rng()); while ((b & 0x7F) == 0x7F);
    std::vector<int32_t> id(N);
    for (int32_t& i : id) i = static_cast<int32_t>(g_rng() % 248000);
    id[7] = kEos;
    std::vector<Row> rw(N);
    for (int t = 0; t < N; ++t) rw[t].id = id[t], rw[t].prev1 = t > 0 ? id[t - 1] : kEos, rw[t].prev2 = t > 1 ? id[t - 2] : kEos, rw[t].pos = t, rw[t].slot = 1;
    const int32_t n32 = N;
    Row* drows = m.up(rw);
    int32_t* nr = m.up(std::vector<int32_t>{n32});
    g.table = m.up(tab), g.rows = drows, g.nrows = nr, g.e = m.make<uint16_t>(size_t(N) * H);
    CK(gather_rows(g, N, g_st));
    const auto e = get(g.e, size_t(N) * H);
    bool eq = true;
    for (int t = 0; t < N; ++t) {
        const uint64_t c1 = rw[t].prev1, c2 = rw[t].prev1 == kEos ? kEos : rw[t].prev2, m2 = (uint64_t(id[t]) * g.c.m[0]) ^ (c1 * g.c.m[1]), m3 = m2 ^ (c2 * g.c.m[2]);
        for (int h = 0; h < kHeads; ++h)
            for (int i = 0; i < kRowBytes; ++i)
                eq &= e[size_t(t) * H + h * kRowBytes + i] == bf(double(g.c.scale) * e4m3(tab[((h < 8 ? m2 : m3) % g.c.P[h] + g.c.O[h]) * kRowBytes + i]));
    }
    expect(eq, "the 16 table rows of every token, bit for bit");

    CK(setup());
    const auto nk = randb(W, 0.1f), nq = randb(W, 0.1f), nc = randb(W, 0.1f), cv = randb(size_t(W) * 4, 0.3f);
    const auto R0 = randf(size_t(N) * W, 2.f), y = randf(size_t(N) * H, 1.f), wi = randf(N * 4, 0.5f), K = randf(size_t(N) * W, 1.f), V = randf(size_t(N) * H, 1.f);
    Mix x{};
    x.w = {m.up(nk), m.up(nq), m.up(nc), m.up(cv)};
    x.nrows = nr, x.ring = m.make<float>(size_t(2) * kRing * W), x.ring_rows = kRing, x.work = m.make<uint8_t>(workspace_bytes());
    const float *dy = m.up(y), *dw = m.up(wi), *dK = m.up(K), *dV = m.up(V);
    float* R = m.make<float>(size_t(N) * W);
    auto run = [&](int first, int n) {
        put(R, &R0[size_t(first) * W], size_t(n) * W), put(nr, &n, 1);
        x.rows = drows + first, x.R = R, x.y = dy + size_t(first) * H, x.w_in = dw + first * 4, x.K = dK + size_t(first) * W, x.V = dV + size_t(first) * H;
        CK(mix_rows(x, n, g_st));
        return get(R, size_t(n) * W);
    };
    const auto all = run(0, N);
    std::vector<double> Nn(size_t(N) * W), want(size_t(N) * W);
    for (int t = 0; t < N; ++t)
        for (int s = 0; s < 4; ++s) {
            std::vector<double> h(H), G(H);
            double sk = 0, sh = 0, z = 0, sg = 0;
            const size_t o = size_t(t) * W + s * H;
            for (int d = 0; d < H; ++d) h[d] = R0[o + d] + double(wi[t * 4 + s]) * y[size_t(t) * H + d], sk += double(K[o + d]) * K[o + d], sh += h[d] * h[d];
            for (int d = 0; d < H; ++d) z += K[o + d] * (1 + bfv(nk[s * H + d])) * h[d] * (1 + bfv(nq[s * H + d]));
            z *= 1 / std::sqrt(sk / H + 1e-6) / std::sqrt(sh / H + 1e-6) / std::sqrt(double(H));
            const double gate = sig(z == 0 ? 0 : std::copysign(std::sqrt(std::max(std::fabs(z), 1e-6)), z));
            for (int d = 0; d < H; ++d) G[d] = gate * V[size_t(t) * H + d], sg += G[d] * G[d];
            for (int d = 0; d < H; ++d) Nn[o + d] = G[d] / std::sqrt(sg / H + 1e-6) * (1 + bfv(nc[s * H + d]));
            for (int d = 0; d < H; ++d) {
                double a = 0;
                for (int k = 0; k < 4; ++k)
                    if (t - 3 * (3 - k) >= 0) a += bfv(cv[size_t(s * H + d) * 4 + k]) * Nn[size_t(t - 3 * (3 - k)) * W + s * H + d];
                want[o + d] = h[d] + G[d] + silu(a);
            }
        }
    near("the mix of 24 tokens", err(all.data(), want.data(), want.size()), 1e-5);
    std::vector<float> one;
    for (int t = 0; t < N; ++t) {
        const auto r = run(t, 1);
        one.insert(one.end(), r.begin(), r.end());
    }
    expect(same(one, all), "one token at a time: the bits of the window");
    {   // a prompt chunk of 300 tokens against windows of 24, with the engine's prompt ring
        constexpr int C = 300;
        const auto R1 = randf(size_t(C) * W, 2.f), y1 = randf(size_t(C) * H, 1.f), w1 = randf(C * 4, 0.5f), K1 = randf(size_t(C) * W, 1.f), V1 = randf(size_t(C) * H, 1.f);
        std::vector<Row> r1(C);
        for (int t = 0; t < C; ++t) r1[t].pos = t, r1[t].slot = 1;
        Mix c = x;
        c.ring = m.make<float>(size_t(2) * kRing * W);
        const Row* dr = m.up(r1);
        const float *cy = m.up(y1), *cw = m.up(w1), *cK = m.up(K1), *cV = m.up(V1);
        auto go = [&](int first, int n) {
            put(nr, &n, 1);
            c.rows = dr + first, c.y = cy + size_t(first) * H, c.w_in = cw + first * 4, c.K = cK + size_t(first) * W, c.V = cV + size_t(first) * H;
            CK(mix_rows(c, n, g_st));
        };
        float* Rw = m.up(R1);
        for (int f = 0; f < C; f += 24) c.R = Rw + size_t(f) * W, go(f, std::min(24, C - f));
        const auto win = get(Rw, size_t(C) * W), ring = get(c.ring, size_t(2) * kRing * W);
        for (const int pr : {0, 100, 309}) {
            CK(cudaMemset(c.ring, 0, size_t(2) * kRing * W * 4));
            c.R = m.up(R1), c.pring = pr ? m.make<float>(size_t(pr) * W) : nullptr, c.pring_rows = pr;
            go(0, C);
            expect(same(get(c.R, size_t(C) * W), win) && same(get(c.ring, size_t(2) * kRing * W), ring), fmt("a prompt chunk of 300 tokens, prompt ring of %.0f rows: the bits of windows", pr));
        }
    }
}

// ------------------------------------------------------------------------------------------------------- output head
void test_head() {
    using namespace kern;
    constexpr int V = kHeadVocab, N = 3, k = 20;
    std::printf("head: %d x %d\n", V, H);
    Mem m;
    const auto w = randb(size_t(V) * H, 0.02f);
    const auto h = randf(size_t(N) * H, 2.f);
    HeadOut o{};
    o.logits = m.make<float>(size_t(N) * V), o.argmax = m.make<int>(N), o.max_logit = m.make<float>(N), o.lse = m.make<float>(N);
    o.top_id = m.make<int>(N * k), o.top_logit = m.make<float>(N * k), o.top_logprob = m.make<float>(N * k);
    const void* dw = m.up(w);
    CK(head(dw, XFmt::f32, m.up(h), H, N, nullptr, k, o, m.make<uint8_t>(head_scratch_bytes()), g_st));
    const auto z = get(o.logits, size_t(N) * V), lse = get(o.lse, N);
    const auto top = get(o.top_id, N * k), arg = get(o.argmax, N);
    std::vector<double> want(V), hb(H);
    for (int d = 0; d < H; ++d) hb[d] = rb(h[size_t(2) * H + d]);
    for (int v = 0; v < V; ++v)
        for (int d = 0; d < H; ++d) want[v] += bfv(w[size_t(v) * H + d]) * hb[d];
    near("logits", err(&z[size_t(2) * V], want.data(), V), 1e-5);
    std::vector<int> id(V);
    std::iota(id.begin(), id.end(), 0);
    const float* z2 = &z[size_t(2) * V];
    std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return z2[a] != z2[b] ? z2[a] > z2[b] : a < b; });
    double sum = 0;
    for (int v = 0; v < V; ++v) sum += std::exp(double(z2[v]) - z2[id[0]]);
    expect(arg[2] == id[0] && std::equal(id.begin(), id.begin() + k, top.begin() + 2 * k), "the 20 largest, in order");
    expect(std::fabs(lse[2] - (z2[id[0]] + std::log(sum))) < 1e-3, "log-sum-exp");

    // The drafts' head: an NVFP4 copy finds the best ids, the BF16 rows decide among them
    constexpr int kB = engine::kMtpBest, R = 8;
    const auto x = randf(size_t(R) * H, 2.f);
    const float* dx = m.up(x);
    const int32_t* live = m.up(std::vector<int32_t>{R});
    HeadOut a{}, b{};
    for (HeadOut* p : {&a, &b}) {
        p->logits = m.make<float>(size_t(R) * V), p->argmax = m.make<int>(R), p->max_logit = m.make<float>(R), p->lse = m.make<float>(R);
        p->top_id = m.make<int>(R * k), p->top_logit = m.make<float>(R * k), p->top_logprob = m.make<float>(R * k);
    }
    void* scr = m.make<uint8_t>(head_scratch_bytes());
    ProdMatrix w4;
    CK(nvfp4_copy(static_cast<const uint16_t*>(dw), V, H, m.make<uint8_t>(nvfp4_bytes(V, H)), g_st, &w4));
    auto exact = [&](int n) { CK(head(dw, XFmt::f32, dx, H, n, live, 0, a, scr, g_st)); };
    auto small = [&](int n) {
        CK(prod(w4, XFmt::f32, dx, H, b.logits, V, n, live, g_st));
        CK(head_select(n, live, kB, b, scr, g_st));
        CK(engine::mtp_rescore(static_cast<const uint16_t*>(dw), dx, b.top_id, live, b.argmax, n, g_st));
    };
    exact(R), small(R);
    const auto za = get(a.logits, size_t(R) * V), zb = get(b.logits, size_t(R) * V);
    double d2 = 0, s2 = 0;
    for (size_t i = 0; i < za.size(); ++i) d2 += double(za[i] - zb[i]) * (za[i] - zb[i]), s2 += double(za[i]) * za[i];
    std::printf("  the copy's logits are off by %.1f %% of their size\n", 100 * std::sqrt(d2 / s2));
    expect(d2 < 0.0225 * s2, "the NVFP4 copy of lm_head gives its logits within 15 %");
    expect(get(a.argmax, R) == get(b.argmax, R), "and with its 16 best scored exactly the same best id");
    std::printf("TIME  a draft's head, 1 row: lm_head %.0f us, its NVFP4 copy %.0f us\n", time_us([&] { exact(1); }), time_us([&] { small(1); }));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    CK(cudaStreamCreate(&g_st));
    bool any = false;
    auto is = [&](const char* n) { const bool y = what == "all" || what == n; any |= y; return y; };
    if (is("hc")) test_hc();
    if (is("formats")) test_formats();
    if (is("shapes")) test_shapes();
    if (is("gdn")) test_gdn();
    if (is("qsa")) test_qsa();
    if (is("mtp")) test_mtp();
    if (is("ple")) test_ple();
    if (is("moe")) test_moe();
    if (is("prod")) test_prod();
    if (is("head")) test_head();
    if (is("dflash")) { const int f = dflash_test(g_st); expect(f == 0, "DFlash 2 at Flash-Next's shape"); }
    if (is("heads")) time_heads();
    if (!any) return std::printf("usage: flash_tests [hc|moe|prod|formats|shapes|gdn|qsa|mtp|ple|head|dflash|heads|all]\n"), 2;
    std::printf("flash_tests: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0;
}
