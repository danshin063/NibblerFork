// dflash_test.cu - flash_tests dflash: the DFlash 2 drafter at Qwen3.8-Flash-Next's shape (src/kern/draft) against its formulas
// (z-lab/dflash model.py, DFlash2DraftModel) in f32 on the CPU: the commit of context rows and the block of 8 rows. Weights: the file
// NIBBLER_DFLASH2_FILE (incoai/Qwen3.8-Flash-Next-DFlash2 model.safetensors), else random ones. Three forms: BF16 with f32 attention, BF16
// with tensor-core attention, and the NVFP4 form the engine runs. Then the time of a round's drafts.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "src/kern/draft/draft.h"

using namespace fp4::kern;

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));     \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

namespace {
using Vec = std::vector<float>;
using Raw = std::vector<uint16_t>;
constexpr int N = kDraftHidden, B = kDraftBlock, L = kDraftLayers, HD = kDraftHeadDim, NH = kDraftHeads, KV = kDraftKvHeads, FF = kDraftFF;
constexpr int QW = NH * HD, VW = KV * HD, G = N / 16, TW = kDraftTapWidth, V = kHeadVocab;

float bfv(uint16_t u) {
    const uint32_t b = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
uint16_t bf(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
void parallel(int n, const std::function<void(int)>& f) {
    const int T = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 32);
    std::vector<std::thread> t;
    for (int k = 0; k < T; ++k)
        t.emplace_back([&, k] { for (int i = k; i < n; i += T) f(i); });
    for (auto& x : t) x.join();
}

struct Weights {   // by the names in the file
    std::map<std::string, Raw> t;
    bool real = false;
    std::mt19937_64 rng{20261223};
    std::string header;
    FILE* f = nullptr;
    void open() {
        const char* e = std::getenv("NIBBLER_DFLASH2_FILE");
        if (!e || !*e || !(f = std::fopen(e, "rb"))) return;
        uint64_t n = 0;
        if (std::fread(&n, 8, 1, f) != 1 || n > (1u << 20)) { std::printf("FAIL %s is no safetensors file\n", e); std::exit(1); }
        header.resize(n);
        if (std::fread(header.data(), 1, n, f) != n) std::exit(1);
        real = true;
    }
    const Raw& get(const std::string& name, size_t count, float mean, float sd) {
        Raw& r = t[name];
        r.resize(count);
        if (real) {
            const size_t at = header.find("\"" + name + "\""), o = at == std::string::npos ? at : header.find("\"data_offsets\":[", at);
            unsigned long long a = 0, b = 0;
            if (o == std::string::npos || std::sscanf(header.c_str() + o + 16, "%llu,%llu", &a, &b) != 2 || b - a != count * 2 ||
                fseeko(f, static_cast<off_t>(8 + header.size() + a), SEEK_SET) || std::fread(r.data(), 2, count, f) != count) {
                std::printf("FAIL tensor %s: not in the file, or of another size\n", name.c_str());
                std::exit(1);
            }
        } else {
            std::normal_distribution<float> d(mean, sd);
            Raw table(65536);
            for (uint16_t& x : table) x = bf(d(rng));
            uint64_t v = 0;
            for (size_t i = 0; i < count; ++i) v = i & 3 ? v >> 16 : rng(), r[i] = table[v & 65535];
        }
        return r;
    }
    ~Weights() { if (f) std::fclose(f); }
};

Vec wide(const Raw& r) {
    Vec v(r.size());
    for (size_t i = 0; i < r.size(); ++i) v[i] = bfv(r[i]);
    return v;
}
// y [rows][M] = x [rows][K] W^T
Vec mul(const Vec& w, int M, int K, const Vec& x) {
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(K));
    Vec y(static_cast<size_t>(rows) * M);
    parallel(M, [&](int m) {
        const float* wr = w.data() + static_cast<size_t>(m) * K;
        for (int r = 0; r < rows; ++r) {
            const float* xr = x.data() + static_cast<size_t>(r) * K;
            float s[16] = {};
            for (int k = 0; k < K; k += 16)
                for (int j = 0; j < 16; ++j) s[j] += wr[k + j] * xr[k + j];
            y[static_cast<size_t>(r) * M + m] = std::accumulate(s, s + 16, 0.f);
        }
    });
    return y;
}
void norm(float* x, int n, const float* w) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const double inv = 1 / std::sqrt(ss / n + 1e-6);
    for (int i = 0; i < n; ++i) x[i] = static_cast<float>(x[i] * inv * w[i]);
}
void norm_rows(Vec& x, int n, const Vec& w) {
    for (size_t r = 0; r * n < x.size(); ++r) norm(x.data() + r * n, n, w.data());
}
void rope(float* x, int pos) {
    for (int d = 0; d < HD / 2; ++d) {
        const double a = pos * std::pow(kDraftRopeTheta, -2.0 * d / HD), c = std::cos(a), s = std::sin(a), u = x[d], v = x[d + HD / 2];
        x[d] = static_cast<float>(u * c - v * s), x[d + HD / 2] = static_cast<float>(v * c + u * s);
    }
}

struct Layer {
    Vec in, abase, aproj, q, k, v, o, qn, kn, post, mbase, mproj, gate, up, down;
    Vec ck, cv;   // the context's keys (normed, rotated) and values
};
// One side of the convolution: rows x [8][N], deltas d [8][4 G]
Vec conv(const Vec& x, const Vec& d, const Vec& base, int side) {
    Vec y(x.size());
    for (int i = 0; i < B; ++i)
        for (int c = 0; c < N; ++c)
            for (int tap = 0; tap < std::min(2, i + 1); ++tap)
                y[size_t(i) * N + c] += (base[(size_t(side) * 2 + tap) * N + c] + d[size_t(i) * 4 * G + (side * 2 + tap) * G + c / 16]) * x[size_t(i - tap) * N + c];
    return y;
}
double err(const float* got, const float* want, size_t n) {
    double d = 0, r = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        d += (double(got[i]) - want[i]) * (double(got[i]) - want[i]), r += double(want[i]) * want[i];
    }
    return std::sqrt(d / std::max(r, 1e-30));
}
int code(float x) { const float a = std::fabs(x); return (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f); }
// The matrices as draft_compress stores them, back in f32: scale2 = amax / (6 448) for those stacked together, an E4M3 scale per 16
// values (the nearest to amax_16 / 6 / scale2 or its neighbour with the smaller squared error), E2M1 codes.
// Operation for operation as the card does it (screen_scale, e2m1_code): with ties of another kind 0.1 % of the values differ, and h by 9e-2.
void nvfp4(const std::vector<Vec*>& ms) {
    float am = 0;
    for (const Vec* m : ms) for (float v : *m) am = std::max(am, std::fabs(v));
    const float s2 = am / (6.f * 448.f);
    float tab[127];
    for (int b = 0; b < 127; ++b) tab[b] = b >> 3 ? std::ldexp(1.f + static_cast<float>(b & 7) / 8.f, (b >> 3) - 7) : std::ldexp(static_cast<float>(b & 7) / 8.f, -6);
    static constexpr float lv[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (Vec* m : ms)
        parallel(static_cast<int>(m->size() / 16), [&](int g) {
            float *w = m->data() + size_t(g) * 16, a = 0;
            for (int i = 0; i < 16; ++i) a = std::max(a, std::fabs(w[i]));
            const float want = a / 6.f / s2;
            int b0 = std::min(static_cast<int>(std::lower_bound(tab, tab + 127, want) - tab), 126);
            if (b0) { const float d = want - tab[b0 - 1], u = tab[b0] - want; if (d < u || (d == u && !((b0 - 1) & 1))) --b0; }
            int best = b0; float be = INFINITY;
            for (int b = std::max(b0 - 1, 1); b0 && b <= std::min(b0 + 1, 126); ++b) {
                const float sv = tab[b] * s2; float e = 0;
                for (int i = 0; i < 16; ++i) { const float q = std::copysign(lv[code(w[i] / sv)], w[i]) * sv, d = w[i] - q; e = std::fma(d, d, e); }
                if (e < be) be = e, best = b;
            }
            const float sv = tab[best] * s2;
            for (int i = 0; i < 16; ++i) w[i] = b0 ? std::copysign(lv[code(w[i] / sv)] * sv, w[i]) : 0.f;
        });
}
int g_fails = 0;
void check(bool ok, const std::string& what) {
    g_fails += !ok;
    std::printf("CHECK %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    std::fflush(stdout);
}
}  // namespace

int dflash_test(cudaStream_t st) {
    Weights W;
    W.open();
    std::printf("== DFlash 2 at Flash-Next's shape, %s weights\n", W.real ? "the drafter's own" : "random");
    std::vector<void*> mem;
    auto dev = [&](size_t bytes) { void* p; CK(cudaMalloc(&p, bytes)); CK(cudaMemset(p, 0, bytes)); mem.push_back(p); return p; };
    auto up = [&](const Raw& r) {
        void* p = dev(r.size() * 2);
        CK(cudaMemcpy(p, r.data(), r.size() * 2, cudaMemcpyHostToDevice));
        return static_cast<const uint16_t*>(p);
    };
    // ---- weights, on the card and as f32 here
    DraftWeights dw{};
    std::vector<Layer> ref(L);
    auto load = [&](const std::string& name, size_t n, float mean, float sd, const uint16_t*& d, Vec& h) {
        const Raw& r = W.get(name, n, mean, sd);
        d = up(r), h = wide(r);
    };
    auto sd = [](int K) { return 1.f / std::sqrt(static_cast<float>(K)); };
    Vec fc, hn, fn, hp;
    load("fc.weight", size_t(N) * TW, 0, sd(TW), dw.fc, fc);
    load("hidden_norm.weight", N, 1, .1f, dw.hidden_norm, hn);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        DraftLayerWeights& y = dw.layer[l];
        Layer& r = ref[size_t(l)];
        load(p + "input_layernorm.weight", N, 1, .1f, y.input_norm, r.in);
        load(p + "attention_conv.base_kernel", 4 * N, .5f, .2f, y.attn_conv_base, r.abase);
        load(p + "attention_conv.kernel_projection.weight", size_t(4) * G * N, 0, .2f * sd(N), y.attn_conv_proj, r.aproj);
        load(p + "self_attn.q_proj.weight", size_t(QW) * N, 0, sd(N), y.q_proj, r.q);
        load(p + "self_attn.k_proj.weight", size_t(VW) * N, 0, sd(N), y.k_proj, r.k);
        load(p + "self_attn.v_proj.weight", size_t(VW) * N, 0, sd(N), y.v_proj, r.v);
        load(p + "self_attn.q_norm.weight", HD, 1.5f, .2f, y.q_norm, r.qn);
        load(p + "self_attn.k_norm.weight", HD, 1.5f, .2f, y.k_norm, r.kn);
        load(p + "self_attn.o_proj.weight", size_t(N) * QW, 0, sd(QW), y.o_proj, r.o);
        load(p + "post_attention_layernorm.weight", N, 1, .1f, y.post_norm, r.post);
        load(p + "mlp_conv.base_kernel", 4 * N, .5f, .2f, y.mlp_conv_base, r.mbase);
        load(p + "mlp_conv.kernel_projection.weight", size_t(4) * G * N, 0, .2f * sd(N), y.mlp_conv_proj, r.mproj);
        load(p + "mlp.gate_proj.weight", size_t(FF) * N, 0, sd(N), y.gate_proj, r.gate);
        load(p + "mlp.up_proj.weight", size_t(FF) * N, 0, sd(N), y.up_proj, r.up);
        load(p + "mlp.down_proj.weight", size_t(N) * FF, 0, sd(FF), y.down_proj, r.down);
    }
    load("norm.weight", N, 1, .1f, dw.norm, fn);
    load("candidate_selector.hidden_projection.weight", size_t(kDraftRank) * N, 0, sd(N), dw.hidden_proj, hp);
    dw.pred_codebook = up(W.get("candidate_selector.predecessor_codebook", size_t(V) * kDraftRank, 0, .1f));
    dw.succ_codebook = up(W.get("candidate_selector.successor_codebook", size_t(V) * kDraftRank, 0, .1f));
    W.real = false;   // the target's tables are not in the drafter's file: random ones
    const Raw& head = W.get("lm_head", size_t(V) * N, 0, .02f);
    const Raw& emb = W.get("embed", size_t(V) * N, 0, .02f);
    dw.lm_head = up(head), dw.embed = up(emb);

    // ---- a context that crosses the ring's end (cell 0 is position 4,128) and starts at lo; slot 1 has a shorter one
    constexpr int lo = 4040, C = 200, C1 = 77, anchor = 1234;
    static_assert(lo < 2 * kDraftRingCells && lo + C > 2 * kDraftRingCells);
    std::normal_distribution<float> nd(0.f, 3.f);
    Vec taps(size_t(C) * TW);
    for (float& x : taps) x = nd(W.rng);

    // ---- the reference
    auto keys = [&](const Layer& r, const Vec& x, int pos0) {
        Vec k = mul(r.k, VW, N, x);
        parallel(static_cast<int>(k.size() / HD), [&](int i) { norm(&k[size_t(i) * HD], HD, r.kn.data()), rope(&k[size_t(i) * HD], pos0 + i / KV); });
        return k;
    };
    auto context = [&] {
        Vec c = mul(fc, N, TW, taps);
        norm_rows(c, N, hn);
        for (Layer& r : ref) r.ck = keys(r, c, lo), r.cv = mul(r.v, VW, N, c);
    };
    context();
    auto block = [&](int ctx) {
        const int pos = lo + ctx;
        Vec x(size_t(B) * N);
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < N; ++j) x[size_t(i) * N + j] = bfv(emb[size_t(i ? kDraftMask : anchor) * N + j]);
        for (const Layer& r : ref) {
            Vec a = x;
            norm_rows(a, N, r.in);
            const Vec d = mul(r.aproj, 4 * G, N, a);
            a = conv(a, d, r.abase, 0);
            Vec q = mul(r.q, QW, N, a), k = keys(r, a, pos), v = mul(r.v, VW, N, a), att(size_t(B) * QW);
            parallel(B * NH, [&](int e) {
                const int i = e / NH, h = e % NH, g = h / (NH / KV);
                float* qr = &q[size_t(e) * HD];
                norm(qr, HD, r.qn.data()), rope(qr, pos + i);
                const int n = ctx + (kDraftCausal ? i + 1 : B);
                std::vector<double> s(static_cast<size_t>(n));
                auto cell = [&](const Vec& ctxv, const Vec& own, int j) { return (j < ctx ? &ctxv[size_t(j) * VW] : &own[size_t(j - ctx) * VW]) + g * HD; };
                double top = -1e300, sum = 0;
                for (int j = 0; j < n; ++j) {
                    const float* kr = cell(r.ck, k, j);
                    double p = 0;
                    for (int t = 0; t < HD; ++t) p += double(qr[t]) * kr[t];
                    s[size_t(j)] = p / std::sqrt(double(HD)), top = std::max(top, s[size_t(j)]);
                }
                std::vector<double> o(HD);
                for (int j = 0; j < n; ++j) {
                    const double w = std::exp(s[size_t(j)] - top);
                    const float* vr = cell(r.cv, v, j);
                    sum += w;
                    for (int t = 0; t < HD; ++t) o[size_t(t)] += w * vr[t];
                }
                for (int t = 0; t < HD; ++t) att[size_t(e) * HD + t] = static_cast<float>(o[size_t(t)] / sum);
            });
            Vec y = conv(mul(r.o, N, QW, att), d, r.abase, 1);
            for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
            Vec m = x;
            norm_rows(m, N, r.post);
            const Vec dm = mul(r.mproj, 4 * G, N, m);
            m = conv(m, dm, r.mbase, 0);
            Vec gt = mul(r.gate, FF, N, m);
            const Vec u = mul(r.up, FF, N, m);
            for (size_t i = 0; i < gt.size(); ++i) gt[i] = gt[i] / (1 + std::exp(-gt[i])) * u[i];
            y = conv(mul(r.down, N, FF, gt), dm, r.mbase, 1);
            for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        }
        norm_rows(x, N, fn);
        return x;
    };
    Vec h0 = block(C), h1 = block(C1);

    // ---- the card
    constexpr int S = 4;
    DraftModel m = draft_model(dw);
    m.scratch_slots = S;
    void* scratch = dev(draft_scratch_bytes(S));
    DraftRings rings{};
    rings.kv = static_cast<uint16_t*>(dev(kDraftRingKvBytes * S)), rings.tag = static_cast<int*>(dev(kDraftRingTagBytes * S)), rings.count = S;
    std::vector<uint16_t> taps16(taps.size());
    for (size_t i = 0; i < taps.size(); ++i) { const __half h = __float2half_rn(taps[i]); std::memcpy(&taps16[i], &h, 2); }
    float* dtaps = static_cast<float*>(dev(taps.size() * 4));
    uint16_t* dtaps16 = static_cast<uint16_t*>(dev(taps.size() * 2));
    CK(cudaMemcpy(dtaps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtaps16, taps16.data(), taps16.size() * 2, cudaMemcpyHostToDevice));
    DraftCommitRow* drow = static_cast<DraftCommitRow*>(dev(sizeof(DraftCommitRow) * C * S));
    std::vector<DraftCommitRow> rows;
    for (int s = 0; s < S; ++s)
        for (int i = 0; i < C; ++i) rows.push_back({s, lo + i});
    CK(cudaMemcpy(drow, rows.data(), rows.size() * sizeof(DraftCommitRow), cudaMemcpyHostToDevice));
    const std::vector<DraftSlot> slots = {{0, anchor, lo + C, lo}, {1, anchor, lo + C1, lo}, {2, anchor, lo + C, lo}, {3, anchor, lo + C1, lo}};
    DraftSlot* dslot = static_cast<DraftSlot*>(dev(sizeof(DraftSlot) * S));
    CK(cudaMemcpy(dslot, slots.data(), sizeof(DraftSlot) * S, cudaMemcpyHostToDevice));
    int* drafts = static_cast<int*>(dev(4 * kDraftDrafts * S));
    float* share = static_cast<float*>(dev(4 * kDraftDrafts * S));
    DraftOut out;
    out.drafts = drafts, out.q = share;
    auto commit = [&] {
        CK(draft_rings_clear(rings, -1, st));
        for (int s = 0; s < S; ++s)
            for (int i = 0; i < (s & 1 ? C1 : C); i += kDraftMaxCommit) {
                const int n = std::min(kDraftMaxCommit, (s & 1 ? C1 : C) - i);
                if (m.nvfp4) CK(draft_commit(m, rings, dtaps16 + size_t(i) * TW, TW, drow + s * C + i, n, nullptr, nullptr, scratch, st));
                else CK(draft_commit(m, rings, dtaps + size_t(i) * TW, TW, drow + s * C + i, n, nullptr, nullptr, scratch, st));
            }
    };
    auto run = [&](int n) {
        CK(draft_block(m, rings, dslot, n, nullptr, scratch, st));
        CK(cudaStreamSynchronize(st));
        Vec h(size_t(n) * B * N);
        CK(cudaMemcpy(h.data(), draft_debug(scratch, S).h, h.size() * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    auto form = [&](const char* name, double limit) {
        commit();
        const Vec one = run(1), four = run(S);
        const size_t sz = size_t(B) * N;
        const double e0 = err(one.data(), h0.data(), sz), e1 = err(four.data() + sz, h1.data(), sz);
        char t[200];
        std::snprintf(t, sizeof t, "%s: h of 8 rows against the formulas, context %d: %.2e, %d: %.2e (limit %.0e)", name, C, e0, C1, e1, limit);
        check(e0 <= limit && e1 <= limit, t);
        check(!std::memcmp(one.data(), four.data(), sz * 4) && !std::memcmp(one.data(), four.data() + 2 * sz, sz * 4), std::string(name) + ": a slot alone and among 4: the same bits");
        return one;
    };
    // Random taps are nothing the drafter was trained on, and its answer to them turns on small things: with the drafter's weights the
    // rounding of the products' inputs to BF16 alone gives 2.1e-2 and 3.8e-2 (to f16: 0.9e-2 and 1.9e-2), computed on a CPU.
    form("BF16, f32 attention", 6e-2);
    {   // the candidates of the exact head
        CK(draft_round(m, rings, dslot, 1, nullptr, out, scratch, st));
        CK(cudaStreamSynchronize(st));
        std::vector<int> cand(kDraftDrafts * kDraftCand);
        CK(cudaMemcpy(cand.data(), draft_debug(scratch, S).cand, cand.size() * 4, cudaMemcpyDeviceToHost));
        const Vec lm = wide(head), h7(h0.begin() + N, h0.end()), z = mul(lm, V, N, h7);
        int hit = 0;
        for (int e = 0; e < kDraftDrafts; ++e) {
            std::vector<int> id(V);
            std::iota(id.begin(), id.end(), 0);
            const float* r = &z[size_t(e) * V];
            std::partial_sort(id.begin(), id.begin() + kDraftCand, id.end(), [&](int a, int b) { return r[a] > r[b]; });
            for (int k = 0; k < kDraftCand; ++k) hit += std::count(cand.begin() + e * kDraftCand, cand.begin() + (e + 1) * kDraftCand, id[size_t(k)]) > 0;
        }
        check(hit >= kDraftDrafts * kDraftCand * 9 / 10, "candidates: " + std::to_string(hit) + " of " + std::to_string(kDraftDrafts * kDraftCand) + " of the reference's best 16 per row");
    }
    m.tc_attn = true;
    form("BF16, tensor-core attention", 6e-2);
    void* screen = dev(draft_screen_bytes(131072));
    CK(draft_screen_build(m, screen, st, 131072, nullptr, 0));
    CK(draft_compress(m, scratch, st));
    CK(cudaStreamSynchronize(st));
    {   // against the formulas on the same rounded weights
        const Vec b0 = h0, b1 = h1;
        nvfp4({&fc});
        for (Layer& r : ref) nvfp4({&r.aproj}), nvfp4({&r.q, &r.k, &r.v}), nvfp4({&r.o}), nvfp4({&r.mproj}), nvfp4({&r.gate, &r.up}), nvfp4({&r.down});
        context();
        h0 = block(C), h1 = block(C1);
        std::printf("the formulas on NVFP4 weights against those on BF16 weights, for these random taps: %.2e, %.2e\n", err(h0.data(), b0.data(), h0.size()), err(h1.data(), b1.data(), h1.size()));
    }
    form("NVFP4, as the engine runs it", 6e-2);
    for (const int n : {1, 2, 4}) {
        std::vector<double> ms[3];
        for (int k = 0; k < 40; ++k) {
            auto timed = [&](int what, auto&& f) {
                CK(cudaStreamSynchronize(st));
                const auto t0 = std::chrono::steady_clock::now();
                f();
                CK(cudaStreamSynchronize(st));
                if (k >= 8) ms[what].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            };
            timed(0, [&] { CK(draft_commit(m, rings, dtaps16, TW, drow, 8 * n, nullptr, nullptr, scratch, st)); });
            timed(1, [&] { CK(draft_block(m, rings, dslot, n, nullptr, scratch, st)); });
            timed(2, [&] { CK(draft_round(m, rings, dslot, n, nullptr, out, scratch, st)); });
        }
        for (auto& v : ms) std::sort(v.begin(), v.end());
        std::printf("TIME  %d slot%s: commit of %d rows %.3f ms, the block %.3f ms, with candidates and walk %.3f ms\n", n, n > 1 ? "s" : "", 8 * n,
                    ms[0][ms[0].size() / 2], ms[1][ms[1].size() / 2], ms[2][ms[2].size() / 2]);
    }
    std::vector<int> d(kDraftDrafts * S);
    CK(cudaMemcpy(d.data(), drafts, d.size() * 4, cudaMemcpyDeviceToHost));
    check(std::all_of(d.begin(), d.end(), [](int t) { return t >= 0 && t < V; }), "every draft is a token id");
    CK(cudaStreamSynchronize(st));
    for (void* p : mem) cudaFree(p);
    return g_fails;
}
