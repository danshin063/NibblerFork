// mtp.cpp - see mtp.h.
#include "src/load/mtp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <thread>

#include "src/load/fragment.h"
#include "src/model/dims.h"
#ifdef __linux__
#include "src/sys/linux.h"
#endif

namespace fp4::load {
namespace {

constexpr int kBlock = 128;   // FP8: one factor per 128 x 128 values
constexpr const char* kProj[3] = {"gate_proj", "up_proj", "down_proj"};

std::string expert_name(int e, int proj, const char* what) { return std::format("mtp.layers.0.mlp.experts.{}.{}.{}", e, kProj[proj], what); }

const std::array<float, 256>& e4m3_table() {
    static const std::array<float, 256> t = [] {
        std::array<float, 256> v{};
        for (int b = 0; b < 256; ++b) {
            const int e = (b >> 3) & 15, m = b & 7;
            const float a = e ? std::ldexp(1.f + static_cast<float>(m) / 8.f, e - 7) : std::ldexp(static_cast<float>(m), -9);
            v[static_cast<size_t>(b)] = (b & 0x7F) == 0x7F ? 0.f : b & 0x80 ? -a : a;   // no NaN among weights
        }
        return v;
    }();
    return t;
}

float bf16(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// The largest E4M3 byte (0 .. 0x7E) whose value is <= x.
int e4m3_floor(float x) {
    const auto& t = e4m3_table();
    return static_cast<int>(std::upper_bound(t.begin(), t.begin() + 0x7F, x) - t.begin()) - 1;
}

struct Header {
    char magic[8];
    uint32_t experts, inner, hidden, pad;
    uint64_t block_bytes, source;      // `source`: a sum of the experts' places in the checkpoint
    uint64_t sum;                      // of the blocks, a file cut short or damaged does not pass
};
constexpr char kMagic[8] = {'N', 'B', 'L', 'M', 'T', 'P', '0', '1'};

void leave_core() {   // a helper of the launch thread, which is pinned to one core
#ifdef __linux__
    sys::run_anywhere();
#endif
}
uint64_t mix(uint64_t h, uint64_t x) { return (h ^ x) * 0x9E3779B97F4A7C15ull ^ (h >> 29); }
uint64_t block_sum(const uint8_t* p, size_t n, uint64_t salt) {   // n % 8 == 0
    uint64_t h = salt + 1;
    for (size_t i = 0; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = mix(h, v);
    }
    return h;
}

struct Sizes {
    int I, H;
    size_t gu_codes, gu_scales, dn_codes, dn_scales, block;
    Sizes(int inner, int hidden) : I(inner), H(hidden) {
        gu_codes = static_cast<size_t>(I) * static_cast<size_t>(H), gu_scales = 2 * frag_scale_bytes(static_cast<uint64_t>(I), static_cast<uint32_t>(H));
        dn_codes = static_cast<size_t>(I) * static_cast<size_t>(H) / 2, dn_scales = frag_scale_bytes(static_cast<uint64_t>(H), static_cast<uint32_t>(I));
        block = gu_codes + gu_scales + dn_codes + dn_scales;
    }
};

// codes and scales as stored -> fragment order; the row of the target for each stored row
template <class Row>
void place(const uint8_t* codes, const uint8_t* scales, int M, int K, uint8_t* fc, uint8_t* fs, Row row) {
    for (int r = 0; r < M; ++r) {
        const uint32_t to = static_cast<uint32_t>(row(r));
        const uint8_t* c = codes + static_cast<size_t>(r) * static_cast<size_t>(K) / 2;
        for (int cb = 0; cb < K / 2; cb += 4) std::memcpy(fc + frag_code_word(to, static_cast<uint32_t>(cb), static_cast<uint32_t>(K)), c + cb, 4);
        const uint8_t* s = scales + static_cast<size_t>(r) * static_cast<size_t>(K) / 16;
        for (int b = 0; b < K / 16; ++b) fs[frag_scale_byte(to, static_cast<uint32_t>(b), static_cast<uint32_t>(K))] = s[b];
    }
}

// One thread's files and buffers.
struct Worker {
    const model::TensorIndex& idx;
    Sizes z;
    std::map<uint32_t, std::ifstream> files;
    std::vector<uint8_t> raw, codes, scales;
    std::vector<uint16_t> factor;
    std::vector<float> x[3];

    Worker(const model::TensorIndex& i, Sizes s) : idx(i), z(s) {}

    bool read(const model::TensorInfo& t, void* to) {
        std::ifstream& f = files[t.file];
        if (!f.is_open()) f.open(idx.files()[t.file], std::ios::binary);
        f.seekg(static_cast<std::streamoff>(t.offset));
        f.read(static_cast<char*>(to), static_cast<std::streamsize>(t.bytes));
        if (f) return true;
        f.clear();
        return false;
    }

    bool matrix(int e, int proj, float* amax) {
        const model::TensorInfo *w = idx.find(expert_name(e, proj, "weight")), *s = idx.find(expert_name(e, proj, "weight_scale_inv"));
        const int M = proj == 2 ? z.H : z.I, K = proj == 2 ? z.I : z.H, kb = K / kBlock;
        raw.resize(w->bytes), factor.resize(s->bytes / 2), x[proj].resize(w->bytes);
        if (!read(*w, raw.data()) || !read(*s, factor.data())) return false;
        const auto& t = e4m3_table();
        float m = 0;
        for (int r = 0; r < M; ++r)
            for (int b = 0; b < kb; ++b) {
                const float f = bf16(factor[static_cast<size_t>(r / kBlock * kb + b)]);
                const size_t o = static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(b) * kBlock;
                for (size_t k = 0; k < kBlock; ++k) {
                    const float v = t[raw[o + k]] * f;
                    x[proj][o + k] = v;
                    m = std::max(m, std::fabs(v));
                }
            }
        *amax = m;
        return std::isfinite(m);
    }

    bool expert(int e, uint8_t* block, float* gu2, float* dn2) {
        float a[3];
        for (int p = 0; p < 3; ++p)
            if (!matrix(e, p, &a[p])) return false;
        *gu2 = nvfp4_scale2(std::max(a[0], a[1])), *dn2 = nvfp4_scale2(a[2]);
        const size_t n = static_cast<size_t>(z.I) * static_cast<size_t>(z.H);
        codes.resize(n / 2), scales.resize(n / 16);
        std::memset(block, 0, z.block);
        for (int p = 0; p < 2; ++p) {   // gate row 8 i + j = fused row 16 i + j, up 8 behind it (moe_interleave_gate_up)
            nvfp4_quantize(x[p].data(), z.I, z.H, *gu2, codes.data(), scales.data());
            place(codes.data(), scales.data(), z.I, z.H, block, block + z.gu_codes, [p](int r) { return (r & ~7) * 2 + (r & 7) + 8 * p; });
        }
        nvfp4_quantize(x[2].data(), z.H, z.I, *dn2, codes.data(), scales.data());
        place(codes.data(), scales.data(), z.H, z.I, block + z.gu_codes + z.gu_scales, block + z.gu_codes + z.gu_scales + z.dn_codes, [](int r) { return r; });
        return true;
    }
};

struct File {
    std::FILE* f = nullptr;
    explicit File(std::FILE* g) : f(g) {}
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() {
        if (f) std::fclose(f);
    }
};

}  // namespace

float e4m3_value(uint8_t b) { return e4m3_table()[b]; }
float nvfp4_scale2(float amax) { return amax > 0.f ? amax / (6.f * 448.f) : 1.f; }

void nvfp4_quantize(const float* x, int M, int K, float scale2, uint8_t* codes, uint8_t* scales) {
    constexpr float level[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float inv2 = 1.f / scale2;
    const size_t groups = static_cast<size_t>(M) * static_cast<size_t>(K) / 16;
    for (size_t g = 0; g < groups; ++g, x += 16, codes += 8) {
        float v[16], amax = 0.f;
        for (int i = 0; i < 16; ++i) v[i] = x[i] * inv2, amax = std::max(amax, std::fabs(v[i]));
        const int s0 = e4m3_floor(amax / 6.f);
        float best = INFINITY;
        int bs = 0;
        uint8_t bc[16] = {};
        // one step above the exact fit, and a few below it, which clip the largest value and give the others finer steps
        for (int s = std::max(1, s0 - 3); s <= std::min(0x7E, std::max(1, s0 + 1)); ++s) {
            const float sc = e4m3_table()[static_cast<size_t>(s)], inv = 1.f / sc;
            float err = 0.f;
            uint8_t c[16];
            for (int i = 0; i < 16; ++i) {
                const float a = std::fabs(v[i]) * inv;
                const int m = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f);
                const float d = (a - level[m]) * sc;
                err += d * d;
                c[i] = static_cast<uint8_t>(m | (v[i] < 0.f && m ? 8 : 0));
            }
            if (err < best) best = err, bs = s, std::memcpy(bc, c, 16);
        }
        scales[g] = static_cast<uint8_t>(bs);
        for (int i = 0; i < 8; ++i) codes[i] = static_cast<uint8_t>(bc[2 * i] | bc[2 * i + 1] << 4);
    }
}

bool mtp_present(const model::TensorIndex& idx, const model::TextConfig& c, std::string* why) {
    const int64_t H = c.hidden, I = c.moe_intermediate, W = 4 * H;
    auto want = [&](const std::string& name, model::DType d, int64_t rows, int64_t cols) {
        const model::TensorInfo* t = idx.find(name);
        const bool ok = t && t->dtype == d && (cols ? t->ndim == 2 && t->shape[0] == rows && t->shape[1] == cols : t->elements() == rows);
        if (!ok && why) *why = t ? std::format("{} is {} {}", name, model::dtype_name(t->dtype), t->shape_text()) : "no " + name;
        return ok;
    };
    using model::DType;
    if (H % kBlock || I % kBlock) return false;
    // every dense tensor the engine will ask for (core.cpp, describe_layers): rows, columns (0: a vector)
    struct Want {
        const char* name;
        int64_t rows, cols;
    };
    constexpr int64_t Q = 2 * dims::kHeads * 256, KV = 512, IK = 640, O = dims::kHeads * 256, R = dims::kHcRank;
    const Want dense[] = {
        {"fc_embedding", H, H}, {"fc_hidden", H, H}, {"pre_fc_norm_embedding", H, 0}, {"pre_fc_norm_hidden", W, 0},
        {"hyper_connection_mixer.hc_norm", W, 0}, {"hyper_connection_mixer.input_mix_weight_down", R, W}, {"hyper_connection_mixer.input_mix_weight_up", W, R},
        {"layers.0.attn_hyper_connection.hc_norm", W, 0}, {"layers.0.attn_hyper_connection.input_mix_weight_down", R, W},
        {"layers.0.attn_hyper_connection.input_mix_weight_up", W, R}, {"layers.0.attn_hyper_connection.block_inject_weight", 4, W},
        {"layers.0.mlp_hyper_connection.hc_norm", W, 0}, {"layers.0.mlp_hyper_connection.input_mix_weight_down", R, W},
        {"layers.0.mlp_hyper_connection.input_mix_weight_up", W, R}, {"layers.0.mlp_hyper_connection.block_inject_weight", 4, W},
        {"layers.0.self_attn.q_proj", Q, H}, {"layers.0.self_attn.k_proj", KV, H}, {"layers.0.self_attn.v_proj", KV, H}, {"layers.0.self_attn.o_proj", H, O},
        {"layers.0.self_attn.indexer.index_qk_proj", IK, H}, {"layers.0.self_attn.q_norm", 256, 0}, {"layers.0.self_attn.k_norm", 256, 0},
        {"layers.0.self_attn.indexer.q_layernorm", 128, 0}, {"layers.0.self_attn.indexer.k_layernorm", 128, 0},
        {"layers.0.mlp.gate", c.experts, H}, {"layers.0.mlp.shared_expert_gate", H, 0},
        {"layers.0.mlp.shared_expert.gate_proj", I, H}, {"layers.0.mlp.shared_expert.up_proj", I, H}, {"layers.0.mlp.shared_expert.down_proj", H, I}};
    for (const Want& d : dense)
        if (!want(std::string("mtp.") + d.name + ".weight", DType::bf16, d.rows, d.cols)) return false;
    for (int e = 0; e < c.experts; ++e)
        for (int p = 0; p < 3; ++p) {
            const int64_t M = p == 2 ? H : I, K = p == 2 ? I : H;
            if (!want(expert_name(e, p, "weight"), DType::f8_e4m3, M, K) ||
                !want(expert_name(e, p, "weight_scale_inv"), DType::bf16, M / kBlock, K / kBlock))
                return false;
        }
    return true;
}

Result<MtpExperts> load_mtp_experts(const model::TensorIndex& idx, const model::TextConfig& c, const std::filesystem::path& file,
                                    const std::function<Result<void>(int expert, const uint8_t* block)>& take) {
    const auto t0 = std::chrono::steady_clock::now();
    const Sizes z(c.moe_intermediate, c.hidden);
    const int E = c.experts;
    MtpExperts o;
    o.experts = E, o.inner = z.I, o.hidden = z.H, o.block_bytes = z.block;
    o.gu2.resize(static_cast<size_t>(E)), o.dn2.resize(static_cast<size_t>(E));
    const auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    Header h{};
    std::memcpy(h.magic, kMagic, 8);
    h.experts = static_cast<uint32_t>(E), h.inner = static_cast<uint32_t>(z.I), h.hidden = static_cast<uint32_t>(z.H), h.block_bytes = z.block;
    for (int e = 0; e < E; ++e)
        for (int p = 0; p < 3; ++p) {
            const model::TensorInfo* t = idx.find(expert_name(e, p, "weight"));
            if (!t) return fail("MTP expert {} is not in the checkpoint", e);
            h.source = mix(mix(h.source, t->offset), idx.file_size(t->file));
        }
    const size_t table = static_cast<size_t>(E) * 4;

    {   // the file of an earlier start. Two passes: nothing of a damaged file reaches the card
        File f{std::fopen(file.string().c_str(), "rb")};
        Header g{};
        if (f.f && std::fread(&g, sizeof g, 1, f.f) == 1 && std::memcmp(&g, &h, offsetof(Header, sum)) == 0 &&
            std::fread(o.gu2.data(), 1, table, f.f) == table && std::fread(o.dn2.data(), 1, table, f.f) == table) {
            std::vector<uint8_t> all(z.block * static_cast<size_t>(E));
            if (std::fread(all.data(), 1, all.size(), f.f) == all.size()) {
                std::vector<uint64_t> sums(static_cast<size_t>(E));
                std::vector<std::thread> pool;
                std::atomic<int> next{0};
                for (unsigned i = 0; i < std::clamp(std::thread::hardware_concurrency(), 1u, 16u); ++i)
                    pool.emplace_back([&] {
                        leave_core();
                        for (int e; (e = next++) < E;) sums[static_cast<size_t>(e)] = block_sum(all.data() + static_cast<size_t>(e) * z.block, z.block, static_cast<uint64_t>(e));
                    });
                for (std::thread& t : pool) t.join();
                uint64_t sum = 0;
                for (const uint64_t s : sums) sum = mix(sum, s);
                if (sum == g.sum) {
                    for (int e = 0; e < E; ++e)
                        if (auto r = take(e, all.data() + static_cast<size_t>(e) * z.block); !r) return std::unexpected(r.error());
                    o.seconds = secs();
                    return o;
                }
            }
            o.note = file.string() + " is damaged, made again";
        } else if (f.f) o.note = file.string() + " belongs to other weights, made again";
    }

    // from the checkpoint, a batch at a time: the threads convert, this one hands out and writes
    const int batch = 64;
    const std::string tmp = file.string() + ".new";
    auto out = std::make_unique<File>(std::fopen(tmp.c_str(), "wb"));
    bool keep = out->f != nullptr;
    const auto put = [&](const void* p, size_t n) { keep = keep && std::fwrite(p, 1, n, out->f) == n; };
    put(&h, sizeof h), put(o.gu2.data(), table), put(o.dn2.data(), table);   // written again at the end
    std::vector<uint8_t> blocks(z.block * static_cast<size_t>(batch));
    std::vector<std::unique_ptr<Worker>> workers;
    for (unsigned i = 0; i < std::clamp(std::thread::hardware_concurrency(), 1u, 64u); ++i) workers.push_back(std::make_unique<Worker>(idx, z));
    uint64_t sum = 0;
    for (int e0 = 0; e0 < E; e0 += batch) {
        const int n = std::min(batch, E - e0);
        std::vector<uint64_t> sums(static_cast<size_t>(n));
        std::atomic<int> next{0}, bad{-1};
        std::vector<std::thread> pool;
        for (auto& w : workers)
            pool.emplace_back([&, w = w.get()] {
                leave_core();
                for (int k; (k = next++) < n;) {
                    const size_t i = static_cast<size_t>(k), e = static_cast<size_t>(e0 + k);
                    uint8_t* b = blocks.data() + i * z.block;
                    if (!w->expert(e0 + k, b, &o.gu2[e], &o.dn2[e])) bad = e0 + k;
                    sums[i] = block_sum(b, z.block, e);
                }
            });
        for (std::thread& t : pool) t.join();
        if (bad >= 0) return fail("MTP expert {} cannot be read", bad.load());
        for (int k = 0; k < n; ++k) {
            sum = mix(sum, sums[static_cast<size_t>(k)]);
            if (auto r = take(e0 + k, blocks.data() + static_cast<size_t>(k) * z.block); !r) return std::unexpected(r.error());
        }
        put(blocks.data(), z.block * static_cast<size_t>(n));
    }
    h.sum = sum;
    keep = keep && std::fseek(out->f, 0, SEEK_SET) == 0;
    put(&h, sizeof h), put(o.gu2.data(), table), put(o.dn2.data(), table);
    keep = keep && std::fflush(out->f) == 0;
    out.reset();
    std::error_code ec;
    if (keep) std::filesystem::rename(tmp, file, ec);
    if (!keep || ec) {
        std::filesystem::remove(tmp, ec);
        o.note += (o.note.empty() ? "" : "; ") + file.string() + " cannot be written: converted at every start";
    }
    o.converted = true, o.seconds = secs();
    return o;
}

}  // namespace fp4::load
