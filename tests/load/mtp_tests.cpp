// mtp_tests.cpp - the MTP block's experts, FP8 -> NVFP4 (src/load/mtp.h), on a small checkpoint made here. CPU only.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "src/load/fragment.h"
#include "src/load/mtp.h"

using namespace fp4;
namespace fs = std::filesystem;

namespace {
int g_checks = 0, g_failed = 0;
void expect(bool ok, const char* what) {
    ++g_checks, g_failed += !ok;
    std::printf("  %s %s\n", ok ? "ok   " : "FAIL ", what);
}
constexpr int kE = 70, kI = 128, kH = 256;   // more experts than one batch
}  // namespace

int main(int argc, char** argv) {
    const fs::path dir = fs::path(argc > 1 ? argv[1] : ".") / "mtp_tests.tmp";
    fs::remove_all(dir), fs::create_directories(dir);
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::string head, data;
    std::vector<std::vector<float>> truth;   // [3 e + proj]
    const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int e = 0; e < kE; ++e)
        for (int p = 0; p < 3; ++p) {
            const int M = p == 2 ? kH : kI, K = p == 2 ? kI : kH;
            std::vector<uint8_t> w(static_cast<size_t>(M * K));
            std::vector<uint16_t> s(static_cast<size_t>(M / 128 * (K / 128)));
            for (auto& x : s) x = static_cast<uint16_t>(0x3A00 + g() % 64);   // bf16 around 5e-4
            std::vector<float> t(w.size());
            for (size_t i = 0; i < w.size(); ++i) {
                const float v = nd(g) * 60.f;
                int best = 0;
                for (int b = 0; b < 255; ++b)
                    if ((b & 127) != 127 && std::fabs(load::e4m3_value(static_cast<uint8_t>(b)) - v) < std::fabs(load::e4m3_value(static_cast<uint8_t>(best)) - v)) best = b;
                w[i] = static_cast<uint8_t>(best);
                const size_t r = i / static_cast<size_t>(K), c = i % static_cast<size_t>(K);
                const uint32_t u = static_cast<uint32_t>(s[r / 128 * static_cast<size_t>(K / 128) + c / 128]) << 16;
                float f;
                std::memcpy(&f, &u, 4);
                t[i] = load::e4m3_value(w[i]) * f;
            }
            truth.push_back(std::move(t));
            const std::string n = std::format("mtp.layers.0.mlp.experts.{}.{}", e, proj[p]);
            auto add = [&](const std::string& name, const char* type, int a, int b, const void* q, size_t bytes) {
                head += std::format("{}\"{}\":{{\"dtype\":\"{}\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}}", head.empty() ? "" : ",", name, type, a, b, data.size(), data.size() + bytes);
                data.append(static_cast<const char*>(q), bytes);
            };
            add(n + ".weight", "F8_E4M3", M, K, w.data(), w.size());
            add(n + ".weight_scale_inv", "BF16", M / 128, K / 128, s.data(), s.size() * 2);
        }
    head = "{" + head + "}";
    while (head.size() % 8) head += ' ';
    {
        std::ofstream f(dir / "model.safetensors", std::ios::binary);
        const uint64_t n = head.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        f << head << data;
    }
    auto idx = model::TensorIndex::open(dir);
    if (!idx) return std::printf("%s\n", idx.error().message.c_str()), 1;
    model::TextConfig c;
    c.hidden = kH, c.moe_intermediate = kI, c.experts = kE;
    const fs::path file = dir / "experts.bin";
    std::vector<uint8_t> all;
    auto take = [&](int e, const uint8_t* b) -> Result<void> {
        const size_t n = load::frag_scale_bytes(kI, kH) * 2 + load::frag_scale_bytes(kH, kI) + kI * kH * 3 / 2;
        if (all.size() != n * static_cast<size_t>(e)) return fail("out of order");
        all.insert(all.end(), b, b + n);
        return {};
    };
    auto a = load::load_mtp_experts(*idx, c, file, take);
    if (!a) return std::printf("%s\n", a.error().message.c_str()), 1;
    expect(a->converted && a->note.empty() && fs::exists(file), "converted, and the file written");
    const std::vector<uint8_t> first = all;
    double se = 0, ss = 0, worst = 0;
    const size_t gs = load::frag_scale_bytes(kI, kH), gu = kI * kH, dn = kI * kH / 2;
    for (int e = 0; e < kE; ++e)
        for (int p = 0; p < 3; ++p) {   // back from the fragment order, as the kernels read it
            const int M = p == 2 ? kH : kI, K = p == 2 ? kI : kH;
            const uint8_t* b = first.data() + static_cast<size_t>(e) * a->block_bytes + (p == 2 ? gu + 2 * gs : 0);
            const uint8_t* s = b + (p == 2 ? dn : gu);
            const float s2 = p == 2 ? a->dn2[static_cast<size_t>(e)] : a->gu2[static_cast<size_t>(e)];
            double e2 = 0, x2 = 0;
            for (int r = 0; r < M; ++r)
                for (int k = 0; k < K; ++k) {
                    const uint32_t to = static_cast<uint32_t>(p == 2 ? r : (r / 8) * 16 + r % 8 + 8 * p);
                    const uint8_t by = b[load::frag_code_word(to, static_cast<uint32_t>(k / 2 & ~3), static_cast<uint32_t>(K)) + static_cast<uint64_t>(k / 2 & 3)];
                    const int code = k & 1 ? by >> 4 : by & 15;
                    constexpr float level[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
                    const float v = (code & 8 ? -1.f : 1.f) * level[code & 7] * load::e4m3_value(s[load::frag_scale_byte(to, static_cast<uint32_t>(k / 16), static_cast<uint32_t>(K))]) * s2;
                    const double t = truth[static_cast<size_t>(3 * e + p)][static_cast<size_t>(r * K + k)], d = v - t;
                    e2 += d * d, x2 += t * t;
                }
            se += e2, ss += x2, worst = std::max(worst, std::sqrt(e2 / x2));
        }
    std::printf("  error of the conversion: %.2f %% (rms), the worst matrix %.2f %%\n", 100 * std::sqrt(se / ss), 100 * worst);
    expect(worst < 0.12, "every value is where the kernels read it, within the format's error");
    all.clear();
    a = load::load_mtp_experts(*idx, c, file, take);
    expect(a && !a->converted && all == first, "the file gives the same blocks");
    const std::vector<float> g2 = a->gu2;
    {
        std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(static_cast<std::streamoff>(fs::file_size(file) / 2));
        f.put('x').put('y').put('z');
    }
    all.clear();
    a = load::load_mtp_experts(*idx, c, file, take);
    expect(a && a->converted && !a->note.empty() && all == first && a->gu2 == g2, "a damaged file is made again");
    all.clear();
    a = load::load_mtp_experts(*idx, c, dir / "no" / "such.bin", take);
    expect(a && a->converted && !a->note.empty() && all == first, "without a place for the file it still works");
    std::string why;
    expect(!load::mtp_present(*idx, c, &why) && !why.empty(), "a checkpoint without the whole block is told apart");
    fs::remove_all(dir);
    std::printf("mtp_tests: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed != 0;
}
