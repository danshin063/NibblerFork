// cpuexpert_tests - an expert on the CPU (src/kern/cpu/cpuexpert.h) against sums in f64 over the documented layout (src/load/fragment.h),
// in every instruction set this processor has; the pool (cpupool.h) with this program playing the card; its speed. CPU only, no model.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#if defined(__linux__)
#include <filesystem>
#include <set>
#include <string>
#include "src/sys/hugepages.h"
#include "src/sys/linux.h"
#endif
#include "src/kern/cpu/cpupool.h"
#include "src/load/fragment.h"

using namespace fp4;
using namespace fp4::kern;

namespace {
int g_checks = 0, g_fails = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}
std::mt19937_64 rng(7);

constexpr int H = 2560, N = 640, T = 10, R = 32;   // Qwen3.8-Flash-Next (src/model/dims.h)
constexpr size_t kGuC = 2ull * N * H / 2, kDnC = 1ull * H * N / 2;
const size_t kGuS = load::frag_scale_bytes(2 * N, H), kDnS = load::frag_scale_bytes(H, N), kBlock = kGuC + kGuS + kDnC + kDnS;

double f16(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const double v = e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return h & 0x8000 ? -v : v;
}
uint16_t to_f16(double v) {   // nearest, half to even; no overflow here
    const double a = std::fabs(v);
    int e = a > 0 ? std::max(-14, std::ilogb(a)) : -14;
    double m = std::nearbyint(std::ldexp(a, 10 - e));
    if (m == 2048) m = 1024, ++e;
    const int bits = m < 1024 ? static_cast<int>(m) : ((e + 15) << 10 | (static_cast<int>(m) - 1024));
    return static_cast<uint16_t>(bits | (std::signbit(v) ? 0x8000 : 0));
}
double e4m3(uint8_t b) { return b >> 3 ? std::ldexp(8 + (b & 7), (b >> 3) - 10) : std::ldexp(b & 7, -9); }
double weight(const uint8_t* codes, const uint8_t* scales, int K, int row, int col) {
    static const double v[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    const uint32_t byte = static_cast<uint32_t>(col) / 2;
    const uint8_t b = codes[load::frag_code_word(static_cast<uint32_t>(row), byte & ~3u, static_cast<uint32_t>(K)) + (byte & 3)];
    const int c = col & 1 ? b >> 4 : b & 15;
    return (c & 8 ? -v[c & 7] : v[c & 7]) * e4m3(scales[load::frag_scale_byte(static_cast<uint32_t>(row), static_cast<uint32_t>(col) / 16, static_cast<uint32_t>(K))]);
}

struct Blocks {
    std::vector<uint8_t> raw;
    uint8_t* at;
    explicit Blocks(int n) : raw(static_cast<size_t>(n) * kBlock + 64) {
        at = raw.data() + (64 - reinterpret_cast<uintptr_t>(raw.data()) % 64) % 64;
        for (size_t i = 0; i + 8 <= static_cast<size_t>(n) * kBlock; i += 8) {
            const uint64_t v = rng();
            std::memcpy(at + i, &v, 8);
        }
        for (int e = 0; e < n; ++e) {
            uint8_t* b = at + static_cast<size_t>(e) * kBlock;
            for (size_t i = 0; i < kGuS; ++i) b[kGuC + i] = b[kGuC + i] % 64;                 // from 0 and the subnormals to 2^0
            for (size_t i = 0; i < kDnS; ++i) b[kGuC + kGuS + kDnC + i] = b[kGuC + kGuS + kDnC + i] % 64;
        }
    }
    const uint8_t* block(int e) const { return at + static_cast<size_t>(e) * kBlock; }
};

// y of one row in f64, h rounded to f16 as on the card
std::vector<double> right(const uint8_t* b, const uint16_t* x, float sg, float sd) {
    std::vector<double> gu(2 * N), h(N), y(H);
    for (int r = 0; r < 2 * N; ++r)
        for (int k = 0; k < H; ++k) gu[static_cast<size_t>(r)] += weight(b, b + kGuC, H, r, k) * f16(x[k]);
    for (int i = 0; i < N; ++i) {
        const double g = sg * gu[static_cast<size_t>(16 * (i / 8) + i % 8)], u = sg * gu[static_cast<size_t>(16 * (i / 8) + 8 + i % 8)];
        h[static_cast<size_t>(i)] = f16(to_f16(g / (1 + std::exp(-g)) * u));
    }
    const uint8_t* d = b + kGuC + kGuS;
    for (int r = 0; r < H; ++r) {
        for (int k = 0; k < N; ++k) y[static_cast<size_t>(r)] += weight(d, d + kDnC, N, r, k) * h[static_cast<size_t>(k)];
        y[static_cast<size_t>(r)] *= sd;
    }
    return y;
}
double off(const float* a, const std::vector<double>& b) {
    double d = 0, n = 0;
    for (int i = 0; i < H; ++i) d += (a[i] - b[static_cast<size_t>(i)]) * (a[i] - b[static_cast<size_t>(i)]), n += b[static_cast<size_t>(i)] * b[static_cast<size_t>(i)];
    return std::sqrt(d / n);
}

// The mailbox in plain memory, and this program as the card
struct Box {
    alignas(64) uint32_t ask = 0;
    uint32_t jobs = 0, pairs = 0, rows = 0;
    alignas(64) uint32_t answer = 0;
    std::vector<CpuMail::Job> job = std::vector<CpuMail::Job>(R * T);
    std::vector<uint16_t> x = std::vector<uint16_t>(static_cast<size_t>(R) * H);
    std::vector<float> yy = std::vector<float>(static_cast<size_t>(R) * T * H + 16);
    float* y = yy.data() + (64 - reinterpret_cast<uintptr_t>(yy.data()) % 64) % 64 / 4;
    CpuMail mail() { return {&ask, &answer, &jobs, &pairs, &rows, job.data(), x.data(), y}; }
    void add(const uint8_t* b, float sg, float sd, const std::vector<int>& of) {   // the rows that chose it
        CpuMail::Job& j = job[jobs++];
        j = {reinterpret_cast<uint64_t>(b) + 4096, sg, sd, 0, static_cast<int>(of.size()), static_cast<int>(pairs), 0, {}};
        for (size_t c = 0; c < of.size(); ++c) j.pair[c] = static_cast<uint16_t>(of[c] * T + static_cast<int>(jobs) % T), rows |= 1u << of[c];
        pairs += static_cast<uint32_t>(of.size());
    }
    void clear() { jobs = pairs = rows = 0; }
    bool ring() {
        const uint32_t n = std::atomic_ref(ask).load() + 1;
        std::atomic_ref(ask).store(n, std::memory_order_release);
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned i = 1; std::atomic_ref(answer).load(std::memory_order_acquire) != n; ++i)
            if (i % 4096 == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(3)) return false;
        return true;
    }
};
const CpuExpertSizes kSizes{H, N, T, R, kGuC, kGuS, kDnC};
}  // namespace

int main() {
    const Blocks w(6);
    Box box;
    std::normal_distribution<double> nd(0, 1);
    for (size_t i = 0; i < box.x.size(); ++i) box.x[i] = to_f16(nd(rng) * (i % 97 == 0 ? 3e-5 : 1));   // some subnormals
    const float sg = 0.011f, sd = 0.023f;
    std::vector<std::vector<double>> want;
    for (int r = 0; r < 5; ++r) want.push_back(right(w.block(0), &box.x[static_cast<size_t>(r) * H], sg, sd));
    int kinds = 0;
    for (const char* name : {"base", "avx2", "avx512"}) {
        const CpuExpertKernel* k = cpu_expert_kernel(name);
        if (!k) { std::printf("%s: not on this processor\n", name); continue; }
        ++kinds;
        std::printf("%s\n", k->name);
        box.clear(), box.ask = box.answer = 0;
        CpuPool pool(box.mail(), kSizes, k, 3, 4096);
        pool.start();
        box.add(w.block(0), sg, sd, {0, 1, 2, 3, 4});
        box.add(w.block(1), sg, sd, {2});
        bool there = box.ring();
        double e = 0;
        // (a value of h that falls to the other side of a rounding step of f16 moves y by about 5e-4 / sqrt(640) = 2e-5)
        std::printf("        relative errors:");
        for (int r = 0; r < 5; ++r) {
            const double d = off(box.y + r * H, want[static_cast<size_t>(r)]);
            std::printf(" %.1e", d), e = std::max(e, d);
        }
        std::printf("\n");
        expect(there && e < 6e-5, "five rows of an expert against sums in f64");
        const std::vector<float> five(box.y, box.y + 6 * H);
        bool same = true;
        for (int r = 0; r < 5; ++r) {
            box.clear(), box.add(w.block(0), sg, sd, {r});
            there &= box.ring();
            same &= !std::memcmp(box.y, &five[static_cast<size_t>(r) * H], H * 4);
        }
        expect(there && same, "a row alone has the bits it has among five");
        pool.stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));   // the threads are asleep
        pool.start(), box.clear(), box.add(w.block(1), sg, sd, {2});
        expect(box.ring() && !std::memcmp(box.y, &five[5 * H], H * 4), "after a sleep: the same answer");
    }
    expect(kinds > 0, "a kernel for this processor");

    {   // Many requests of changing sizes, with more threads than cores: every answer that of the expert and the row it asks for
        std::vector<std::vector<float>> all;
        box.clear(), box.ask = box.answer = 0;
        CpuPool pool(box.mail(), kSizes, cpu_expert_kernel(), static_cast<int>(std::thread::hardware_concurrency()) + 2, 4096);
        pool.start();
        bool ok = true;
        for (int e = 0; e < 6; ++e) {
            box.clear(), box.add(w.block(e), sg, sd, {0, 1, 2, 3, 4, 5, 6, 7});
            ok &= box.ring();
            all.emplace_back(box.y, box.y + 8 * H);
        }
        for (int k = 0; k < 400 && ok; ++k) {
            box.clear();
            std::vector<std::pair<int, int>> asked;
            for (int j = 0, n = 1 + static_cast<int>(rng() % 4); j < n; ++j) {
                std::vector<int> of;
                const int e = static_cast<int>(rng() % 6);
                for (int r = 0; r < 8; ++r)
                    if (rng() % 8 == 0) of.push_back(r);
                if (of.empty()) of.push_back(static_cast<int>(rng() % 8));
                for (const int r : of) asked.push_back({e, r});
                box.add(w.block(e), sg, sd, of);
            }
            if (k % 50 == 0) pool.stop(), std::this_thread::sleep_for(std::chrono::milliseconds(k % 100 ? 5 : 1)), pool.start();
            std::fill(box.y, box.y + asked.size() * H, NAN);
            ok &= box.ring();
            for (size_t i = 0; i < asked.size(); ++i)
                ok &= !std::memcmp(box.y + i * H, &all[static_cast<size_t>(asked[i].first)][static_cast<size_t>(asked[i].second) * H], H * 4);
        }
        expect(ok, "400 requests of 1 to 4 experts, with pauses: every answer in its place");
    }

    // From here on this thread is pinned to one core, as the engine's launch thread is when it makes the pool: the threads must not
    // share that core (they did: 0.4 GB/s of weights instead of 25, report 20261223-104147)
#if defined(__linux__)
    {
        const cpu_set_t may = sys::process_cpus();
        int last = 0;
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &may) && std::filesystem::exists("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology")) last = c;
        std::thread([&, last] {   // (a thread of its own: the main thread's mask is the process's)
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(last, &one);
            const bool pinned = sched_setaffinity(0, sizeof one, &one) == 0;
            box.clear(), box.ask = box.answer = 0;
            const int n = cpu_pool_threads();
            CpuPool pool(box.mail(), kSizes, cpu_expert_kernel(), n, 4096);
            pool.start(), box.add(w.block(1), sg, sd, {2});
            const bool there = box.ring();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));   // every thread has found its place
            std::set<int> cores;
            int threads = 0;
            bool apart = true;
            for (const auto& e : std::filesystem::directory_iterator("/proc/self/task")) {
                const int id = std::stoi(e.path().filename().string());
                cpu_set_t at;
                CPU_ZERO(&at);
                if (id == gettid() || id == getpid() || sched_getaffinity(id, sizeof at, &at) != 0) continue;
                ++threads;
                int first = -1;
                for (int c = CPU_SETSIZE - 1; c >= 0; --c)
                    if (CPU_ISSET(c, &at)) first = c;
                cores.insert(first), apart &= !CPU_ISSET(last, &at);
            }
            std::printf("made by a thread pinned to CPU %d: %d threads on %zu cores\n", last, threads, cores.size());
            expect(pinned && there && threads == n && cores.size() == static_cast<size_t>(n) && apart, "each thread of the pool has a core of its own, not that of its maker");
        }).join();
    }
#endif

    // Speed, with weights that no cache holds: 4 experts per request, as a layer of an edit asks for
    const int many = 200;
    const Blocks far(many);
    const int threads = cpu_pool_threads();
    std::printf("speed: %d threads, %s, 4 experts of %.2f MB per request\n", threads, cpu_expert_kernel()->name, kBlock / 1e6);
    for (const int rows : {1, 2, 4}) {
        box.clear(), box.ask = box.answer = 0;
        CpuPool pool(box.mail(), kSizes, cpu_expert_kernel(), threads, 4096);
        pool.start();
        std::vector<int> of;
        for (int r = 0; r < rows; ++r) of.push_back(r);
        const auto t0 = std::chrono::steady_clock::now();
        for (int e = 0; e < many; e += 4) {
            box.clear();
            for (int j = 0; j < 4; ++j) box.add(far.block(e + j), sg, sd, of);
            if (!box.ring()) { expect(false, "the pool answers"); break; }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("TIME  %d row%s per expert: %.3f ms per expert, %.1f GB/s of weights\n", rows, rows > 1 ? "s" : "", ms / many, many * kBlock / ms / 1e6);
    }
    {   // What holds it back? The same expert again and again (its weights stay in the cores' caches: arithmetic and hand-over alone) ..
        for (const int n : {1, 4}) {
            box.clear(), box.ask = box.answer = 0;
            CpuPool pool(box.mail(), kSizes, cpu_expert_kernel(), threads, 4096);
            pool.start();
            double ms[2];
            for (const int cached : {1, 0}) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int e = 0; e < many; e += n) {
                    box.clear();
                    for (int j = 0; j < n; ++j) box.add(far.block(cached ? 0 : e + j), sg, sd, {0});
                    if (!box.ring()) { expect(false, "the pool answers"); break; }
                }
                ms[cached] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / many * n;
            }
            std::printf("TIME  %d expert%s of one row per request: %.3f ms per request, %.3f ms with the weights in the caches\n", n, n > 1 ? "s" : "", ms[0], ms[1]);
        }
        if (const int more = static_cast<int>(std::thread::hardware_concurrency()) - 2; more > threads) {   // two threads per core
            box.clear(), box.ask = box.answer = 0;
            CpuPool pool(box.mail(), kSizes, cpu_expert_kernel(), more, 4096);
            pool.start();
            const auto t0 = std::chrono::steady_clock::now();
            for (int e = 0; e < many; e += 4) {
                box.clear();
                for (int j = 0; j < 4; ++j) box.add(far.block(e + j), sg, sd, {0});
                if (!box.ring()) { expect(false, "the pool answers"); break; }
            }
            std::printf("TIME  4 experts of one row per request, %d threads: %.3f ms per request\n", more,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / many * 4);
        }
        // .. and the same weights only read, by as many threads: the memory alone
        std::atomic<uint64_t> sum{0};
        std::vector<std::thread> readers;
        const auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < threads; ++t)
            readers.emplace_back([&, t] {
                const auto* p = reinterpret_cast<const uint64_t*>(far.at);
                const size_t part = static_cast<size_t>(many) * kBlock / 8 / static_cast<size_t>(threads), from = part * static_cast<size_t>(t);
                uint64_t s = 0;
                for (int again = 0; again < 4; ++again)
                    for (size_t i = from; i < from + part; ++i) s += p[i] ^ static_cast<uint64_t>(again);
                sum += s;
            });
        for (std::thread& t : readers) t.join();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("TIME  the weights only read by %d threads: %.1f GB/s (%d)\n", threads, 4.0 * many * static_cast<double>(kBlock) / ms / 1e6, static_cast<int>(sum & 1));
    }
#if defined(__linux__)
    {   // The experts in RAM lie in pages of 2 MiB (Arena::mapped_huge): what does the processor gain by them? Turn about, twice
        double ms[2] = {};
        size_t in_huge = 0;
        for (int k = 0; k < 4; ++k) {
            const bool huge = k & 1;
            const sys::Pages p = sys::map_pages(static_cast<size_t>(many) * kBlock, huge);
            if (!p.at) { expect(false, "memory for the pages"); break; }
            if (huge) in_huge = p.in_huge;
            expect(reinterpret_cast<uintptr_t>(p.at) % sys::kHugePage == 0, "pages of 2 MiB start on 2 MiB");
            auto* const at = static_cast<uint8_t*>(p.at);
            std::memcpy(at, far.at, static_cast<size_t>(many) * kBlock);
            box.clear(), box.ask = box.answer = 0;
            {
                CpuPool pool(box.mail(), kSizes, cpu_expert_kernel(), threads, 4096);
                pool.start();
                const auto t0 = std::chrono::steady_clock::now();
                for (int again = 0; again < 3; ++again)
                    for (int e = 0; e < many; e += 4) {
                        box.clear();
                        for (int j = 0; j < 4; ++j) box.add(at + static_cast<size_t>((e * 7 + j * 53) % many) * kBlock, sg, sd, {0});   // not in order
                        if (!box.ring()) { expect(false, "the pool answers"); break; }
                    }
                ms[huge] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            sys::unmap(p);
        }
        const double all = 2.0 * 3 * many * static_cast<double>(kBlock) / 1e6;
        std::printf("TIME  1 row per expert, weights in pages of 4 KiB: %.1f GB/s; of 2 MiB: %.1f GB/s (%.0f %% of the memory in them)\n", all / ms[0], all / ms[1],
                    100.0 * static_cast<double>(in_huge) / (static_cast<double>(many) * static_cast<double>(kBlock)));
    }
#endif
    std::printf("cpuexpert_tests: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
