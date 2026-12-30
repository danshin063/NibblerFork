// cpupool.cpp - see cpupool.h.
#include "src/kern/cpu/cpupool.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <new>
#include <string>
#include <utility>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include "src/sys/linux.h"
#endif

namespace fp4::kern {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int kGuTiles = 8, kDnTiles = 32;   // tiles per piece: 144 and 180 KiB of weights
constexpr auto kSpin = std::chrono::milliseconds(3);   // after a round: the next one usually starts sooner

inline void relax() {
#if defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
uint32_t load32(const uint32_t* p) { return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p)).load(std::memory_order_acquire); }

// Takes a piece of request `epoch`: its index, or -1 when none is left (or another request is on). One word holds the request's number
// and the pieces left, so a thread that comes late cannot take a piece by an old number and a new count.
int take(std::atomic<uint64_t>& next, uint32_t epoch) {
    uint64_t at = next.load(std::memory_order_acquire);
    for (;;) {
        const uint32_t left = static_cast<uint32_t>(at);
        if (static_cast<uint32_t>(at >> 32) != epoch || left == 0) return -1;
        if (next.compare_exchange_weak(at, at - 1, std::memory_order_acq_rel, std::memory_order_acquire)) return static_cast<int>(left) - 1;
    }
}
float* aligned(size_t floats) { return static_cast<float*>(::operator new(floats * 4, std::align_val_t(64))); }
}  // namespace

void CpuPool::FreeAligned::operator()(float* p) const { ::operator delete(p, std::align_val_t(64)); }

namespace {
// The cores the process may use, each with its hardware threads; empty where that cannot be read. (Not hardware_concurrency():
// some versions of glibc count the CPUs of the calling thread, one on the launch thread.)
std::vector<std::vector<int>> process_cores() {
    std::vector<std::vector<int>> out;
#if defined(__linux__)
    const cpu_set_t may = sys::process_cpus();
    std::map<std::pair<int, int>, std::vector<int>> cores;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &may)) continue;
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream core(dir + "core_id"), package(dir + "physical_package_id");
        int a = -1, b = -1;
        if (core >> a && package >> b) cores[{b, a}].push_back(c);
    }
    for (auto& [id, cpus] : cores) out.push_back(std::move(cpus));
#endif
    return out;
}
}  // namespace

int cpu_pool_threads() {
    const int cores = static_cast<int>(process_cores().size());
    return std::clamp((cores ? cores : static_cast<int>(std::thread::hardware_concurrency())) - 1, 1, 32);
}

void CpuPool::places(int threads) {
    cpus_.assign(static_cast<size_t>(threads), {});
#if defined(__linux__)
    auto cores = process_cores();
    cpu_set_t mine;
    CPU_ZERO(&mine);
    if (sched_getaffinity(0, sizeof mine, &mine) == 0 && CPU_COUNT(&mine) == 1)   // a pinned launch thread: it spins there during a round
        std::erase_if(cores, [&](const std::vector<int>& c) { return std::ranges::any_of(c, [&](int i) { return CPU_ISSET(i, &mine); }); });
    if (cores.size() >= static_cast<size_t>(threads))
        for (size_t i = 0; i < cpus_.size(); ++i) cpus_[i] = cores[i];
#endif
}

void CpuPool::settle(int i) const {
#if defined(__linux__)
    sys::run_anywhere();   // also when the core below is refused
    if (const auto& cpus = cpus_[static_cast<size_t>(i)]; !cpus.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (const int c : cpus) CPU_SET(c, &set);
        (void)sched_setaffinity(0, sizeof set, &set);
    }
#else
    (void)i;
#endif
}

CpuPool::CpuPool(const CpuMail& mail, const CpuExpertSizes& sizes, const CpuExpertKernel* kernel, int threads, int64_t shift)
    : mail_(mail), z_(sizes), k_(kernel), shift_(shift), gu_chunks_((2 * sizes.inner / 16 + kGuTiles - 1) / kGuTiles),
      dn_chunks_((sizes.hidden / 16 + kDnTiles - 1) / kDnTiles), xp_(aligned(cpu_x_floats(sizes.hidden) * static_cast<size_t>(sizes.max_rows))),
      h_(aligned(static_cast<size_t>(sizes.inner) * static_cast<size_t>(sizes.max_rows * sizes.picks))) {
    // (the number before the thread starts: a request may come before it runs)
    places(std::max(1, threads));
    threads_.emplace_back([this, last = load32(mail_.ask)] { settle(0), leader(last); });
    for (int i = 1; i < threads; ++i) threads_.emplace_back([this, i] { settle(i), worker(); });
}

CpuPool::~CpuPool() {
    close_ = true;
    calls_.fetch_add(1), calls_.notify_all();
    for (std::thread& t : threads_) t.join();
}

void CpuPool::start() {
    on_.store(true, std::memory_order_seq_cst);
    calls_.fetch_add(1, std::memory_order_seq_cst);
    calls_.notify_all();
}
void CpuPool::stop() { on_.store(false, std::memory_order_seq_cst); }

CpuPool::Stats CpuPool::stats() const { return {requests_, experts_, rows_, static_cast<double>(ns_) / 1e6}; }

// Nothing was to be done for kSpin: sleep until the next start()
bool CpuPool::idle_wait(std::atomic<uint32_t>& calls, uint32_t& seen) {
    seen = calls.load(std::memory_order_seq_cst);
    if (!on_.load(std::memory_order_seq_cst) && !close_) calls.wait(seen, std::memory_order_seq_cst);
    return !close_;
}

void CpuPool::leader(uint32_t last) {
    uint32_t seen = 0;
    auto idle = Clock::now();
    for (unsigned spins = 0;; ++spins) {
        const uint32_t n = load32(mail_.ask);
        if (n != last) {
            serve(n);
            last = n;
            continue;
        }
        relax();
        if (spins % 256) continue;
        if (close_) return;
        if (on_.load(std::memory_order_relaxed)) idle = Clock::now();
        else if (Clock::now() - idle > kSpin) {
            if (!idle_wait(calls_, seen)) return;
            idle = Clock::now();
        }
    }
}

void CpuPool::worker() {
    uint32_t last = epoch_.load(std::memory_order_acquire), seen = 0;
    auto idle = Clock::now();
    for (unsigned spins = 0;; ++spins) {
        const uint32_t e = epoch_.load(std::memory_order_acquire);
        if (e != last) {
            work(e);
            last = e;
            continue;
        }
        relax();
        if (spins % 256) continue;
        if (close_) return;
        if (on_.load(std::memory_order_relaxed)) idle = Clock::now();
        else if (Clock::now() - idle > kSpin) {
            if (!idle_wait(calls_, seen)) return;
            idle = Clock::now();
        }
    }
}

void CpuPool::serve(uint32_t number) {
    const auto t0 = Clock::now();
    const int jobs = static_cast<int>(*mail_.jobs);
    const size_t row = cpu_x_floats(z_.hidden);
    for (int r = 0; r < z_.max_rows; ++r)
        if (*mail_.rows >> r & 1) k_->expand(mail_.x + static_cast<size_t>(r) * static_cast<size_t>(z_.hidden), z_.hidden, xp_.get() + static_cast<size_t>(r) * row);
    const uint32_t e = epoch_.load(std::memory_order_relaxed) + 1;
    // Nobody can take a piece until the numbers of the request stand in next_gu_ and next_dn_
    left_gu_.store(jobs * gu_chunks_, std::memory_order_relaxed), left_dn_.store(jobs * dn_chunks_, std::memory_order_relaxed);
    next_dn_.store(static_cast<uint64_t>(e) << 32 | static_cast<uint32_t>(jobs * dn_chunks_), std::memory_order_release);
    next_gu_.store(static_cast<uint64_t>(e) << 32 | static_cast<uint32_t>(jobs * gu_chunks_), std::memory_order_release);
    epoch_.store(e, std::memory_order_release);
    work(e);
    while (left_dn_.load(std::memory_order_acquire) > 0) relax();
    std::atomic_ref<uint32_t>(*mail_.answer).store(number, std::memory_order_release);
    requests_.fetch_add(1, std::memory_order_relaxed), experts_.fetch_add(static_cast<uint64_t>(jobs), std::memory_order_relaxed);
    rows_.fetch_add(*mail_.pairs, std::memory_order_relaxed);
    ns_.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()), std::memory_order_relaxed);
}

void CpuPool::work(uint32_t epoch) {
    const size_t row = cpu_x_floats(z_.hidden), H = static_cast<size_t>(z_.hidden), N = static_cast<size_t>(z_.inner);
    const float* in[32];
    float* out[32];
    for (int i; (i = take(next_gu_, epoch)) >= 0;) {
        const CpuMail::Job& j = mail_.job[i / gu_chunks_];
        const uint8_t* b = reinterpret_cast<const uint8_t*>(static_cast<int64_t>(j.block) - shift_);
        for (int c = 0; c < j.n; ++c) in[c] = xp_.get() + static_cast<size_t>(j.pair[c] / z_.picks) * row, out[c] = h_.get() + static_cast<size_t>(j.first + c) * N;
        const int t = i % gu_chunks_ * kGuTiles;
        k_->gate_up(b, b + z_.gu_codes, z_.hidden, j.gu_scale2, t, std::min(t + kGuTiles, 2 * z_.inner / 16), j.n, in, out);
        left_gu_.fetch_sub(1, std::memory_order_acq_rel);
    }
    // down reads all of h. left_gu_ may already count the next request here: then no piece of this one is left, and take() says so
    while (left_gu_.load(std::memory_order_acquire) > 0 && epoch_.load(std::memory_order_acquire) == epoch) relax();
    for (int i; (i = take(next_dn_, epoch)) >= 0;) {
        const CpuMail::Job& j = mail_.job[i / dn_chunks_];
        const uint8_t* b = reinterpret_cast<const uint8_t*>(static_cast<int64_t>(j.block) - shift_) + z_.gu_codes + z_.gu_scales;
        for (int c = 0; c < j.n; ++c) in[c] = h_.get() + static_cast<size_t>(j.first + c) * N, out[c] = mail_.y + static_cast<size_t>(j.first + c) * H;
        const int t = i % dn_chunks_ * kDnTiles;
        k_->down(b, b + z_.dn_codes, z_.inner, j.dn_scale2, t, std::min(t + kDnTiles, z_.hidden / 16), j.n, in, out);
        left_dn_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

// ------------------------------------------------------------------------------------- the copies of cpuexpert.cpp
#if defined(__x86_64__)
extern const CpuExpertKernel kCpuExpert_avx512, kCpuExpert_avx2;
#endif
extern const CpuExpertKernel kCpuExpert_base;

const CpuExpertKernel* cpu_expert_kernel(const char* want) {
    const std::string w = want ? want : "";
#if defined(__x86_64__)
    __builtin_cpu_init();
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    const bool avx512 = avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
                        __builtin_cpu_supports("avx512vl");
    if (avx512 && (w.empty() || w == "avx512")) return &kCpuExpert_avx512;
    if (avx2 && (w.empty() || w == "avx2")) return &kCpuExpert_avx2;
#endif
    return w.empty() || w == "base" ? &kCpuExpert_base : nullptr;
}

}  // namespace fp4::kern
