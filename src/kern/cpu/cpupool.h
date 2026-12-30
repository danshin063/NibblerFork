// cpupool.h - the CPU's side of the experts in RAM (src/kern/moe/moe.h MoeMail): one thread waits for the card's requests, it and the
// others compute them (cpuexpert.h) and the answer goes back. Each thread has a core of its own, none of them that of the launch thread. Between start() and stop() of a round the threads spin; a few
// milliseconds after the last stop() they sleep. No CUDA here: the tests play the card.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "src/kern/cpu/cpuexpert.h"

namespace fp4::kern {

// The mailbox as the pool sees it (MoeMail's fields, found by the caller, so that this file needs no CUDA header)
struct CpuMail {
    struct Job {   // kern::MoeMailJob
        uint64_t block;
        float gu_scale2, dn_scale2;
        int32_t expert, n, first, pad;
        uint16_t pair[32];
    };
    uint32_t *ask = nullptr, *answer = nullptr;
    const uint32_t *jobs = nullptr, *pairs = nullptr, *rows = nullptr;
    const Job* job = nullptr;
    const uint16_t* x = nullptr;   // [rows][hidden]
    float* y = nullptr;            // [pairs][hidden]
};
struct CpuExpertSizes {
    int hidden, inner, picks, max_rows;
    size_t gu_codes, gu_scales, dn_codes;   // bytes of the parts of a block, in this order, down's scales behind them
};

class CpuPool {
public:
    // host = block address - `shift`: from the card's view of the pinned RAM to the CPU's
    CpuPool(const CpuMail& mail, const CpuExpertSizes& sizes, const CpuExpertKernel* kernel, int threads, int64_t shift);
    ~CpuPool();
    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;

    void start();   // a round is about to be launched
    void stop();    // it is over
    struct Stats {
        uint64_t requests = 0, experts = 0, rows = 0;
        double ms = 0;   // from seeing a request to its answer
    };
    Stats stats() const;   // between rounds
    int threads() const { return static_cast<int>(threads_.size()); }

private:
    void places(int threads);   // the CPUs of each thread, chosen by the thread that makes the pool
    void settle(int i) const;   // thread i goes there
    void leader(uint32_t last);
    void worker();
    void serve(uint32_t number);
    void work(uint32_t epoch);
    bool idle_wait(std::atomic<uint32_t>& calls, uint32_t& seen);   // false: the pool closes

    CpuMail mail_;
    CpuExpertSizes z_;
    const CpuExpertKernel* k_;
    int64_t shift_;
    int gu_chunks_, dn_chunks_;   // pieces of one expert's gate+up and down
    struct FreeAligned { void operator()(float* p) const; };
    std::unique_ptr<float[], FreeAligned> xp_, h_;   // [rows][expanded x], [pairs][inner]
    // The next piece to take, the number of the request in the upper half and the pieces left in the lower
    alignas(64) std::atomic<uint64_t> next_gu_{0};
    alignas(64) std::atomic<uint64_t> next_dn_{0};
    alignas(64) std::atomic<int> left_gu_{0};
    alignas(64) std::atomic<int> left_dn_{0};
    alignas(64) std::atomic<uint32_t> epoch_{0};
    alignas(64) std::atomic<bool> on_{false};
    std::atomic<bool> close_{false};
    std::atomic<uint32_t> calls_{0};
    std::atomic<uint64_t> requests_{0}, experts_{0}, rows_{0}, ns_{0};
    std::vector<std::vector<int>> cpus_;   // [thread]; empty: anywhere the process may run
    std::vector<std::thread> threads_;
};

// Threads to use when nothing is asked: the processor's cores (not its hardware threads) but one, which waits for the card.
int cpu_pool_threads();

}  // namespace fp4::kern
