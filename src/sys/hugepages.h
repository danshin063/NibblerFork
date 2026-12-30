// hugepages.h - memory in pages of 2 MiB where Linux has them to give (transparent huge pages: no root, no reserved pool). A processor
// that reads gigabytes once looks up 512 times fewer addresses. Header only, Linux only, as linux.h.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include <sys/mman.h>

#include "src/sys/linux.h"

namespace fp4::sys {

inline constexpr size_t kHugePage = size_t{2} << 20;

// Zeroed private memory, every page of it there. `at` starts on 2 MiB and has whole huge pages' length.
struct Pages {
    void* at = nullptr;
    size_t bytes = 0;     // to give back
    size_t in_huge = 0;   // of them in pages of 2 MiB, as the system says
};

// Bytes of [at, at + bytes) in huge pages (/proc/self/smaps; a neighbour the system merged with it may count too).
inline size_t huge_bytes(const void* at, size_t bytes) {
    const auto lo = reinterpret_cast<uintptr_t>(at), hi = lo + bytes;
    size_t sum = 0;
    if (std::FILE* f = std::fopen("/proc/self/smaps", "r")) {
        char line[512];
        bool in = false;
        while (std::fgets(line, sizeof line, f)) {
            unsigned long long a, b, kb;
            if (std::sscanf(line, "%llx-%llx ", &a, &b) == 2) in = a < hi && b > lo;
            else if (in && std::sscanf(line, "AnonHugePages: %llu kB", &kb) == 1) sum += static_cast<size_t>(kb) << 10;
        }
        std::fclose(f);
    }
    return std::min(sum, bytes);
}

inline void unmap(const Pages& p) noexcept {
    if (p.at) munmap(p.at, p.bytes);
}

// huge false: pages of 4 KiB, to compare. at nullptr: the system has no such memory.
inline Pages map_pages(size_t bytes, bool huge = true) {
    Pages p;
    p.bytes = (bytes + kHugePage - 1) & ~(kHugePage - 1);
    void* const raw = mmap(nullptr, p.bytes + kHugePage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) return {};
    auto* const from = static_cast<uint8_t*>(raw);
    const size_t before = (kHugePage - reinterpret_cast<uintptr_t>(raw) % kHugePage) % kHugePage;
    if (before) munmap(from, before);
    if (before != kHugePage) munmap(from + before + p.bytes, kHugePage - before);
    auto* const at = from + before;
    p.at = at;
    (void)madvise(at, p.bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);   // refused where the kernel has none: 4 KiB then
    // The first touch makes the page, and zeroing takes a while: several threads, on any core
    const size_t pages = p.bytes / kHugePage;
    const int n = static_cast<int>(std::min<size_t>(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u), pages));
    std::vector<std::thread> threads;
    for (int t = 0; t < n; ++t)
        threads.emplace_back([=] {
            run_anywhere();
            const size_t a = pages * static_cast<size_t>(t) / static_cast<size_t>(n), b = pages * static_cast<size_t>(t + 1) / static_cast<size_t>(n);
            for (size_t i = a * kHugePage; i < b * kHugePage; i += 4096) static_cast<volatile uint8_t*>(at)[i] = 0;
        });
    for (std::thread& t : threads) t.join();
    if (huge) p.in_huge = huge_bytes(at, p.bytes);
    return p;
}

}  // namespace fp4::sys
