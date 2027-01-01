// ctxgrow.h - a context window that grows while the server runs (--ctx-max; the CMP 170HX build): when a conversation reaches the
// window's end, or running conversations fill the KV pool, the window doubles, up to a ceiling (8,192 -> 16,384 -> ... -> 262,144).
//   where the room comes from  the KV pool's new pages take the end of the card's block of routed experts; the experts that lose
//             their place go to new pinned RAM and are computed there like the others that never fitted (core.cpp grow())
//   the RAM   a step is made only if GrowState::keep_ram bytes (4 GiB, --ctx-ram-gib) of the RAM stay free after it; else the window stays and the request is
//             refused, or its answer ends, as at the end of a fixed window
//   the pool  its pages are addressed as base + id * page bytes. The base is moved down so that every page that may ever be added
//             has an id >= 0 already at the start: the kernels, whose graphs hold the base, never change. Ids between the experts'
//             block and the pool exist but are never handed out
// Where an expert lives never changes a bit of a card kernel's answer; the CPU's sums differ in their last bits (docs/cmp170hx.md 8).
// Pure arithmetic, no GPU: tests/engine/ctxgrow_tests.cpp.
#pragma once

#include <algorithm>
#include <cstdint>

namespace fp4::engine {

inline constexpr double kGrowKeepGiB = 4.0;                          // of the RAM stay free after a step
inline constexpr int kGrowSparePages = 13;                           // pages of the pool beyond one whole window (server.sh, small_kv)
inline constexpr int kGrowTokens = 256;                              // tokens of a page; the window is a multiple of it

inline int next_window(int window, int ceiling) {
    const int64_t w = (static_cast<int64_t>(window) * 2 + kGrowTokens - 1) / kGrowTokens * kGrowTokens;
    return static_cast<int>(std::min<int64_t>(w, ceiling));
}

// The card's memory: `blocks` experts of block_bytes from `experts` on, the pool of pool_pages x page_bytes at `pool`.
struct GrowMap {
    uint64_t experts = 0, block_bytes = 0, pool = 0, page_bytes = 0;
    int blocks = 0, pool_pages = 0;

    // blocks 0: nothing to take, the pool alone
    uint64_t base() const {
        if (!blocks || experts >= pool) return pool;
        return pool - (pool - experts) / page_bytes * page_bytes;
    }
    int first_id() const { return static_cast<int>((pool - base()) / page_bytes); }   // of the pool's own pages
    uint64_t end() const { return experts + static_cast<uint64_t>(blocks) * block_bytes; }
    // ids of the pages that lie whole in the experts' block: [low(), high())
    int low() const { return blocks ? static_cast<int>((std::max(experts, base()) - base() + page_bytes - 1) / page_bytes) : 0; }
    int high() const { return blocks && end() > base() ? std::max(low(), static_cast<int>((end() - base()) / page_bytes)) : low(); }
    int ids() const { return std::max(first_id() + pool_pages, high()); }
    // experts' blocks that stay whole when the pages from id `from` on are the pool's
    int blocks_below(int from) const {
        if (from >= high()) return blocks;
        return static_cast<int>((base() + static_cast<uint64_t>(from) * page_bytes - experts) / block_bytes);
    }
};

// What has been taken so far; a copy of it answers reach() on any thread.
struct GrowState {
    GrowMap map;
    int window = 0, ceiling = 0;
    int taken = 0;        // pages of the experts' block that are the pool's now
    int least_blocks = 0; // so many experts' blocks stay on the card
    double keep_ram = kGrowKeepGiB * 1024 * 1024 * 1024;
    bool off = false;     // a step failed for a reason that will not pass

    int pages() const { return map.pool_pages + taken; }
    int blocks() const { return map.blocks_below(map.high() - taken); }
};

enum class GrowStop { none, ceiling, card, ram, off };

struct GrowStep {
    GrowStop stop = GrowStop::none;
    int window = 0;       // after the step
    int pages = 0;        // new pages: ids [from, from + pages)
    int from = 0;
    int blocks = 0;       // experts' blocks left on the card
    int moved = 0;        // experts that go to the RAM
    double ram = 0;       // bytes of new pinned RAM
    explicit operator bool() const { return stop == GrowStop::none; }
};

inline GrowStep plan_growth(const GrowState& s, double ram_free) {
    GrowStep g;
    g.window = s.window, g.blocks = s.blocks();
    const auto stopped = [&](GrowStop why) { return g.stop = why, g; };
    if (s.off) return stopped(GrowStop::off);
    if (s.window >= s.ceiling) return stopped(GrowStop::ceiling);
    const int to = next_window(s.window, s.ceiling);
    const int pages = std::max(0, to / kGrowTokens + kGrowSparePages - s.pages());
    const int from = s.map.high() - s.taken - pages;
    if (pages > 0 && from < s.map.low()) return stopped(GrowStop::card);
    const int left = pages > 0 ? s.map.blocks_below(from) : s.blocks();
    if (pages > 0 && left < s.least_blocks) return stopped(GrowStop::card);
    const int moved = s.blocks() - left;
    const double ram = static_cast<double>(moved) * static_cast<double>(s.map.block_bytes);
    if (ram_free - ram < s.keep_ram) return stopped(GrowStop::ram);
    g.window = to, g.pages = pages, g.from = from, g.blocks = left, g.moved = moved, g.ram = ram;
    return g;
}

inline void take_growth(GrowState& s, const GrowStep& g) { s.window = g.window, s.taken += g.pages; }

// The window that the steps possible with this much free RAM lead to: what a request may ask for now.
inline int growth_reach(GrowState s, double ram_free) {
    for (GrowStep g = plan_growth(s, ram_free); g; g = plan_growth(s, ram_free)) ram_free -= g.ram, take_growth(s, g);
    return s.window;
}

}  // namespace fp4::engine
