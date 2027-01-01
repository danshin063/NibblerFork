// ctxgrow_tests - a window that grows (src/engine/ctxgrow.h) with the experts' moves (ExpertMover::shrink), on a model of the card's
// memory byte range by byte range: no page may ever lie over an expert that is still read from the card, or over another page.
// CPU only, no model.
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "src/engine/ctxgrow.h"
#include "src/engine/expertmove.h"

using namespace fp4::engine;

namespace {
int g_checks = 0, g_fails = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}
constexpr double GiB = 1024.0 * 1024 * 1024;

// The sizes of Qwen3.8-Flash-Next on the CMP 170HX, `gap` bytes of other things between the experts and the pool.
void run(uint64_t gap, bool pool_first, uint64_t block, int start, int ceiling = 524288) {
    std::printf("gap %llu, pool %s the experts, blocks of %llu bytes, window %d\n", static_cast<unsigned long long>(gap), pool_first ? "before" : "behind",
                static_cast<unsigned long long>(block), start);
    const int L = 49, E = 512, N = L * E;
    std::mt19937 g(7);
    std::vector<uint8_t> on(static_cast<size_t>(N));
    for (auto& x : on) x = g() % 100 < 75;
    ExpertMover m(on, L, E, {1, 96, 0.9f, 1.f});
    GrowState s;
    s.map.block_bytes = block, s.map.page_bytes = 5570560, s.map.blocks = m.card_blocks(), s.map.pool_pages = start / 256 + 13;
    const uint64_t low = 0x7f0000000000ull;
    const uint64_t pool_bytes = static_cast<uint64_t>(s.map.pool_pages) * s.map.page_bytes;
    s.map.pool = pool_first ? low : low + static_cast<uint64_t>(s.map.blocks) * block + gap;
    s.map.experts = pool_first ? low + pool_bytes + gap : low;
    s.window = start, s.ceiling = ceiling, s.least_blocks = s.map.blocks / 2;
    // what every block holds
    std::vector<int> card(static_cast<size_t>(m.card_blocks()), -1), ram(static_cast<size_t>(m.ram_blocks()), -1);
    auto at = [&](ExpertMover::Place p) -> int& { return p.card ? card.at(static_cast<size_t>(p.block)) : ram.at(static_cast<size_t>(p.block)); };
    for (int e = 0; e < N; ++e) at(m.place(e)) = e;
    std::set<int> pages;
    for (int i = 0; i < s.map.pool_pages; ++i) pages.insert(s.map.first_id() + i);
    expect(s.map.first_id() >= 0 && s.map.low() >= 0 && s.map.ids() <= 1 << 20, "page numbers fit");
    double ram_free = 40 * GiB;
    const int reach = growth_reach(s, ram_free);
    bool window = true, apart = true, whole = true, within = true, hot = true;
    int steps = 0, last = s.window, want = 0;
    for (int w = start; w < reach; w = next_window(w, ceiling)) ++want;
    for (;; ++steps) {
        for (int k = 0; k < 20000; ++k) m.used(static_cast<int>(g() % L), static_cast<int>(std::min(g() % E, g() % E)));
        const auto moves = m.begin(4);
        for (const auto& x : moves) at(x.to) = at(x.from);
        m.commit();
        const GrowStep step = plan_growth(s, ram_free);
        if (!step) break;
        window &= step.window == next_window(last, s.ceiling) && step.window % 256 == 0;
        const auto sh = m.shrink(step.blocks);
        whole &= sh.ok && static_cast<int>(sh.out.size()) == step.moved;
        if (!sh.ok) break;
        ram.resize(ram.size() + sh.out.size(), -1);
        for (const auto& x : sh.out) at(x.to) = at(x.from);
        for (const auto& x : sh.within) at(x.to) = at(x.from);
        m.shrunk(sh);
        card.resize(static_cast<size_t>(step.blocks));
        for (int e = 0; e < N; ++e) whole &= at(m.place(e)) == e;
        const uint64_t cards_end = s.map.experts + static_cast<uint64_t>(m.card_blocks()) * block;
        for (int id = step.from; id < step.from + step.pages; ++id) {
            apart &= pages.insert(id).second;
            const uint64_t a = s.map.base() + static_cast<uint64_t>(id) * s.map.page_bytes;
            within &= a >= cards_end && a + s.map.page_bytes <= s.map.end();
        }
        ram_free -= step.ram;
        take_growth(s, step);
        hot &= s.pages() * 256 >= s.window && static_cast<int>(pages.size()) == s.pages();
        last = s.window;
    }
    expect(steps == want && steps >= 2 && window, "twice as large each time, whole pages");
    expect(whole, "every expert is found after every step, with moves between the steps");
    expect(within, "new pages lie behind the experts that stay and inside the room they left");
    expect(apart, "no page twice");
    expect(hot, "the pool holds the whole window");
    expect(reach == s.window, "the reach told beforehand is where it ends");
}
}  // namespace

int main() {
    {
        bool ok = true;
        int w = 8192;
        for (const int to : {16384, 32768, 65536, 131072, 262144, 262144}) ok &= (w = next_window(w, 262144)) == to;
        expect(ok, "the steps from 8K to 256K");
        expect(next_window(73728, 262144) == 147456 && next_window(147456, 262144) == 262144, "the steps from 72K");
    }
    for (const bool first : {false, true})
        for (const uint64_t gap : {0ull, 256ull, 123456768ull}) run(gap, first, 2793472, 73728);
    for (const bool first : {false, true}) run(4096, first, 2793472, 8192, 262144);
    run(4096, false, 2793472, 204800);
    run(4096, false, 6000000, 73728);   // blocks larger than a page
    {
        GrowState s;
        s.map.block_bytes = 2793472, s.map.page_bytes = 5570560, s.map.blocks = 20000, s.map.pool_pages = 301;
        s.map.experts = 1ull << 40, s.map.pool = s.map.experts + 20000ull * 2793472;
        s.window = 73728, s.ceiling = 524288, s.least_blocks = 10000;
        const GrowStep a = plan_growth(s, 100 * GiB);
        expect(a && plan_growth(s, 4 * GiB + a.ram) && plan_growth(s, 4 * GiB + a.ram - 1).stop == GrowStop::ram, "4 GiB of the RAM stay free, to the byte");
        expect(growth_reach(s, 3 * GiB) == 73728, "no RAM, no growth");
        s.keep_ram = 0;
        expect(static_cast<bool>(plan_growth(s, a.ram)), "--ctx-ram-gib 0");
        s.least_blocks = 20000;
        expect(plan_growth(s, 100 * GiB).stop == GrowStop::card, "the card keeps its least number of experts");
        s.map.pool_pages = 2061;
        expect(growth_reach(s, 100 * GiB) == 524288 && plan_growth(s, 100 * GiB).moved == 0, "a pool that is large enough: nothing moves");
        s.map.blocks = 0, s.map.pool_pages = 700, s.least_blocks = 0;
        expect(s.map.first_id() == 0 && s.map.ids() == 700 && growth_reach(s, 100 * GiB) == 147456, "no experts in RAM: as far as the pool goes");
        s.off = true;
        expect(!plan_growth(s, 100 * GiB), "after a failure: off");
        s = GrowState{};
        expect(!plan_growth(s, 100 * GiB), "a fixed window never grows");
    }
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0;
}
