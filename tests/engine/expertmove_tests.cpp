// expertmove_tests - the experts' moves between card and RAM (src/engine/expertmove.h) against a model of the two memories: every
// block holds the number of the expert it was filled with, so a wrong address, a copy over a live block or a lost expert shows.
// Then made-up conversations whose favourite experts change: do the moves pay? CPU only, no model.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include <set>

#include "src/engine/expertmove.h"

using namespace fp4::engine;

namespace {
int g_checks = 0, g_fails = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}

struct Memories {
    std::vector<int> card, ram;
    explicit Memories(const ExpertMover& m, int n) : card(static_cast<size_t>(m.card_blocks()), -1), ram(static_cast<size_t>(m.ram_blocks()), -1) {
        for (int e = 0; e < n; ++e) at(m.place(e)) = e;
    }
    int& at(ExpertMover::Place p) { return p.card ? card.at(static_cast<size_t>(p.block)) : ram.at(static_cast<size_t>(p.block)); }
    bool right(const ExpertMover& m, int n) {
        for (int e = 0; e < n; ++e)
            if (at(m.place(e)) != e) return false;
        return true;
    }
};

// Conversations: each has its own favourites in every layer (weights 1 / rank^s over a shuffled order that is partly shared).
struct Talk {
    std::vector<std::vector<int>> order;
    Talk(int layers, int experts, std::mt19937& g, const Talk* base) {
        for (int l = 0; l < layers; ++l) {
            std::vector<int> o(static_cast<size_t>(experts));
            if (base) o = base->order[static_cast<size_t>(l)];
            else std::iota(o.begin(), o.end(), 0), std::shuffle(o.begin(), o.end(), g);
            if (base)   // half of the experts change their rank
                for (int k = 0; k < experts / 4; ++k) std::swap(o[g() % o.size()], o[g() % o.size()]);
            order.push_back(o);
        }
    }
};
}  // namespace

int main() {
    const int L = 48, E = 512, N = L * E, K = 10;
    std::mt19937 g(5);
    auto plan = [&](double share) {
        std::vector<uint8_t> c(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) c[static_cast<size_t>(i)] = i % E < share * E;
        return c;
    };
    {   // the bookkeeping, with moves in every round and some rounds cancelled
        ExpertMover m(plan(0.7), L, E, {1, 8, 0.9f, 0.5f});
        Memories mem(m, N);
        bool right = true, live = true, pairs = true;
        for (int r = 0; r < 3000; ++r) {
            for (int k = 0; k < 400; ++k) m.used(static_cast<int>(g() % L), static_cast<int>(std::min(g() % E, g() % E) + r / 8) % E);
            const auto mv = m.begin();
            std::set<std::pair<bool, int>> held;
            for (int e = 0; e < N && r % 50 == 0; ++e) held.insert({m.place(e).card, m.place(e).block});
            size_t in = 0;
            for (const auto& x : mv) {
                if (r % 50 == 0) live &= !held.contains({x.to.card, x.to.block});   // never over a block in use
                in += x.to.card;
                mem.at(x.to) = mem.at(x.from);
            }
            pairs &= in * 2 == mv.size() && mv.size() <= 16;
            right &= mem.right(m, N);   // the old addresses still hold while the copies are under way
            if (r % 7 == 3) m.cancel();
            else m.commit();
            right &= mem.right(m, N);
        }
        expect(m.moved() > 1000, "experts moved");
        expect(right, "every expert is found at its address before, during and after a round");
        expect(live, "a copy never goes over a block in use");
        expect(pairs, "as many in as out, at most the limit");
    }
    {
        ExpertMover all(plan(1.0), L, E), none(plan(0.0), L, E);
        for (int r = 0; r < 20; ++r) all.used(3, 5), none.used(3, 5);
        bool quiet = true;
        for (int r = 0; r < 20; ++r) quiet &= all.begin().empty() && none.begin().empty();
        expect(quiet && all.card_blocks() == N && none.ram_blocks() == N, "all on the card, or none: no moves, no spare blocks");
        ExpertMover one(plan(0.5), L, E, {1, 8, 1.f, 1.5f});
        one.used(0, 511);
        expect(one.begin().empty(), "one use is not enough to move");
        one.used(0, 511);
        const bool first = one.begin().size() == 2;
        expect(first && one.begin().empty(), "two uses are; no second round before the first has landed");
        // expert 0 (card) in every token of an earlier run, 1 (card) and 511 (RAM) never; now 511 three times
        std::vector<uint64_t> before(static_cast<size_t>(N), 0);
        before[0] = 1000, before[1] = 0;
        for (int i = 2; i < 256; ++i) before[static_cast<size_t>(i)] = 500;
        for (int l = 1; l < L; ++l)
            for (int e = 0; e < 256; ++e) before[static_cast<size_t>(l * E + e)] = 500;
        ExpertMover s(plan(0.5), L, E, {4, 8, 0.92f, 1.5f});
        s.seed(before, K);
        for (int r = 0; r < 3; ++r) s.used(0, 511);
        expect(s.begin(3).empty(), "a window of 3 rows is 3 rounds: not due yet");
        const auto mv = s.begin(1);
        expect(mv.size() == 2 && mv[0].expert == 511 && mv[1].expert == 1, "counts of earlier runs protect the experts they saw");
    }
    {   // the text ahead is known: its experts come in, and the coldest that it does not need go out
        ExpertMover s(plan(0.5), L, E, {4, 8, 0.92f, 1.5f, 3.f});
        for (int l = 0; l < L; ++l)
            for (int e = 0; e < 256; ++e)
                for (int k = 0; k < (e < 8 ? 2 : 3); ++k) s.used(l, e);   // 0 .. 7 are the coldest on the card
        std::vector<uint16_t> t(static_cast<size_t>((L - 1) * K), 0xFFFF);   // the last layer is not known
        for (int k = 0; k < K; ++k) t[static_cast<size_t>(k)] = static_cast<uint16_t>(k < 4 ? k : 296 + k);   // layer 0: 0 .. 3 and 300 .. again
        s.ahead_start();
        for (int r = 0; r < 20; ++r) s.ahead(t, K, 3.f);
        expect(s.due(4) && !s.due(3), "due after four rows");
        const auto mv = s.begin(4);
        bool in = mv.size() == 2 * static_cast<size_t>(K - 4), out = in;
        for (const auto& x : mv) in &= !x.to.card || (x.expert >= 300 && x.expert < 296 + K), out &= x.to.card || (x.expert % E < 8 && x.expert >= 4 && x.expert < (L - 1) * E);
        expect(in && out, "what the text ahead chose comes in; what it needs too, and a layer nobody knows, stays");
        s.commit(), s.ahead_start();
        const auto back = s.begin(4);
        bool same = back.size() == 2 * static_cast<size_t>(K - 4);
        for (const auto& x : back) same &= x.to.card ? x.expert % E < 8 && x.expert < (L - 1) * E : x.expert >= 300 && x.expert < 296 + K;
        expect(same, "forgotten: the heat alone decides, and trades them back");
    }
    {   // a prompt chunk's counts at once against the same choices as single rounds
        const std::vector<uint8_t> c = plan(0.5);
        const MovePolicy p{4, 32, 0.92f, 1.5f};
        ExpertMover a(c, L, E, p), b(c, L, E, p);
        std::vector<uint64_t> before(static_cast<size_t>(N));
        for (auto& x : before) x = g() % 1000;
        a.seed(before, K), b.seed(before, K);
        // expert e of a layer is chosen in every (e % 97 + 2)th row; the last layer does not run
        const int rows = 4096;
        std::vector<int32_t> n(static_cast<size_t>(N), 0);
        for (int r = 0; r < rows; ++r) {
            for (int l = 0; l < L - 1; ++l)
                for (int e = 0; e < E; ++e)
                    if ((r + e) % (e % 97 + 2) == 0) a.used(l, e), ++n[static_cast<size_t>(l * E + e)];
            a.begin(), a.cancel();
        }
        b.used_chunk(n, rows);
        expect(a.hits() == b.hits() && a.misses() == b.misses() && std::equal(a.counts().begin(), a.counts().end(), b.counts().begin()), "a chunk's counts add up like single rounds");
        const auto ma = a.more(), mb = b.more();
        std::set<int> ia, ib;
        for (const auto& x : ma) if (x.to.card) ia.insert(x.expert % E % 97);
        for (const auto& x : mb) if (x.to.card) ib.insert(x.expert % E % 97);
        expect(ma.size() == 64 && mb.size() == 64 && *ib.rbegin() <= 4 && *ia.rbegin() <= 4, "the same kind of experts move: the most used ones");
        expect(b.more().empty(), "no second round before the first has landed");
        size_t rounds = 1, last = 0, layer = 0;
        for (b.commit(); rounds < 1000; ++rounds, b.commit()) {
            const auto mv = b.more();
            if (mv.empty()) break;
            last = mv.size();
            for (const auto& x : mv) layer += x.expert / E == L - 1 && !x.to.card;
        }
        std::printf("    %zu rounds until every place is right (last one: %zu moves), %zu experts of the layer that did not run left the card\n", rounds, last, layer);
        expect(rounds < 1000, "the moves come to an end");
    }
    {   // what a chunk copies ahead: by the counts, only from RAM, likeliest first; the ring of blocks
        ExpertMover m(plan(0.5), L, E);
        std::vector<int> w;
        m.likely(7, 1024, K, {}, 0.3, 1000, &w);
        expect(w.size() == 256 && *std::min_element(w.begin(), w.end()) == 256, "nothing known: every expert of the layer in RAM");
        std::vector<uint64_t> before(static_cast<size_t>(N), 0);
        for (int e = 0; e < E; ++e) before[static_cast<size_t>(7 * E + e)] = e < 300 ? 1000 : e < 310 ? 5 : 0;
        m.likely(7, 1024, K, before, 0.3, 1000, &w);
        expect(w.size() == 44 && w[0] == 256 && w[43] == 299, "earlier counts: only those a chunk of this size will probably choose");
        for (int r = 0; r < 20; ++r) m.used(7, 500);
        m.likely(7, 1024, K, before, 0.3, 10, &w);
        expect(w.size() == 10 && w[0] == 500, "the newest text counts too, the likeliest come first, at most the limit");
        StageRing ring(100);
        bool safe = true, full = true;
        for (int chunk = 0; chunk < 50; ++chunk) {
            ring.start();
            std::vector<int> owner(100, -1);
            for (int l = 0; l < L; ++l) {
                const int n = static_cast<int>(g() % 101);
                int last = -1;
                for (int k = 0; k < n; ++k) {
                    const auto t = ring.take(l);
                    safe &= t.after == owner[static_cast<size_t>(t.block)] && t.after < l;
                    full &= t.after >= last;   // the waits come in order
                    last = t.after, owner[static_cast<size_t>(t.block)] = l;
                }
            }
        }
        expect(safe, "a block is written over only after the kernels of the layer that held it, never the asking layer's own");
        expect(full, "a layer's waits come in ascending order");
        // the first two layers' experts copied beside the chunk before (core.cpp run_layers): their blocks hold until those layers ended
        StageRing two(100);
        std::vector<std::pair<int, int>> pre;   // block, layer
        bool kept = true, own = true;
        for (int chunk = 0; chunk < 200; ++chunk) {
            two.start();
            std::vector<int> owner(100, -1);
            for (const auto& [b, l] : pre) two.keep(b, l), owner[static_cast<size_t>(b)] = l;
            int room = 100 - static_cast<int>(pre.size());
            for (int l = 0; l < L; ++l) {
                int n = static_cast<int>(g() % 101);
                if (l < 2) n = std::min(n, room), room -= n;
                for (int k = 0; k < n; ++k) {
                    const auto t = two.take(l);
                    kept &= t.after == owner[static_cast<size_t>(t.block)] && t.after < l;
                    owner[static_cast<size_t>(t.block)] = l;
                }
            }
            pre.clear();
            int most = 75;
            for (int l = 0; l < 2; ++l) {
                const int n = static_cast<int>(g() % static_cast<unsigned>(most + 1));
                most -= n;
                for (int k = 0; k < n; ++k) {
                    const auto t = two.take(L);
                    own &= t.after < L && t.after == owner[static_cast<size_t>(t.block)];
                    owner[static_cast<size_t>(t.block)] = L, pre.emplace_back(t.block, l);
                }
            }
        }
        expect(kept, "blocks filled beside the chunk before are written over only after their layer");
        expect(own, "and they take only blocks whose layer in this chunk is known");
    }
    // The milliseconds per token that PCIe costs: 0.45 for an expert read from RAM, 0.45 for a pair moved
    std::printf("  simulated conversations, 12 of 400 tokens each (made-up routing, not a measurement):\n");
    for (const double share : {0.70, 0.95}) {
        double cost[3] = {}, hit[3] = {}, plan_ms = 0;
        for (int v = 0; v < 3; ++v) {   // fixed; moving; moving, started with the counts of the one before
            static std::vector<uint64_t> learned;
            std::vector<uint8_t> c = plan(share);
            if (v == 2) {
                std::vector<int> o(static_cast<size_t>(N));
                std::iota(o.begin(), o.end(), 0);
                std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return learned[static_cast<size_t>(a)] > learned[static_cast<size_t>(b)]; });
                const int n = std::accumulate(c.begin(), c.end(), 0);
                std::fill(c.begin(), c.end(), 0);
                for (int k = 0; k < n; ++k) c[static_cast<size_t>(o[static_cast<size_t>(k)])] = 1;
            }
            MovePolicy p;
            if (v == 0) p.swaps = 0;
            ExpertMover m(c, L, E, p);
            std::mt19937 h(11);
            const Talk base(L, E, h, nullptr);
            std::vector<double> w(static_cast<size_t>(E));
            for (int i = 0; i < E; ++i) w[static_cast<size_t>(i)] = 1.0 / std::pow(i + 5.0, 0.9);
            std::discrete_distribution<int> rank(w.begin(), w.end());
            double ms = 0;
            int tokens = 0;
            for (int t = 0; t < 12; ++t) {
                const Talk talk(L, E, h, &base);
                for (int tok = 0; tok < 400; ++tok, ++tokens) {
                    for (int l = 0; l < L; ++l) {
                        int got[K], n = 0;
                        while (n < K) {
                            const int e = talk.order[static_cast<size_t>(l)][static_cast<size_t>(rank(h))];
                            if (std::find(got, got + n, e) == got + n) got[n++] = e, m.used(l, e);
                        }
                    }
                    const auto a = std::chrono::steady_clock::now();
                    const size_t mv = m.begin().size();
                    m.commit();
                    plan_ms = std::max(plan_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
                    ms += 0.45 * static_cast<double>(mv) / 2;
                }
            }
            ms += 0.45 * static_cast<double>(m.misses());
            cost[v] = ms / tokens, hit[v] = 100.0 * static_cast<double>(m.hits()) / static_cast<double>(m.hits() + m.misses());
            learned.assign(m.counts().begin(), m.counts().end());
        }
        std::printf("    %.0f %% on the card: fixed %.1f %% hits, %.1f ms per token; moving %.1f %%, %.1f ms; with the counts of the last run %.1f %%, %.1f ms\n",
                    100 * share, hit[0], cost[0], hit[1], cost[1], hit[2], cost[2]);
        expect(cost[1] < cost[0] && cost[2] < cost[1], "moving costs less than it saves; the counts of the last run help");
        std::printf("    choosing a round: at most %.2f ms of the host\n", plan_ms);
    }
    {
        const std::string f = (std::filesystem::temp_directory_path() / ("expert-counts-" + std::to_string(std::random_device{}()))).string();
        std::vector<uint64_t> c(static_cast<size_t>(N));
        for (auto& x : c) x = g();
        expect(bool(save_expert_counts(f, L, E, c)) && load_expert_counts(f, L, E).value_or(std::vector<uint64_t>{}) == c, "counts saved and read again");
        expect(!load_expert_counts(f, 40, 256), "counts of another model are refused");
        std::filesystem::resize_file(f, 5000);
        expect(!load_expert_counts(f, L, E) && !load_expert_counts(f + ".none", L, E), "a damaged or missing file is an error");
        std::filesystem::remove(f);
    }
    {   // lent blocks: what a kernel would read through the table is always the right expert
        std::mt19937 r(77);
        std::vector<uint8_t> card(static_cast<size_t>(N));
        for (auto& x : card) x = r() % 100 < 70;
        ExpertMover m(card, L, E, {.every = 4, .swaps = 24});
        const int B = 300;
        m.lend(B);
        std::vector<int> on_card(static_cast<size_t>(m.card_blocks()), -1), in_ram(static_cast<size_t>(m.ram_blocks()), -1), lent(static_cast<size_t>(B), -1);
        struct At { int kind, block; };   // 0 RAM, 1 card, 2 lent
        std::vector<At> table(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            const auto p = m.place(i);
            (p.card ? on_card : in_ram)[static_cast<size_t>(p.block)] = i, table[static_cast<size_t>(i)] = {p.card, p.block};
        }
        bool good = true, once = true, none = true;
        int most = 0, swapped = 0, closed = 0;
        std::vector<int> dropped;
        for (int step = 0; step < 4000; ++step) {
            for (int i = 0; i < N && good; ++i) {
                const At a = table[static_cast<size_t>(i)];
                good = (a.kind == 0 ? in_ram : a.kind == 1 ? on_card : lent)[static_cast<size_t>(a.block)] == i;
            }
            for (int k = 0; k < 200; ++k) m.used(static_cast<int>(r() % static_cast<unsigned>(L)), static_cast<int>((r() % 64 + r() % 64 + static_cast<unsigned>(step) / 500 * 40) % static_cast<unsigned>(E)));
            const auto mv = m.begin(1 + static_cast<int>(r() % 6));
            for (const auto& x : mv) (x.to.card ? on_card : in_ram)[static_cast<size_t>(x.to.block)] = x.expert;   // spare blocks: free to write
            if (r() % 3) {   // the moves have landed
                for (const auto& x : m.under_way()) table[static_cast<size_t>(x.expert)] = {x.to.card, x.to.block};
                m.commit();
            }
            if (r() % 97 == 0) {   // a prompt
                for (const int e : m.lend_end()) table[static_cast<size_t>(e)] = {0, m.place(e).block};
                std::fill(lent.begin(), lent.end(), -7), ++closed;
                none = none && m.lent() == 0;
                continue;
            }
            if (!m.lending().empty() && r() % 2) {
                for (const auto& c : m.lending()) table[static_cast<size_t>(c.expert)] = {2, c.block};
                m.lend_land();
            }
            if (m.lending().empty()) {
                const auto cp = m.lend_pick(40, &dropped);
                for (const int e : dropped) table[static_cast<size_t>(e)] = {0, m.place(e).block}, ++swapped;
                for (const auto& c : cp) once = once && !m.place(c.expert).card, lent[static_cast<size_t>(c.block)] = c.expert;
            }
            most = std::max(most, m.lent());
        }
        expect(good, "lent blocks: every address holds its expert at every step, beside the moves");
        expect(once && none, "only experts in RAM get a copy; a prompt takes all of them back");
        expect(most == B && swapped > 100 && closed > 10, "the blocks fill up and hotter experts replace colder copies");
    }
    std::printf("expertmove_tests: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0;
}
