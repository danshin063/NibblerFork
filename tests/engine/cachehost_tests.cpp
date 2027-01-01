// cachehost_tests - the conversation cache (src/engine/cache.cpp) with its host tier, on a Core made of arrays: pages hold the tokens
// that were read into them, copies to and from RAM end some calls after they were queued, as on the card. Requests follow
// Batch::prepare_read and open_read. What the cache brings back must be the conversation's own tokens. CPU only, no model.
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "src/engine/cache.h"
#include "src/engine/core.h"

namespace fp4::engine {

constexpr int kPage = 256, kSnapBlocks = 23;

struct Core::Impl {
    struct Snap { SnapshotInfo info; uint64_t sum = 0; };
    struct Slot { std::vector<int> pages; int pos = 0; uint64_t sum = 0; };
    std::vector<std::vector<int32_t>> page, block;
    std::vector<int> refs, free;
    std::vector<Snap> snap;
    std::vector<uint64_t> block_sum;
    std::vector<Slot> slot;
    uint64_t fences = 0, done = 0;
    int polls = 0, grow_by = 0, grows = 0;
    GrowState growth;
};

static Core::Impl* g_last = nullptr;
Core::Core(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Core::~Core() = default;
// slots, snapshots; kv_gib: pages; host_cache_gib: blocks; grow_context: pages a step adds, two steps at most
std::unique_ptr<Core> Core::open(const CoreOptions& o, std::string*, OpenInfo*) {
    auto m = std::make_unique<Impl>();
    m->page.resize(static_cast<size_t>(o.kv_gib)), m->refs.resize(m->page.size());
    for (int i = static_cast<int>(m->page.size()); i-- > 0;) m->free.push_back(i);
    m->block.resize(static_cast<size_t>(o.host_cache_gib)), m->block_sum.resize(m->block.size());
    m->snap.resize(static_cast<size_t>(o.snapshots)), m->slot.resize(static_cast<size_t>(o.slots));
    g_last = m.get();
    m->grow_by = o.grow_context, m->growth.ceiling = o.grow_context ? 1 : 0;
    return std::unique_ptr<Core>(new Core(std::move(m)));
}
const GrowState& Core::growth() const { return impl_->growth; }
bool Core::grow(bool, bool* grown, std::string*) {
    *grown = impl_->grow_by > 0 && impl_->grows < 2;
    if (!*grown) return true;
    ++impl_->grows;
    for (int i = 0; i < impl_->grow_by; ++i) impl_->free.push_back(static_cast<int>(impl_->page.size())), impl_->page.emplace_back(), impl_->refs.push_back(0);
    return true;
}
int Core::position(int s) const { return impl_->slot[static_cast<size_t>(s)].pos; }
int Core::kv_free_pages() const { return static_cast<int>(impl_->free.size()); }
std::span<const int> Core::slot_pages(int s) const { return impl_->slot[static_cast<size_t>(s)].pages; }
void Core::retain_pages(std::span<const int> p) { for (int x : p) ++impl_->refs.at(static_cast<size_t>(x)); }
void Core::release_pages(std::span<const int> p) {
    for (int x : p) if (--impl_->refs.at(static_cast<size_t>(x)) == 0) impl_->free.push_back(x), impl_->page[static_cast<size_t>(x)].clear();
}
int Core::page_refs(int p) const { return impl_->refs.at(static_cast<size_t>(p)); }
std::vector<int> Core::take_pages(int n) {
    std::vector<int> r;
    for (; n > 0 && !impl_->free.empty(); --n) r.push_back(impl_->free.back()), impl_->free.pop_back(), impl_->refs[static_cast<size_t>(r.back())] = 1;
    return r;
}
bool Core::reset(int s, std::string*) {
    Impl::Slot& v = impl_->slot[static_cast<size_t>(s)];
    release_pages(v.pages);
    v = {};
    return true;
}
int Core::host_blocks() const { return static_cast<int>(impl_->block.size()); }
size_t Core::host_block_bytes() const { return 1; }
int Core::host_snapshot_blocks() const { return kSnapBlocks; }
bool Core::host_put_pages(std::span<const int> p, std::span<const int> b, std::string*) {
    for (size_t i = 0; i < p.size(); ++i) impl_->block.at(static_cast<size_t>(b[i])) = impl_->page.at(static_cast<size_t>(p[i]));
    return p.size() == b.size();
}
bool Core::host_get_pages(std::span<const int> b, std::span<const int> p, std::string*) {
    for (size_t i = 0; i < p.size(); ++i) impl_->page.at(static_cast<size_t>(p[i])) = impl_->block.at(static_cast<size_t>(b[i]));
    return p.size() == b.size();
}
bool Core::host_put_snapshot(int e, std::span<const int> b, std::string*) { return impl_->block_sum.at(static_cast<size_t>(b[0])) = impl_->snap.at(static_cast<size_t>(e)).sum, true; }
bool Core::host_get_snapshot(std::span<const int> b, const SnapshotInfo& i, int e, std::string*) { return impl_->snap.at(static_cast<size_t>(e)) = {i, impl_->block_sum.at(static_cast<size_t>(b[0]))}, true; }
bool Core::host_fence(uint64_t* f, std::string*) { return *f = ++impl_->fences, true; }
bool Core::host_done(uint64_t f) {
    if (f > impl_->done && ++impl_->polls % 3 == 0) ++impl_->done;
    return f <= impl_->done;
}
bool Core::host_wait(uint64_t f, std::string*) { return impl_->done = std::max(impl_->done, f), true; }
int Core::snapshot_count() const { return static_cast<int>(impl_->snap.size()); }
SnapshotInfo Core::snapshot_info(int e) const { return impl_->snap.at(static_cast<size_t>(e)).info; }
bool Core::snapshot_save(int s, int e, std::string*) {
    const Impl::Slot& v = impl_->slot[static_cast<size_t>(s)];
    Impl::Snap& x = impl_->snap.at(static_cast<size_t>(e));
    x.info.valid = true, x.info.pos = v.pos, x.sum = v.sum;
    return true;
}
bool Core::snapshot_save_staged(int s, int e, std::string* err) { return snapshot_save(s, e, err); }
bool Core::resume(int s, int e, std::span<const int32_t> history, std::span<const int> pages, bool adopt, std::string* error) {
    if (!reset(s, error)) return false;
    Impl::Slot& v = impl_->slot[static_cast<size_t>(s)];
    const Impl::Snap& x = impl_->snap.at(static_cast<size_t>(e));
    v.pos = x.info.pos, v.sum = x.sum;
    const size_t full = static_cast<size_t>(v.pos / kPage), need = static_cast<size_t>((v.pos + kPage - 1) / kPage);
    if (history.size() < static_cast<size_t>(v.pos) || pages.size() < need) return *error = "resume: too few pages", false;
    // as Core::Impl::resume: the last page is copied if it is partly filled and shared
    v.pages.assign(pages.begin(), pages.begin() + static_cast<std::ptrdiff_t>(need));
    if (!adopt) retain_pages(v.pages);
    else release_pages(pages.subspan(need));
    if (need > full && page_refs(v.pages.back()) > 1) {
        const std::vector<int> n = take_pages(1);
        if (n.empty()) {
            release_pages(v.pages), v = {};
            return *error = "resume: the pool is full", false;
        }
        impl_->page[static_cast<size_t>(n[0])] = impl_->page[static_cast<size_t>(v.pages.back())];
        release_pages(std::span<const int>(v.pages).last(1));
        v.pages.back() = n[0];
    }
    return true;
}

// what a request reads: tokens into the slot's pages
bool test_read(Core& c, Core::Impl& m, int s, std::span<const int32_t> ids) {
    Core::Impl::Slot& v = m.slot[static_cast<size_t>(s)];
    while (static_cast<int>(v.pages.size()) * kPage < static_cast<int>(ids.size())) {
        const std::vector<int> n = c.take_pages(1);
        if (n.empty()) return false;
        v.pages.push_back(n[0]);
    }
    for (; v.pos < static_cast<int>(ids.size()); ++v.pos) {
        auto& p = m.page[static_cast<size_t>(v.pages[static_cast<size_t>(v.pos / kPage)])];
        p.resize(static_cast<size_t>(v.pos % kPage));   // a restart inside a page writes over the rest
        p.push_back(ids[static_cast<size_t>(v.pos)]), v.sum = v.sum * 31 + static_cast<uint64_t>(ids[static_cast<size_t>(v.pos)]);
    }
    return true;
}
bool test_holds(const Core::Impl& m, int s, std::span<const int32_t> ids) {
    const Core::Impl::Slot& v = m.slot[static_cast<size_t>(s)];
    uint64_t sum = 0;
    for (int i = 0; i < v.pos; ++i) {
        const auto& p = m.page[static_cast<size_t>(v.pages[static_cast<size_t>(i / kPage)])];
        if (i % kPage >= static_cast<int>(p.size()) || p[static_cast<size_t>(i % kPage)] != ids[static_cast<size_t>(i)]) return false;
        sum = sum * 31 + static_cast<uint64_t>(ids[static_cast<size_t>(i)]);
    }
    return sum == v.sum;
}
}  // namespace fp4::engine

using namespace fp4::engine;
namespace {
int g_checks = 0, g_fails = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}
using Ids = std::vector<int32_t>;
Ids make(int seed, int n) {
    std::mt19937 g(static_cast<unsigned>(seed));
    Ids v(static_cast<size_t>(n));
    for (auto& x : v) x = static_cast<int32_t>(g() % 100000);
    return v;
}
struct Rig {
    std::unique_ptr<Core> core;
    std::unique_ptr<ConvCache> cache;
    Core::Impl* impl = nullptr;
    std::string err;
    int grown = 0, refused = 0;
    bool right = true;
    Rig(int pages, int blocks, int snaps, int slots, int step);
    // Batch::prepare_read and open_read: how many tokens came from the cache, -1: no room. *conv: to close it with
    int begin(int slot, const Ids& ids, int* conv) {
        const int P = static_cast<int>(ids.size()), pages = (P + 32 + 255) / 256;
        for (;;) {
            bool ready = false;
            if (!cache->prepare(ids, P - 1, pages, &ready, &err)) return -1;
            if (ready && cache->wants() > core->kv_free_pages() && core->growth().ceiling > 0) {
                bool more = false;
                const int had = core->kv_free_pages();
                if (!core->grow(true, &more, &err)) return -1;
                if (more && core->kv_free_pages() > had) { ++grown; continue; }
            }
            if (ready) break;
            if (!cache->wait_copies(&err)) return -1;
        }
        const ConvCache::Match m = cache->find(ids, P - 1);
        *conv = cache->open(slot, ids, m, &err);
        if (*conv == -1) {   // the request fails; only a pool that cannot grow any more may do that
            bool more = false;
            if (core->kv_free_pages() == 0 && core->grow(true, &more, &err) && !more) err.clear(), ++refused;
            return -1;
        }
        const int from = core->position(slot), need = pages - static_cast<int>(core->slot_pages(slot).size());
        right &= test_holds(*impl, slot, ids);
        while (need > core->kv_free_pages() && !cache->make_room(need)) {
            bool more = false;
            if (!core->grow(true, &more, &err)) return -1;
            if (!more) { cache->drop(*conv), core->reset(slot, &err); return -1; }
            ++grown;
        }
        if (!test_read(*core, *impl, slot, ids)) return -1;
        right &= test_holds(*impl, slot, ids);
        return from;
    }
    void end(int slot, const Ids& ids, int conv) { right &= cache->close(conv, ids, true, &err), core->reset(slot, &err); }
    int turn(int slot, const Ids& ids) {
        int c = 0;
        const int n = begin(slot, ids, &c);
        if (n >= 0) end(slot, ids, c);
        return n;
    }
};

Rig::Rig(int pages, int blocks, int snaps, int slots, int step) {
    CoreOptions o;
    o.kv_gib = pages, o.host_cache_gib = blocks, o.snapshots = snaps, o.slots = slots, o.grow_context = step;
    core = Core::open(o, &err);
    impl = g_last;
    cache = std::make_unique<ConvCache>(*core, 8);
}
Ids longer(Ids v, int seed, int n) {
    const Ids m = make(seed, n);
    v.insert(v.end(), m.begin(), m.end());
    return v;
}
}  // namespace

int main() {
    std::printf("a conversation in RAM while running requests hold the whole pool\n");
    for (const int step : {229, 0}) {
        Rig r(296, 1186, 32, 4, step);
        const Ids first = make(1, 24000);
        expect(r.turn(0, first) == 0, "the first read");
        int conv[3];
        Ids ids[3];
        bool ok = true;
        for (int k = 0; k < 3; ++k) ids[k] = make(2 + k, 24000), ok &= r.begin(1 + k, ids[k], &conv[k]) == 0;
        expect(ok && r.grown == 0, "three others run; the first has gone to RAM");
        const Ids next = longer(first, 9, 80);
        const int got = r.turn(0, next);
        if (step) expect(got == 24000 && r.grown == 1, "the pool grows once and the conversation comes back from RAM, nothing is read again");
        else expect(got == -1 && r.grown == 0, "a pool that cannot grow: no room, as before");
        for (int k = 0; k < 3; ++k) r.end(1 + k, ids[k], conv[k]);
        expect(r.turn(0, longer(next, 10, 50)) >= 24000, "once more when they have ended: from the cache");
        expect(r.right && r.err.empty(), "every page holds its conversation's tokens");
    }
    std::printf("the tier in RAM is full when the conversation comes back\n");
    {
        // the pool holds two conversations, the tier three: making room for the oldest one must not push it out
        Rig r(200, 3 * (94 + 23), 32, 2, 0);
        Ids c[5];
        for (int k = 0; k < 5; ++k) c[k] = make(20 + k, 24000), r.turn(0, c[k]);
        expect(r.cache->stats().host_conversations == 3, "two on the card, three in RAM");
        expect(r.turn(0, longer(c[0], 30, 100)) == 24000, "the oldest in RAM comes back");
        expect(r.right && r.err.empty(), "with its own tokens");
    }
    std::printf("random conversations\n");
    int64_t reused = 0, grown = 0;
    bool right = true, went_on = true, whole = true;
    for (int seed = 0; seed < 60; ++seed) {
        std::mt19937 g(static_cast<unsigned>(seed));
        const auto below = [&](int n) { return static_cast<int>(g() % static_cast<unsigned>(n)); };
        Rig r(50 + below(seed % 2 ? 20 : 60), 120 + below(200), 6 + below(10), 3, seed % 2 ? 40 : 0);
        std::vector<Ids> talk;
        int conv[3] = {-9, -9, -9};
        Ids run[3];
        for (int step = 0; step < 150; ++step) {
            const int s = below(3);
            if (conv[s] != -9) {
                r.end(s, run[s], conv[s]), conv[s] = -9;
                continue;
            }
            const int old = talk.empty() || below(4) == 0 ? -1 : below(static_cast<int>(talk.size()));
            Ids ids = old < 0 ? make(1000 * seed + step, 300 + below(11000)) : talk[static_cast<size_t>(old)];
            if (old >= 0 && below(4) == 0) ids.resize(ids.size() / 2);        // a changed message in the middle
            if (old >= 0) ids = longer(std::move(ids), 7000 * seed + step, 1 + below(900));
            if (ids.size() > 12000) continue;
            const int n = r.begin(s, ids, &conv[s]);
            if (n < 0) { conv[s] = -9; continue; }        // no room: refused
            reused += n, run[s] = ids, talk.push_back(ids);
        }
        for (int s = 0; s < 3; ++s) if (conv[s] != -9) r.end(s, run[s], conv[s]);
        right &= r.right, went_on &= r.err.empty(), grown += r.grown;
        r.cache->evict_all_to_host(&r.err);
        whole &= r.core->kv_free_pages() == static_cast<int>(r.impl->page.size());
    }
    std::printf("  %lld tokens came from the cache, %lld times the pool grew\n", static_cast<long long>(reused), static_cast<long long>(grown));
    expect(right, "every page holds its conversation's tokens");
    expect(went_on, "no error");
    expect(whole, "no page is lost");
    expect(reused > 100000 && grown > 10, "the cache and the growth were used");
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0;
}
