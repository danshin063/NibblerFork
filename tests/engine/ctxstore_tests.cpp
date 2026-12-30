// ctxstore_tests - conversations on the SSD (src/engine/ctxstore.h): saved, found by prefix and read back over a restart; quota and
// rotation; a longer conversation replaces its beginning; other models, damaged and cut-off files; foreign files stay. CPU only.
// usage: engine_ctxstore_tests [folder on the disk to time]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <thread>

#include "src/engine/ctxstore.h"

using namespace fp4::engine;
namespace fs = std::filesystem;

namespace {
int g_checks = 0, g_fails = 0;
void expect(bool ok, const char* what) {
    ++g_checks, g_fails += !ok;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}
struct Talk {
    std::vector<int32_t> ids;
    std::vector<std::vector<std::byte>> pages, snaps;
    std::vector<int32_t> pos;
};
std::mt19937_64 g_rng(3);
std::vector<std::byte> noise(size_t n) {
    std::vector<std::byte> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<std::byte>(g_rng() >> 24);
    return v;
}
Talk talk(int tokens, std::vector<int32_t> pos, const CtxFormat& f, const Talk* base = nullptr) {
    Talk t;
    if (base) t = *base, t.snaps.clear();
    while (static_cast<int>(t.ids.size()) < tokens) t.ids.push_back(static_cast<int32_t>(g_rng() % 248320));
    while (t.pages.size() * f.page_tokens < t.ids.size()) t.pages.push_back(noise(f.page_bytes));
    t.pos = std::move(pos);
    for (size_t i = 0; i < t.pos.size(); ++i) t.snaps.push_back(noise(f.snap_bytes));
    return t;
}
fp4::Result<bool> save(CtxStore& s, const Talk& t, std::string_view salt = "") {
    std::vector<std::span<const std::byte>> p(t.pages.begin(), t.pages.end());
    std::vector<CtxStore::Snap> n;
    for (size_t i = 0; i < t.pos.size(); ++i) n.push_back({t.pos[i], t.snaps[i]});
    return s.save(salt, t.ids, p, n);
}
bool back(CtxStore& s, const Talk& t, const CtxStore::Match& m, const CtxFormat& f) {
    std::vector<std::vector<std::byte>> p(static_cast<size_t>(m.pages), std::vector<std::byte>(f.page_bytes));
    std::vector<std::span<std::byte>> ps(p.begin(), p.end());
    std::vector<std::byte> n(f.snap_bytes);
    if (!s.load(m, ps, n)) return false;
    return std::equal(p.begin(), p.end(), t.pages.begin()) && n == t.snaps[static_cast<size_t>(m.snap)];
}
size_t files(const fs::path& d) { return static_cast<size_t>(std::distance(fs::directory_iterator(d), fs::directory_iterator{})); }
}  // namespace

int main(int argc, char** argv) {
    const fs::path dir = fs::path(argc > 1 ? argv[1] : fs::temp_directory_path().string()) / ("nbctx-test-" + std::to_string(std::random_device{}()));
    const CtxFormat f{0x1234, 40000, 256, 9000};
    const uint64_t free = 0;
    const Talk a = talk(1000, {300, 900}, f), b = talk(700, {700}, f);
    {
        auto s = CtxStore::open(dir / "a", 10'000'000, f, free);
        expect(bool(s) && save(*s, a).value_or(false) && save(*s, b, "other").value_or(false), "two conversations saved");
        auto m = s->find("", a.ids, 100000);
        expect(m.pos == 900 && m.pages == 4 && back(*s, a, m, f), "found at its last snapshot, the same bytes");
        std::vector<int32_t> fork(a.ids.begin(), a.ids.begin() + 500);
        fork.push_back(7);
        m = s->find("", fork, 100000);
        expect(m.pos == 300 && m.pages == 2 && back(*s, a, m, f), "a fork resumes at the snapshot before it");
        expect(s->find("", a.ids, 899).pos == 300 && s->find("", a.ids, 200).id < 0, "the limit is kept");
        expect(s->find("", b.ids, 10000).id < 0 && s->find("other", b.ids, 10000).pos == 700, "another cache_salt shares nothing");
    }
    {
        auto s = CtxStore::open(dir / "a", 10'000'000, f, free);   // the server started again
        const auto m = s->find("", a.ids, 100000);
        expect(s->stats().files == 2 && m.pos == 900 && back(*s, a, m, f), "after a restart: there, the same bytes");
        const Talk longer = talk(1500, {900, 1400}, f, &a);
        expect(save(*s, longer).value_or(false) && s->stats().files == 2 && s->stats().replaced == 1, "the longer conversation replaces its beginning");
        expect(save(*s, longer).value_or(false) && s->stats().saves == 1, "unchanged: not written again");
        CtxFormat g = f;
        g.model = 99;
        auto o = CtxStore::open(dir / "a", 10'000'000, g, free);
        expect(o->find("", longer.ids, 100000).id < 0 && o->stats().files == 2 && files(dir / "a") == 2, "another model finds nothing and deletes nothing");
    }
    {   // rotation: a file here is 4 pages and a snapshot, about 173 KB; the quota holds five
        std::ofstream(dir / "a" / "letter.txt") << "not mine";
        fs::create_directories(dir / "q");
        std::ofstream(dir / "q" / "letter.txt") << "not mine";
        auto s = CtxStore::open(dir / "q", 900'000, f, free);
        std::vector<Talk> t;
        for (int i = 0; i < 5; ++i) t.push_back(talk(1000, {1000}, f)), expect(save(*s, t.back()).value_or(false), "saved");
        expect(back(*s, t[0], s->find("", t[0].ids, 2000), f), "the oldest is used again");
        bool within = true;
        for (int i = 5; i < 8; ++i) t.push_back(talk(1000, {1000}, f)), save(*s, t.back()), within &= s->stats().bytes <= 900'000;
        auto has = [&](int i) { return s->find("", t[static_cast<size_t>(i)].ids, 2000).pos == 1000; };
        expect(within && s->stats().rotated == 3, "never above the quota");
        expect(has(0) && !has(1) && !has(2) && !has(3) && has(4) && has(7), "the least recently used went first");
        const Talk big = talk(8000, {8000}, f);
        expect(!save(*s, big).value_or(true) && has(0) && has(7), "one that cannot fit is left out, the others stay");
        expect(fs::exists(dir / "q" / "letter.txt"), "foreign files are not touched");
        auto r = CtxStore::open(dir / "q", 400'000, f, free);
        expect(r->stats().bytes <= 400'000 && r->stats().files == 2 && r->find("", t[7].ids, 2000).pos == 1000, "a smaller quota after a restart: the newest stay");
        auto full = CtxStore::open(dir / "full", 10'000'000, f, uint64_t{1} << 60);
        expect(!save(*full, b).value_or(true), "a disk that is nearly full: nothing is written");
    }
    {   // damage
        auto s = CtxStore::open(dir / "d", 10'000'000, f, free);
        save(*s, a), save(*s, b);
        std::vector<fs::path> p;
        for (const auto& e : fs::directory_iterator(dir / "d")) p.push_back(e.path());
        for (const auto& x : p) {
            std::fstream io(x, std::ios::in | std::ios::out | std::ios::binary);
            io.seekp(static_cast<std::streamoff>(fs::file_size(x)) - 100);
            io.put('\x5A'), io.put('\x5B');
        }
        auto m = s->find("", a.ids, 10000);
        expect(!back(*s, a, m, f) && s->stats().damaged == 1 && s->find("", a.ids, 10000).id < 0, "a changed byte: refused and dropped, not used");
        std::ofstream(dir / "d" / "ctx-00.nbctx.new") << "cut off";
        for (const auto& e : fs::directory_iterator(dir / "d")) if (e.path().extension() == ".nbctx") fs::resize_file(e.path(), fs::file_size(e.path()) / 2);
        auto r = CtxStore::open(dir / "d", 10'000'000, f, free);
        expect(bool(r) && r->stats().files == 0 && files(dir / "d") == 0, "cut-off files are cleared at the start");
        Talk bad = a;
        bad.pages.resize(1);
        expect(!save(*r, bad) && files(dir / "d") == 0, "too few pages: an error, no file");
    }
    if (argc > 1) {   // the disk: a conversation of 120,000 tokens in Qwen4's BF16 pages
        const CtxFormat q{1, 5570560, 256, 78000000};
        Talk t;
        t.ids.resize(120000), t.pos = {120000}, t.pages.assign(469, noise(q.page_bytes)), t.snaps = {noise(q.snap_bytes)};
        auto s = CtxStore::open(dir / "t", 20ull << 30, q);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = save(*s, t).value_or(false);
        const auto t1 = std::chrono::steady_clock::now();
        const bool ok2 = ok && back(*s, t, s->find("", t.ids, 1 << 20), q);
        const auto t2 = std::chrono::steady_clock::now();
        const double gb = static_cast<double>(s->stats().bytes) / 1e9, w = std::chrono::duration<double>(t1 - t0).count(), r = std::chrono::duration<double>(t2 - t1).count();
        std::printf("TIME  %.2f GB: written in %.2f s, read back and checked in %.2f s (from the file cache where the system kept it)\n", gb, w, r);
        expect(ok2, "a large conversation");
    }
    std::error_code ec;
    fs::remove_all(dir, ec);   // the folder this run made
    std::printf("ctxstore_tests: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0;
}
