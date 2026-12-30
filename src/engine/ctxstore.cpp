// ctxstore.cpp - see ctxstore.h. File: Head | salt | ids | snapshot positions | sums (pages, snapshots) | pad to 4096 | pages | snapshots.
#include "src/engine/ctxstore.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <numeric>

namespace fp4::engine {

namespace fs = std::filesystem;

namespace {

constexpr char kMagic[8] = {'N', 'B', 'L', 'C', 'T', 'X', '0', '1'};
constexpr uint64_t kAlign = 4096;
constexpr uint32_t kMaxIds = 1u << 24, kMaxSnaps = 1024, kMaxSalt = 1u << 16;

struct Head {
    char magic[8];
    uint64_t model;
    uint32_t page_bytes, page_tokens, snap_bytes;
    uint32_t salt, ids, snaps, pages, spare;
    uint64_t meta_sum;   // of everything between the head and the pad
    uint64_t head_sum;   // of the fields above
};
static_assert(sizeof(Head) == 64);

uint64_t sum64(std::span<const std::byte> b, uint64_t h = 0x9E3779B97F4A7C15ull) {
    size_t i = 0;
    for (; i + 8 <= b.size(); i += 8) {
        uint64_t w;
        std::memcpy(&w, b.data() + i, 8);
        h = (h ^ w) * 0xFF51AFD7ED558CCDull, h ^= h >> 32;
    }
    uint64_t w = b.size() - i;
    if (i < b.size()) std::memcpy(reinterpret_cast<char*>(&w) + 1, b.data() + i, b.size() - i);
    h = (h ^ w) * 0xC4CEB9FE1A85EC53ull;
    return h ^ (h >> 29);
}
template <class T>
std::span<const std::byte> bytes_of(const T& v) { return std::as_bytes(std::span(v)); }
uint64_t head_sum(const Head& h) { return sum64(std::as_bytes(std::span(&h, 1)).first(offsetof(Head, head_sum))); }

struct File {
    std::FILE* f;
    ~File() { if (f) std::fclose(f); }
    bool put(std::span<const std::byte> b) { return b.empty() || std::fwrite(b.data(), 1, b.size(), f) == b.size(); }
    bool get(std::span<std::byte> b) { return b.empty() || std::fread(b.data(), 1, b.size(), f) == b.size(); }
    bool at(uint64_t o) {
#ifdef _WIN32
        return _fseeki64(f, static_cast<long long>(o), SEEK_SET) == 0;
#else
        return fseeko(f, static_cast<off_t>(o), SEEK_SET) == 0;
#endif
    }
};
bool ours(const std::string& n) { return n.starts_with("ctx-") && n.ends_with(".nbctx"); }
uint64_t ticks(fs::file_time_type t) { return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count() + (int64_t{1} << 62)); }

// The next moment of use, later than every earlier one, and the file's time set to it. The file system's own clock ticks in
// milliseconds: two files of one tick would lose their order at the next start.
uint64_t touch(const fs::path& file, uint64_t last) {
    std::error_code ec;
    const uint64_t t = std::max(ticks(fs::file_time_type::clock::now()), last + 1);
    fs::last_write_time(file, fs::file_time_type(std::chrono::duration_cast<fs::file_time_type::duration>(std::chrono::microseconds(static_cast<int64_t>(t) - (int64_t{1} << 62)))), ec);
    return t;
}

}  // namespace

Result<CtxStore> CtxStore::open(const fs::path& dir, uint64_t quota, const CtxFormat& format, uint64_t keep_free) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (!fs::is_directory(dir)) return fail("context cache: cannot make the folder {}: {}", dir.string(), ec.message());
    if (format.page_bytes == 0 || format.page_tokens == 0 || format.snap_bytes == 0) return fail("context cache: bad format");
    CtxStore s;
    s.dir_ = dir, s.quota_ = quota, s.format_ = format, s.keep_free_ = keep_free;
    for (const auto& de : fs::directory_iterator(dir, ec)) {
        const std::string name = de.path().filename().string();
        if (name.starts_with("ctx-") && name.ends_with(".nbctx.new")) {   // a write that was cut off
            fs::remove(de.path(), ec);
            continue;
        }
        if (!ours(name) || !de.is_regular_file(ec)) continue;
        Entry e;
        e.name = name, e.bytes = de.file_size(ec), e.used = ticks(de.last_write_time(ec));
        File f{std::fopen(de.path().string().c_str(), "rb")};
        Head h{};
        if (!f.f || !f.get(std::as_writable_bytes(std::span(&h, 1))) || std::memcmp(h.magic, kMagic, 8) || h.head_sum != head_sum(h) ||
            h.ids > kMaxIds || h.snaps > kMaxSnaps || h.salt > kMaxSalt || h.pages > kMaxIds) {
            ++s.stats_.damaged, s.drop(e);
            continue;
        }
        e.readable = CtxFormat{h.model, h.page_bytes, h.page_tokens, h.snap_bytes} == format;
        if (e.readable) {
            e.salt.resize(h.salt), e.ids.resize(h.ids), e.snap_pos.resize(h.snaps), e.sums.resize(h.pages + h.snaps);
            bool ok = f.get(std::as_writable_bytes(std::span(e.salt))) && f.get(std::as_writable_bytes(std::span(e.ids))) &&
                      f.get(std::as_writable_bytes(std::span(e.snap_pos))) && f.get(std::as_writable_bytes(std::span(e.sums)));
            ok = ok && sum64(bytes_of(e.sums), sum64(bytes_of(e.snap_pos), sum64(bytes_of(e.ids), sum64(bytes_of(e.salt))))) == h.meta_sum;
            const uint64_t meta = sizeof h + h.salt + 4ull * h.ids + 4ull * h.snaps + 8ull * e.sums.size();
            e.data_at = (meta + kAlign - 1) / kAlign * kAlign;
            ok = ok && e.bytes == e.data_at + uint64_t{h.pages} * h.page_bytes + uint64_t{h.snaps} * h.snap_bytes;
            if (!ok) {
                ++s.stats_.damaged, s.drop(e);
                continue;
            }
        }
        s.clock_ = std::max(s.clock_, e.used);
        s.entries_.push_back(std::move(e));
    }
    if (ec) return fail("context cache: cannot read the folder {}: {}", dir.string(), ec.message());
    std::sort(s.entries_.begin(), s.entries_.end(), [](const Entry& a, const Entry& b) { return a.used < b.used; });
    for (Entry& e : s.entries_)   // a quota made smaller since
        if (s.total() > quota && !e.gone) ++s.stats_.rotated, s.drop(e);
    return s;
}

void CtxStore::drop(Entry& e) {
    std::error_code ec;
    if (ours(e.name)) fs::remove(dir_ / e.name, ec);
    e.gone = true, e.ids.clear(), e.sums.clear(), e.snap_pos.clear();
}

uint64_t CtxStore::total() const {
    return std::accumulate(entries_.begin(), entries_.end(), uint64_t{0}, [](uint64_t s, const Entry& e) { return s + (e.gone ? 0 : e.bytes); });
}

Result<bool> CtxStore::save(std::string_view salt, std::span<const int32_t> ids, std::span<const std::span<const std::byte>> pages,
                            std::span<const Snap> snaps) {
    if (snaps.empty() || ids.empty() || ids.size() > kMaxIds || snaps.size() > kMaxSnaps || salt.size() > kMaxSalt) return fail("context cache: nothing to save");
    int32_t last = 0;
    for (const Snap& s : snaps) {
        if (s.pos <= 0 || static_cast<size_t>(s.pos) > ids.size() || s.data.size() != format_.snap_bytes) return fail("context cache: bad snapshot");
        last = std::max(last, s.pos);
    }
    const size_t need_pages = (static_cast<size_t>(last) + format_.page_tokens - 1) / format_.page_tokens;
    if (pages.size() < need_pages) return fail("context cache: {} pages for {} tokens", pages.size(), last);
    pages = pages.first(need_pages);
    for (const auto& p : pages)
        if (p.size() != format_.page_bytes) return fail("context cache: bad page size");

    // The same conversation, at least as long, is there already: only its age changes. Files of its beginning are replaced.
    auto begins = [](std::span<const int32_t> a, std::span<const int32_t> b) { return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin()); };
    for (Entry& e : entries_)
        if (!e.gone && e.readable && e.salt == salt && begins(ids, e.ids) && std::find(e.snap_pos.begin(), e.snap_pos.end(), last) != e.snap_pos.end()) {
            e.used = clock_ = touch(dir_ / e.name, clock_);
            return true;
        }

    Entry e;
    e.salt = salt, e.ids.assign(ids.begin(), ids.end());
    for (const Snap& s : snaps) e.snap_pos.push_back(s.pos);
    for (const auto& p : pages) e.sums.push_back(sum64(p));
    for (const Snap& s : snaps) e.sums.push_back(sum64(s.data));
    Head h{};
    std::memcpy(h.magic, kMagic, 8);
    h.model = format_.model, h.page_bytes = format_.page_bytes, h.page_tokens = format_.page_tokens, h.snap_bytes = format_.snap_bytes;
    h.salt = static_cast<uint32_t>(salt.size()), h.ids = static_cast<uint32_t>(ids.size()), h.snaps = static_cast<uint32_t>(snaps.size()), h.pages = static_cast<uint32_t>(pages.size());
    h.meta_sum = sum64(bytes_of(e.sums), sum64(bytes_of(e.snap_pos), sum64(bytes_of(e.ids), sum64(bytes_of(e.salt)))));
    h.head_sum = head_sum(h);
    const uint64_t meta = sizeof h + h.salt + 4ull * h.ids + 4ull * h.snaps + 8ull * e.sums.size();
    e.data_at = (meta + kAlign - 1) / kAlign * kAlign;
    e.bytes = e.data_at + uint64_t{h.pages} * h.page_bytes + uint64_t{h.snaps} * h.snap_bytes;
    if (e.bytes > quota_) return ++stats_.skipped, false;

    // Room: first the files this one replaces (dropped only once it is complete, so they do not count), then the oldest
    auto replaced = [&](const Entry& o) { return !o.gone && o.readable && o.salt == salt && begins(o.ids, ids); };
    auto kept = [&] {
        uint64_t s = 0;
        for (const Entry& o : entries_)
            if (!o.gone && !replaced(o)) s += o.bytes;
        return s;
    };
    std::error_code ec;
    auto disk = [&] { const auto sp = fs::space(dir_, ec); return ec ? uint64_t{0} : static_cast<uint64_t>(sp.available); };
    while (kept() + e.bytes > quota_ || disk() < e.bytes + keep_free_) {
        Entry* old = nullptr;
        for (Entry& o : entries_)
            if (!o.gone && !replaced(o) && (!old || o.used < old->used)) old = &o;
        if (!old) return ++stats_.skipped, false;
        ++stats_.rotated, drop(*old);
    }
    do e.name = std::format("ctx-{:016x}.nbctx", sum64(bytes_of(e.ids), sum64(bytes_of(e.salt), ++serial_)));
    while (fs::exists(dir_ / e.name, ec));
    const fs::path tmp = dir_ / (e.name + ".new");
    {
        File f{std::fopen(tmp.string().c_str(), "wb")};
        const std::vector<std::byte> pad(e.data_at - meta);
        bool ok = f.f && f.put(std::as_bytes(std::span(&h, 1))) && f.put(bytes_of(e.salt)) && f.put(bytes_of(e.ids)) && f.put(bytes_of(e.snap_pos)) &&
                  f.put(bytes_of(e.sums)) && f.put(pad);
        for (const auto& p : pages) ok = ok && f.put(p);
        for (const Snap& s : snaps) ok = ok && f.put(s.data);
        ok = ok && std::fflush(f.f) == 0;
        if (f.f) ok = std::fclose(f.f) == 0 && ok, f.f = nullptr;
        if (ok) fs::rename(tmp, dir_ / e.name, ec);
        if (!ok || ec) {
            fs::remove(tmp, ec);
            return fail("context cache: cannot write to {} (disk full?)", dir_.string());
        }
    }
    for (Entry& o : entries_)
        if (replaced(o)) ++stats_.replaced, drop(o);
    std::erase_if(entries_, [](const Entry& o) { return o.gone; });
    e.readable = true, e.used = clock_ = touch(dir_ / e.name, clock_), ++stats_.saves;
    entries_.push_back(std::move(e));
    return true;
}

CtxStore::Match CtxStore::find(std::string_view salt, std::span<const int32_t> ids, int limit) const {
    Match m;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& e = entries_[i];
        if (e.gone || !e.readable || e.salt != salt) continue;
        const size_t n = std::min(ids.size(), e.ids.size());
        const int common = static_cast<int>(std::mismatch(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n), e.ids.begin()).first - ids.begin());
        for (size_t k = 0; k < e.snap_pos.size(); ++k)
            if (const int p = e.snap_pos[k]; p <= std::min(common, limit) && p > m.pos)
                m = {static_cast<int>(i), p, static_cast<int>(k), (p + static_cast<int>(format_.page_tokens) - 1) / static_cast<int>(format_.page_tokens)};
    }
    return m;
}

Result<void> CtxStore::load(const Match& m, std::span<const std::span<std::byte>> pages, std::span<std::byte> snap) {
    if (m.id < 0 || static_cast<size_t>(m.id) >= entries_.size() || entries_[static_cast<size_t>(m.id)].gone) return fail("context cache: no such file");
    Entry& e = entries_[static_cast<size_t>(m.id)];
    const size_t n = e.sums.size() - e.snap_pos.size();   // pages in the file
    if (pages.size() != static_cast<size_t>(m.pages) || pages.size() > n || snap.size() != format_.snap_bytes || static_cast<size_t>(m.snap) >= e.snap_pos.size())
        return fail("context cache: bad load request");
    File f{std::fopen((dir_ / e.name).string().c_str(), "rb")};
    bool ok = f.f && f.at(e.data_at);
    for (size_t i = 0; i < pages.size() && ok; ++i) ok = pages[i].size() == format_.page_bytes && f.get(pages[i]) && sum64(pages[i]) == e.sums[i];
    const size_t k = static_cast<size_t>(m.snap);
    ok = ok && f.at(e.data_at + uint64_t{n} * format_.page_bytes + uint64_t{k} * format_.snap_bytes) && f.get(snap) && sum64(snap) == e.sums[n + k];
    if (!ok) {
        ++stats_.damaged, drop(e);
        return fail("context cache: {} is damaged or unreadable: dropped, the conversation is read again", e.name);
    }
    e.used = clock_ = touch(dir_ / e.name, clock_), ++stats_.loads;
    return {};
}

CtxStore::Stats CtxStore::stats() const {
    Stats s = stats_;
    s.bytes = total(), s.quota = quota_;
    s.files = static_cast<int>(std::count_if(entries_.begin(), entries_.end(), [](const Entry& e) { return !e.gone; }));
    return s;
}

}  // namespace fp4::engine
