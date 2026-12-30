// ctxstore.h - the last tier of the conversation cache: files on an SSD. The tiers above (src/engine/cache.h): the KV pool in
// the card's memory, then pinned RAM (README "Host tier"). What a resume needs is the same in every tier: the token ids, the KV
// pages below the restart point and a snapshot at it; here it is one file per conversation, so that a conversation that fell
// out of the RAM, or one from before a restart of the server, is read back instead of being computed again.
//   quota      the folder never holds more than `quota_bytes` of these files; the least recently used go first (rotation), and
//              nothing is written that would leave the disk less than `keep_free_bytes`
//   safety     written beside its name and renamed when complete; checksums over the head and every block; a file of another
//              model, KV format or version is not read, a damaged one is dropped and the conversation computed anew
//   a longer conversation replaces the file of its own beginning
// Only files of its own name pattern (ctx-*.nbctx) are ever touched. Not thread-safe: one thread (the cache's writer) uses it.
// No GPU in here: tests/engine/ctxstore_tests.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::engine {

struct CtxFormat {            // everything that decides whether stored bytes mean the same now
    uint64_t model = 0;       // fingerprint of the weights and the engine options that change the state's bits
    uint32_t page_bytes = 0;  // one KV page
    uint32_t page_tokens = 256;
    uint32_t snap_bytes = 0;  // one snapshot entry
    bool operator==(const CtxFormat&) const = default;
};

class CtxStore {
public:
    struct Snap {
        int32_t pos = 0;                    // tokens the snapshot stands after
        std::span<const std::byte> data;    // snap_bytes
    };
    struct Match {
        int id = -1;        // -1: nothing
        int pos = 0;        // the best restart point
        int snap = -1;      // its index
        int pages = 0;      // pages to read for it
    };
    struct Stats {
        int files = 0;
        uint64_t bytes = 0, quota = 0;
        int64_t saves = 0, loads = 0, rotated = 0, replaced = 0, damaged = 0, skipped = 0;
    };

    // Creates the folder if needed and reads the heads of the files there; those of another format stay unread but count.
    static Result<CtxStore> open(const std::filesystem::path& dir, uint64_t quota_bytes, const CtxFormat& format,
                                 uint64_t keep_free_bytes = 5ull << 30);

    // Saves a conversation: pages[i] holds tokens i * page_tokens .. (page_bytes each, for every page below the last snapshot).
    // False: not saved, because it alone is larger than the quota, or the disk is too full; an error: the write failed.
    Result<bool> save(std::string_view salt, std::span<const int32_t> ids, std::span<const std::span<const std::byte>> pages,
                      std::span<const Snap> snaps);
    // The file with the latest restart point at or below min(common prefix, limit) of a conversation with the same salt.
    Match find(std::string_view salt, std::span<const int32_t> ids, int limit) const;
    // Reads the pages [0, m.pages) and the snapshot. A damaged file is dropped and an error returned: compute it anew.
    Result<void> load(const Match& m, std::span<const std::span<std::byte>> pages, std::span<std::byte> snap);

    Stats stats() const;

private:
    struct Entry {
        std::string name, salt;
        std::vector<int32_t> ids;
        std::vector<int32_t> snap_pos;
        uint64_t bytes = 0, data_at = 0, used = 0;   // used: larger = more recent
        std::vector<uint64_t> sums;                  // per page, then per snapshot
        bool readable = false;                       // this format
        bool gone = false;
    };
    void drop(Entry& e);
    uint64_t total() const;

    std::filesystem::path dir_;
    CtxFormat format_;
    uint64_t quota_ = 0, keep_free_ = 0, clock_ = 0, serial_ = 0;
    std::vector<Entry> entries_;
    Stats stats_;
};

}  // namespace fp4::engine
