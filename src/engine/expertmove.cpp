// expertmove.cpp - see expertmove.h.
#include "src/engine/expertmove.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>

namespace fp4::engine {

ExpertMover::ExpertMover(std::span<const uint8_t> card, int layers, int experts, MovePolicy policy)
    : layers_(layers), experts_(experts), policy_(policy), place_(card.size()), heat_(card.size()), total_(card.size()) {
    for (size_t i = 0; i < card.size(); ++i) place_[i] = {card[i] != 0, card[i] ? card_blocks_++ : ram_blocks_++};
    // No spares when there is nothing to trade
    const int spare = std::min({std::max(0, policy_.swaps), card_blocks_, ram_blocks_});
    for (int k = 0; k < spare; ++k) card_spare_.push_back(card_blocks_++), ram_spare_.push_back(ram_blocks_++);
}

void ExpertMover::seed(std::span<const uint64_t> counts, int picks) {
    if (counts.size() != heat_.size() || picks < 1) return;
    const double tokens = static_cast<double>(std::accumulate(counts.begin(), counts.end(), uint64_t{0})) / (static_cast<double>(layers_) * picks);
    if (!(tokens > 0)) return;
    // the heat of an expert chosen in every round settles at every / (1 - decay)
    const double full = policy_.decay < 1.f ? policy_.every / (1.0 - static_cast<double>(policy_.decay)) : tokens;
    const double scale = std::min(1.0, full / tokens);
    for (size_t i = 0; i < heat_.size(); ++i) heat_[i] = static_cast<float>(static_cast<double>(counts[i]) * scale);
}

void ExpertMover::used_chunk(std::span<const int32_t> counts, int rows, int per) {
    if (counts.size() != heat_.size() || rows < 1) return;
    const int every = per > 0 ? per : policy_.every;
    // n = rows / every times: add every * c / rows, then multiply by d. In closed form h d^n + (every c / rows) (1 - d^n) / (1 - d),
    // without the last d (begin() counts first and fades after picking; the difference is one fade for all alike).
    const double d = policy_.decay, n = static_cast<double>(rows) / every;
    const double keep = d < 1 ? std::pow(d, n) : 1.0, scale = (d < 1 ? (1 - keep) / (1 - d) : n) * every / rows;
    for (int l = 0; l < layers_; ++l) {
        const auto c = counts.subspan(static_cast<size_t>(l) * static_cast<size_t>(experts_), static_cast<size_t>(experts_));
        if (std::all_of(c.begin(), c.end(), [](int32_t x) { return x <= 0; })) continue;
        for (size_t e = 0; e < c.size(); ++e) {
            const size_t i = static_cast<size_t>(l) * c.size() + e;
            const auto x = static_cast<uint64_t>(std::max(c[e], 0));
            heat_[i] = static_cast<float>(heat_[i] * keep + static_cast<double>(x) * scale);
            total_[i] += x;
            (place_[i].card ? hits_ : misses_) += x;
        }
    }
}

void ExpertMover::ahead_start() {
    if (ahead_sum_ > 0) std::fill(ahead_.begin(), ahead_.end(), 0.f);
    ahead_.resize(heat_.size()), ahead_sum_ = 0, ahead_layers_ = 0;
}

void ExpertMover::ahead(std::span<const uint16_t> choices, int picks, float weight) {
    const int layers = std::min(layers_, static_cast<int>(choices.size()) / picks);
    ahead_.resize(heat_.size());
    const uint16_t* c = choices.data();
    float* a = ahead_.data();
    for (int l = 0; l < layers; ++l, c += picks, a += experts_)
        for (int k = 0; k < picks; ++k)
            if (c[k] < experts_) a[c[k]] += weight;
    ahead_layers_ = std::max(ahead_layers_, layers), ahead_sum_ += weight;
}

std::span<const ExpertMover::Move> ExpertMover::begin(int rounds) {
    if (card_spare_.empty() || !moves_.empty() || (rounds_ += rounds) < policy_.every) return {};
    rounds_ = 0;
    pick();
    for (float& h : heat_) h *= policy_.decay;
    return moves_;
}

void ExpertMover::likely(int layer, int rows, int picks, std::span<const uint64_t> before, double least, int most, std::vector<int>* experts) const {
    experts->clear();
    const size_t E = static_cast<size_t>(experts_), o = static_cast<size_t>(layer) * E;
    const bool old = before.size() == total_.size();
    double heat = 0, all = 0;
    for (size_t e = 0; e < E; ++e) heat += heat_[o + e], all += static_cast<double>(total_[o + e] + (old ? before[o + e] : 0));
    const double per = static_cast<double>(rows) * picks;
    std::vector<std::pair<double, int>> c;
    for (size_t e = 0; e < E; ++e) {
        if (place_[o + e].card) continue;
        double x = all > 0 ? static_cast<double>(total_[o + e] + (old ? before[o + e] : 0)) / all : 1.0 / experts_;
        if (heat > 0) x = std::max(x, heat_[o + e] / heat);
        if (x * per >= least) c.emplace_back(-x, static_cast<int>(e));
    }
    std::sort(c.begin(), c.end());
    if (c.size() > static_cast<size_t>(std::max(most, 0))) c.resize(static_cast<size_t>(std::max(most, 0)));
    for (const auto& [x, e] : c) experts->push_back(e);
}

// The pairs worth trading now, into moves_ (empty before).
std::span<const ExpertMover::Move> ExpertMover::pick() {
    in_.clear(), out_.clear();
    const bool known = ahead_sum_ > 0;
    const float gain = known ? policy_.ahead_gain : policy_.min_gain;
    if (known) {
        // An expert in every token has a heat of about one fade's rows / (1 - decay), 8 rows a window: so many tokens the heat stands for
        const float rate = 1.f + ahead_sum_ * (1.f - policy_.decay) / 8.f;
        const size_t named = static_cast<size_t>(ahead_layers_) * static_cast<size_t>(experts_);
        score_.resize(heat_.size());
        for (size_t i = 0; i < heat_.size(); ++i) score_[i] = i < named ? heat_[i] + ahead_[i] : heat_[i] * rate;
    }
    const std::vector<float>& s = known ? score_ : heat_;
    for (int i = 0; i < static_cast<int>(place_.size()); ++i) {
        const size_t k = static_cast<size_t>(i);
        if (place_[k].card) out_.push_back(i);
        else if (!lent_.empty() && lent_[k]) continue;   // its copy on the card serves as well
        else if (s[k] >= gain) in_.push_back(i);   // colder ones cannot win against any count >= 0
    }
    auto hot = [&](int a, int b) { return s[static_cast<size_t>(a)] != s[static_cast<size_t>(b)] ? s[static_cast<size_t>(a)] > s[static_cast<size_t>(b)] : a < b; };
    auto cold = [&](int a, int b) { return s[static_cast<size_t>(a)] != s[static_cast<size_t>(b)] ? s[static_cast<size_t>(a)] < s[static_cast<size_t>(b)] : a < b; };
    const size_t n = std::min({card_spare_.size(), in_.size(), out_.size()});
    std::partial_sort(in_.begin(), in_.begin() + static_cast<std::ptrdiff_t>(n), in_.end(), hot);
    std::partial_sort(out_.begin(), out_.begin() + static_cast<std::ptrdiff_t>(n), out_.end(), cold);
    for (size_t k = 0; k < n; ++k) {
        const size_t i = static_cast<size_t>(in_[k]), o = static_cast<size_t>(out_[k]);
        if (s[i] < s[o] + gain) break;
        moves_.push_back({in_[k], place_[i], {true, card_spare_[k]}});
        moves_.push_back({out_[k], place_[o], {false, ram_spare_[k]}});
    }
    return moves_;
}

void ExpertMover::commit() {
    for (size_t k = 0; k + 1 < moves_.size(); k += 2) {
        const Move &in = moves_[k], &out = moves_[k + 1];
        place_[static_cast<size_t>(in.expert)] = in.to, place_[static_cast<size_t>(out.expert)] = out.to;
        card_spare_[k / 2] = out.from.block, ram_spare_[k / 2] = in.from.block;
        ++moved_;
    }
    moves_.clear();
}

std::span<const ExpertMover::Lent> ExpertMover::lend_pick(int most, std::vector<int>* dropped) {
    dropped->clear();
    if (lent_by_.empty() || !lending_.empty() || most < 1) return {};
    auto coming = [&](int e) {
        for (size_t k = 0; k < moves_.size(); k += 2)
            if (moves_[k].expert == e) return true;
        return false;
    };
    std::vector<int> free, full;
    for (int b = 0; b < static_cast<int>(lent_by_.size()); ++b) (lent_by_[static_cast<size_t>(b)] < 0 ? free : full).push_back(b);
    auto heat = [&](int e) { return heat_[static_cast<size_t>(e)]; };
    std::vector<int> in;
    float floor = 0.f;   // without a free block nothing below the coldest copy can win
    if (free.empty()) {
        floor = heat(lent_by_[static_cast<size_t>(full[0])]);
        for (const int b : full) floor = std::min(floor, heat(lent_by_[static_cast<size_t>(b)]));
        floor += policy_.min_gain;
    }
    for (int i = 0; i < static_cast<int>(place_.size()); ++i)
        if (const size_t k = static_cast<size_t>(i); !place_[k].card && !lent_[k] && heat_[k] > 0.f && heat_[k] >= floor) in.push_back(i);
    if (in.empty()) return {};
    const size_t n = std::min({static_cast<size_t>(most), in.size(), lent_by_.size()}), m = std::min(in.size(), n + moves_.size() / 2);
    std::partial_sort(in.begin(), in.begin() + static_cast<std::ptrdiff_t>(m), in.end(), [&](int a, int b) { return heat(a) != heat(b) ? heat(a) > heat(b) : a < b; });
    in.resize(m);
    std::erase_if(in, coming);
    const size_t c = std::min(n > free.size() ? n - free.size() : 0, full.size());
    std::partial_sort(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(c), full.end(), [&](int a, int b) {
        const float x = heat(lent_by_[static_cast<size_t>(a)]), y = heat(lent_by_[static_cast<size_t>(b)]);
        return x != y ? x < y : a < b;
    });
    for (size_t k = 0; k < std::min(n, in.size()); ++k) {
        int b;
        if (k < free.size()) b = free[k];
        else {
            if (k - free.size() >= c) break;
            b = full[k - free.size()];
            const int old = lent_by_[static_cast<size_t>(b)];
            if (heat(in[k]) < heat(old) + policy_.min_gain) break;
            lent_[static_cast<size_t>(old)] = 0, --lent_n_;
            dropped->push_back(old);
        }
        lent_by_[static_cast<size_t>(b)] = in[k], lent_[static_cast<size_t>(in[k])] = 1, ++lent_n_;
        lending_.push_back({in[k], b});
    }
    return lending_;
}

void ExpertMover::lend_land() {
    for (const Lent& l : lending_) lent_[static_cast<size_t>(l.expert)] = 2;
    lending_.clear();
}

std::vector<int> ExpertMover::lend_end() {
    std::vector<int> had;
    for (int& e : lent_by_)
        if (e >= 0) had.push_back(e), lent_[static_cast<size_t>(e)] = 0, e = -1;
    lending_.clear(), lent_n_ = 0;
    return had;
}

ExpertMover::Shrink ExpertMover::shrink(int card_blocks) const {
    Shrink s;
    s.card_blocks = card_blocks;
    const int spares = static_cast<int>(card_spare_.size()), go = card_blocks_ - card_blocks;
    if (go < 0 || !moves_.empty() || lent_n_ > 0 || card_blocks <= spares) return s;
    std::vector<int> on;
    for (int i = 0; i < static_cast<int>(place_.size()); ++i)
        if (place_[static_cast<size_t>(i)].card) on.push_back(i);
    if (static_cast<int>(on.size()) != card_blocks_ - spares) return s;
    std::sort(on.begin(), on.end(), [&](int a, int b) {
        const auto x = static_cast<size_t>(a), y = static_cast<size_t>(b);
        return heat_[x] != heat_[y] ? heat_[x] < heat_[y] : total_[x] != total_[y] ? total_[x] < total_[y] : a < b;
    });
    std::vector<int> free;
    for (const int b : card_spare_)
        if (b < card_blocks) free.push_back(b);
    for (int k = 0; k < go; ++k) {
        const int e = on[static_cast<size_t>(k)];
        const Place at = place_[static_cast<size_t>(e)];
        s.out.push_back({e, at, {false, ram_blocks_ + k}});
        if (at.block < card_blocks) free.push_back(at.block);
    }
    size_t used = 0;
    for (size_t k = static_cast<size_t>(go); k < on.size(); ++k)
        if (const Place at = place_[static_cast<size_t>(on[k])]; at.block >= card_blocks) s.within.push_back({on[k], at, {true, free[used++]}});
    s.spare.assign(free.begin() + static_cast<std::ptrdiff_t>(used), free.end());
    s.ok = true;
    return s;
}

void ExpertMover::shrunk(const Shrink& s) {
    for (const auto* v : {&s.out, &s.within})
        for (const Move& m : *v) place_[static_cast<size_t>(m.expert)] = m.to;
    card_spare_ = s.spare;
    card_blocks_ = s.card_blocks, ram_blocks_ += static_cast<int>(s.out.size());
}

namespace {
struct Header {
    char magic[8];
    uint32_t layers, experts;
    uint64_t sum;   // of the counts: a file cut short or damaged does not pass
};
constexpr char kMagic[8] = {'N', 'B', 'L', 'E', 'X', 'P', 'C', '1'};
struct File {
    std::FILE* f;
    ~File() {
        if (f) std::fclose(f);
    }
};
}  // namespace

Result<void> save_expert_counts(const std::string& path, int layers, int experts, std::span<const uint64_t> counts) {
    if (counts.size() != static_cast<size_t>(layers) * static_cast<size_t>(experts)) return fail("expert counts: wrong size");
    Header h{};
    std::memcpy(h.magic, kMagic, 8);
    h.layers = static_cast<uint32_t>(layers), h.experts = static_cast<uint32_t>(experts);
    h.sum = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
    const std::string tmp = path + ".new";
    {
        File o{std::fopen(tmp.c_str(), "wb")};
        if (!o.f) return fail("expert counts: cannot write {}", tmp);
        const bool ok = std::fwrite(&h, sizeof h, 1, o.f) == 1 && std::fwrite(counts.data(), 8, counts.size(), o.f) == counts.size() &&
                        std::fflush(o.f) == 0;
        if (!ok) return fail("expert counts: cannot write {} (disk full?)", tmp);
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) return fail("expert counts: cannot replace {}: {}", path, ec.message());
    return {};
}

Result<std::vector<uint64_t>> load_expert_counts(const std::string& path, int layers, int experts) {
    File i{std::fopen(path.c_str(), "rb")};
    if (!i.f) return fail("expert counts: no file {}", path);
    Header h{};
    if (std::fread(&h, sizeof h, 1, i.f) != 1 || std::memcmp(h.magic, kMagic, 8) != 0) return fail("expert counts: {} is not such a file", path);
    if (h.layers != static_cast<uint32_t>(layers) || h.experts != static_cast<uint32_t>(experts))
        return fail("expert counts: {} is of a model with {} x {} experts", path, h.layers, h.experts);
    std::vector<uint64_t> c(static_cast<size_t>(layers) * static_cast<size_t>(experts));
    char more = 0;
    if (std::fread(c.data(), 8, c.size(), i.f) != c.size() || std::fread(&more, 1, 1, i.f) != 0 ||
        std::accumulate(c.begin(), c.end(), uint64_t{0}) != h.sum)
        return fail("expert counts: {} is damaged", path);
    return c;
}

}  // namespace fp4::engine
