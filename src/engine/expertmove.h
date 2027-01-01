// expertmove.h - which experts change places between the card and the RAM while the server runs (the start's placement:
// expertplan.h). The policy follows Strata's adaptive tier (MIT, github.com/Niko1221/Strata: --adapt-every, --adapt-swaps,
// --adapt-decay, --adapt-min-gain; its idea and starting values, not its code):
//   every choice of an expert counts 1; every `every` rounds the most used experts in RAM trade places with the least used on the
//   card, at most `swaps` pairs, only where the newcomer's count is larger by `min_gain`; then all counts are multiplied by
//   `decay`, so that old conversations fade.
// The copies never touch a block that a kernel may be reading: there are `swaps` spare blocks on either side. A round
//   begin()   picks pairs; the caller copies every Move (from its block into a spare one) on a stream of its own while the
//             kernels go on with the old addresses;
//   commit()  after the copies have landed and between two decode steps: the addresses change, the blocks left behind
//             become the new spares. cancel() instead: nothing has changed.
// Where an expert lives never changes an answer: the same kernel multiplies the same bytes.
// No GPU in here: tests/engine/expertmove_tests.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::engine {

struct MovePolicy {
    int every = 4;          // decode rounds between two rounds of moves
    int swaps = 96;         // pairs per round at most: 2.8 MB each way, about 0.45 ms of PCIe Gen2 x16 for a pair, as much as one
                            // read of an expert in RAM. As Strata. 32 were too few where the text changes: an edit of a source just
                            // read had 51 choices from RAM per token for 200 windows (report 20261223-051716); settled text has few
                            // pairs worth moving, whatever the limit
    float decay = 0.92f;
    float min_gain = 1.5f;
    float ahead_gain = 3.f;   // the same while experts are expected by the text ahead (ExpertMover::ahead)
};

class ExpertMover {
public:
    struct Place {
        bool card = false;
        int block = 0;      // index into the card's or the RAM's blocks
    };
    struct Move {
        int expert = 0;     // layer * experts + expert
        Place from, to;
    };

    // `card`: ExpertPlan::card. Blocks 0 .. n - 1 of each side are filled in ascending expert order, then the spares.
    ExpertMover(std::span<const uint8_t> card, int layers, int experts, MovePolicy policy = {});

    int card_blocks() const { return card_blocks_; }   // with the spares: what the caller allocates
    int ram_blocks() const { return ram_blocks_; }
    Place place(int expert) const { return place_[static_cast<size_t>(expert)]; }

    void used(int layer, int expert) {
        const size_t i = static_cast<size_t>(layer) * experts_ + expert;
        heat_[i] += 1.f, ++total_[i];
        ++(place_[i].card || (!lent_.empty() && lent_[i] == 2) ? hits_ : misses_);
    }
    // After a prompt chunk of `rows` tokens: how many of them chose each expert ([layers][experts]). The heat becomes what `rows`
    // single rounds would have left, the choices spread evenly over them. A layer without any choice did not run (the last
    // layer's experts in a chunk: core.cpp "dead end") and keeps its heat. `per`: rows between two fades, 0 = the policy's `every`.
    // A prompt read in windows of 32 rows fades once per window, so its heat covers 32 / (1 - decay) = 400 tokens, not 50: with 32
    // a chunk leaves the same, and the text that follows (an edit of the source just read) finds its experts on the card.
    void used_chunk(std::span<const int32_t> counts, int rows, int per = 0);
    // Counts of earlier runs as a starting heat, as if their average had gone on until now: without it the first moves would
    // throw out experts that are used all the time but not yet in this run. `picks`: experts per layer and token.
    void seed(std::span<const uint64_t> counts, int picks);
    // After a window: the moves to copy now (empty: none due, or a round is still under way). `rounds`: the window's rows, so
    // that a prompt window of 32 rows counts as 32 rounds. more(): after used_chunk, which has faded the counts already: pairs are
    // due at once, as often as it is called.
    std::span<const Move> begin(int rounds = 1);
    bool due(int rounds) const { return !card_spare_.empty() && moves_.empty() && rounds_ + rounds >= policy_.every; }
    // Text that is being copied (an edit of a source in the conversation) is known in advance, and so are the experts its tokens
    // chose when they were read: the next begin() / more() trades by the heat plus these. ahead_start() forgets the last ones;
    // ahead() is one token's `picks` experts of layers 0 .. layers - 1 ([layers][picks], ids beyond the last are left out), worth
    // `weight` uses each. Layers nobody named keep their footing: their heat counts as going on at its rate.
    void ahead_start();
    void ahead(std::span<const uint16_t> choices, int picks, float weight);
    std::span<const Move> more() { return moves_.empty() ? pick() : std::span<const Move>{}; }
    std::span<const Move> under_way() const { return moves_; }
    // The experts of a layer in RAM that a prompt chunk of `rows` tokens will probably choose, the likeliest first, at most `most`:
    // those expected in `least` rows or more by their share of the layer's heat or of all its choices (this run's and `before`,
    // empty or the size of counts()). `picks`: experts per layer and token. Only a guess of what is worth copying ahead.
    void likely(int layer, int rows, int picks, std::span<const uint64_t> before, double least, int most, std::vector<int>* experts) const;
    void commit();   // the moves of under_way() are in place; under_way() is empty afterwards
    // Lent blocks: room on the card that belongs to the prompt path and is idle while answers are written. They hold copies of the
    // most used experts in RAM; those stay in RAM as well, so the room can be taken back at any moment without a copy.
    //   lend_pick()  what to copy now, at most `most`: free blocks first, then in place of the coldest copies where the newcomer's
    //                count is larger by `min_gain`. `dropped`: the experts whose copies go; their addresses must be the RAM's again
    //                before the copies start. Empty while the last ones are under way.
    //   lend_land()  the copies have landed: these experts count as on the card.
    //   lend_end()   the room is wanted: every expert that had a copy, landed or not.
    // An expert with a copy does not trade places, and one that is about to does not get a copy.
    struct Lent {
        int expert = 0, block = 0;
    };
    void lend(int blocks) { lent_by_.assign(static_cast<size_t>(std::max(0, blocks)), -1), lent_.assign(place_.size(), 0); }
    std::span<const Lent> lend_pick(int most, std::vector<int>* dropped);
    std::span<const Lent> lending() const { return lending_; }
    void lend_land();
    std::vector<int> lend_end();
    int lent() const { return lent_n_; }
    void cancel() { moves_.clear(); }
    // The card keeps its first `card_blocks` blocks only (ctxgrow.h). The coldest experts go to new RAM blocks (ids from ram_blocks()
    // on), then those that stay leave the blocks that go for ones that have come free: `out` first, all of it done, then `within`.
    // Nothing may be under way or lent. Only a plan: shrunk() makes it so once the copies are there. ok false: too few blocks left.
    struct Shrink {
        bool ok = false;
        int card_blocks = 0;
        std::vector<Move> out, within;
        std::vector<int> spare;
    };
    Shrink shrink(int card_blocks) const;
    void shrunk(const Shrink& s);

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t moved() const { return moved_; }
    std::span<const uint64_t> counts() const { return total_; }   // ExpertAsk::usage of the next start

private:
    std::span<const Move> pick();

    int layers_, experts_, card_blocks_ = 0, ram_blocks_ = 0, rounds_ = 0;
    MovePolicy policy_;
    std::vector<Place> place_;
    std::vector<float> heat_, ahead_, score_;
    int ahead_layers_ = 0;
    float ahead_sum_ = 0;   // of the weights: 0 = nothing is known of the text ahead
    std::vector<uint64_t> total_;
    std::vector<int> card_spare_, ram_spare_, in_, out_;
    std::vector<Move> moves_;
    uint64_t hits_ = 0, misses_ = 0, moved_ = 0;
    std::vector<int> lent_by_;        // per lent block: its expert, -1 = free
    std::vector<uint8_t> lent_;       // per expert: 0 no copy, 1 under way, 2 there (empty: nothing is lent)
    std::vector<Lent> lending_;
    int lent_n_ = 0;
};

// Blocks on the card through which a prompt chunk's experts pass, layer by layer: while one layer computes, the experts of the next
// ones are copied. take() hands out the blocks in turn and names the layer whose kernels must have ended before the block may be
// written over: -1 for none, and never the layer that asks as long as it takes at most size() blocks.
class StageRing {
public:
    explicit StageRing(int blocks = 0) : owner_(static_cast<size_t>(blocks), -1) {}
    int size() const { return static_cast<int>(owner_.size()); }
    void start() { std::fill(owner_.begin(), owner_.end(), -1); }   // a new chunk: every kernel of the last one has ended
    struct Taken {
        int block = 0, after = -1;
    };
    Taken take(int layer) {
        const Taken t{next_, owner_[static_cast<size_t>(next_)]};
        owner_[static_cast<size_t>(next_)] = layer;
        if (++next_ == size()) next_ = 0;
        return t;
    }
    void keep(int block, int layer) { owner_[static_cast<size_t>(block)] = layer; }   // after start(): it was filled for this layer before

private:
    std::vector<int> owner_;
    int next_ = 0;
};

// The counts of earlier runs, so that a start begins with the experts that are used. Written beside the old file and renamed;
// a file of another model, or a damaged one, is an error and the caller starts without counts.
Result<void> save_expert_counts(const std::string& path, int layers, int experts, std::span<const uint64_t> counts);
Result<std::vector<uint64_t>> load_expert_counts(const std::string& path, int layers, int experts);

}  // namespace fp4::engine
