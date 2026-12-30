// expertplan.h - where the routed experts live when a card may be too small for all of them (Qwen3.8-Flash-Next: 24,576 experts,
// 68 GB): on the card, or in pinned RAM that the GPU reads over PCIe. Decided at the start from the card's free memory:
//   auto (default)  the other weights, the buffers, the KV pool asked for and a reserve first, experts in all that is left
//   all             every expert on the card, or a refusal with the numbers
//   <GiB>           at most this much of the card for experts
// One program for a 64 GB and an 80 GB card: only the table of addresses (kern::MoeLayer::where) differs.
// Which experts: the most used first, from counts of earlier runs; without counts every layer gets the same number.
// Pure arithmetic, no GPU: tests/engine/expertplan_tests.cpp.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/gpu/system_memory.h"

namespace fp4::engine {

inline constexpr double kExpertsAuto = -1.0, kExpertsAll = -2.0;

struct ExpertAsk {
    int layers = 0, experts = 0;     // experts per layer
    double expert_bytes = 0;         // one expert's block
    double device_other = 0;         // the card's bytes for everything else but the KV pool
    double kv_gib = 4.0;             // the KV pool to leave room for
    double reserve_gib = 3.0;        // stays free on the card (CUDA's graphs and modules)
    double pinned_other = 0;         // pinned RAM for everything else (tables, snapshots, buffers)
    double ram_reserve_gib = 4.0;    // stays free in the RAM
    double card_gib = kExpertsAuto;  // kExpertsAuto, kExpertsAll or the most GiB for experts
    std::span<const uint64_t> usage; // [layers * experts] how often each was chosen; empty: unknown
};

struct ExpertPlan {
    bool ok = false;
    std::string error;               // for people, empty when ok
    std::string why;                 // one line for the log
    int on_card = 0, in_ram = 0;
    double card_bytes = 0, ram_bytes = 0;
    double used_on_card = 1.0;       // the share of the counted choices that hit the card (without counts: of the experts)
    std::vector<uint8_t> card;       // [layers * experts] 1 = on the card
};

ExpertPlan plan_experts(const SystemMemory& m, const ExpertAsk& a);

// "auto", "all" or a number of GiB (0 or more) into ExpertAsk::card_gib; false: none of them.
bool parse_experts_card(std::string_view text, double& card_gib);

}  // namespace fp4::engine
