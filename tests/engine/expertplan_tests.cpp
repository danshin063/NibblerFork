// expertplan_tests - where the experts of Qwen3.8-Flash-Next go (src/engine/expertplan.h) on made-up machines: 64, 80 and 96 GiB
// cards, little RAM, a forced choice, usage counts, one shared memory. CPU only, no model.
#include <algorithm>
#include <cstdio>
#include <numeric>

#include "src/engine/expertplan.h"

using namespace fp4::engine;
using fp4::SystemMemory;

namespace {
int g_checks = 0, g_fails = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}
constexpr double kG = 1024.0 * 1024.0 * 1024.0;

SystemMemory card(double gib, double ram_free) {
    SystemMemory m;
    m.discrete = true;
    m.share = static_cast<uint64_t>(gib * kG), m.share_used = static_cast<uint64_t>(1.9 * kG);   // as the CMP 170HX's start shows
    m.ram_total = static_cast<uint64_t>(125.5 * kG), m.ram_free = static_cast<uint64_t>(ram_free * kG);
    return m;
}
ExpertAsk flash_next() {
    ExpertAsk a;
    a.layers = 48, a.experts = 512;
    a.expert_bytes = 1638400.0 + 204800 + 819200 + 122880;   // kern::kMoeExpertBytes: down's scales in whole quads
    a.device_other = 8.62e9 + 2.2e9;                         // dense weights, buffers
    a.pinned_other = 52.5e9 + 5.2e9;                         // n-gram table and embedding, snapshots and buffers
    return a;
}
}  // namespace

int main() {
    const ExpertAsk a = flash_next();
    const int n = a.layers * a.experts;
    const ExpertPlan p64 = plan_experts(card(63.39, 121.3), a), p80 = plan_experts(card(79.39, 121.3), a), p96 = plan_experts(card(95, 121.3), a);
    for (const ExpertPlan* p : {&p64, &p80, &p96}) std::printf("%s\n", (p->ok ? p->why : p->error).c_str());
    expect(p64.ok && p64.on_card > n / 2 && p64.in_ram > 0, "64 GB: most experts on the card, the rest in RAM");
    expect(p80.ok && p80.on_card > n * 9 / 10, "80 GB: more than 90 % on the card");
    expect(p96.ok && p96.in_ram == 0 && p96.used_on_card == 1.0, "96 GB: all on the card");
    for (const ExpertPlan* p : {&p64, &p80})
        expect(p->card_bytes + a.device_other + (a.kv_gib + a.reserve_gib) * kG <= (p == &p64 ? 61.49 : 77.49) * kG &&
                   std::accumulate(p->card.begin(), p->card.end(), 0) == p->on_card && p->on_card + p->in_ram == n,
               "inside the free memory, every expert has one place");
    int lo = n, hi = 0;
    for (int l = 0; l < a.layers; ++l) {
        const int c = std::accumulate(p64.card.begin() + l * a.experts, p64.card.begin() + (l + 1) * a.experts, 0);
        lo = std::min(lo, c), hi = std::max(hi, c);
    }
    expect(hi - lo <= 1, "without counts every layer gets the same number");

    ExpertAsk b = a;
    b.card_gib = kExpertsAll;
    const ExpertPlan all = plan_experts(card(63.39, 121.3), b);
    expect(!all.ok && all.error.find("--experts-card auto") != std::string::npos, "all on a 64 GB card: refused, the way out is named");
    expect(plan_experts(card(95, 121.3), b).ok, "all on a 96 GB card");
    b.card_gib = 20;
    const ExpertPlan lim = plan_experts(card(95, 121.3), b);
    expect(lim.ok && lim.card_bytes <= 20 * kG && lim.card_bytes > 19.9 * kG, "a limit of 20 GiB is kept");
    expect(plan_experts(card(63.39, 60), a).error.find("RAM") != std::string::npos, "too little RAM for the rest: refused");
    expect(plan_experts(card(12, 121.3), a).error.find("GPU memory") != std::string::npos, "a card without room for the base: refused");

    std::vector<uint64_t> use(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) use[static_cast<size_t>(i)] = static_cast<uint64_t>((i * 7919ll) % n);   // all different
    b = a, b.usage = use;
    const ExpertPlan u = plan_experts(card(63.39, 121.3), b);
    uint64_t least_on = UINT64_MAX, most_off = 0;
    for (int i = 0; i < n; ++i) (u.card[static_cast<size_t>(i)] ? least_on = std::min(least_on, use[static_cast<size_t>(i)]) : most_off = std::max(most_off, use[static_cast<size_t>(i)]));
    expect(u.ok && u.on_card == p64.on_card && least_on > most_off, "with counts the most used are on the card");
    expect(u.used_on_card > static_cast<double>(u.on_card) / n, "and take more than their share of the choices");
    use.pop_back(), b.usage = use;
    expect(!plan_experts(card(63.39, 121.3), b).ok, "counts of another model are refused");

    SystemMemory spark;
    spark.unified = true, spark.share = spark.ram_total = static_cast<uint64_t>(121 * kG), spark.ram_free = static_cast<uint64_t>(115 * kG);
    spark.share_used = spark.share - spark.ram_free;
    expect(plan_experts(spark, a).in_ram == 0 && plan_experts(spark, a).ok, "one shared memory: nothing to move");

    double g = 0;
    expect(parse_experts_card("auto", g) && g == kExpertsAuto && parse_experts_card("all", g) && g == kExpertsAll &&
               parse_experts_card("40.5", g) && g == 40.5 && parse_experts_card("0", g) && g == 0, "the flag's values");
    expect(!parse_experts_card("", g) && !parse_experts_card("-1", g) && !parse_experts_card("40GB", g) && !parse_experts_card("nan", g) &&
               !parse_experts_card("inf", g), "and what it refuses");
    std::printf("expertplan_tests: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails != 0;
}
