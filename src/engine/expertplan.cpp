// expertplan.cpp - see expertplan.h.
#include "src/engine/expertplan.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <numeric>

namespace fp4::engine {

namespace {
constexpr double kG = 1024.0 * 1024.0 * 1024.0;
double room(uint64_t total, uint64_t used) { return total > used ? static_cast<double>(total - used) : 0.0; }
}  // namespace

ExpertPlan plan_experts(const SystemMemory& m, const ExpertAsk& a) {
    ExpertPlan p;
    const int n = a.layers * a.experts;
    if (n <= 0 || a.expert_bytes <= 0 || (!a.usage.empty() && a.usage.size() != static_cast<size_t>(n))) {
        p.error = "internal: bad expert plan request";
        return p;
    }
    const double free = room(m.share, m.share_used), all = n * a.expert_bytes;
    const double fixed = a.device_other + (a.kv_gib + a.reserve_gib) * kG;
    const double left = std::max(0.0, free - fixed);
    if (free < fixed) {
        p.error = std::format("not enough GPU memory: without any expert the model needs {:.1f} GiB ({:.1f} GiB of weights and "
                              "buffers, {:.1f} GiB of conversation cache, {:.1f} GiB of reserve), {:.1f} GiB are free",
                              fixed / kG, a.device_other / kG, a.kv_gib, a.reserve_gib, free / kG);
        return p;
    }
    int fit = static_cast<int>(std::min<double>(n, std::floor(left / a.expert_bytes)));
    if (m.unified) {   // one pool for the GPU and the programs: RAM would be the same memory
        if (fit < n) {
            p.error = std::format("not enough memory: the experts need {:.1f} GiB, {:.1f} GiB are left for them", all / kG, left / kG);
            return p;
        }
    } else if (a.card_gib == kExpertsAll) {
        if (fit < n) {
            p.error = std::format("not all experts fit on the card: they need {:.1f} GiB, {:.1f} GiB are left for them. Start with "
                                  "--experts-card auto: the rest then stays in the RAM",
                                  all / kG, left / kG);
            return p;
        }
    } else if (a.card_gib >= 0) {
        fit = std::min(fit, static_cast<int>(std::min<double>(n, std::floor(a.card_gib * kG / a.expert_bytes))));
    }
    p.on_card = fit, p.in_ram = n - fit;
    p.card_bytes = fit * a.expert_bytes, p.ram_bytes = p.in_ram * a.expert_bytes;
    const double ram = m.ram_free - a.pinned_other - a.ram_reserve_gib * kG;
    if (p.in_ram > 0 && p.ram_bytes > ram) {
        p.error = std::format("not enough free RAM: {} of {} experts do not fit on the card and need {:.1f} GiB of RAM, {:.1f} GiB "
                              "are left for them. Close other programs, or make the conversation cache smaller (--kv-gib)",
                              p.in_ram, n, p.ram_bytes / kG, std::max(0.0, ram) / kG);
        return p;
    }
    // The order: most used first; equal counts (and no counts) go round the layers, so that every layer gets its share
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto round_robin = [&](int i) { return (i % a.experts) * a.layers + i / a.experts; };
    auto before = [&](int x, int y) {
        if (!a.usage.empty() && a.usage[static_cast<size_t>(x)] != a.usage[static_cast<size_t>(y)])
            return a.usage[static_cast<size_t>(x)] > a.usage[static_cast<size_t>(y)];
        return round_robin(x) < round_robin(y);
    };
    std::sort(order.begin(), order.end(), before);
    p.card.assign(static_cast<size_t>(n), 0);
    double hit = 0, sum = 0;
    for (int i = 0; i < n; ++i) {
        const int e = order[static_cast<size_t>(i)];
        const double u = a.usage.empty() ? 1.0 : static_cast<double>(a.usage[static_cast<size_t>(e)]);
        sum += u;
        if (i < fit) p.card[static_cast<size_t>(e)] = 1, hit += u;
    }
    p.used_on_card = sum > 0 ? hit / sum : static_cast<double>(fit) / n;
    const char* how = m.unified ? "one memory" : a.card_gib == kExpertsAll ? "all asked for" : a.card_gib >= 0 ? "limit asked for" : "auto";
    p.why = std::format("experts ({}): {} of {} on the card ({:.1f} GiB), {} in RAM ({:.1f} GiB){}; {:.1f} GiB of the card were free",
                        how, p.on_card, n, p.card_bytes / kG, p.in_ram, p.ram_bytes / kG,
                        p.in_ram == 0      ? std::string()
                        : a.usage.empty() ? std::string(", no usage counts yet: the same number in every layer")
                                          : std::format(", {:.1f} % of the counted choices on the card", 100 * p.used_on_card),
                        free / kG);
    p.ok = true;
    return p;
}

bool parse_experts_card(std::string_view t, double& card_gib) {
    if (t == "auto") return card_gib = kExpertsAuto, true;
    if (t == "all") return card_gib = kExpertsAll, true;
    double v = 0;
    const auto r = std::from_chars(t.data(), t.data() + t.size(), v);
    if (r.ec != std::errc() || r.ptr != t.data() + t.size() || !std::isfinite(v) || v < 0) return false;
    return card_gib = v, true;
}

}  // namespace fp4::engine
