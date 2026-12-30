// placement.cu - what belongs on the card when not everything fits: experts or the KV cache? Measures on this card and this PCIe
// link what one decoded token of Qwen3.8-Flash-Next reads, from the card's memory and from pinned RAM. No model files.
//   experts  48 layers, one after the other, 10 experts of 2,785,280 bytes each (kern::kMoeExpertBytes), any 10 of the pool
//   KV       12 attention layers, one after the other, as src/kern/qsa reads a row: the group keys of the whole context (512 bytes
//            per 4 tokens), then K and V of the 512 selected groups (4 cells, 2 heads, 512 bytes each) wherever they lie in the pages
// Every read is checked: the bits read from the RAM and from the card must be the same. Then the sum for 64 and 80 GB cards: KV
// on the card costs the place of some experts, which are then read from RAM when a token chooses them.
// These are the memory's times alone: no products, one row, no drafts. usage: placement
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));     \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

constexpr int kLayers = 48, kExperts = 512, kTopK = 10, kAttn = 12, kGroups = 512, kPage = 256;
constexpr size_t kExpert = 2785280;
constexpr size_t kK = 2ull * kPage * 512, kKg = 2 * kK, kLayerPage = kKg + kPage / 4 * 512ull, kKvPage = kAttn * kLayerPage;

__global__ void fill_kernel(uint4* p, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) {
        const uint32_t a = static_cast<uint32_t>(i) * 0x9E3779B1u, b = (a ^ (a >> 15)) * 0x85EBCA77u;
        p[i] = make_uint4(a, b, a ^ (b >> 13), b + static_cast<uint32_t>(i >> 32));
    }
}
__device__ __forceinline__ void add(uint32_t& x, const uint4& v) { x += v.x ^ v.y ^ v.z ^ v.w; }
__device__ __forceinline__ void put(uint32_t x, uint32_t* sum) {   // one atomic per warp: the sum does not depend on the order
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(sum, x);
}
// 10 blocks, 16 bytes per thread and step
__global__ void expert_kernel(const uint8_t* base, const int* which, uint32_t* sum) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x, n = kExpert / 16;
    uint32_t x = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n * kTopK; i += stride)
        add(x, __ldcs(reinterpret_cast<const uint4*>(base + static_cast<size_t>(which[i / n]) * kExpert) + i % n));
    put(x, sum);
}
__global__ void keys_kernel(const uint8_t* base, int layer, int groups, uint32_t* sum) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x, n = static_cast<size_t>(groups) * 32;
    uint32_t x = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) {
        const size_t g = i / 32;
        add(x, __ldcs(reinterpret_cast<const uint4*>(base + g / 64 * kKvPage + layer * kLayerPage + kKg + g % 64 * 512) + i % 32));
    }
    put(x, sum);
}
__global__ void cells_kernel(const uint8_t* base, int layer, const int* group, uint32_t* sum) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x, n = kGroups * 16ull * 32;   // a group: K, V x 2 heads x 4 cells
    uint32_t x = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) {
        const size_t s = i / 32, part = s % 16, g = static_cast<size_t>(group[s / 16]);
        const size_t cell = part / 4 * kPage + g % 64 * 4 + part % 4;   // part / 4: K head 0, K head 1, V head 0, V head 1
        add(x, __ldcs(reinterpret_cast<const uint4*>(base + g / 64 * kKvPage + layer * kLayerPage + cell * 512) + i % 32));
    }
    put(x, sum);
}

int main() {
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    // One pool for both tests on either side: 256K tokens of KV are 6.8 GB; less if the machine has less
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    uint8_t *card = nullptr, *ram = nullptr, *ram_dev = nullptr;
    int ctx_max = 262144;
    for (; ctx_max >= 8192; ctx_max /= 2) {
        const size_t b = static_cast<size_t>(ctx_max) / kPage * kKvPage;
        if (b + (size_t(1) << 30) < free_b && cudaMalloc(&card, b) == cudaSuccess) {
            if (cudaHostAlloc(&ram, b, cudaHostAllocMapped) == cudaSuccess) break;
            CK(cudaFree(card));
        }
        (void)cudaGetLastError();
        card = nullptr;
    }
    if (!card) {
        std::printf("FAIL no room: something else holds the card or the RAM (stop Nibbler and Ollama first)\n");
        return 1;
    }
    CK(cudaHostGetDevicePointer(&ram_dev, ram, 0));
    const size_t bytes = static_cast<size_t>(ctx_max) / kPage * kKvPage;
    const int pool = static_cast<int>(bytes / kExpert);
    const dim3 grid(sms * 4), block(512);
    fill_kernel<<<grid, block, 0, st>>>(reinterpret_cast<uint4*>(card), bytes / 16);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(ram, card, bytes, cudaMemcpyDeviceToHost, st));
    int *which, *group;
    uint32_t* sum;
    CK(cudaMalloc(&which, kLayers * kTopK * 4));
    CK(cudaMalloc(&group, kAttn * kGroups * 4));
    CK(cudaMalloc(&sum, 4));
    std::mt19937 g(1);
    bool same = true;
    // Median of 5 tokens, every one with other experts and other groups: nothing is served from L2 by repetition
    auto token = [&](const uint8_t* base, int ctx, uint32_t& check) {
        g.seed(static_cast<unsigned>(ctx) + 1);
        std::vector<double> t;
        check = 0;
        for (int r = 0; r < 6; ++r) {
            std::vector<int> w(kLayers * kTopK), s(kAttn * kGroups);
            for (int& v : w) v = static_cast<int>(g() % static_cast<unsigned>(pool));
            for (int l = 0; l < kAttn && ctx; ++l) {   // distinct groups in ascending order, as the selection leaves them
                const int n = ctx / 4;
                std::vector<int> all(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) all[static_cast<size_t>(i)] = i;
                for (int i = 0; i < kGroups; ++i) std::swap(all[static_cast<size_t>(i)], all[static_cast<size_t>(i) + g() % static_cast<unsigned>(n - i)]);
                std::sort(all.begin(), all.begin() + kGroups);
                std::copy_n(all.begin(), kGroups, s.begin() + l * kGroups);
            }
            CK(cudaMemcpyAsync(which, w.data(), w.size() * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(group, s.data(), s.size() * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(sum, 0, 4, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(ea, st));
            if (ctx == 0) {
                for (int l = 0; l < kLayers; ++l) expert_kernel<<<grid, block, 0, st>>>(base, which + l * kTopK, sum);
            } else {
                for (int l = 0; l < kAttn; ++l) {
                    keys_kernel<<<grid, block, 0, st>>>(base, l, ctx / 4, sum);
                    cells_kernel<<<grid, block, 0, st>>>(base, l, group + l * kGroups, sum);
                }
            }
            CK(cudaGetLastError());
            CK(cudaEventRecord(eb, st));
            CK(cudaEventSynchronize(eb));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, ea, eb));
            uint32_t v = 0;
            CK(cudaMemcpyAsync(&v, sum, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            check = check * 31 + v;
            if (r) t.push_back(ms);   // the first one warms up
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    auto both = [&](int ctx, double& on_card, double& in_ram) {
        uint32_t a = 0, b = 0;
        on_card = token(card, ctx, a), in_ram = token(ram_dev, ctx, b);
        if (a != b || a == 0) same = false, std::printf("FAIL the card and the RAM gave different bits\n");
    };
    double ec = 0, er = 0;
    both(0, ec, er);
    const double per_expert = (er - ec) / (kLayers * kTopK);
    std::printf("one token's memory time, Qwen3.8-Flash-Next (median of 5)\n");
    std::printf("experts, 480 of them        card %8.3f ms   RAM %8.2f ms   (one expert from RAM: +%.3f ms)\n", ec, er, per_expert);
    struct Row {
        int ctx;
        double card, ram;
    };
    std::vector<Row> rows;
    for (int ctx = 8192; ctx <= ctx_max; ctx *= 2) {
        Row r{ctx, 0, 0};
        both(ctx, r.card, r.ram);
        rows.push_back(r);
        std::printf("KV of %6d tokens         card %8.3f ms   RAM %8.2f ms   (%.2f GiB)\n", ctx, r.card, r.ram, ctx / kPage * kKvPage / 1073741824.0);
    }
    // The sum. Room for experts without any KV: free memory - 10.1 GiB of other weights and buffers - 3 GiB of reserve
    // (src/engine/expertplan.h). `rare`: how often an expert that was sent to the RAM is chosen against the average one: 1 = no
    // better than chance, 0.25 = the moves by use (src/engine/expertmove.h) keep the favourites on the card.
    std::printf("\nextra ms per token for what is read from RAM: KV on the card (fewer experts there) | KV in RAM (more experts on the card)\n");
    int kv_wins = 0, all = 0;
    for (const double free_gib : {61.5, 77.5})
        for (const double rare : {1.0, 0.25}) {
            std::printf("%s GB card, RAM experts chosen %s\n", free_gib < 70 ? "64" : "80", rare == 1.0 ? "as often as the others" : "a quarter as often as the average");
            for (const Row& r : rows) {
                const double kv = static_cast<double>(r.ctx) / kPage * kKvPage, room = (free_gib - 13.1) * 1073741824.0;
                auto miss = [&](double left) {   // experts in RAM x how often x the price
                    const double off = std::max(0.0, kLayers * kExperts - std::floor(left / kExpert));
                    return off / (kLayers * kExperts) * rare * kLayers * kTopK * per_expert;
                };
                const double a = miss(room - kv), b = miss(room) + (r.ram - r.card);
                ++all, kv_wins += a < b;
                std::printf("  context %6d: %7.2f | %7.2f   %s\n", r.ctx, a, b, a < b ? "KV on the card" : "experts on the card");
            }
        }
    std::printf("RESULT the KV cache of the running conversation belongs on the %s in %d of %d cases\n", kv_wins * 2 >= all ? "card" : "RAM side", kv_wins * 2 >= all ? kv_wins : all - kv_wins, all);
    std::printf("placement: %s\n", same ? "ok" : "FAILED");
    return !same;
}
