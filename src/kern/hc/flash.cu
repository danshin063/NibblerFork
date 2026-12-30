// flash.cu - the hyper-connection read of Qwen3.8-Flash-Next (hidden 2560, rank 320; NIBBLER_MODEL=flash-next). hc.cu, window.cu and
// chunk.cu cut one kernel's work for 4 x 2048 values and rank 256 down to the thread; here the same formulas (spec 01 4.4, 4.5) run
// as six launches with the two large matrices through prod(): more launches per read, nothing tuned, any size.
//   prep    (row, stream) per CTA: fold or embed, R back, the stream's norm, xn = (R rsqrt(ms + eps)) (1 + w): f32 and bf16
//   down    z = W_down bf16(xn)                                     inject  u = W_inj bf16(xn)
//   lo      lo = bf16(silu(z / 4)), w = 2 sigmoid(u / 4)
//   up      a = W_up lo
//   mix     mixed = ((g0 x0 + g2 x2) + (g1 x1 + g3 x3)) / 4, g = sigmoid(a), x = xn in f32
// Every row is computed by itself in a fixed order: its bits do not depend on the other rows or on ncap (design A1).
// A prompt chunk (read_chunk) is the same six launches for more rows, its products as prod_rows() tiles: the bits of read_window.
// Up to 8 rows (read_window; every round of the generation) take one launch instead, few_kernel, with the same bits.
// The E4M3 format is not there yet.
#include "src/kern/hc/device.cuh"
#include "src/kern/hc/hc.h"
#include "src/kern/prod/prod.h"

#include <cuda_fp16.h>

#include <cstdlib>

#if !FP4_FLASH_NEXT
#error "flash.cu is for NIBBLER_MODEL=flash-next; Qwen4 has hc.cu, window.cu, chunk.cu"
#endif

namespace fp4::hc {
namespace {

using namespace fp4::kdev;

constexpr int kT = kHidden / 8, kW = kT / 32;   // a thread takes 8 values of one stream: 320 threads, 10 warps
static_assert(kHidden % 256 == 0 && kRank % 64 == 0 && kRank <= kT);

struct Work {
    float* xn;        // [rows][kWidth]
    uint16_t* xb;     // [rows][kWidth] bf16(xn)
    float* z;         // [rows][kRank]
    float* u;         // [rows][16]
    uint16_t* lo;     // [rows][kRank]
    float* a;         // [rows][kWidth]
};
constexpr size_t al(size_t b) { return (b + 255) & ~size_t(255); }
// The buffers for up to `rows` rows (102 KB each) from `base` on; `end` (may be null): the byte behind them.
Work work(uint8_t* b, size_t rows, uint8_t** end = nullptr) {
    auto take = [&](size_t bytes) {
        uint8_t* p = b;
        b += al(bytes);
        return p;
    };
    Work w{};
    w.xn = reinterpret_cast<float*>(take(rows * kWidth * 4));
    w.xb = reinterpret_cast<uint16_t*>(take(rows * kWidth * 2));
    w.z = reinterpret_cast<float*>(take(rows * kRank * 4));
    w.u = reinterpret_cast<float*>(take(rows * 16 * 4));
    w.lo = reinterpret_cast<uint16_t*>(take(rows * kRank * 2));
    w.a = reinterpret_cast<float*>(take(rows * kWidth * 4));
    if (end) *end = b;
    return w;
}
size_t work_bytes(size_t rows) {   // carved at a made-up base: only added up
    uint8_t *const base = reinterpret_cast<uint8_t*>(uintptr_t{1} << 40), *end = nullptr;
    work(base, rows, &end);
    return static_cast<size_t>(end - base);
}

__device__ __forceinline__ int live(const int32_t* nrows, int ncap) {
    return min(max(*reinterpret_cast<const volatile int32_t*>(nrows), 0), ncap);
}
__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    const float4 a = ldcg4(p), b = ldcg4(p + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ void bf8(const uint16_t* p, float (&v)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = bf_lo(w[i]), v[2 * i + 1] = bf_hi(w[i]);
}

// One stream c of row j by the first kT threads of a CTA; the other threads only meet its barrier.
__device__ __forceinline__ void prep(const Read& a, const Work& w, const int j, const int c, float* part) {
    if (threadIdx.x >= kT) {
        __syncthreads();
        return;
    }
    const int d = 8 * threadIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* Rp = a.R + static_cast<size_t>(j) * kWidth + c * kHidden + d;
    float x[8], g[8];
    if (a.src == Source::kEmbed) {
        const int id = a.ids[static_cast<size_t>(j) * a.ids_stride];
        const uint16_t* e = id < kVocab ? a.emb + static_cast<size_t>(id) * kHidden : a.emb_x + static_cast<size_t>(id - kVocab) * kHidden;
        bf8(e + d, x);
    } else {
        load8(Rp, x);
        if (a.src == Source::kFold) {
            float y[8];
            load8(a.y + static_cast<size_t>(j) * kHidden + d, y);
            const float wi = a.w_in[j * 4 + c];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = __fmaf_rn(wi, y[i], x[i]);
        }
    }
    if (a.src != Source::kStreams) store8(Rp, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = __fmaf_rn(x[i], x[i], ss);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float sum = part[0];
#pragma unroll
    for (int i = 1; i < kW; ++i) sum = __fadd_rn(sum, part[i]);
    const float s = __frsqrt_rn(__fadd_rn(__fmul_rn(sum, 1.0f / kHidden), 1e-6f));
    bf8(a.m.norm + c * kHidden + d, g);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = __fmul_rn(__fmul_rn(x[i], s), __fadd_rn(1.0f, g[i]));
    const size_t o = static_cast<size_t>(j) * kWidth + c * kHidden + d;
    store8(w.xn + o, x);
    *reinterpret_cast<uint4*>(w.xb + o) = make_uint4(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]), pack_bf16(x[4], x[5]), pack_bf16(x[6], x[7]));
}

__global__ void __launch_bounds__(kT) prep_kernel(const Read a, const Work w, const int ncap) {
    __shared__ float part[kW];
    pdl_trigger();
    const int j = blockIdx.x >> 2, c = blockIdx.x & 3;
    pdl_wait();
    if (j < live(a.nrows, ncap)) prep(a, w, j, c, part);
}

// ---- Up to 8 rows in one launch (every round of the generation) -------------------------------------------------------------------
// The six launches above need 73 us for one row, of which the weights' 13 MB are 10 (2026-12-23). Here 40 CTAs of 16 warps, all
// resident, do the same in three phases with two grid barriers, and the up matrix loads while the down product runs. The bits are
// prod()'s: its chains (kChains runs of K, each summed in ascending k inside the mma accumulator) and its tree of their sums.
constexpr int kFew = kMaxRows, kFewCtas = 2 * (kRank / 16), kFewWarps = 16, kChains = 8, kDownSteps = kWidth / 64 / kChains;
static_assert(kFew == 8 && kFewCtas * kFewWarps * 4 == kHidden && kT <= 32 * kFewWarps && 4 * kFew <= kFewCtas && kDownSteps % 2 == 0);
constexpr int kLoStride = kRank + 8;
struct Few {
    unsigned* bar;   // the grid barrier's word: zero once, then never reset
    float* z;        // [2 halves of the chains][8 rows][kRank]
    float* u;        // [2][8 rows][16]
    Work w;
};
Few few(uint8_t* b, uint8_t** end = nullptr) {
    Few f{};
    f.bar = reinterpret_cast<unsigned*>(b), b += 256;
    f.z = reinterpret_cast<float*>(b), b += al(size_t{2} * kFew * kRank * 4);
    f.u = reinterpret_cast<float*>(b), b += al(size_t{2} * kFew * 16 * 4);
    f.w = work(b, kFew, end);
    return f;
}
size_t few_bytes() {
    uint8_t *const base = reinterpret_cast<uint8_t*>(uintptr_t{1} << 40), *end = nullptr;
    few(base, &end);
    return static_cast<size_t>(end - base);
}

__global__ void __launch_bounds__(32 * kFewWarps, 1) few_kernel(const Read a, const Few f) {
    __shared__ float part[kW];
    __shared__ __align__(16) float red[2][4][4][32];              // [product][chain][value][lane]
    __shared__ __align__(16) uint16_t lo[kFew * kLoStride];
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, warp = tid >> 5, b = blockIdx.x;
    pdl_trigger();
    pdl_wait();
    const int W = live(a.nrows, kFew);
    // ---- 1: the streams, their norms, xn (CTA 4 j + c)
    if (b < 4 * W) prep(a, f.w, b >> 2, b & 3, part);

    // Up: warp q takes d = 4 q .. 4 q + 3 of all four streams, rows g = 4 c + e and g + 8 = 4 (c + 2) + e of its tile
    const int q = b * kFewWarps + warp, uc = g >> 2, ud = 4 * q + (g & 3);
    uint4 wu[kRank / 64][4];
    auto load_up = [&] {
        const uint16_t* ra = a.m.up + (static_cast<size_t>(uc) * kHidden + ud) * kRank + 16 * t;
        const uint16_t* rb = ra + 2 * static_cast<size_t>(kHidden) * kRank;
#pragma unroll
        for (int s = 0; s < kRank / 64; ++s)
            wu[s][0] = ldw(ra + 64 * s), wu[s][1] = ldw(ra + 64 * s + 8), wu[s][2] = ldw(rb + 64 * s), wu[s][3] = ldw(rb + 64 * s + 8);
    };
    // ---- 2: z = W_down xb: tile b / 2, chains 4 (b & 1) + warp in warps 0..3; u = W_inj xb: warps 4..7 of CTAs 0 and 1
    const int job = warp >> 2, half = b & 1;
    if (job == 0 || (job == 1 && b < 2 && a.m.inject)) {
        const int rows = job ? 4 : 16, s0 = (4 * half + (warp & 3)) * kDownSteps;
        const uint16_t* ra = (job ? a.m.inject : a.m.down + static_cast<size_t>(b >> 1) * 16 * kWidth) + static_cast<size_t>(g) * kWidth + s0 * 64 + 16 * t;
        const uint16_t* rb = ra + 8 * static_cast<size_t>(kWidth);
        const uint4 zero = make_uint4(0, 0, 0, 0);
        auto load = [&](uint4 (&u)[2][4], int s) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u[i][0] = g < rows ? ldw(ra + 64 * (s + i)) : zero, u[i][1] = g < rows ? ldw(ra + 64 * (s + i) + 8) : zero;
                u[i][2] = rows == 16 ? ldw(rb + 64 * (s + i)) : zero, u[i][3] = rows == 16 ? ldw(rb + 64 * (s + i) + 8) : zero;
            }
        };
        const uint16_t* x = f.w.xb + static_cast<size_t>(g) * kWidth + s0 * 64 + 16 * t;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        auto sum = [&](const uint4 (&u)[2][4], int s) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t xw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (g < W) {
                    const uint4 l0 = __ldcg(reinterpret_cast<const uint4*>(x + 64 * (s + i))), l1 = __ldcg(reinterpret_cast<const uint4*>(x + 64 * (s + i) + 8));
                    xw[0] = l0.x, xw[1] = l0.y, xw[2] = l0.z, xw[3] = l0.w, xw[4] = l1.x, xw[5] = l1.y, xw[6] = l1.z, xw[7] = l1.w;
                }
                mma_chunk(d, u[i][0], u[i][1], u[i][2], u[i][3], xw);
            }
        };
        uint4 A[2][4], B[2][4];   // two units: one in flight while the other is computed
        load(A, 0), load(B, 2);
        grid_sync(f.bar);
        for (int s = 0; s < kDownSteps; s += 4) {
            sum(A, s);
            if (s + 4 < kDownSteps) load(A, s + 4);
            if (s + 2 < kDownSteps) sum(B, s + 2);
            if (s + 6 < kDownSteps) load(B, s + 6);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) red[job][warp & 3][i][lane] = d[i];
        load_up();
        __syncthreads();
        if ((warp & 3) == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto& p = red[job];
                d[i] = __fadd_rn(__fadd_rn(p[0][i][lane], p[1][i][lane]), __fadd_rn(p[2][i][lane], p[3][i][lane]));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = 2 * t + i;
                if (j >= W) continue;
                if (job) {
                    if (g < 4) f.u[(half * kFew + j) * 16 + g] = d[i];
                } else {
                    float* z = f.z + static_cast<size_t>(half * kFew + j) * kRank + (b >> 1) * 16 + g;
                    z[0] = d[i], z[8] = d[i + 2];
                }
            }
        }
    } else {
        load_up();   // the idle warps' weights arrive beside the down matrix
        grid_sync(f.bar);
        __syncthreads();
    }
    grid_sync(f.bar);
    // ---- 3: lo and the injection weights, then a = W_up lo and the mix
    for (int i = tid; i < W * kRank; i += 32 * kFewWarps) {
        const int j = i / kRank, k = i % kRank;
        const float z = __fadd_rn(ldcg(f.z + i), ldcg(f.z + static_cast<size_t>(kFew) * kRank + i));
        const __nv_bfloat16 h = __float2bfloat16_rn(silu(__fmul_rn(z, 0.25f)));
        lo[j * kLoStride + k] = *reinterpret_cast<const uint16_t*>(&h);
    }
    if (b == 0 && a.m.inject && tid < 4 * W) {
        const int j = tid >> 2, c = tid & 3;
        const float u = __fadd_rn(ldcg(f.u + j * 16 + c), ldcg(f.u + (kFew + j) * 16 + c));
        a.w_out[j * 4 + c] = __fmul_rn(2.0f, sigmoid(__fmul_rn(u, 0.25f)));
    }
    float x[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = 2 * t + i;
        if (j < W) {
            const float* p = f.w.xn + static_cast<size_t>(j) * kWidth + uc * kHidden + ud;
            x[i][0] = ldcg(p), x[i][1] = ldcg(p + 2 * kHidden);
        }
    }
    __syncthreads();
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < kRank / 64; ++s) {
        uint32_t xw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (g < W) {
            const uint4* p = reinterpret_cast<const uint4*>(lo + g * kLoStride + 64 * s + 16 * t);
            const uint4 l0 = p[0], l1 = p[1];
            xw[0] = l0.x, xw[1] = l0.y, xw[2] = l0.z, xw[3] = l0.w, xw[4] = l1.x, xw[5] = l1.y, xw[6] = l1.z, xw[7] = l1.w;
        }
        mma_chunk(d, wu[s][0], wu[s][1], wu[s][2], wu[s][3], xw);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // lane g has streams c and c + 2, lane g ^ 4 the other two
        const float own = __fadd_rn(__fmul_rn(sigmoid(d[i]), x[i][0]), __fmul_rn(sigmoid(d[i + 2]), x[i][1]));
        const float m = __fmul_rn(__fadd_rn(own, __shfl_xor_sync(0xffffffffu, own, 16)), 0.25f);
        const int j = 2 * t + i;
        if (g < 4 && j < W) {
            const size_t o = static_cast<size_t>(j) * kHidden + ud;
            if (a.mixed) a.mixed[o] = m;
            if (a.mixed_bf16) {
                const __nv_bfloat16 h = __float2bfloat16_rn(m);
                a.mixed_bf16[o] = *reinterpret_cast<const uint16_t*>(&h);
            }
            if (a.mixed_f16) a.mixed_f16[o] = __half_as_ushort(__float2half_rn(m));
        }
    }
}
bool g_few = false;   // setup(): the card can hold all CTAs of few_kernel at once

__global__ void __launch_bounds__(kRank) lo_kernel(const Read a, const Work w, const int ncap) {
    pdl_trigger();
    const int j = blockIdx.x, k = threadIdx.x;
    pdl_wait();
    if (j >= live(a.nrows, ncap)) return;
    const __nv_bfloat16 h = __float2bfloat16_rn(silu(__fmul_rn(w.z[static_cast<size_t>(j) * kRank + k], 0.25f)));
    w.lo[static_cast<size_t>(j) * kRank + k] = *reinterpret_cast<const uint16_t*>(&h);
    if (a.m.inject && k < 4) a.w_out[j * 4 + k] = __fmul_rn(2.0f, sigmoid(__fmul_rn(w.u[j * 16 + k], 0.25f)));
}

__global__ void __launch_bounds__(kT) mix_kernel(const Read a, const Work w, const int ncap) {
    pdl_trigger();
    const int j = blockIdx.x, d = 8 * threadIdx.x;
    pdl_wait();
    if (j >= live(a.nrows, ncap)) return;
    float t[4][8];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float x[8], g[8];
        const size_t o = static_cast<size_t>(j) * kWidth + c * kHidden + d;
        load8(w.xn + o, x), load8(w.a + o, g);
#pragma unroll
        for (int i = 0; i < 8; ++i) t[c][i] = __fmul_rn(sigmoid(g[i]), x[i]);
    }
    float m[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = __fmul_rn(__fadd_rn(__fadd_rn(t[0][i], t[2][i]), __fadd_rn(t[1][i], t[3][i])), 0.25f);
    const size_t o = static_cast<size_t>(j) * kHidden + d;
    if (a.mixed) store8(a.mixed + o, m);
    if (a.mixed_bf16)
        *reinterpret_cast<uint4*>(a.mixed_bf16 + o) = make_uint4(pack_bf16(m[0], m[1]), pack_bf16(m[2], m[3]), pack_bf16(m[4], m[5]), pack_bf16(m[6], m[7]));
    if (a.mixed_f16)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.mixed_f16[o + i] = __half_as_ushort(__float2half_rn(m[i]));
}

template <class K, class... A>
cudaError_t launch(K kernel, int grid, int threads, cudaStream_t st, bool pdl, A... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid), cfg.blockDim = dim3(threads), cfg.stream = st;
#if FP4_SM80
    (void)pdl;   // no programmatic dependent launch on 8.0 (src/gpu/sm80.cuh)
#else
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr, cfg.numAttrs = pdl ? 1 : 0;
#endif
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

kern::ProdMatrix matrix(const uint16_t* w, int M, int K) {
    return {kern::WFmt::bf16, M, K, kern::prod_chains(kern::WFmt::bf16, M, K), w, nullptr, 1.f};
}

// One read of up to ncap rows; prod_rows() is prod() up to 32 rows and tiles with the same bits above. A caller's workspace
// is carved for the call's own ncap, so a small chunk uses the front of the large chunks' buffer.
cudaError_t read_rows(const Read& r, int ncap, cudaStream_t st, bool pdl, bool window = false) {
    if (r.R16 || r.hc2 || r.m.fmt != WFmt::kBf16 || !r.nrows || !r.work || !r.R) return cudaErrorInvalidValue;
    if (!r.mixed && !r.mixed_bf16 && !r.mixed_f16) return cudaErrorInvalidValue;
    if (window && ncap <= kFew && g_few) return launch(few_kernel, kFewCtas, 32 * kFewWarps, st, pdl, r, few(static_cast<uint8_t*>(r.work)));
    // in a window's workspace few_kernel's part comes first: its barrier word must stay as it is
    const Work w = work(static_cast<uint8_t*>(r.work) + (window ? few_bytes() : 0), static_cast<size_t>(ncap));
    auto prod = [&](const uint16_t* m, int M, int K, const uint16_t* x, float* y, int ldy) {
        return kern::prod_rows(matrix(m, M, K), kern::XFmt::x16, x, K, y, ldy, ncap, r.nrows, st, pdl);
    };
    cudaError_t e;
    if ((e = launch(prep_kernel, 4 * ncap, kT, st, pdl, r, w, ncap)) != cudaSuccess) return e;
    if ((e = prod(r.m.down, kRank, kWidth, w.xb, w.z, kRank)) != cudaSuccess) return e;
    if (r.m.inject)
        if ((e = prod(r.m.inject, 4, kWidth, w.xb, w.u, 16)) != cudaSuccess) return e;
    if ((e = launch(lo_kernel, ncap, kRank, st, pdl, r, w, ncap)) != cudaSuccess) return e;
    if ((e = prod(r.m.up, kWidth, kRank, w.lo, w.a, kWidth)) != cudaSuccess) return e;
    return launch(mix_kernel, ncap, kT, st, pdl, r, w, ncap);
}

}  // namespace

size_t workspace_bytes() { return few_bytes() + work_bytes(kMaxWindow); }
cudaError_t setup() {
    int per_sm = 0, sms = 0, dev = 0;
    cudaError_t e;
    if ((e = cudaGetDevice(&dev)) != cudaSuccess || (e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess) return e;
    if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, few_kernel, 32 * kFewWarps, 0)) != cudaSuccess) return e;
    const char* off = std::getenv("NIBBLER_HC_FEW");   // 0: the six launches at every size (tests, measurements)
    g_few = per_sm * sms >= kFewCtas && !(off && off[0] == '0');
    // the products' chains as few_kernel has them
    if (kern::prod_chains(kern::WFmt::bf16, kRank, kWidth) != kChains || kern::prod_chains(kern::WFmt::bf16, 4, kWidth) != kChains ||
        kern::prod_chains(kern::WFmt::bf16, kWidth, kRank) != 1) g_few = false;
    return cudaSuccess;
}

cudaError_t read_window(const Read& r, int ncap, cudaStream_t st, bool pdl) {
    return ncap < 1 || ncap > kMaxWindow ? cudaErrorInvalidValue : read_rows(r, ncap, st, pdl, true);
}
cudaError_t read(const Read& r, cudaStream_t st, bool pdl) { return read_window(r, kMaxRows, st, pdl); }
cudaError_t read_m1(const Read& r, cudaStream_t st, bool pdl) { return read_window(r, kMaxRows, st, pdl); }
cudaError_t window_kernel_launch(const Read& r, int ncap, cudaStream_t st, bool pdl) { return read_window(r, ncap, st, pdl); }

size_t chunk_workspace_bytes(int ncap) { return work_bytes(static_cast<size_t>(ncap < kMaxWindow ? kMaxWindow : ncap)); }
cudaError_t read_chunk(const Read& r, int ncap, cudaStream_t st, bool pdl) {
    return ncap < 1 ? cudaErrorInvalidValue : read_rows(r, ncap, st, pdl);
}

size_t e4m3_scratch_bytes() { return 0; }
cudaError_t convert_e4m3(Module&, void*, cudaStream_t) { return cudaErrorNotSupported; }
size_t read_bytes(const Module& m) { return 2 * (2ull * kRank * kWidth + kWidth + (m.inject ? 4ull * kWidth : 0)); }

}  // namespace fp4::hc
