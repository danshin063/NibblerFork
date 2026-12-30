// mtp.cu - see mtp.h.
#include "src/engine/mtp.h"

#include <cuda_runtime.h>

#include "src/gpu/kernels.cuh"

namespace fp4::engine {
namespace {

constexpr int kH = dims::kHidden, kW = 4 * kH;
constexpr int kInThreads = kH / 8;   // 8 values of every stream and of the embedding row per thread
static_assert(kInThreads % 32 == 0);
constexpr uint32_t kEmbRows = 248320;   // embed_tokens

__device__ __forceinline__ int live(const int32_t* n, int ncap) {
    const int v = *reinterpret_cast<const volatile int32_t*>(n);
    return v < 0 ? 0 : v < ncap ? v : ncap;
}
__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint32_t bf_rn(float x) {   // nearest, ties to even
    const uint32_t u = __float_as_uint(x);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ void put8(uint16_t* p, const float (&v)[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = bf_rn(v[2 * i]) | bf_rn(v[2 * i + 1]) << 16;
    *reinterpret_cast<uint4*>(p) = make_uint4(w[0], w[1], w[2], w[3]);
}

// A CTA per slot of the window; lane i takes its rows i, i + 32, ..
__global__ void __launch_bounds__(32) plan_kernel(const MtpPlan p, MtpTables* t) {
    const int k = blockIdx.x, lane = threadIdx.x;
    const qsa::Slot s = p.slots[k];
    const int keep = s.keep, nd = p.drafted ? live(p.n_drafted, p.drafted) : 0;
    const int after = p.host_next ? p.host_next[k] : p.anchor[4 * k + 1];
    if (s.nrows > 0)
        for (int i = lane; i < s.nrows; i += 32) {
            const int r = s.row0 + i;
            t->next[r] = i == keep - 1 ? after : i + 1 < s.nrows ? p.ids[r + 1] : p.ids[r];
        }
    if (lane == 0) {
        qsa::Slot a = s;
        if (k < nd && keep > 0) a.keep = keep - 1;
        t->a[k] = a;
        t->last[k] = s.row0 + (keep > 0 ? keep - 1 : 0);
        t->state[k] = s.state;
    }
    if (lane < kMtpMaxDrafts) {
        qsa::Slot b{};
        b.row0 = k, b.nrows = k < nd && keep > 0 ? 1 : 0, b.pos0 = s.pos0 + keep - 1 + lane, b.keep = b.nrows, b.state = s.state, b.delta = s.delta;
        t->step[lane][k] = b;
    }
    if (k == 0 && lane == 8) t->n4 = 4 * *p.nrows;
    if (k == 0 && lane == 9) t->nd = nd, t->nd4 = 4 * nd;
}

// A CTA per row.
__global__ void __launch_bounds__(kInThreads) in_kernel(const MtpIn a, const int ncap) {
    __shared__ float part[kInThreads / 32][2];
    const int r = blockIdx.x, n = live(a.nrows, ncap), d = 8 * threadIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (r == 0 && threadIdx.x == 0 && a.n4) *a.n4 = 4 * n;
    if (r >= n) return;
    const float* h = a.h + static_cast<size_t>(r) * kW + d;
    float x[4][8], e[8], sh = 0.f, se = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 u = *reinterpret_cast<const float4*>(h + c * kH), v = *reinterpret_cast<const float4*>(h + c * kH + 4);
        x[c][0] = u.x, x[c][1] = u.y, x[c][2] = u.z, x[c][3] = u.w, x[c][4] = v.x, x[c][5] = v.y, x[c][6] = v.z, x[c][7] = v.w;
#pragma unroll
        for (int i = 0; i < 8; ++i) sh += x[c][i] * x[c][i];
    }
    const uint32_t id = static_cast<uint32_t>(a.next[r]);   // a guess of rows nobody keeps may be anything: never outside the table
    const uint4 w = *reinterpret_cast<const uint4*>(a.emb + static_cast<size_t>(id < kEmbRows ? id : 0) * kH + d);
    const uint32_t q[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) e[2 * i] = __uint_as_float(q[i] << 16), e[2 * i + 1] = __uint_as_float(q[i] & 0xFFFF0000u);
#pragma unroll
    for (int i = 0; i < 8; ++i) se += e[i] * e[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) sh += __shfl_xor_sync(0xffffffffu, sh, o), se += __shfl_xor_sync(0xffffffffu, se, o);
    if (lane == 0) part[warp][0] = sh, part[warp][1] = se;
    __syncthreads();
    sh = se = 0.f;
#pragma unroll
    for (int i = 0; i < kInThreads / 32; ++i) sh += part[i][0], se += part[i][1];
    const float fh = __frsqrt_rn(sh * (1.f / kW) + 1e-6f), fe = __frsqrt_rn(se * (1.f / kH) + 1e-6f);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[c][i] = x[c][i] * fh * (1.f + bf(a.wh[c * kH + d + i]));
        put8(a.xh + (static_cast<size_t>(r) * 4 + c) * kH + d, x[c]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) e[i] = e[i] * fe * (1.f + bf(a.we[d + i]));
    put8(a.xe + static_cast<size_t>(r) * kH + d, e);
}

__global__ void __launch_bounds__(kH / 4) add_kernel(float* x, const float* e, const int32_t* nrows, const int ncap) {
    const int r = blockIdx.x, d = 4 * threadIdx.x;
    if (r >= live(nrows, ncap)) return;
    const float4 v = *reinterpret_cast<const float4*>(e + static_cast<size_t>(r) * kH + d);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float4* p = reinterpret_cast<float4*>(x + (static_cast<size_t>(r) * 4 + c) * kH + d);
        const float4 u = *p;
        *p = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
    }
}

__global__ void __launch_bounds__(512) pick_kernel(const MtpTables* t, const float* R, const float* X, const float* W, float* Rb, float* Xb,
                                                   float* Wb, const int ncap) {
    const int k = blockIdx.x;
    if (k >= live(&t->nd, ncap)) return;
    const size_t r = t->last[k];
    for (int i = threadIdx.x; i < kW / 4; i += blockDim.x) reinterpret_cast<float4*>(Rb + static_cast<size_t>(k) * kW)[i] = reinterpret_cast<const float4*>(R + r * kW)[i];
    for (int i = threadIdx.x; i < kH / 4; i += blockDim.x) reinterpret_cast<float4*>(Xb + static_cast<size_t>(k) * kH)[i] = reinterpret_cast<const float4*>(X + r * kH)[i];
    if (threadIdx.x < 4) Wb[4 * k + threadIdx.x] = W[4 * r + threadIdx.x];
}

__global__ void __launch_bounds__(qsa::kIdxDim) tail_kernel(const MtpTables* t, const float* tail, float* spare, const int ncap) {
    const int k = blockIdx.x;
    if (k >= live(&t->nd, ncap)) return;
    const size_t o = static_cast<size_t>(t->state[k]) * qsa::kTailFloats + static_cast<size_t>(qsa::kLayers) * 4 * qsa::kIdxDim + 4 * threadIdx.x;
    *reinterpret_cast<float4*>(spare + o) = *reinterpret_cast<const float4*>(tail + o);
}

__global__ void __launch_bounds__(32) out_kernel(MtpTables* t, const int32_t* argmax, const float* max_logit, const float* lse, int32_t* ids,
                                                 float* q, const int ld, const int j, const int ncap) {
    const int k = threadIdx.x;
    if (k >= live(&t->nd, ncap)) return;
    const int id = argmax[k];
    t->draft[k] = id;
    ids[k * ld + j] = id;
    q[k * ld + j] = __expf(max_logit[k] - lse[k]);
}

// A CTA per row: warp w takes candidates w and w + 8, lane i every 32nd group of 8 values
constexpr int kBestThreads = 256;
static_assert(kH % 256 == 0 && kMtpBest == 2 * kBestThreads / 32);
__global__ void __launch_bounds__(kBestThreads) rescore_kernel(const uint16_t* lm, const float* x, const int32_t* top, const int32_t* nrows, int32_t* argmax,
                                                               const int ncap) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (r >= live(nrows, ncap)) return;
    __shared__ float val[kMtpBest];
    const float* xr = x + static_cast<size_t>(r) * kH;
    const int32_t* tr = top + static_cast<size_t>(r) * kMtpBest;
    const uint16_t* const a = lm + static_cast<size_t>(tr[w]) * kH;
    const uint16_t* const b = lm + static_cast<size_t>(tr[w + 8]) * kH;
    float sa = 0.f, sb = 0.f;
    for (int i = 8 * lane; i < kH; i += 256)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = bf(static_cast<uint16_t>(bf_rn(xr[i + k])));
            sa = __fmaf_rn(bf(a[i + k]), v, sa), sb = __fmaf_rn(bf(b[i + k]), v, sb);
        }
#pragma unroll
    for (int o = 16; o; o >>= 1) sa += __shfl_xor_sync(0xffffffffu, sa, o), sb += __shfl_xor_sync(0xffffffffu, sb, o);
    if (lane == 0) val[w] = sa, val[w + 8] = sb;
    __syncthreads();
    if (threadIdx.x) return;
    int best = 0;
    for (int k = 1; k < kMtpBest; ++k)
        if (val[k] > val[best] || (val[k] == val[best] && tr[k] < tr[best])) best = k;
    argmax[r] = tr[best];
}

}  // namespace

cudaError_t mtp_rescore(const uint16_t* lm_head, const float* x, const int32_t* top, const int32_t* nrows, int32_t* argmax, int ncap, cudaStream_t s) {
    if (!lm_head || !x || !top || !nrows || !argmax || ncap < 1) return cudaErrorInvalidValue;
    return gpu::launch_pdl(rescore_kernel, dim3(ncap), dim3(kBestThreads), 0, s, lm_head, x, top, nrows, argmax, ncap);
}
cudaError_t mtp_plan(const MtpPlan& p, MtpTables* t, cudaStream_t s) {
    if (p.max_slots < 1 || p.max_slots > kMtpMaxSlots || p.drafted > p.max_slots || (!p.anchor && !p.host_next)) return cudaErrorInvalidValue;
    return gpu::launch_pdl(plan_kernel, dim3(p.max_slots), dim3(32), 0, s, p, t);
}
cudaError_t mtp_in(const MtpIn& a, int ncap, cudaStream_t s) { return gpu::launch_pdl(in_kernel, dim3(ncap), dim3(kInThreads), 0, s, a, ncap); }
cudaError_t mtp_add(float* x, const float* e, const int32_t* nrows, int ncap, cudaStream_t s) {
    return gpu::launch_pdl(add_kernel, dim3(ncap), dim3(kH / 4), 0, s, x, e, nrows, ncap);
}
cudaError_t mtp_pick(const MtpTables* t, const float* R, const float* X, const float* W, float* Rb, float* Xb, float* Wb, int ncap, cudaStream_t s) {
    return gpu::launch_pdl(pick_kernel, dim3(ncap), dim3(512), 0, s, t, R, X, W, Rb, Xb, Wb, ncap);
}
cudaError_t mtp_tail_copy(const MtpTables* t, const float* tail, float* spare, int ncap, cudaStream_t s) {
    return gpu::launch_pdl(tail_kernel, dim3(ncap), dim3(qsa::kIdxDim), 0, s, t, tail, spare, ncap);
}
cudaError_t mtp_out(MtpTables* t, const int32_t* argmax, const float* max_logit, const float* lse, int32_t* ids, float* q, int ld, int j, int ncap,
                    cudaStream_t s) {
    if (ncap > 32) return cudaErrorInvalidValue;
    return gpu::launch_pdl(out_kernel, dim3(1), dim3(32), 0, s, t, argmax, max_logit, lse, ids, q, ld, j, ncap);
}

}  // namespace fp4::engine
