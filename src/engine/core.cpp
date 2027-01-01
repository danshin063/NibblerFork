// core.cpp - the forward pass (design M1, M2, M3, M5): load and placement, the engine's buffers in the arena, slot
// state, the round recorded once per window bucket (1, 2, 4, 8, 16, 32 rows) and captured as CUDA graphs with PDL in
// every kernel (design A10, F3) - with the DFlash 2 taps, ring commit and drafter block (design section 7) - the
// prompt chunk graphs (A16), the launch with a spin wait on the mapped done word, the debug graph of ref_match, the
// per-family profile and the state fingerprints of the identity tests.
#include "src/engine/core.h"
#include "src/engine/expertmove.h"
#include "src/engine/expertplan.h"

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include "src/engine/sha256_linux.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <map>
#include <thread>
#include <numeric>
#include <utility>
#include <vector>

#include "src/engine/kernels.h"
#include "src/engine/mtp.h"
#include "src/engine/memplan.h"
#include "src/engine/policy.h"
#include "src/gpu/arena.h"
#include "src/gpu/gpu.h"
#include "src/gpu/kernels.h"
#include "src/gpu/stream.h"
#include "src/kern/draft/draft.h"
#include "src/kern/gdn/gdn.h"
#include "src/kern/hc/hc.h"
#include "src/kern/head/head.h"
#include "src/kern/head/head2.h"
#include "src/kern/moe/moe.h"
#include "src/kern/ple/ple.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/mx8.h"
#include "src/kern/prod/prod.h"
#include "src/kern/qsa/qsa.h"
#include "src/load/loader.h"
#include "src/load/mtp.h"

namespace fp4::engine {
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr int kH = dims::kHidden, kW = 4 * kH;
constexpr int kGdnLayers = dims::kGdnLayers, kExpertsPerRow = kern::kMoeTopK;
constexpr int kRows = kMaxWide;                                // rows of the largest window (a wide copy round): the
                                                               // control block's and head results' row arrays; the row
                                                               // buffers are sized for Impl::rows_max
constexpr int kWS = kMaxWindowSlots;
// The draft tree (README "Draft tree"): leaves are QSA slot entries of their own right after the window's slots, at
// most kLeafCap in a window; the QSA kernels take up to 32 entries. A window's slots and leaves never exceed its rows
// (every slot has >= 1 row, every leaf is a row), so they always fit.
constexpr int kQsaSlots = 32;
constexpr int kLeafCap = 16;
static_assert(kWS <= kQsaSlots && kMaxWindow <= kQsaSlots);   // a wide window holds one slot and no leaves
constexpr int kGdnProj = 2 * gdn::kHeads + gdn::kQkv + gdn::kValue;   // [a | b | qkv | z] = 12,352 outputs
constexpr int kOffA = 0, kOffB = gdn::kHeads, kOffM = 2 * gdn::kHeads, kOffZ = kOffM + gdn::kQkv;
constexpr int kX16Rows = 16;                                  // windows from this many rows feed 16-bit product rows
constexpr int kRingRows = 48;                                  // PLE ring rows per slot (>= 9 + kMaxWindow, spec 06 6);
                                                               // with wide copy rounds 9 + wide (Impl::ring_rows)
constexpr int kPleRingRows = 1024 + 9;                          // the PLE prompt ring: 1,024-row sub-chunks (33.8 MB)
constexpr size_t kExpertBytes = kern::kMoeExpertBytes;                       // one routed expert: codes + scales of gate, up, down
constexpr int kTapLd = kern::kDraftTapWidth;                   // a row of taps: [5][2048] f32
// DFlash 2 tap k is taken behind the attention read of this layer: Qwen4 taps that read, Flash-Next the streams it has just folded the
// layer before into.
constexpr int tap_layer(int k) { return kern::kDraftTapLayers[k] + (FP4_FLASH_NEXT ? 1 : 0); }
static_assert(tap_layer(4) < kLayers);
constexpr int kMaxChunk = kChunkBuckets[kChunkBucketCount - 1];
// A snapshot point at most this far before a read's end is taken inside the chunk that covers it (README "Snapshot
// inside the chunk"): the rings are positional and the rows past the point must not push out what a resume at the
// point reads (PLE ring: 9 rows back; DFlash ring: kDraftReach back, 2,064 cells).
constexpr int kSnapReach = 16;
// taps of the prompt's last kDraftReach positions (and, with a snapshot inside the read, those of the point's)
constexpr int kRingTapRows = 2048 + 32;
constexpr int kRingCalls = kRingTapRows / kern::kDraftMaxCommit;   // ring commit calls of 32 rows
constexpr int kRingGraphs = 8;                                 // 1, 2, 4, .. 64 calls, then kRingCalls
constexpr int ring_calls(int j) { return std::min(1 << j, kRingCalls); }
// Chunk-path layouts of the QSA products inside the GDN projection buffer (row stride kGdnProj).
constexpr int kCq = 0, kCk = qsa::kQg, kCv = kCk + qsa::kKv, kCik = kCv + qsa::kKv;
static_assert(kAcceptRows == kRows && kAcceptCand == kTopK && kAcceptStops == kMaxStopIds);
static_assert(kAcceptGoOn == kFinishNone && kAcceptStop == kFinishStop && kAcceptLength == kFinishLength);
static_assert(kRingRows >= 9 + kMaxWindow);
static_assert(kCik + qsa::kIk <= kGdnProj);
static_assert(kRingTapRows % kern::kDraftMaxCommit == 0 && ring_calls(kRingGraphs - 1) == kRingCalls &&
              (1 << (kRingGraphs - 2)) < kRingCalls);
static_assert(kDraftReach + kSnapReach <= kRingTapRows);
static_assert(kDraftReach + kSnapReach < kern::kDraftRingCells);   // the point's reach and the read's end share the ring
static_assert(9 + kSnapReach <= kRingRows);
static_assert(sizeof(kern::DraftCommitRow) == 8 && sizeof(kern::DraftSlot) == 16);
static_assert(kern::kDraftAlt == kDraftAlt);

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::string lname(int l, std::string_view rest) { return std::format("model.language_model.layers.{}.{}", l, rest); }

// Kernel families of the profile (bit mask of what record() enqueues).
enum : unsigned { kHc = 1, kGdn = 2, kQsa = 4, kMoe = 8, kPle = 16, kHead = 32, kDraft = 64, kAll = 127 };
constexpr int kFamilies = 7;

int chunk_bucket_index(int rows, int cap) {
    for (int b = 0; b < kChunkBucketCount && kChunkBuckets[b] <= cap; ++b)
        if (rows <= kChunkBuckets[b]) return b;
    return -1;
}

int bucket_index(int rows) {
    for (int b = 0; b < kBucketCount; ++b)
        if (rows <= kBuckets[b]) return b;
    return -1;
}

// Per-round values the host writes before each launch (mapped memory, design F3: no node updates). The accept
// kernel writes the keep fields of gslot / qslot inside the round, in the device copy (ctl_gpu) every kernel reads.
struct Control {
    int32_t nrows;                  // live rows of the window
    int32_t dc_n;                   // rows the DFlash 2 ring commit reads (nrows; kept ones land, by ring_end)
    int32_t ds_n;                   // slots of the drafter block: the window's first ds_n slots (0: none)
    int32_t nl;                     // leaves of the window (draft tree): entries of `leaf`
    int32_t pad[12];
    int32_t ids[kRows];             // the window's tokens (hc kEmbed, accept)
    gdn::Slot gslot[kWS];
    qsa::Slot qslot[kQsaSlots];     // the window's slots, then one entry per leaf (from the window's slot count on)
    LeafRow leaf[kLeafCap];         // the leaves' PLE rings (kernels.h leaf_ring)
    ple::Row prow[kRows];
    AcceptSlot acc[kWS];
    kern::DraftCommitRow drow[kRows];   // ring and position of every window row
    int32_t hfull[kRows];           // stage-2 head (head2): 1 = the row needs the full two-plane pass (logprobs)
    int32_t hk[kRows];              // stage-2 head: the row's own top-k (greedy rows without penalties: 1)
    kern::DraftSample dsamp[kWS];   // speculative sampling: per drafted slot, draw the drafts from q (WindowIn::spec)
    int32_t hn[kRows / 32];         // a wide window (more than 32 rows): live rows of each 32-row head slice
    int32_t dcn[kRows / 32];        // ... and of each 32-row DFlash ring commit slice
    int32_t mnext[kWS];             // MTP, prompt windows: the token after each slot's last row
};
static_assert(offsetof(Control, ids) % 16 == 0 && offsetof(Control, gslot) % 16 == 0 && offsetof(Control, prow) % 16 == 0);

// Per-chunk values of the prompt path (A16), mapped, copied to device memory by the chunk graph's first kernel.
// Images (docs/design/vision.md 2, 3): ids >= kVocab name row id - kVocab of the staging rows (emb_x) instead of an
// embedding row; pos3_on = 1: the QSA prep kernel takes every row's own and group-start (t, h, w) from pos3
// (mrope.h kPos3Words) instead of pos + qslot delta.
struct ChunkControl {
    int32_t nrows;                  // live rows of the chunk
    int32_t tap_off;                // taps of row r go to ring tap row r + tap_off (if in [0, kRingTapRows))
    int32_t pos3_on;                // 1: the rows' positions are pos3's (a media span touches the chunk)
    int32_t snap;                   // k > 0: the job's snapshot point follows row k - 1 (= gslot[0].snap; snapshot_tail)
    int32_t n4;                     // MTP: 4 x nrows
    int32_t pad[11];
    gdn::Slot gslot[1];
    qsa::Slot qslot[1];
    int32_t ids[kMaxChunk];
    ple::Row prow[kMaxChunk];
    int32_t pos3[kMaxChunk][kPos3Words];
#if FP4_FLASH_NEXT
    int32_t next[kMaxChunk];        // MTP: the token after each row
#endif
};
static_assert(offsetof(ChunkControl, ids) % 16 == 0 && offsetof(ChunkControl, prow) % 16 == 0 &&
              offsetof(ChunkControl, pos3) % 16 == 0);

// The lazy GDN commit's flush (README "Lazy GDN commit"): one entry per slot whose kept rows still wait (nrows 0,
// pkeep > 0), mapped, copied to device memory by the flush graph's first kernel. Indexed 0.. (not by slot).
constexpr int kFlushSlots = 64;   // = the largest opt.slots
struct FlushControl {
    gdn::Slot gslot[kFlushSlots];
};

// The ring commit after a chunked prompt: rows of call c are drow[32 c ..], cnt[c] of them live.
struct RingControl {
    int32_t cnt[kRingCalls];
    kern::DraftCommitRow drow[kRingTapRows];
};

// What the head writes for the host and the accept (mapped), row-major per window row.
struct HeadHost {
    int32_t argmax[kRows];
    float max_logit[kRows];
    float lse[kRows];
    int32_t top_id[kRows * kTopK];
    float top_logit[kRows * kTopK];
    float top_logprob[kRows * kTopK];
};

// Debug taps (device): what step_debug copies back (row 0 of a 1-row pass).
struct Taps {
    float* stream0;   // [8192]
    float* R;         // [40][8192] streams before layer l's MoE write
    float* Y;         // [40][2048] layer l's MoE output
    float* w_attn;    // [40][4]
    float* w_mlp;     // [40][4]
    float* idx;       // [40][8] (int bits)
    float* wts;       // [40][8]
    float* h;         // [2048]
};

struct GdnLayer {
    bool fused = false;
    bool k8 = false;                          // stage 2 (kStageGdn): in8 and out8 replace in and out
    bool w4 = false;                          // dense_w4: in is an NVFP4 (K3) matrix, in8 unused (out: out.fmt nvfp4,
                                              // or out8 with NIBBLER_W4_SKIP=gdn_out; k8: in8 or out8 has weights)
    kern::K8Matrix in8{}, out8{};
    kern::ProdMatrix in;                      // fused [a; b; qkv; z]
    kern::ProdMatrix a, b, qkv, z;            // when the four are not contiguous
    kern::ProdMatrix out;
    gdn::Layer L{};
    gdn::Layer Lc{};                          // the prompt chunk form (gdn::chunk)
    gdn::Layer Lf{};                          // the flush form (window kernel on FlushControl entries)
};

struct QsaLayer {
    kern::ProdMatrix q, k, v, ik, o;
    // stage 2 (kStageAttnQ/K/V/O): each of q8, k8m, v8, o8 that has weights (w != nullptr) replaces q, k, v, o
    kern::K8Matrix q8{}, k8m{}, v8{}, o8{};
    qsa::Layer L{};
    qsa::Layer Lc{};                          // the prompt chunk form (qsa::prompt)
};

// Score mode: per-chunk inputs and outputs in mapped memory, chunk_cap rows (design A7).
struct ScoreIo {
    int32_t* ctl = nullptr;      // [0] has_gather, [1 + b] live rows of head block b
    int32_t* next = nullptr;     // [cap]
    int32_t* gather = nullptr;   // [cap][kScoreTop]
    int32_t* top_id = nullptr;   // [cap][kScoreTop]
    float* top_lp = nullptr;     // [cap][kScoreTop]
    float* rest = nullptr;       // [cap]
    float* next_lp = nullptr;    // [cap]
    float* g_lp = nullptr;       // [cap][kScoreTop]
    float* g_rest = nullptr;     // [cap]
    int32_t* force = nullptr;    // [kLayers][cap][8] routed experts to use (row r: -1 at [r][0] = its own choice)
    int32_t* experts = nullptr;  // [kLayers][cap][8] the routed experts every row used
};
static_assert(kScoreTop == kScoreK);
constexpr int kScoreBlocks = kChunkBuckets[kChunkBucketCount - 1] / kScoreBlock;
// ScoreIo::ctl: [0] has_gather, [1 + b] live rows of head block b, [kScoreSub + q] live rows of 32-row group q
constexpr int kScoreSub = 1 + kScoreBlocks, kScoreCtlWords = FP4_FLASH_NEXT ? 1280 : 640;
static_assert(kScoreSub + kChunkBuckets[kChunkBucketCount - 1] / 32 <= kScoreCtlWords);

// Stage 2 per layer (convert_stage2): the model layers whose o_proj (kStageAttnO) and shared expert (kStageShared)
// become K8, bit l = layer l. o_proj: attention layers 3, 7, 23, 27, 31, 35, 39 (not 11, 15, 19); shared: 0..19.
constexpr uint64_t kAttnOLayers = (1ull << 3) | (1ull << 7) | (1ull << 23) | (1ull << 27) | (1ull << 31) | (1ull << 35) | (1ull << 39);
constexpr uint64_t kSharedLayers = (1ull << 20) - 1;
// dense_w4 defaults (2026-12-09, branch pr-w4def; src/engine/README.md "dense_w4"): the hashes of our own GPTQ side
// files for every dense_w4 matrix (CoreOptions::w4_file; either one is accepted) and the matrix types the gate keeps
// K8 / BF16 (tests/gate, src/kern/prod README "W4 defaults"). Both files pass the gate with this skip list.
struct W4Known { const char* sha; const char* what; };
constexpr W4Known kW4Known[] = {
    // fitted 2026-12-09 on a corpus that is not published; this machine's file, the fastest on new code
    {"41af76fd3ac89f615076513b78aaef3896560e353fb019b520fde64052456bf3", "own corpus 2026-12-09"},
    // fitted 2026-12-10 on publishable text only (tools/w4cal corpus v1); the file the release ships, 6-10 % slower on
    // C# / JS new code (src/kern/prod README "W4 side file from public text")
    {"5c2bc46f42e4836af9ee2988d58f532e0ede9373112c968990c3d8aa89870417", "public text 2026-12-10"},
};
constexpr const char* kW4DefaultSkip = "gdn_out,shared,attn_o@11,attn_o@15,attn_o@19";

// The auto KV pool and the auto snapshot pool: memplan.h (kKvAuto*, kSnapAuto*), sized in configure().

kern::ProdMatrix bf16_matrix(const void* w, int M, int K) {
    return kern::ProdMatrix{kern::WFmt::bf16, M, K, kern::prod_chains(kern::WFmt::bf16, M, K), w, nullptr, 1.f};
}

// NIBBLER_DRAFT_VOCAB=N: the drafter screens only N hot ids (src/kern/draft README "Hot vocabulary"); 0: all ids;
// unset: kDraftVocabDefault (2026-12-09: 128K keeps code AL unchanged and covers other languages better than 96K).
constexpr int kDraftVocabDefault = 131072;
constexpr int kHeadApproxDefault = 128;
int draft_vocab_env() {
    const char* e = std::getenv("NIBBLER_DRAFT_VOCAB");
    return e && *e ? std::max(std::atoi(e), 0) : kDraftVocabDefault;
}
// NIBBLER_DRAFT_EXTRA=0: the hot screen does not also score the prompt's ids outside the hot set (src/kern/draft
// README "Prompt ids outside the hot set"); default on.
bool draft_extra_env() {
    const char* e = std::getenv("NIBBLER_DRAFT_EXTRA");
    return !(e && std::string_view(e) == "0");
}
// NIBBLER_DRAFT_VOCAB_ORDER=<file>: int32 ids, most wanted first (experiments); unset: src/kern/draft/hot_vocab.inc.
std::vector<int> draft_vocab_order() {
    std::vector<int> v;
    const char* e = std::getenv("NIBBLER_DRAFT_VOCAB_ORDER");
    if (!e || !*e) return v;
    if (FILE* f = std::fopen(e, "rb")) {
        int x;
        while (std::fread(&x, 4, 1, f) == 1) v.push_back(x);
        std::fclose(f);
    }
    return v;
}

// The PLE gather's graph branch in a prompt chunk (README "PLE gather beside layer 0"): CTAs of its persistent grid.
// NIBBLER_PLE_BRANCH=<n> sets them, 0 records the gather in line (one CTA per row, before layer 0's key product).
constexpr int kPleBranchCtas = 32;
int ple_branch_ctas() {
    const char* e = std::getenv("NIBBLER_PLE_BRANCH");
    if (!e || !*e) return kPleBranchCtas;
    return std::clamp(std::atoi(e), 0, 1024);
}

// Two events of a fork and join inside a stream capture; they only carry dependencies (no timing).
struct ForkEvents {
    cudaEvent_t fork = nullptr, join = nullptr;
    ForkEvents() = default;
    ForkEvents(const ForkEvents&) = delete;
    ForkEvents& operator=(const ForkEvents&) = delete;
    ~ForkEvents() {
        if (fork) cudaEventDestroy(fork);
        if (join) cudaEventDestroy(join);
    }
};

}  // namespace

// The longest a prompt chunk's graph may take before the engine calls it hung (Impl::launch).
constexpr double kChunkTimeoutMs = 120000.0;

struct Core::Impl {
    CoreOptions opt;
    gpu::DeviceInfo dev;
    std::unique_ptr<gpu::Arena> arena;
    gpu::Stream stream;
    std::unique_ptr<load::Weights> w;
    gpu::DoneWord done;
    std::string report;
    double load_s = 0, relayout_s = 0, convert_s = 0;
    unsigned stage2g = 0;                     // stage-2 groups in effect (kStage*)
    int moe_yfmt = kern::kMoeYf32;            // the y format the MoE prompt scratch is sized for (moe_y: f16)
    double k8_freed = 0;                      // BF16 bytes the int8 forms no longer use (left in place)
    bool w4 = false;                          // dense_w4 (kStageDenseW4): the K8 groups as NVFP4 (convert_w4)
    double w4_k8 = 0, w4_bytes = 0;           // dense_w4: bytes per pass of those matrices as K8 and as NVFP4
    double w4_bf16 = 0;                       // dense_w4: of those, matrices that were BF16 (v, index q/k, o 11/15/19): BF16 bytes
    int w4_count = 0, w4_file_count = 0;
    int w4_kept = 0;                          // dense_w4: matrices NIBBLER_W4_SKIP keeps K8 (w4_skip)
    std::string w4_skip_list;                 // dense_w4: the skip list in effect (NIBBLER_W4_SKIP or kW4DefaultSkip)
    // prompt_k8 (CoreOptions::prompt_k8, NIBBLER_PROMPT_K8; 2026-12-09, branch pr-promptk8): the dense_w4 matrices
    // that were K8 keep that form too (behind their NVFP4 bytes, in the same BF16 tensor: no extra memory); prompt
    // chunks run K8 (+ dense_a8), windows and score mode NVFP4 (NIBBLER_SCORE_FORM=prompt: score mode on K8, gate)
    bool prompt_k8 = false, score_k8 = false;
    // prompt_r16 (CoreOptions::prompt_r16, NIBBLER_PROMPT_R16=1; 2026-12-16, basalt-0.8-hc-dense H1): the K8 prompt
    // chunks keep the streams in BF16 (cR16, hc.h Read::R16, ple.h Mix::R16) and round y to BF16 where it is read;
    // every other chunk graph keeps f32. cr16_only: no graph uses f32 streams (no NVFP4 chunks, score mode on K8), so
    // the streams buffer has BF16 size; else it has f32 size and the K8 chunks use its first half.
    bool prompt_r16 = false, cr16_only = false, r16_asked = false;
    // prompt_hc2 (CoreOptions::prompt_hc2, NIBBLER_PROMPT_HC2; 2026-12-18): the hc reads of the prompt_r16 chunks at
    // hc::Read::hc2 = this level (0: off; src/kern/hc README "hc2")
    int hc2 = 0, hc2_asked = 0;
    // prompt_k8_min (2026-12-10, branch pr-k8min): reads shorter than this run NVFP4 chunks (g_chunk4 / g_part4, the
    // windows' bits). K8 saves ~5 % of the read, a few ms below 4K tokens, while a short prompt read on K8 changes
    // the text the model writes and measured 4 % fewer drafter tokens per round on new code (9 texts, A B B A).
    int k8_min = 0, chunk4_graphs = 0;
    // prompt_gdnc (CoreOptions::prompt_gdnc, NIBBLER_PROMPT_GDNC; 2026-12-16): prompt chunks run the GDN scan in chunked
    // (WY) form on tensor cores (gdn::chunk_wy, f16 operands); windows keep the serial scan. Score graphs follow it
    // only with NIBBLER_SCORE_FORM=prompt (score_prompt), so the decode form stays the windows' arithmetic
    bool gdnc = false, score_prompt = false;
    // prompt_k4x2 (CoreOptions::prompt_k4x2, NIBBLER_PROMPT_K4X2; 2026-12-16, basalt-0.8-experts change 1): the K8
    // prompt chunks run the routed experts as k4x2 (MoeLayer::a4: x and h as two NVFP4 terms on mxf4nvf4); every other
    // graph keeps the layers' own form (moe_a8 H4 in the serving set), decode included. On by default since
    // 2026-12-17 (the user's decision): faster long reads and closer to A16 than H4 (src/kern/moe README "k4x2")
    bool k4x2 = true;
    // prompt_a16 (CoreOptions::prompt_a16, NIBBLER_PROMPT_A16=1; 2026-12-16, basalt-0.8-attention R2): the K8 prompt
    // chunks' selecting rows attend with q and P rounded once to bf16 and ex2.approx (qsa::Layer::a16, kv8 only);
    // windows, the NVFP4 chunks and score mode's decode form keep the exact form
    bool a16 = false, a16_asked = false;
    int pk8_count = 0;                        // matrices with both forms
    double pk8_bytes = 0;                     // their K8 bytes (per prompt pass)
    bool w4_skip_env = false;                 // ... from NIBBLER_W4_SKIP
    // dense_w4 side file (NIBBLER_W4_FILE, w4_open): calibrated NVFP4 values of the dense matrices
    std::unique_ptr<model::TensorIndex> w4_index;
    std::FILE* w4_fp = nullptr;
    std::string w4_note;                      // what came from where (startup report)
    struct W4Part {
        std::string name;                     // tensor prefix in the side file; empty: RTN from the BF16 rows
        int rows = 0;
    };
    // dense_w4 calibration (NIBBLER_W4_HESS=<dir>, debug, default off): H = X^T X (f32, upper 128-tiles) of every
    // dense_w4 matrix input over the prompt chunks' rows; hess_dump writes them to <dir>
    struct Hess {
        int layer = 0, K = 0;
        const char* what = "";               // gdn_in, gdn_out, attn_in (q / k / v / index q/k), attn_o, sh_in, sh_down
        float* H = nullptr;                  // [K][K] device
    };
    std::vector<Hess> hess;
    std::string hess_dir;
    unsigned long long* hess_n = nullptr;     // [hess.size()] rows accumulated (device)
    // index into hess (-1: not captured) of layer l's input (0), output-projection input (1), shared expert input (2)
    // and shared expert down input hs (3)
    int hess_at[kLayers][4];
    Result<void> hess_init();
    // QSA pruning study (NIBBLER_DUMP_QSA=<dir>, debug, default off): the prompt chunks copy the index queries of every
    // 64th position of attention layers kQdumpLayer into qdump (device, [qdump_rows][512] each); qsa_dump writes them
    // and the slot's group keys of those layers to <dir> (tools/qsa_prune.py)
    static constexpr int kQdumpLayers = 3;
    static constexpr int kQdumpLayer[kQdumpLayers] = {0, 4, 8};   // model layers 3, 19, 35 (39 keeps no queries)
    std::string qdump_dir;
    float* qdump[kQdumpLayers]{};
    int qdump_rows = 0;
    bool null_weight = false;
    kern::Head2 head2m{};                     // stage 2 (kStageHead): lm_head as two int16 planes + this table
    float2* head2_table = nullptr;
    double hc_e4_bytes = 0;                   // stage 2 (kStageHc): bytes of the 81 modules' reads after conversion                 // NIBBLER_GATE_NULL: one weight changed by one ulp (gate noise floor)
    // score mode (A7)
    float* slogits = nullptr;                 // [kScoreBlock][kVocab]
    ScoreIo sio{}, sio_dev{};
    gpu::Graph g_score[kChunkBucketCount];

    // layers
    std::vector<model::LayerKind> kind;
    hc::Module hc_attn[kLayers]{}, hc_mlp[kLayers]{}, hc_mixer{};
    int gdn_index[kLayers]{}, qsa_index[kLayers]{};
    std::vector<GdnLayer> gdn;                // 30
    std::vector<QsaLayer> qsa;                // 10
    kern::MoeLayer moe[kLayers]{};
    kern::ProdMatrix ple_key, ple_value;
    ple::Gather ple_gather{};
    ple::Mix ple_mix{};
    const void* lm_head = nullptr;
    const uint16_t* embed = nullptr;

    // row buffers, [kRows][..] each
    float *R = nullptr, *X = nullptr, *Y = nullptr, *Wv = nullptr;
    float *proj = nullptr, *qs = nullptr, *stage = nullptr, *r = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *ik = nullptr, *qn = nullptr, *iq = nullptr, *scores = nullptr;
    int32_t* sel = nullptr;
    uint32_t* hist = nullptr;
    float *part_o = nullptr, *part_ml = nullptr, *rwin = nullptr, *u = nullptr;
    void* moe_base = nullptr;
    kern::MoeScratch moe_s{};
    uint16_t* ple_e = nullptr;
    // 16-bit copies of the product inputs for windows of kX16Rows rows and more (prod.h XFmt::x16: above 8 rows the f32
    // rows, read by every tile from L2, slow the products down): X16 = bf16(mixed) of the attention reads, Z16 =
    // bf16 of the GDN output r / the attention output u. The same values as the rounding inside the products (A1).
    uint16_t *X16 = nullptr, *Z16 = nullptr;
    uint16_t* X16h = nullptr;                 // dense_w4: f16(mixed) of the attention reads (the NVFP4 in-projections)
    // dense_a8 (kStageDenseA8): int8 activation rows + their scales for the K8 products, windows (Q8 [kRows][4096],
    // QS) and prompt chunks (cq8 [chunk_cap][4096], cqs); a8_out: also out_proj / o_proj. a8g: a power-of-two scale
    // per 32 values (k8.h prod8g, the default: QS / cqs [rows][128]); NIBBLER_A8_GROUP=row: one scale per row
    // (prod8a8, QS / cqs [2 rows]).
    bool a8 = false, a8_out = true, a8_gate = true, a8_shared = false, a8g = true;
    int8_t *Q8 = nullptr, *cq8 = nullptr;
    float *QS = nullptr, *cqs = nullptr;
    float *ple_K = nullptr, *ple_V = nullptr, *ring = nullptr;
    void *ple_work = nullptr, *hc_work = nullptr, *head_scratch = nullptr;
    float* logits = nullptr;                  // [kRows][kVocab]
    uint16_t* head_x16w = nullptr;            // wide copy rounds with the approximate head: f16 rows of the screen
    float* gdn_state = nullptr;               // [slots][30][kStateFloats]
    uint8_t* kv_pool = nullptr;               // the pool's own memory (the load borrows it as scratch)
    int kv_pages = 0;
    // Pages are kv_base + id * page_b: the pool's own ids start at kv_first, those of a grown window's pages lie below or between
    // (ctxgrow.h). Fixed window: kv_base = kv_pool, kv_first = 0, kv_ids = kv_pages
    uint8_t* kv_base = nullptr;
    int kv_first = 0, kv_ids = 0;
    int start_context = 0;                    // the window at the start; opt.max_context is the ceiling
    GrowState growth;
    GrowStop grow_said = GrowStop::none;      // the refusal logged last
    Result<bool> grow_step(bool for_pages);
    // Key16 (CoreOptions::qsa_key16, NIBBLER_QSA_KEY16; 2026-12-17, src/kern/qsa README "Key16"): the f16 copy of the
    // group keys, one qsa::kK16Page block per KV page plus one for the leaves (block kv_pages); decode windows select
    // from it (bound16 + pick, the same groups as score + select). Its bytes count in kv_gib (kv_page_cost)
    bool key16 = false;
    uint8_t* ikey16 = nullptr;
    bool kv_auto = false;                     // CoreOptions::kv_gib 0: the pool sized from the free share (kKvAuto*)
    // The memory plan (memplan.h, configure()): the machine's numbers it was made from, its choice, and the block's
    // bytes besides the weights (with the pool). plan_only: Core::plan, no CUDA; device_before: the bytes the server
    // takes before the engine that the counters do not show yet (Core::plan: the vision tower).
    SystemMemory sys;
    PoolPlan pool;
    size_t block_mine = 0;
    bool planned = false;
    bool plan_only = false;
    double device_before = 0;
    double pinned_tables = 0, pinned_buffers = 0, weights_device = 0, engine_device = 0;
    double device_tables = 0;   // the gather tables in the block (CoreOptions::tables_gpu), else 0
    std::array<double, kEngineParts> dry_parts{};   // the last dry layout's bytes by EnginePart (Core::plan)
    bool kv8 = false;                        // stage-2 group kv8: int8 KV pages (qsa.h), fixed at start
    int kvq = 0;                              // gate emulation of kv8 in BF16 pages (NIBBLER_KV8_EMU=<group>), 0 = off
    // gate emulation of D3 (NIBBLER_GATE_DFAKE, score mode in the prompt form; tests/gate README "D3 again"): dfa the
    // activation form (kern::kFake*) of the K8 chunk products, dfw: their weights as MXFP8 values in BF16 instead of
    // NVFP4 + K8 (dfw_m: those matrices); dq16 [chunk_cap][4096] the emulated rows
    int dfa = 0;
    bool dfw = false, dfw_bf = false;   // dfw_bf: the BF16 weights kept as they are (a check of the path)
    std::vector<const void*> dfw_m;
    uint16_t* dq16 = nullptr;
    size_t page_b = qsa::kPageBytes;          // bytes of one KV page in this format
    float* tail = nullptr;                    // [slots][kTailFloats]
    int32_t* force_dev = nullptr;             // device view of the forced routing (debug graph)
    Taps taps{};
    int ld_scores = 0, ld_pages = 0;
    // test hooks
    float *snap_gdn = nullptr, *snap_tail = nullptr;   // [slots][..]
    uint8_t* snap_ring = nullptr;             // [slots][ring kv + tags] (drafter)
    unsigned long long* hash_acc = nullptr;   // device [8]
    struct Saved {
        bool valid = false;
        int pos = 0, prev1 = 0, prev2 = 0;
        int delta = 0, media_end = 0;
    };
    std::vector<Saved> saved;

    // DFlash 2 (design section 7)
    bool drafter = false;
    int mtp = 0;                              // Qwen3.8-Flash-Next's own drafts (mtp.h) per round; 0: off or not in the checkpoint
    bool dflash2 = false;                     // NIBBLER_FLASH_DRAFTER=dflash2: the DFlash 2 drafter instead of them
    int mtp_many = 3;                         // the same in a round that drafts for several slots (NIBBLER_MTP_MANY; 4 at once: 177 tok/s with 3, 163 with 5)
    int mtp_steps(int drafted) const { return drafted > 1 ? std::min(mtp, mtp_many) : mtp; }
    std::vector<int32_t> mtp_page;            // MTP: per slot a page for guesses beyond its last one
    std::vector<int32_t> next_id;             // per slot the token after the piece read next (Core::next_token), -1: unknown
    kern::DraftModel dmodel{};
    kern::DraftRings rings{};
    void* draft_scratch = nullptr;
    void* draft_screen = nullptr;             // NVFP4 head screen of the fast drafter (src/kern/draft README)
    int32_t* extra_host = nullptr;            // mapped [slots][kDraftExtra] + [slots]: each slot's prompt ids outside
    int32_t* extra_dev = nullptr;             // the hot set (DraftModel::extra; null: off, NIBBLER_DRAFT_EXTRA=0)
    std::vector<char> hot_host;               // [vocab] 1: the drafter's screen holds the id
    int head_approx = 0;                      // NIBBLER_HEAD_APPROX=C: the approximate stage-2 head (head2.h Head2::approx)
    void* head_screen = nullptr;              // its NVFP4 copy of the whole head (draft_screen_bytes(0), 286 MB)
    float* dtaps = nullptr;                   // [kRows][kTapLd] the window's taps (f16 with the NVFP4 drafter, f32 else)
    // Tree-cut study (tests only: test_hooks and NIBBLER_CUT_TAP=<layer>): `mixed` of that layer's attention read for
    // every row of a window, [N][2048] f32 (Core::cut_taps). Off: no buffer, no launch.
    int cut_tap = -1;
    float* cut_taps = nullptr;
    float* taps_ring = nullptr;               // [kRingTapRows][kTapLd] taps of a chunked prompt's last positions (same)
    int32_t* ring_end = nullptr;              // device [slots]: written by accept
    int32_t* dslot = nullptr;                 // device [kWS][4]: DraftSlot of the next block, written by accept
    kern::DraftQ* qtab = nullptr;             // device [slots]: the sampled drafts' q rows (speculative sampling)
    int32_t spec_src = 0;                     // NIBBLER_SPEC_Q: 0 lattice (default), 1 head values (measurement)
    float spec_qtemp = 0.8f;                  // NIBBLER_SPEC_QT: q's temperature as a multiple of the request's
    int32_t* dout_ids_host = nullptr;         // mapped [kWS][7]
    int32_t* dout_ids_dev = nullptr;
    float* dout_q_host = nullptr;             // mapped [kWS][7]
    float* dout_q_dev = nullptr;
    int32_t* dout_alt_host = nullptr;         // mapped [kWS][kDraftAlt]: the first position's alternatives (tree)
    int32_t* dout_alt_dev = nullptr;
    float* dout_altq_host = nullptr;          // mapped [kWS][kDraftAlt]
    float* dout_altq_dev = nullptr;

    // prompt chunks (design A16): buffers for chunk_cap rows
    int chunk_cap = 0, chunk_graphs = 0;
    float *cR = nullptr, *cX = nullptr, *cY = nullptr, *cWv = nullptr, *cproj = nullptr, *cgdn_o = nullptr;
    uint16_t* cR16 = nullptr;                 // prompt_r16: cR's bytes as BF16 streams [chunk_cap][8192]
    float *cqn = nullptr, *ciq = nullptr, *cscores = nullptr, *crwin = nullptr;
    int32_t* csel = nullptr;
    uint32_t* chist = nullptr;
    uint8_t* ckg16 = nullptr;                 // qsa bound form 3: the slot's f16 group keys and norms (scratch_kg16)
    uint16_t* cx16 = nullptr;                 // [chunk_cap][4096] 16-bit product inputs
    unsigned* cgate = nullptr;                // [30][64] GDN row-gate words: scan progress [32], out_proj exits [1]; dense_a8: quantization progress [40..55], exits [56]
    bool gdn_gate = false;
    // The prompt chunks' dead end (README "Dead end of layer 39"): a chunk graph that runs the last layer and no head
    // skips what only the final streams need. NIBBLER_DEAD_TAIL=0 runs it all (A/B runs, identity checks).
    bool dead_tail = true;
    uint16_t* cple_e = nullptr;
    // The PLE prompt ring (src/kern/ple README "Prompt ring"): a chunk's layer-1 mix in ~1,024-row sub-chunks instead
    // of 39-row ones through the slot's ring (16 + 1 kernels per 8,192 rows instead of 422; same bits).
    // NIBBLER_PLE_RING=0: off (no buffer, the slot's ring).
    bool ple_ring = true;
    float* cple_ring = nullptr;               // [cple_ring_rows][8192] f32
    int cple_ring_rows = 0;
    int ple_ctas = 0;                         // > 0: the chunk's PLE gather on a graph branch beside layer 0 (ple_side)
    gpu::Stream ple_side;
    ForkEvents ple_ev;
    uint16_t* emb_x = nullptr;                // [chunk_cap][2048] BF16: a chunk's image rows (ids >= kVocab, vision.md 2)
    float *cple_K = nullptr, *cple_V = nullptr;
    void *hc_cwork = nullptr, *moe_pbase = nullptr, *share_base = nullptr;
    // Shared prompt scratch (README "Shared prompt scratch"): cproj, cX, emb_x, qsa's qn / iq / sel, cple_V and the
    // MoE prompt scratch in one region, by phase (share_plan). NIBBLER_SCRATCH_SHARE=0 (read once at open) and
    // NIBBLER_W4_HESS: separate buffers as before. share_note: why not, for the start report.
    bool scratch_share = true;
    size_t share_bytes = 0, share_saved = 0;
    std::string share_note;
    kern::MoePromptScratch moe_ps{};
    int ctile = 256;                          // QSA score / select tile rows
    // A snapshot inside a chunk (README "Snapshot inside the chunk"): the 30 GDN states, then the TAIL, at the job's
    // snapshot point, written by gdn::chunk and snapshot_tail; copied into a pool entry by snapshot_save_staged
    float* stage_snap = nullptr;
    ChunkControl* cctl = nullptr;             // mapped host view
    ChunkControl* cctl_dev = nullptr;
    ChunkControl* cctl_gpu = nullptr;         // device copy
    RingControl* rctl = nullptr;
    RingControl* rctl_dev = nullptr;
    RingControl* rctl_gpu = nullptr;
    FlushControl* fctl = nullptr;             // mapped host view (lazy GDN commit)
    FlushControl* fctl_dev = nullptr;
    FlushControl* fctl_gpu = nullptr;         // device copy

    // mapped
    Control* ctl = nullptr;                   // host view; ctl_dev for kernels
    Control* ctl_dev = nullptr;
    Control* ctl_gpu = nullptr;               // device copy, made by each round's first kernel: what the kernels read
    int32_t* pages_host = nullptr;            // [slots][ld_pages]
    int32_t* pages_dev = nullptr;
    HeadHost* head_host = nullptr;
    HeadHost* head_dev = nullptr;
    AcceptOut* acc_host = nullptr;            // [kWS]
    AcceptOut* acc_dev = nullptr;
    int32_t* history_host = nullptr;          // [slots][max_context] tokens by position (device penalties)
    int32_t* history_dev = nullptr;
    int32_t* force_host = nullptr;            // [40][8], mapped; force_dev points at its device view
    int32_t* xstat_host = nullptr;            // NIBBLER_TRIM_STATS: [40][32][8] every row's experts, mapped
    int32_t* xstat_dev = nullptr;
    kern::MoeRoute* route_host = nullptr;     // [32][40][8] every row's routed experts of the last full window, mapped
    kern::MoeRoute* route_dev = nullptr;      // (written by the MoE's top-k kernel: MoeLayer::route, GET /api/routes)

    // graphs: per bucket the prompt form (no head), the full round (head, accept, commits) and the full round with
    // the drafter block for 1, up to 4 and up to 8 slots; per chunk bucket the prompt chunk, whole and in parts; the
    // ring commit after a chunked prompt (1 .. 64 calls)
    gpu::Graph g_body[kBucketCount], g_full[kBucketCount], g_draft[kBucketCount], g_debug;
    gpu::Graph g_dtier[kDraftTiers][kBucketCount];   // tiers 1..: the drafter block for 2..4, 5..8, 9..16 slots
    int draft_tiers = 1;                      // tiers built (the slots and multi_draft decide)
    gpu::Graph g_chunk[kChunkBucketCount], g_ring[kRingGraphs];
    gpu::Graph g_part[kChunkBucketCount][kLayers];   // part p of bucket b: layers [p part_l[b], ...), part_n[b] of them
    gpu::Graph g_chunk4[kChunkBucketCount], g_part4[kChunkBucketCount][kLayers];   // prompt_k8_min: NVFP4 chunks
    // chunk parts (core.h kPartRowLayers): layers per part and parts per bucket (0: no part graphs), the rows of a
    // chunk read in parts, the position beyond which single-layer parts fall back to the next smaller bucket
    int part_l[kChunkBucketCount]{}, part_n[kChunkBucketCount]{};
    int part_rows = 0, part_far = kPartFarPos;
    gpu::Graph g_flush;                       // the lazy GDN commit's flush: 30 window kernels on FlushControl
    // wide copy rounds (CoreOptions::wide, core.h kMaxWide): one-slot decode windows of 64 / 128 rows, without and with
    // the drafter block for that slot
    gpu::Graph g_wide[kWideBucketCount], g_wided[kWideBucketCount];
    int wide = 0;                             // CoreOptions::wide in effect (0 off, 64, 128)
    int rows_max = kMaxWindow;                // rows the row buffers hold: wide, else kMaxWindow
    int ring_rows = kRingRows;                // PLE ring rows per slot: >= 9 + rows_max (positional, spec 06 6)
    // Lazy GDN commit (README "Lazy GDN commit"): every window stages its rows in buffer stage_buf ^ 1 of the double
    // buffer; the kept rows of the last window wait in buffer stage_buf until the slot's next window (or a flush)
    // replays them. Invariant: every pending row is from the last window (fill() flushes the others into it).
    int stage_buf = 0;
    bool have_parts = false, have_multi = false;
    int ws = kWS;                             // slot entries the round kernels look at: min(slots, kWS)
    int leaf_cap = 0;                         // leaves a window may hold: min(2 ws, kLeafCap); QSA entries <= kQsaSlots
    uint8_t* leaf_kv = nullptr;               // QSA cells of the leaves, qsa::kLeafKvBytes per layer
    size_t kernels_full = 0;

    // slots
    struct SlotState {
        int pos = 0;
        int prev1 = ple::kEos, prev2 = ple::kEos;
        std::vector<int> pages;     // one reference each (design A17)
        // lazy GDN commit: kept rows of the slot's last window not yet in its GDN state (gdn::Slot pkeep, prow0, palt)
        int pkeep = 0, prow0 = 0, palt = 1;
        // images (docs/design/vision.md 3): text cells sit at cell + delta (qsa::Slot::delta of every window entry);
        // media_end: the end of the last span read, a window row's group start must not lie below it
        int delta = 0, media_end = 0;
        int guessed = 0;                    // MTP: `guess` holds this many drafts made in the slot's last round
        int32_t guess[kDraftCount]{};
        int source = -1, source_age = 0;    // WindowIn::source after the last window that had one, and the tokens written since
    };
    std::vector<SlotState> slot;
    uint64_t g_seen[kDraftCount]{}, g_hit[kDraftCount]{};   // MTP drafts by place: those whose forerunners were all right, and the right ones
    std::vector<int> free_pages;
    std::vector<int> page_ref;      // [kv_pages]

    // snapshots (design A17): pinned mapped host pool
    uint8_t* snap_pool = nullptr;
    size_t snap_bytes = 0;
    size_t snap_off_tail = 0, snap_off_ple = 0, snap_off_dkv = 0, snap_off_dtag = 0;
    std::vector<SnapshotInfo> snap_info;

    // host tier (CoreOptions::host_cache_gib; README "Host tier"): host_n blocks of page_b bytes in pinned mapped
    // Windows RAM, copies on copy_stream after host_main (the main stream's work so far), fences as events in order
    double host_gib = 0;
    uint8_t* host_pool = nullptr;
    int host_n = 0;
    gpu::Stream copy_stream;
    cudaEvent_t host_main = nullptr;
    std::vector<std::pair<uint64_t, cudaEvent_t>> host_fences;   // pending, oldest first
    std::vector<cudaEvent_t> host_spare;
    uint64_t host_next = 1, host_upto = 0;
    std::string host_error;                   // a failed copy (host_wait reports it)
    std::vector<void*> host_dst;              // the pieces of one batch (host_batch)
    std::vector<const void*> host_src;
    std::vector<size_t> host_len;
    Result<void> host_order();
    Result<void> host_batch();
    Result<void> host_pages(std::span<const int> pages, std::span<const int> blocks, bool put);
    Result<void> host_snap(int e, std::span<const int> blocks, bool put);
    void host_poll();

    // the step-wise prompt read (prompt_start / prompt_run)
    struct PromptJob {
        int slot = -1;
        std::vector<int32_t> tokens;
        int i = 0;          // tokens whose chunks are complete
        int part = 0;       // next part of the current chunk (0: the chunk has not started)
        int c = 0, b = 0;   // rows and bucket of the current chunk
        int end = 0, ring_base = 0;
        int next = -1;                        // the token after the last one, -1: unknown (Core::next_token)
        bool w4 = false;    // prompt_k8_min: this read runs the NVFP4 chunk graphs
        // images (MediaPlan): every span of the sequence and its device rows; empty: text only
        std::vector<MediaSpan> spans;
        std::vector<const uint16_t*> rows;
        int snap = -1;      // position of the snapshot taken inside the read (-1: none), see Staged
    } job;
    // The snapshot a finished read took inside its chunks (stage_snap holds its GDN states and TAIL): valid until the
    // slot moves, is reset or resumed, or the next read starts. The rings are the slot's own (positional).
    struct Staged {
        bool valid = false;
        int slot = -1, end = 0;   // the read's slot and end (the slot's position when it may be saved)
        int pos = 0, prev1 = 0, prev2 = 0, delta = 0, media_end = 0;
    } staged, staging;            // staging: the values of the read in progress
    bool have_logits = false;
    int logit_rows = 0, last_bucket = 0;
    double launch_us = 0, wait_us = 0;
    bool rounds_on = false;                                     // NIBBLER_ROUND_LOG=1
    std::map<std::array<int, 3>, std::pair<int, double>> rounds_by;   // {slots, slots drafted for, rows}: count, ms
    void round_log();

    // byte model per family
    // NIBBLER_STAGE_TIMES=1 (measurement only): the rounds of up to 32 rows run kernel by kernel, not as a graph, with an event after
    // every stage; the sums go to the log with the experts' lines. The same kernels in the same order, a little slower.
    struct StageTimes {
        struct Sum {
            const char* name;
            double ms;
            uint64_t n;
        };
        bool on = false, live = false;   // live: record() enqueues such a round now (else it is being captured: no marks)
        std::vector<cudaEvent_t> ev;
        std::vector<const char*> label;   // of ev[0 .. size)
        struct Of {
            std::vector<Sum> sums;
            uint64_t rounds = 0, rows = 0;
            double ms = 0;
        } of[kBucketCount],       // by the round's graph: 1 .. 32 rows
            chunk[kChunkBucketCount];   // prompt chunks, by their rows; one of these counts a whole chunk or a part of it
        ~StageTimes() {
            for (cudaEvent_t e : ev) cudaEventDestroy(e);
        }
    } st_times;
    Result<void> tune_products();                // the dense products' launch shapes, timed on this card (NIBBLER_PROD_TUNE)
    Result<void> stage_mark(const char* name);   // what ran since the last mark was `name`
    Result<void> stage_round(int rows, int draft_slots, int live_rows);
    Result<void> stage_chunk(int b, int live_rows, int l0, int l1, bool nv4);
    template <class F>
    Result<void> stage_run(StageTimes::Of& f, int live_rows, F&& run, double timeout_ms = 0);
    void stage_log();
    double fam_bytes[kFamilies]{};
    int fam_kernels[kFamilies]{};

    Result<void> init();
    Result<load::LoadPlan> configure();
    void snap_layout();
    Result<void> layout(bool dry, size_t* total);
    Result<void> relayout();
#if FP4_FLASH_NEXT
    Result<void> place_experts(load::LoadOptions& lo, load::LoadPlan& plan, double mine);
    ExpertPlan xplan;                         // which experts are on the card
    uint64_t* xwhere = nullptr;               // device [kLayers][kMoeExperts]: their addresses; nullptr: all on the card, in order
    // Experts changing places by use (expertmove.h). A round of moves: after a window the copies start on two streams of their own
    // (one per direction, PCIe carries both at once) into spare blocks nobody reads; before a later window, when they have landed,
    // the new addresses go to xwhere on the main stream, so that no window sees half a change.
    // MTP drafts (mtp.h): the model's own draft block, after every window and prompt chunk
    int x_layers = kLayers;                   // layers of experts: the model's, and one more with MTP
    std::string mtp_note;
    hc::Module mtp_attn{}, mtp_mlp{}, mtp_mixer{};
    QsaLayer mtp_q{};
    kern::MoeLayer mtp_moe{};
    kern::ProdMatrix mtp_fh{}, mtp_fe{};
    const uint16_t *mtp_wh = nullptr, *mtp_we = nullptr;
    MtpTables* mt = nullptr;
    float *mR = nullptr, *mE = nullptr;       // [rows][kW], [rows][kH]: the block's own streams, the embedding part
    uint16_t *mxh = nullptr, *mxe = nullptr;  // [4 rows][kH], [rows][kH]
    float *mRb = nullptr, *mXb = nullptr, *mYb = nullptr, *mWb = nullptr;   // one row per drafted slot
    float *mlogits = nullptr, *mtail = nullptr, *ms2 = nullptr;             // [slots][vocab]; the guesses' TAILs; the experts' weight_scale_2
    uint16_t* mtp_sh = nullptr;               // the shared expert's gate and up, interleaved
    HeadHost* mhead = nullptr;                // device
    bool head4 = true;                        // the drafts' head on an NVFP4 copy of lm_head, its best ids scored exactly; NIBBLER_DRAFT_HEAD4=0: lm_head
    void* mhead4 = nullptr;
    kern::ProdMatrix mtp_lm{};
    kern::MoeRoute *mroute_host = nullptr, *mroute_dev = nullptr;   // [drafts][slots][picks]: the drafting steps' experts
    int draft_cap() const { return std::min(kDraftTier[draft_tiers - 1], ws); }
    Result<void> mtp_experts();
    void cpu_mail(kern::MoeLayer& M) const {   // a layer of a round: its experts in RAM go to the CPU
        if (!cpu_pool) return;
        M.mail = mail_dev, M.mail_state = mail_state, M.mail_pcie = cpu_pcie;
        M.card_lo = reinterpret_cast<uint64_t>(arena->device_base()), M.card_hi = M.card_lo + arena->device_capacity();   // lent blocks too
    }
    Result<void> record_mtp(int rows, bool full, int drafted);
    std::unique_ptr<ExpertMover> mover;       // null: all on the card, or a plan only
    gpu::Stream x_in, x_out;                  // RAM -> card, card -> RAM
    cudaEvent_t x_in_done = nullptr, x_out_done = nullptr;
    uint64_t* xwhere_host = nullptr;          // pinned: what xwhere holds, or will after the copy queued last
    std::vector<uint64_t> x_before;           // the counts of earlier runs
    struct RamPart {
        int first = 0, blocks = 0;            // blocks of the RAM side beyond the load's own region (grow_step)
        uint8_t *host = nullptr, *dev = nullptr;
    };
    std::vector<RamPart> x_more;
    int x_ram0 = 0;                           // blocks of the load's region
    std::string x_file;                       // where they are kept; empty: nowhere
    int x_windows = 0;                        // since the counts were saved
    uint8_t* expert_at(ExpertMover::Place p, bool host) const;
    Result<void> experts_open();
    Result<void> experts_settle();            // before a window: moves that have landed take effect
    // The prompt path's buffers while no prompt is read: copies of the most used experts in RAM (ExpertMover::lend). job_start()
    // takes them back before anything of the prompt path is queued. Only with NIBBLER_LEND=1: a copy costs 0.4 ms of PCIe and saves
    // about two reads of 0.09 ms before the next prompt takes the block back (code 148 -> 125 tok/s, edits 225 -> 191, report 20261223-155738)
    static constexpr int kLendStep = 64;      // copies per window at most: ~30 ms of PCIe
    std::vector<uint8_t*> lend_at;            // the blocks
    cudaEvent_t lend_done = nullptr;
    uint64_t lend_copies = 0;
    int lend_wait = 0;                        // windows until full blocks are looked at again
    void lend_area(void* p, size_t bytes) {
        for (size_t o = 0; p && o + kExpertBytes <= bytes; o += kExpertBytes) lend_at.push_back(static_cast<uint8_t*>(p) + o);
    }
    Result<void> lend_close();
    // the experts every token of a slot's text chose ([slot][position][kLayers][picks], 0xFFFF: not known), for text that is copied
    static constexpr int kAhead = 512, kAheadAge = 64;   // tokens looked ahead; tokens a lost copy is still believed in
    std::vector<std::vector<uint16_t>> x_text;
    kern::MoeRoute *croute_host = nullptr, *croute_dev = nullptr;   // mapped [chunk_cap][kLayers][picks]: MoeLayer::route of the chunk graphs
    uint64_t cp_all = 0, cp_same = 0, cp_rows = 0;
    void text_store(int s, int pos, int rows, const kern::MoeRoute* from);
    void text_ahead();
    Result<void> experts_count(int rows, std::span<const WindowIn> in, std::span<const WindowOut> out);     // after a window: its choices, and the next moves
    Result<void> experts_count_chunk(int rows, int wait_rounds);   // the same after a whole prompt chunk (xcount_host)
    // Prompt chunks of kStageRows rows and more, whole: one graph per layer, and beside it the experts in RAM that the next layers
    // will probably choose are copied to the card (x_in: the copy engine, no kernel), each once per chunk. Without that the expert
    // kernel reads each over PCIe again for every 32 rows while the card waits (2026-12-23: 12 ms per layer of 4,096 rows on the
    // card, 703 ms from RAM). xstage holds the addresses these graphs read: the card's, the staged copies', or the RAM's for an
    // expert nobody expected (read as before), so a wrong guess costs time, never the answer.
    static constexpr double kSmallKvGiB = 2.0;   // CoreOptions::small_kv
    static constexpr int kMtpDefault = 7;     // NIBBLER_MTP; 2026-12-23: 3 -> 5 -> 7 drafts, code 127 -> 138 -> 142 tok/s, edits 200 -> 205 -> 207
    static constexpr int kStageRows = 1024, kStageBlocks = 256;   // 256 blocks: 0.66 GiB, about two layers' experts in RAM
    int stage_blocks = 0;                     // NIBBLER_EXPERT_PREFETCH=<blocks>, 0 = off
    uint8_t* stage_x = nullptr;               // [stage_blocks] experts
    uint64_t *xstage = nullptr, *xstage_host = nullptr;   // [kLayers][kMoeExperts]
    StageRing stage_ring;
    std::array<cudaEvent_t, kLayers> ev_staged{}, ev_layer{};   // a layer's copies are there; its kernels have ended
    std::array<gpu::Graph, kLayers> g_layer[kChunkBucketCount];
    bool rec_stage = false;                   // record_chunk: read xstage instead of xwhere
    uint64_t staged_n = 0, staged_used = 0, unstaged_reads = 0;
    std::vector<uint8_t> staged_now;          // [kLayers * kMoeExperts]: copied for the current chunk
    bool staged_bucket(int b) const { return stage_blocks > 0 && xplan.in_ram > 0 && kChunkBuckets[b] >= kStageRows; }
    Result<void> run_layers(int b, int rows, int next);
    // The experts of the first kPreLayers layers of the read's next chunk, copied while the last layers of this one compute: without
    // that layer 1 of every chunk waited ~200 ms for its own copies, behind a round of moves (2026-12-26). NIBBLER_EXPERT_PRE=0: off.
    static constexpr int kPreLayers = 2;
    struct Pre {
        int expert, block;   // layer * kMoeExperts + expert; the ring's block
    };
    std::vector<Pre> pre_staged;   // empty: nothing was copied for the chunk that comes next
    cudaEvent_t ev_pre = nullptr;
    bool x_pre = true;
    // An expert is copied ahead if it is expected in so many rows of the chunk (NIBBLER_EXPERT_LEAST). The copies, not the
    // products, are what a chunk waits for: 21 400 tokens read at 1842 / 1886 / 2033 tok/s with 0.3 / 1.5 / 6 (2026-12-23); 31 800 at
    // 2526 / 2675 / 2490 with 6 / 16 / 40 (2026-12-26): 16 leaves out copies nobody uses, 40 too many that many rows then read from RAM.
    double stage_least = 16;
    // NIBBLER_EXPERT_LOG=1: a line per stretch of windows between two resets or reads: their rows, misses, moves and time
    bool x_log = false;
    Clock::time_point x_chunk_t{};           // x_log: where the time between the chunks' kernels goes (job_run)
    double x_queue_ms = 0, x_first_ms = 0;   // run_layers: until everything was queued; from there to the end of layer 1
    int by_rows_n[kRows + 1]{};
    double by_rows_ms[kRows + 1]{};
#if FP4_FLASH_NEXT
    // Experts in RAM computed by the CPU (kern::MoeMail); the pool goes first when the engine ends: it reads the arena's pinned memory
    int cpu_threads = 0, cpu_pcie = 0;
    kern::MoeMail *mail_host = nullptr, *mail_dev = nullptr;
    kern::MoeMailState* mail_state = nullptr;   // device
    std::unique_ptr<kern::CpuPool> cpu_pool;
    kern::CpuPool::Stats cpu_seen;              // at the last experts_log()
    // NIBBLER_EXPERT_LOG=1, by the round's graph: what the CPU computed in it and where the experts it lacked had been seen before
    struct RoundKind {
        uint64_t rounds = 0, rows = 0, kept = 0, missing = 0, again = 0, read = 0, pairs = 0;
        double ms = 0;
        kern::CpuPool::Stats cpu;
    } kinds[kBucketCount];
    kern::CpuPool::Stats cpu_round;             // before this round
    std::vector<uint32_t> x_missed, x_read;     // [layer * experts + expert]: the round that last lacked it, the text whose prompt chose it
    uint32_t x_round = 0, x_round0 = 0, x_text_no = 1;   // x_round0: the last round before this answer
#endif
    bool x_ahead = false;   // NIBBLER_EXPERT_AHEAD=1: text_ahead() on (measured: no gain, see there)
    std::FILE* x_trace = nullptr;             // NIBBLER_EXPERT_TRACE=file: every choice, to try move policies without a card
    void experts_trace(int32_t kind, int32_t rows, const void* data, size_t bytes);
    uint64_t w_n = 0, w_rows = 0, w_miss0 = 0, w_moved0 = 0;
    double w_ms = 0;
    void experts_log();
    int x_hurry = 0;                          // windows after a read in which moves do not wait for their turn
    Result<void> experts_copy(std::span<const ExpertMover::Move> moves);
    int32_t *xcount_host = nullptr, *xcount_dev = nullptr;   // mapped [kLayers][kMoeExperts]: MoeLayer::counts of the chunk graphs
    void experts_save();
#endif
    Result<void> convert_stage2();
    // gu8: the parts are gate and up of the shared expert, rows interleaved by 8 (moe_interleave_gate_up) on the device
    Result<void> convert_w4(const kern::ProdMatrix& m, kern::ProdMatrix* out, const std::vector<W4Part>& parts = {},
                            bool gu8 = false);
    Result<void> w4_open();
    bool w4_skip(std::string_view type, int layer) const;
    std::string w4_skip_note() const;
    Result<bool> w4_side(const kern::ProdMatrix& m, const std::vector<W4Part>& parts, kern::ProdMatrix* out, bool gu8);
    Result<void> do_score(int s, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                          std::span<const uint8_t> force, ScoreRows* out, const MediaPlan* media = nullptr);
    Result<void> describe_layers();
    Result<void> record(int rows, bool full, bool debug, unsigned families, int draft_slots = 0);
    Result<void> record_chunk(int rows, int l0 = 0, int l1 = kLayers, bool score = false, bool nv4 = false);
    Result<void> record_ring(int calls);
    Result<void> record_flush();
    // Lazy GDN commit: replays the pending rows of slot s (-1: of every slot) into its GDN state, so the state holds
    // every committed row (before anything reads the state directly: snapshots, fingerprints, prompt chunks).
    Result<void> flush(int s);
    Result<void> map_pages(int s, int upto);
    int alloc_page();
    void release_page(int p);
    Result<void> do_prompt(int s, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, int nv4 = -1);
    Result<void> job_start(int s, std::span<const int32_t> tokens, int nv4 = -1, const MediaPlan* media = nullptr,
                           int snap = -1);
    void extra_add(int s, std::span<const int32_t> tokens);
    Result<void> job_fill_chunk(int cap);
    int job_part_cap() const;
    void job_end_chunk();
    Result<void> job_ring();
    Result<void> job_run(int parts, int* read, bool* finished);
    Result<void> do_snapshot_save(int s, int e);
    Result<void> do_snapshot_save_staged(int s, int e);
    Result<void> snap_copy(int s, int e, const float* gdn_src, const float* tail_src);
    Result<void> do_resume(int s, int e, std::span<const int32_t> history, std::span<const int> pages, bool adopt);
    // Waits up to `timeout_ms` for the graph's done word: a round takes milliseconds, so 5 s means a hang; a prompt
    // chunk deep in a long read takes seconds (its selection scans every group before it; the app's 1M read of
    // 2026-12-16 passed 5 s in one chunk), so chunks get kChunkTimeoutMs.
    Result<void> launch(const gpu::Graph& g, double timeout_ms = 5000.0);
    Result<int> fill(std::span<const WindowIn> in, Mode mode);
    void collect(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out);
    Result<void> run_window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, const gpu::Graph* g);
    Result<void> do_reset(int s);
    Result<void> do_profile(int s, int reps, Profile* out, std::span<const int32_t> window);
    Result<void> do_fingerprint(int s, Fingerprint* out);
    void read_row(int row, StepResult* out) const;
    // Tests: the slot's drafter ring (cells and tags) to (save) or from its snapshot.
    Result<void> copy_ring(int s, bool save) {
        uint8_t* kv = reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes;
        uint8_t* tg = reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes;
        uint8_t* sk = snap_ring + static_cast<size_t>(s) * (kern::kDraftRingKvBytes + kern::kDraftRingTagBytes);
        uint8_t* st = sk + kern::kDraftRingKvBytes;
        FP4_CUDA(cudaMemcpyAsync(save ? sk : kv, save ? kv : sk, kern::kDraftRingKvBytes, cudaMemcpyDeviceToDevice, stream.get()));
        FP4_CUDA(cudaMemcpyAsync(save ? st : tg, save ? tg : st, kern::kDraftRingTagBytes, cudaMemcpyDeviceToDevice, stream.get()));
        return {};
    }
};

// ------------------------------------------------------------------------------------------------ start-up

// Everything decided before a byte is allocated: the options, the load plan (file headers only), the block's buffers
// (a dry layout) and the memory plan (memplan.h) from `sys`. No CUDA call, so Core::plan runs it without a context.
// pool.ok false: the plan's error says why the machine has no room (the caller decides what to do with it).
Result<load::LoadPlan> Core::Impl::configure() {
    if (opt.slots < 1 || opt.slots > 64) return fail("slots must be 1..64, not {}", opt.slots);
    if (opt.max_context < 256 || opt.max_context % 256) return fail("max_context must be a multiple of 256");
    if (opt.grow_context % 256) return fail("grow_context must be a multiple of 256");
    if (!start_context) start_context = opt.max_context;
    if (opt.grow_context > opt.max_context) opt.max_context = opt.grow_context;   // every table by position is made for the ceiling
    load::LoadOptions lo;
    lo.main_dir = std::filesystem::path(opt.model_dir);
#if FP4_FLASH_NEXT
    // Not ported yet: wide rounds, score mode, the 4-bit forms of the dense weights, the two-plane head. docs/cmp170hx.md 11.
    // NIBBLER_STAGE2=gdn,attn: those products in 8 bits; =kv8 or NIBBLER_KV8=1: the KV cells. Off unless asked: no quality gate ran for them.
    // The drafts come from incoai/Qwen3.8-Flash-Next-DFlash2 (--drafter-dir; tools/flash-next.sh drafter) where its weights are there: code 145
    // -> 164 tok/s, edits and 4 requests at once as before (report 20261223-183005); else from the model's own MTP block. NIBBLER_FLASH_DRAFTER=
    // mtp|dflash2 names one (dflash2 without its weights: an error); NIBBLER_MTP=<n> alone means MTP.
    if (const char* e = std::getenv("NIBBLER_FLASH_DRAFTER"); e && *e) {
        if (std::string_view(e) != "mtp" && std::string_view(e) != "dflash2") return fail("NIBBLER_FLASH_DRAFTER: {} (mtp, dflash2)", e);
        dflash2 = std::string_view(e) == "dflash2";
    } else if (const char* n = std::getenv("NIBBLER_MTP"); !n || !*n) {
        std::error_code ec;
        const std::filesystem::path d(opt.drafter_dir);
        dflash2 = !opt.drafter_dir.empty() && std::filesystem::is_regular_file(d / "config.json", ec) && std::filesystem::is_regular_file(d / "model.safetensors", ec);
    }
    opt.drafter = dflash2 && opt.drafter, dflash2 = opt.drafter;
    opt.wide = 0, opt.prompt_k8 = 0, opt.qsa_key16 = 0, opt.stage2 = 0;
    if (const char* e = std::getenv("NIBBLER_STAGE2"); e && *e) opt.stage2 = static_cast<int>(stage2_from_env() & (kStageGdn | kStageAttn | kStageKv8));
    if (const char* e = std::getenv("NIBBLER_KV8"); e && *e == '1') opt.stage2 |= static_cast<int>(kStageKv8);
    // The experts of a window that are in RAM are computed there (src/kern/cpu) where the processor has AVX2 and 4 cores to spare: code 69 ->
    // 102 tok/s, edits 63 -> 141 (report 20261223-120233). NIBBLER_CPU_EXPERTS=<threads>|auto|0: 0 = the card reads them over PCIe, whose
    // answers are the same bits every time (the CPU's sums differ in the last bits, and which experts it gets depends on what ran before). NIBBLER_CPU_PCIE=<percent>: the part of them the card still reads.
    if (const int n = kern::cpu_pool_threads(); n >= 4 && std::string_view(kern::cpu_expert_kernel()->name) != "base") cpu_threads = n;
    if (const char* e = std::getenv("NIBBLER_CPU_EXPERTS"); e && *e) {
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (std::string_view(e) == "auto") cpu_threads = kern::cpu_pool_threads();
        else if (*end || n < 0 || n > 64) return fail("NIBBLER_CPU_EXPERTS: {} (threads, auto, 0 = off)", e);
        else cpu_threads = static_cast<int>(n);
    }
    if (const char* e = std::getenv("NIBBLER_CPU_PCIE"); e && *e) {
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (*end || n < 0 || n > 100) return fail("NIBBLER_CPU_PCIE: {} (percent)", e);
        cpu_pcie = static_cast<int>(n);
    }
    if (opt.score) return fail("score mode is not there for Qwen3.8-Flash-Next yet (its buffers hold 8 experts per row)");
    // NIBBLER_PROMPT_CHUNK=<rows> wins over --prompt-chunk; 0 reads prompts in windows of 32 rows: the same bits, slowly
    if (const char* e = std::getenv("NIBBLER_PROMPT_CHUNK"); e && *e) {
        char* end = nullptr;
        const long rows = std::strtol(e, &end, 10);
        if (*end || rows < 0 || rows > kChunkBuckets[kChunkBucketCount - 1]) return fail("NIBBLER_PROMPT_CHUNK: {} (rows, 0: windows)", e);
        opt.prompt_chunk = static_cast<int>(rows);
    }
    stage_blocks = kStageBlocks;
    if (const char* e = std::getenv("NIBBLER_EXPERT_PREFETCH"); e && *e) {
        char* end = nullptr;
        const long blocks = std::strtol(e, &end, 10);
        if (*end || blocks < 0 || blocks > 4096) return fail("NIBBLER_EXPERT_PREFETCH: {} (experts, 0 = off)", e);
        stage_blocks = static_cast<int>(blocks);
    }
    if (const char* e = std::getenv("NIBBLER_EXPERT_LEAST"); e && *e) {
        stage_least = std::atof(e);
        if (!(stage_least > 0)) return fail("NIBBLER_EXPERT_LEAST: {} (expected rows per chunk, more than 0)", e);
    }
    if (const char* e = std::getenv("NIBBLER_EXPERT_LOG"); e && *e == '1') x_log = true;
#if FP4_FLASH_NEXT
    if (const char* e = std::getenv("NIBBLER_EXPERT_PRE"); e && *e == '0') x_pre = false;
#endif
    if (const char* e = std::getenv("NIBBLER_EXPERT_AHEAD"); e && *e == '1') x_ahead = true;
    if (const char* e = std::getenv("NIBBLER_EXPERT_TRACE"); e && *e && !(x_trace = std::fopen(e, "wb"))) return fail("NIBBLER_EXPERT_TRACE: cannot write {}", e);
    if (opt.prompt_chunk < kStageRows) stage_blocks = 0;
    mtp = kMtpDefault;
    if (const char* e = std::getenv("NIBBLER_MTP"); e && *e) {
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (*end || n < 0 || n > kDraftCount) return fail("NIBBLER_MTP: {} (drafts per round, 0 = off, at most {})", e, kDraftCount);
        mtp = static_cast<int>(n);
    }
    if (const char* e = std::getenv("NIBBLER_MTP_MANY"); e && *e >= '1' && *e <= '7' && !e[1]) mtp_many = *e - '0';
    if (dflash2) mtp = 0;
    set_drafter_ms(dflash2 ? 1.5 : 0);
    lo.mtp = mtp > 0;
    if (const char* e = std::getenv("NIBBLER_DRAFT_HEAD4"); e && *e == '0') head4 = false;
#endif
    if (const char* e = std::getenv("NIBBLER_STAGE_TIMES"); e && *e == '1') st_times.on = true;
    if (const char* e = std::getenv("NIBBLER_ROUND_LOG"); e && *e == '1') rounds_on = true;
    drafter = opt.drafter;
    if (drafter) lo.drafter_dir = std::filesystem::path(opt.drafter_dir);
    else lo.drafter_dir.clear();
    // the gather tables in the block (CoreOptions::tables_gpu; README "Tables in the GPU share")
    if (opt.tables_gpu >= 0) lo.tables_device = opt.tables_gpu > 0;
    else if (const char* e = std::getenv("NIBBLER_TABLES_GPU"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("NIBBLER_TABLES_GPU: {} (0, 1)", e);
        lo.tables_device = std::string_view(e) == "1";
#if FP4_SM80
    } else {
        // A discrete card: every gather from pinned RAM crosses PCIe, so the tables belong into its memory where they
        // fit (~20.3 GiB beside the ~22 GiB of weights, the engine's buffers and a useful KV pool).
#if FP4_FLASH_NEXT
        // Flash-Next's n-gram table is 51 GB: on the card it would take the room of the experts. A token reads a few of its
        // rows (kilobytes over PCIe), but megabytes of experts: the table stays in the RAM, the card holds experts.
        lo.tables_device = false;
#else
        lo.tables_device = sys.share >= (56ull << 30);
#endif
#endif
    }
    chunk_cap = 0;
    for (int b = 0; b < kChunkBucketCount; ++b)
        if (kChunkBuckets[b] <= opt.prompt_chunk) chunk_cap = kChunkBuckets[b], chunk_graphs = b + 1;
    if (opt.prompt_chunk > 0 && chunk_cap != opt.prompt_chunk)
        return fail("prompt_chunk must be 0 or one of 64, 256, 1024, 4096, 8192, 16384{}, not {}", FP4_FLASH_NEXT ? ", 32768" : "", opt.prompt_chunk);
    ctile = std::min(256, std::max(chunk_cap, 1));
    ws = std::min(opt.slots, kWS);   // a window holds distinct slots < opt.slots: kernels never look further
    leaf_cap = std::min(2 * ws, kLeafCap);
    have_multi = drafter && opt.multi_draft;
    draft_tiers = 1;
    if (have_multi)   // tier t serves kDraftTier[t - 1] + 1 .. kDraftTier[t] slots
        while (draft_tiers < kDraftTiers && kDraftTier[draft_tiers - 1] < std::min(opt.slots, kMaxWindowSlots)) ++draft_tiers;
    have_parts = chunk_cap > 0 && opt.chunk_parts;
    static_assert(kLayers % kChunkParts == 0 || FP4_FLASH_NEXT);   // Flash-Next: 12 parts of 4 layers with part_layers 0
    if (have_parts) {   // the part layout (core.h kPartRowLayers; src/engine README "Bigger chunks in thinner parts")
        int n = opt.part_layers;
        if (n < 0) {
            n = std::clamp(kPartRowLayers / chunk_cap, 1, kPartLayersMax);
            if (const char* e = std::getenv("NIBBLER_PART_LAYERS"); e && *e) {
                char* end = nullptr;
                const long pl = std::strtol(e, &end, 10);
                if (*end || pl < 0 || pl > kLayers)
                    return fail("NIBBLER_PART_LAYERS: {} (layers per part, 1..{}; 0: 4-layer parts of 4,096-row chunks)", e,
                                kLayers);
                n = static_cast<int>(pl);
            }
        }
        if (n > kLayers) return fail("part_layers must be -1 or 0..{}, not {}", kLayers, n);
        if (n == 0) {   // before 2026-12-16
            for (int b = 0; b < chunk_graphs && kChunkBuckets[b] <= kPartChunk; ++b)
                part_l[b] = kLayers / kChunkParts, part_rows = kChunkBuckets[b];
        } else {
            // the largest bucket within the row-layer budget at n layers per part (at least the smallest bucket)
            part_rows = kChunkBuckets[0];
            for (int b = 1; b < chunk_graphs; ++b)
                if (kChunkBuckets[b] * n <= kPartRowLayers) part_rows = kChunkBuckets[b];
            // smaller buckets (a read's last chunk): more layers per part in the same budget, at most kPartLayersMax
            const int budget = part_rows * n;
            for (int b = 0; b < chunk_graphs && kChunkBuckets[b] <= part_rows; ++b)
                part_l[b] = std::max(n, std::min(kPartLayersMax, budget / kChunkBuckets[b]));
        }
        for (int b = 0; b < chunk_graphs; ++b)
            if (part_l[b] > 0) part_n[b] = (kLayers + part_l[b] - 1) / part_l[b];
        if (const char* e = std::getenv("NIBBLER_PART_FAR"); e && *e) {
            char* end = nullptr;
            const long far_pos = std::strtol(e, &end, 10);
            if (*end || far_pos < 0 || far_pos > (1 << 24)) return fail("NIBBLER_PART_FAR: {} (a position, 0: never)", e);
            part_far = static_cast<int>(far_pos);
        }
    }
    if (opt.snapshots < -1 || opt.snapshots > 4096) return fail("snapshots must be -1 (auto) or 0..4096, not {}", opt.snapshots);
    const bool snap_auto = opt.snapshots < 0;
    if (snap_auto) opt.snapshots = kSnapAuto;   // more below if the KV pool grows and the RAM has room
    stage2g = (opt.stage2 < 0 ? stage2_from_env() : static_cast<unsigned>(opt.stage2)) & (kStageAvailable | kStageDenseA8 | kStageDenseW4);
#if FP4_SM80
    stage2g &= ~kStageMoeA8;   // the W4A8 experts need FP8 tensor products (10.0+): the f16 form on 8.0, as stage 1 runs
#endif
    a8 = (stage2g & kStageDenseA8) != 0;
    w4 = (stage2g & kStageDenseW4) != 0;
    // NIBBLER_HEAD_APPROX=C (src/kern/head README "Approximate head"): the stage-2 head screens with an NVFP4 copy of the
    // head and takes every result from the exact values of the C best screened ids; default 128 (since 2026-12-09, the
    // user's decision), 0: the exact head. Requests that want logprobs and score mode always use the exact head.
    head_approx = kHeadApproxDefault;
    if (const char* e = std::getenv("NIBBLER_HEAD_APPROX"); e && *e) {
        head_approx = std::atoi(e);
        if (head_approx < 0 || head_approx > kern::kHead2ApproxMax)
            return fail("NIBBLER_HEAD_APPROX: {} (0..{})", e, kern::kHead2ApproxMax);
    }
    FP4_TRY(w4_open());   // may switch dense_w4 off (no valid side file): before anything is sized for it (plan_only:
                          // the file's presence, no hash)
    if (opt.prompt_k8 >= 0) prompt_k8 = w4 && opt.prompt_k8 > 0;
    else {
        const char* e = std::getenv("NIBBLER_PROMPT_K8");
        prompt_k8 = w4 && !(e && std::string_view(e) == "0");
    }
    k8_min = opt.prompt_k8_min;
    if (k8_min < 0) {
        k8_min = kPromptK8MinDefault;
        if (const char* e = std::getenv("NIBBLER_PROMPT_K8_MIN"); e && *e) {
            char* end = nullptr;
            const long nv = std::strtol(e, &end, 10);
            if (*end || nv < 0 || nv > (1 << 24)) return fail("NIBBLER_PROMPT_K8_MIN: {} (tokens, 0 = K8 for every read)", e);
            k8_min = static_cast<int>(nv);
        }
    }
    if (opt.prompt_gdnc >= 0) gdnc = opt.prompt_gdnc > 0;
    else if (const char* e = std::getenv("NIBBLER_PROMPT_GDNC"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("NIBBLER_PROMPT_GDNC: {} (0, 1)", e);
        gdnc = std::string_view(e) == "1";
    }
    if (opt.prompt_k4x2 >= 0) k4x2 = opt.prompt_k4x2 > 0;
    else if (const char* e = std::getenv("NIBBLER_PROMPT_K4X2"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("NIBBLER_PROMPT_K4X2: {} (0, 1)", e);
        k4x2 = std::string_view(e) == "1";
    }
#if FP4_SM80
    k4x2 = false;   // two NVFP4 terms on mxf4nvf4: FP4 tensor products (10.0+)
#endif
    if (const char* e = std::getenv("NIBBLER_SCORE_FORM"); e && *e) {
        if (std::string_view(e) != "prompt" && std::string_view(e) != "decode")
            return fail("NIBBLER_SCORE_FORM: {} (prompt, decode)", e);
        score_prompt = std::string_view(e) == "prompt";
        score_k8 = prompt_k8 && score_prompt;
    }
    if (opt.prompt_a16 >= 0) a16_asked = opt.prompt_a16 > 0;
    else if (const char* e = std::getenv("NIBBLER_PROMPT_A16"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("NIBBLER_PROMPT_A16: {} (0, 1)", e);
        a16_asked = std::string_view(e) == "1";
    }
    if (opt.prompt_r16 >= 0) r16_asked = opt.prompt_r16 > 0;
    else {
        const char* e = std::getenv("NIBBLER_PROMPT_R16");
        r16_asked = e && std::string_view(e) == "1";
    }
    prompt_r16 = prompt_k8 && r16_asked;
    if (opt.prompt_hc2 >= 0) hc2_asked = opt.prompt_hc2 > 0 ? hc::kHc2Level : 0;
    else if (const char* e = std::getenv("NIBBLER_PROMPT_HC2"); e && *e) {
        const int lvl = std::atoi(e);
        if (lvl < 0 || lvl > hc::kHc2Level) return fail("NIBBLER_PROMPT_HC2: {} (0, 1, or a level up to {})", e, hc::kHc2Level);
        hc2_asked = lvl == 1 ? hc::kHc2Level : lvl;
    }
    hc2 = prompt_r16 ? hc2_asked : 0;
    // the NVFP4 chunks (k8_min > 0) and score mode's decode form read f32 streams
    cr16_only = prompt_r16 && k8_min == 0 && (!opt.score || score_k8);
    if (const char* e = std::getenv("NIBBLER_A8_OUT"); e && std::string_view(e) == "0") a8_out = false;
    if (const char* e = std::getenv("NIBBLER_A8_GATE"); e && std::string_view(e) == "0") a8_gate = false;
    if (const char* e = std::getenv("NIBBLER_PLE_RING"); e && std::string_view(e) == "0") ple_ring = false;
    if (const char* e = std::getenv("NIBBLER_DEAD_TAIL"); e && std::string_view(e) == "0") dead_tail = false;
    if (const char* e = std::getenv("NIBBLER_SCRATCH_SHARE"); e && std::string_view(e) == "0") {
        scratch_share = false;
        share_note = "NIBBLER_SCRATCH_SHARE=0";
    }
    if (const char* e = std::getenv("NIBBLER_W4_HESS"); e && *e && scratch_share) {   // hacc reads xb and hs: kept apart
        scratch_share = false;
        share_note = "NIBBLER_W4_HESS";
    }
    // the shared expert on W8A8 too (src/kern/moe): +1.5 % per MoE block in prompt chunks, +2-3 us per layer in
    // decode rounds of 1-4 rows (two more small kernels), so off unless NIBBLER_A8_SHARED=1 (src/kern/prod README)
    if (const char* e = std::getenv("NIBBLER_A8_GROUP"); e && std::string_view(e) == "row") a8g = false;
    // (the shared expert's W8A8 has the row form only)
    if (const char* e = std::getenv("NIBBLER_A8_SHARED"); e && std::string_view(e) == "1") a8_shared = a8 && !a8g;
    // y as f16 halves the routed y of the MoE prompt scratch (256 MiB at 8,192 rows). The gate's stage-1 runs
    // (NIBBLER_GATE_NULL / NIBBLER_GATE_FAKEQ, convert_stage2) drop moe_y after the layout: f32 size for them.
    {
        const char* fq = std::getenv("NIBBLER_GATE_FAKEQ");
        const bool gate_stage1 = std::getenv("NIBBLER_GATE_NULL") || (fq && *fq);
        moe_yfmt = (stage2g & kStageMoeY) && !gate_stage1 ? kern::kMoeYf16 : kern::kMoeYf32;
    }
    if (opt.score && !chunk_cap) return fail("score mode needs the prompt chunk path (prompt_chunk > 0)");
    wide = opt.wide;
    if (wide < 0) {
        wide = 0;
        if (const char* e = std::getenv("NIBBLER_COPY_WIDE"); e && *e) {
            char* end = nullptr;
            const long rows_env = std::strtol(e, &end, 10);
            if (*end) return fail("NIBBLER_COPY_WIDE: {} (rows of a wide copy round: 0, 64, 128)", e);
            wide = static_cast<int>(rows_env);
        }
    }
    if (wide != 0 && wide != 64 && wide != 128) return fail("wide must be 0, 64 or 128 rows, not {}", wide);
    if (wide && !chunk_cap) return fail("wide copy rounds need the prompt chunk path (prompt_chunk > 0)");
    rows_max = wide ? wide : kMaxWindow;
    ring_rows = std::max(kRingRows, 9 + rows_max);
    host_gib = opt.host_cache_gib;
    if (host_gib < 0) {
        host_gib = 0;
        if (const char* e = std::getenv("NIBBLER_HOST_CACHE_GIB"); e && *e) {
            char* end = nullptr;
            host_gib = std::strtod(e, &end);
            if (*end || !(host_gib >= 0)) return fail("NIBBLER_HOST_CACHE_GIB: {} (GiB of Windows RAM, 0 = off)", e);
        }
    }
    if (!(host_gib >= 0 && host_gib <= 1024)) return fail("host_cache_gib must be 0..1024 GiB, not {}", host_gib);
    if (opt.snapshots == 0) host_gib = 0;   // the host tier keeps conversations of the cache, which needs snapshots
#if FP4_FLASH_NEXT
    lo.expert_blocks = true;
#endif
    auto plan = load::make_plan(lo);
    if (!plan) return fail_with("plan", plan.error());
    if (drafter) {
        const model::DrafterConfig& d = plan->drafter_config;
        if (d.hidden != kern::kDraftHidden || d.layers != kern::kDraftLayers || d.intermediate != kern::kDraftFF || d.heads != kern::kDraftHeads ||
            d.kv_heads != kern::kDraftKvHeads || d.head_dim != kern::kDraftHeadDim || d.vocab != kVocab || d.block_size != kern::kDraftBlock)
            return fail("the drafter in {} is not this model's: hidden {}, {} layers, {} heads, {} key heads (expected {}, {}, {}, {})", opt.drafter_dir,
                        d.hidden, d.layers, d.heads, d.kv_heads, kern::kDraftHidden, kern::kDraftLayers, kern::kDraftHeads, kern::kDraftKvHeads);
    }
#if FP4_FLASH_NEXT
    if (dflash2) mtp_note = "off, DFlash 2 drafts instead (NIBBLER_FLASH_DRAFTER=mtp: these)";
    if (mtp && !plan->mtp) mtp_note = "off, this checkpoint has not all of it (" + plan->mtp_why + ")", mtp = 0, lo.mtp = false;
    if (mtp) {
        x_layers = kLayers + 1;
        dead_tail = false;   // the block reads the streams after the last layer
        have_multi = opt.multi_draft, draft_tiers = 1;
        while (have_multi && draft_tiers < kDraftTiers && kDraftTier[draft_tiers - 1] < std::min(opt.slots, kMaxWindowSlots)) ++draft_tiers;
    }
#endif
    ld_pages = opt.max_context / 256 + (mtp ? 1 : 0);   // MTP: the guesses' cells may lie behind the context's end
    ld_scores = (opt.max_context / 4 + 3) & ~3;
    if (const char* fq = std::getenv("NIBBLER_GATE_FAKEQ"); std::getenv("NIBBLER_GATE_NULL") || (fq && *fq))
        stage2g &= ~kStageKv8;   // the gate's stage-1 runs (they drop stage 2 after the layout): BF16 pages
    kv8 = (stage2g & kStageKv8) != 0;
    a16 = a16_asked && prompt_k8 && kv8;   // prompt_a16 has only a kv8 form (qsa prompt_sel8)
    if (const char* e = std::getenv("NIBBLER_KV8_EMU"); e && *e && !kv8) {   // tests/gate: kv8's values in BF16 pages
        kvq = std::atoi(e);
        if (kvq != 8 && kvq != 16 && kvq != 32 && kvq != 64 && kvq != 128 && kvq != 256)
            return fail("NIBBLER_KV8_EMU must be a group size 8..256 (a power of two), not {}", e);
    }
    // [mx8|i8g32|cp][w|bf]: the activation form (cp: a plain copy, a check), then w = MXFP8 weights, bf = BF16 weights
    if (const char* e = std::getenv("NIBBLER_GATE_DFAKE"); e && *e) {
        std::string_view df = e;
        dfa = df.starts_with("mx8") ? kern::kFakeMx8 : df.starts_with("i8g32") ? kern::kFakeI8G
            : df.starts_with("cp") ? kern::kFakeCopy : kern::kFakeNone;
        df.remove_prefix(dfa == kern::kFakeMx8 ? 3 : dfa == kern::kFakeI8G ? 5 : dfa == kern::kFakeCopy ? 2 : 0);
        dfw = df == "w" || df == "bf", dfw_bf = df == "bf";
        if ((!dfw && !df.empty()) || (!dfw && !dfa)) return fail("NIBBLER_GATE_DFAKE must be [mx8|i8g32|cp][w|bf], not {}", e);
        if (!opt.score) return fail("NIBBLER_GATE_DFAKE needs score mode");
    }
    page_b = qsa::page_bytes(kv8);
    if (opt.qsa_key16 >= 0) key16 = opt.qsa_key16 > 0;
    else if (const char* e = std::getenv("NIBBLER_QSA_KEY16"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("NIBBLER_QSA_KEY16: {} (0, 1)", e);
        key16 = std::string_view(e) == "1";
    }
    // bytes of the pool per page: the KV page, and with Key16 its copy's block (kept inside kv_gib)
    const double kv_page_cost = static_cast<double>(page_b) + (key16 ? static_cast<double>(qsa::kK16Page) : 0.0);
    // The block without the pool (a dry layout with no pages: the pool is pages x kv_page_cost on top), the pinned
    // RAM besides the snapshot pool (the plan's mapped regions: n-gram table and embedding, ~20.3 GiB; the loader's
    // read ring, the token history and the small regions), then the plan.
    kv_pages = 0;
    size_t mine0 = 0;
    FP4_TRY(layout(true, &mine0));
    snap_layout();
#if FP4_FLASH_NEXT
    FP4_TRY(place_experts(lo, *plan, static_cast<double>(mine0)));
#endif
    weights_device = static_cast<double>(plan->device_bytes());
    pinned_tables = static_cast<double>(plan->mapped_bytes());   // 0 with the tables in the block (tables_gpu)
    device_tables = plan->options.tables_device ? static_cast<double>(plan->table_bytes()) : 0.0;
    pinned_buffers = static_cast<double>(plan->options.slots) * plan->options.block_bytes +
                     static_cast<double>(opt.slots) * opt.max_context * 4 + 64.0 * 1024 * 1024;
    PoolAsk ask;
    ask.device_fixed = weights_device + static_cast<double>(mine0) + static_cast<double>(16ull << 20);
    ask.device_before = device_before;
    ask.page_cost = kv_page_cost;
    ask.pinned_tables = pinned_tables;
    ask.tables_movable = plan->options.tables_device ? 0.0 : static_cast<double>(plan->table_bytes());
    ask.pinned_buffers = pinned_buffers;
    ask.pinned_host = host_gib * kGiB;
    ask.snapshot_bytes = static_cast<double>(snap_bytes);
    ask.kv_gib = opt.kv_gib > 0 ? opt.kv_gib : 0.0;
    ask.snapshots = snap_auto ? -1 : opt.snapshots;
#if FP4_SM80
    if (sys.discrete) ask.kv_auto_max = kKvAutoMaxDiscreteGiB;
#endif
    if (opt.kv_auto_max > 0) ask.kv_auto_max = opt.kv_auto_max;
    if (opt.snapshots_auto_max > 0) ask.snapshots_auto_max = opt.snapshots_auto_max;
    pool = plan_pool(sys, ask);
    kv_auto = pool.kv_auto;
    opt.kv_gib = pool.kv_gib;
    opt.snapshots = pool.snapshots;   // at least kSnapAutoMin when auto: the dry layout's snapshot staging stays right
    kv_pages = pool.kv_pages;
    planned = true;
    if (!pool.ok) return plan;
    if (static_cast<double>(kv_pages) * page_b < 433.0 * 1024 * 1024)
        return fail("kv_gib {} is too small (the expert re-layout borrows 433 MiB of the pool)", opt.kv_gib);
    FP4_TRY(layout(true, &block_mine));   // the block with the pool
    engine_device = static_cast<double>(block_mine) + static_cast<double>(16ull << 20);
    return plan;
}

// The fastest launch shape of the attention kinds' BF16 products for windows, by their own weights on this card (prod.h prod_tune; 1.6 s
// at the start). The same bits in every shape. NIBBLER_PROD_TUNE=0: the built-in shapes.
Result<void> Core::Impl::tune_products() {
    kern::prod_untune();
    const char* e = std::getenv("NIBBLER_PROD_TUNE");
    if (e && std::string_view(e) == "0") return {};
    if (e && *e && std::string_view(e) != "1") return fail("NIBBLER_PROD_TUNE: {} (0, 1)", e);
    const auto t0 = Clock::now();
    auto tune = [&](const char* what, const std::vector<kern::ProdMatrix>& m, const float* x, const uint16_t* x16, float* y, int ldy) -> Result<void> {
        if (m.empty()) return {};
        for (const int rows : {8, 16, 32}) {
            const bool half = rows >= kX16Rows;   // as record() feeds them
            if (rows > rows_max || (half && !x16)) continue;
            kern::ProdTuned t;
            FP4_CUDA(kern::prod_tune(m.data(), static_cast<int>(m.size()), half ? kern::XFmt::x16 : kern::XFmt::f32, half ? static_cast<const void*>(x16) : x, m[0].K, y,
                                     ldy, rows, stream.get(), &t));
            std::fprintf(stderr, "product shapes: %s, %d rows: %.1f us -> %.1f us (%.0f GB/s): %d chains, %d groups, %d CTAs at most, %d steps per load, %s per SM\n",
                         what, rows, t.before_us, t.after_us, 2e-3 * m[0].M * m[0].K / t.after_us, m[0].chains, t.launch.groups, t.launch.ctas, t.launch.G,
                         t.launch.sm == 1 ? "one" : "several");
        }
        return {};
    };
    std::vector<kern::ProdMatrix> in, out, aq, ao;
    for (const GdnLayer& g : gdn) {
        if (g.fused && !g.in8.w && g.in.fmt == kern::WFmt::bf16) in.push_back(g.in);
        if (!g.out8.w && g.out.fmt == kern::WFmt::bf16) out.push_back(g.out);
    }
    for (const QsaLayer& a : qsa) {
        if (!a.q8.w && a.q.fmt == kern::WFmt::bf16) aq.push_back(a.q);
        if (!a.o8.w && a.o.fmt == kern::WFmt::bf16) ao.push_back(a.o);
    }
    FP4_TRY(tune("linear attention, in", in, X, X16, proj, kGdnProj));
    FP4_TRY(tune("linear attention, out", out, r, Z16, Y, kH));
    FP4_TRY(tune("attention, queries", aq, X, X16, q, aq.empty() ? 0 : aq[0].M));
    if (!out.empty() && !ao.empty() && (ao[0].M != out[0].M || ao[0].K != out[0].K)) FP4_TRY(tune("attention, out", ao, u, Z16, Y, kH));   // else the same shape
    std::fprintf(stderr, "product shapes: %.2f s\n", seconds_since(t0));
    return {};
}

Result<void> Core::Impl::stage_mark(const char* name) {
    if (!st_times.live) return {};
    const size_t i = st_times.label.size();
    if (i == st_times.ev.size()) {
        cudaEvent_t e;
        FP4_CUDA(cudaEventCreate(&e));
        st_times.ev.push_back(e);
    }
    FP4_CUDA(cudaEventRecord(st_times.ev[i], stream.get()));
    st_times.label.push_back(name);
    return {};
}

// launch() for a round or a prompt chunk that is not a graph
Result<void> Core::Impl::stage_round(int rows, int draft_slots, int live_rows) {
    return stage_run(st_times.of[bucket_index(rows)], live_rows, [&] { return record(rows, true, false, kAll, draft_slots); });
}

// The first part of a chunk counts it and its rows, the others only add their times.
Result<void> Core::Impl::stage_chunk(int b, int live_rows, int l0, int l1, bool nv4) {
    StageTimes::Of& f = st_times.chunk[b];
    FP4_TRY(stage_run(f, l0 == 0 ? live_rows : 0, [&] { return record_chunk(kChunkBuckets[b], l0, l1, false, nv4); }, kChunkTimeoutMs));
    if (l0 != 0) --f.rounds;
    return {};
}

template <class F>
Result<void> Core::Impl::stage_run(StageTimes::Of& f, int live_rows, F&& run, double timeout_ms) {
    StageTimes& t = st_times;
    t.label.clear();
    done.reset(0);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const auto t0 = Clock::now();
    t.live = true;
    auto ran = stage_mark("");
    if (ran) ran = run();
    t.live = false;
    if (!ran) return ran;
    const auto t1 = Clock::now();
    FP4_TRY(timeout_ms > 0 ? done.wait(1, stream.get(), timeout_ms) : done.wait(1, stream.get()));
    launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    wait_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();
    ++f.rounds, f.rows += static_cast<uint64_t>(live_rows), f.ms += (launch_us + wait_us) / 1e3;
    for (size_t i = 1; i < t.label.size(); ++i) {
        float ms = 0;
        FP4_CUDA(cudaEventElapsedTime(&ms, t.ev[i - 1], t.ev[i]));
        auto at = std::find_if(f.sums.begin(), f.sums.end(), [&](const StageTimes::Sum& x) { return x.name == t.label[i] || !std::strcmp(x.name, t.label[i]); });
        if (at == f.sums.end()) at = f.sums.insert(at, {t.label[i], 0, 0});
        at->ms += ms, ++at->n;
    }
    return {};
}

void Core::Impl::stage_log() {
    for (int b = 0; b < kBucketCount + kChunkBucketCount; ++b) {
        const bool chunk = b >= kBucketCount;
        StageTimes::Of& t = chunk ? st_times.chunk[b - kBucketCount] : st_times.of[b];
        if (!t.rounds) continue;
        const double n = static_cast<double>(t.rounds);
        double sum = 0;
        for (const auto& x : t.sums) sum += x.ms;
        std::fprintf(stderr, "stages: %d-row %s, %llu rounds of %.1f rows, %.2f ms each, %.2f of them in the stages:\n",
                     chunk ? kChunkBuckets[b - kBucketCount] : kBuckets[b], chunk ? "prompt chunk" : "graph", static_cast<unsigned long long>(t.rounds),
                     static_cast<double>(t.rows) / n, t.ms / n, sum / n);
        for (const auto& x : t.sums)
            std::fprintf(stderr, "stages:   %-30s %7.3f ms per round %5.1f %%  (%.0f times, %.1f us)\n", x.name, x.ms / n, 100 * x.ms / sum,
                         static_cast<double>(x.n) / n, 1000 * x.ms / static_cast<double>(x.n));
        t = {};
    }
}

// NIBBLER_ROUND_LOG=1: what a round costs by slots, with and without drafts for the next one, and rows. policy.cpp's tables come from this.
void Core::Impl::round_log() {
    if (!rounds_on || rounds_by.empty()) return;
    std::string t;
    int slots = -1, drafts = -1;
    for (const auto& [key, v] : rounds_by) {
        if (key[0] != slots || key[1] != drafts) slots = key[0], drafts = key[1], t += std::format("\nrounds: {} slots, drafting for {}, rows:ms x count:", slots, drafts);
        t += std::format(" {}:{:.2f}x{}", key[2], v.second / v.first, v.first);
    }
    std::fprintf(stderr, "%s\n", t.c_str() + 1);
    rounds_by.clear();
}

#if FP4_FLASH_NEXT
// Which experts are on the card (expertplan.h). All of them: the plan stays as it is, every expert at its fixed place. Else the
// plan is made again with a place for each.
Result<void> Core::Impl::place_experts(load::LoadOptions& lo, load::LoadPlan& plan, double mine) {
    double card = opt.experts_card;
    if (const char* e = std::getenv("NIBBLER_EXPERTS_CARD"); card == kExpertsAuto && e && *e)
        if (!parse_experts_card(e, card)) return fail("NIBBLER_EXPERTS_CARD: {} (auto, all or GiB)", e);
    ExpertAsk a;
    a.layers = x_layers, a.experts = kern::kMoeExperts, a.expert_bytes = static_cast<double>(plan.expert_block_bytes);
    if (plan.expert_block_bytes != kExpertBytes) return fail("an expert has {} bytes, its kernel reads {}", plan.expert_block_bytes, kExpertBytes);
    const double all = static_cast<double>(plan.regions[plan.expert_card].bytes);
    a.device_other = static_cast<double>(plan.device_bytes()) - all + mine + static_cast<double>(16ull << 20) + device_before;
    // int8 KV pages: the same number of tokens in about half the room, the rest for experts
    if (kv8 && opt.kv_gib <= 0) opt.kv_gib = kKvAutoMinGiB * static_cast<double>(qsa::page_bytes(true)) / static_cast<double>(qsa::page_bytes(false));
    // The conversation cache at 2 GiB instead of 4 (but room for one whole context): 776 more experts on the card, code +5 %, edits +8 %
    // (report 20261223-153741). What it drops goes to 8 GiB of RAM and comes back from there. --small-kv 0: as before
    bool small = opt.small_kv != 0 && sys.discrete && opt.kv_gib <= 0 && card != kExpertsAll;
    if (const char* e = std::getenv("NIBBLER_SMALL_KV"); e && *e == '0') small = false;
    if (small) {
        opt.kv_gib = std::clamp(static_cast<double>(start_context / 256 + (mtp ? 1 : 0) + 12) * static_cast<double>(page_b) / kGiB, kSmallKvGiB, kKvAutoMinGiB);
        const double others = static_cast<double>(plan.mapped_bytes()) + (static_cast<double>(kSnapAuto) * static_cast<double>(snap_bytes)) + 40.0 * kGiB;   // 24 for experts, 16 for the system
        if (opt.host_cache_gib < 0 && !std::getenv("NIBBLER_HOST_CACHE_GIB") && opt.snapshots != 0 && static_cast<double>(sys.ram_free) > others + 8 * kGiB) host_gib = 8;
        std::fprintf(stderr, "conversation cache: %.2f GiB on the card, the rest of its room goes to experts; %.0f GiB of RAM behind it (--small-kv 0: 4 GiB on the card)\n", opt.kv_gib, host_gib);
    }
    a.kv_gib = opt.kv_gib > 0 ? opt.kv_gib : kKvAutoMinGiB;
    a.pinned_other = static_cast<double>(plan.mapped_bytes()) + static_cast<double>(snap_bytes) * opt.snapshots + host_gib * kGiB +
                     static_cast<double>(opt.slots) * opt.max_context * 4 + static_cast<double>(plan.options.slots) * plan.options.block_bytes;
    a.card_gib = card;
    // What stays free on the card: everything is allocated at the start, and with 3 GiB of reserve 2.85 GiB stayed unused. The 694 experts
    // more are worth 4 % (code) and 9 % (edits), report 20261223-122706. NIBBLER_CARD_RESERVE=<GiB>
    if (sys.discrete) a.reserve_gib = 1.2;
    if (const char* e = std::getenv("NIBBLER_CARD_RESERVE"); e && *e) {
        char* end = nullptr;
        a.reserve_gib = std::strtod(e, &end);
        if (*end || !(a.reserve_gib >= 0.5 && a.reserve_gib <= 32)) return fail("NIBBLER_CARD_RESERVE: {} (GiB, 0.5 to 32)", e);
    }
    MovePolicy policy;
    if (const char* e = std::getenv("NIBBLER_EXPERT_MOVES"); e && *e) {
        char* end = nullptr;
        const long pairs = std::strtol(e, &end, 10), every = *end == ',' ? std::strtol(end + 1, &end, 10) : policy.every;
        if (*end || pairs < 0 || pairs > 1024 || every < 1 || every > 100000) return fail("NIBBLER_EXPERT_MOVES: {} (pairs[,rounds]; 0 = off)", e);
        policy.swaps = static_cast<int>(pairs), policy.every = static_cast<int>(every);
    }
    if (card == kExpertsAll) policy.swaps = 0;   // nothing to trade: no spare blocks
    a.device_other += policy.swaps * a.expert_bytes, a.pinned_other += policy.swaps * a.expert_bytes;
    x_file = (std::filesystem::path(opt.model_dir) / "nibbler-expert-counts.bin").string();
    if (const char* e = std::getenv("NIBBLER_EXPERT_COUNTS"); e && *e) x_file = std::string_view(e) == "0" ? "" : e;
    if (!x_file.empty() && std::filesystem::exists(x_file)) {
        auto c = load_expert_counts(x_file, x_layers, kern::kMoeExperts);
        const int other = x_layers == kLayers ? kLayers + 1 : kLayers;   // counts of a run with, or without, the MTP block
        if (!c)
            if (auto d = load_expert_counts(x_file, other, kern::kMoeExperts)) {
                const uint64_t all = std::accumulate(d->begin(), d->end(), uint64_t{0});
                d->resize(static_cast<size_t>(x_layers) * kern::kMoeExperts, all / d->size());   // a new layer: average use
                c = std::move(d);
            }
        if (c) x_before = std::move(*c);
        else std::fprintf(stderr, "%s: starting without counts\n", c.error().message.c_str());
    }
    a.usage = x_before;
    xplan = plan_experts(sys, a);
    if (!xplan.ok) return std::unexpected(Error{xplan.error});
    if (xplan.in_ram == 0) return {};
    mover = std::make_unique<ExpertMover>(xplan.card, x_layers, kern::kMoeExperts, policy);
    mover->seed(x_before, kExpertsPerRow);
    lo.card_blocks = static_cast<uint32_t>(mover->card_blocks()), lo.ram_blocks = static_cast<uint32_t>(mover->ram_blocks());
    lo.spot.resize(xplan.card.size());
    for (size_t i = 0; i < lo.spot.size(); ++i) {
        const ExpertMover::Place at = mover->place(static_cast<int>(i));
        lo.spot[i] = {at.card, static_cast<uint32_t>(at.block)};
    }
    auto again = load::make_plan(lo);
    if (!again) return fail_with("plan", again.error());
    plan = std::move(*again);
    return {};
}

// A block's address: for kernels (and the copies' card side), or the CPU's for one in RAM.
uint8_t* Core::Impl::expert_at(ExpertMover::Place p, bool host) const {
    if (!p.card && p.block >= x_ram0)
        for (const RamPart& m : x_more)
            if (p.block >= m.first && p.block < m.first + m.blocks) return (host ? m.host : m.dev) + static_cast<size_t>(p.block - m.first) * kExpertBytes;
    const load::LoadPlan& pl = w->plan();
    const load::Region& r = pl.regions[p.card ? pl.expert_card : pl.expert_ram];
    return static_cast<uint8_t*>(host && !p.card ? r.host : r.ptr) + static_cast<size_t>(p.block) * pl.expert_block_bytes;
}

// After the load: the table of addresses, the streams of the moves.
Result<void> Core::Impl::experts_open() {
    x_ram0 = mover->ram_blocks();
    const size_t n = static_cast<size_t>(x_layers) * kern::kMoeExperts;
    auto t = arena->mapped(n * 8, "mapped: expert addresses");
    if (!t) return std::unexpected(t.error());
    xwhere_host = static_cast<uint64_t*>(t->host);
    for (size_t i = 0; i < n; ++i) xwhere_host[i] = reinterpret_cast<uint64_t>(expert_at(mover->place(static_cast<int>(i)), false));
    FP4_CUDA(cudaMemcpyAsync(xwhere, xwhere_host, n * 8, cudaMemcpyHostToDevice, stream.get()));
    FP4_TRY(stream.sync());
#if FP4_FLASH_NEXT
    if (cpu_threads) {
        auto c = arena->mapped(sizeof(kern::MoeMail), "mapped: experts on the CPU");
        if (!c) return std::unexpected(c.error());
        mail_host = static_cast<kern::MoeMail*>(c->host), mail_dev = static_cast<kern::MoeMail*>(c->dev);
        std::memset(mail_host, 0, sizeof(kern::MoeMail));
        FP4_CUDA(cudaMemsetAsync(mail_state, 0, sizeof(kern::MoeMailState), stream.get()));
        FP4_TRY(stream.sync());
        const load::Region& ram = w->plan().regions[w->plan().expert_ram];
        cpu_pool = std::make_unique<kern::CpuPool>(kern::moe_cpu_mail(mail_host), kern::moe_cpu_sizes(), kern::cpu_expert_kernel(), cpu_threads,
                                                   static_cast<const uint8_t*>(ram.ptr) - static_cast<const uint8_t*>(ram.host));
        std::fprintf(stderr, "experts in RAM: computed by %d CPU threads (%s), %d %% of them read by the card\n", cpu_threads, kern::cpu_expert_kernel()->name, cpu_pcie);
    }
#endif
    for (gpu::Stream* s : {&x_in, &x_out}) {
        auto c = gpu::Stream::create(0);   // the lowest priority: copies give way to the rounds' kernels
        if (!c) return std::unexpected(c.error());
        *s = std::move(*c);
    }
    if (chunk_cap) {   // before the chunk graphs are captured
        auto c = arena->mapped(n * 4, "mapped: experts of a prompt chunk");
        if (!c) return std::unexpected(c.error());
        xcount_host = static_cast<int32_t*>(c->host), xcount_dev = static_cast<int32_t*>(c->dev);
        std::memset(xcount_host, 0, n * 4);
#if FP4_FLASH_NEXT
        static_assert(sizeof(kern::MoeRoute) == 2);
        if (x_ahead || x_trace) {
        const size_t b = static_cast<size_t>(chunk_cap) * kLayers * kExpertsPerRow * sizeof(kern::MoeRoute);
        auto r = arena->mapped(b, "mapped: experts of a prompt chunk");
        if (!r) return std::unexpected(r.error());
        croute_host = static_cast<kern::MoeRoute*>(r->host), croute_dev = static_cast<kern::MoeRoute*>(r->dev);
        std::memset(croute_host, 0xFF, b);
        }
#endif
    }
    if (stage_x) {
        auto c = arena->mapped(n * 8, "mapped: expert addresses");
        if (!c) return std::unexpected(c.error());
        xstage_host = static_cast<uint64_t*>(c->host);
        stage_ring = StageRing(stage_blocks), staged_now.assign(n, 0);
        FP4_CUDA(cudaEventCreateWithFlags(&ev_pre, cudaEventDisableTiming));
        for (auto* set : {&ev_staged, &ev_layer})
            for (cudaEvent_t& e : *set) FP4_CUDA(cudaEventCreateWithFlags(&e, x_log ? cudaEventDefault : cudaEventDisableTiming));
    }
    if (x_trace) {
        std::vector<uint8_t> on(n);
        for (size_t i = 0; i < n; ++i) on[i] = mover->place(static_cast<int>(i)).card;
        std::vector<uint64_t> before(x_before);
        before.resize(n);
        const int32_t h[6] = {x_layers, kern::kMoeExperts, kExpertsPerRow, static_cast<int32_t>(sizeof(kern::MoeRoute)), mover->card_blocks(), kLayers};
        std::fwrite("NBLTRC1", 1, 8, x_trace), std::fwrite(h, sizeof h, 1, x_trace);
        std::fwrite(on.data(), 1, n, x_trace), std::fwrite(before.data(), 8, n, x_trace);
    }
    FP4_CUDA(cudaEventCreateWithFlags(&x_in_done, cudaEventDisableTiming));
    FP4_CUDA(cudaEventCreateWithFlags(&x_out_done, cudaEventDisableTiming));
    FP4_CUDA(cudaEventCreateWithFlags(&lend_done, cudaEventDisableTiming));
    mover->lend(static_cast<int>(lend_at.size()));
    if (!lend_at.empty())
        std::fprintf(stderr, "experts: while no prompt is read, its buffers hold copies of %zu more (%.2f GiB)\n", lend_at.size(), static_cast<double>(lend_at.size()) * static_cast<double>(kExpertBytes) / kGiB);
    return {};
}

Result<void> Core::Impl::experts_settle() {
    if (!mover) return {};
    // The copy of the table queued last has long run: a window came after it, and its done word was seen.
    bool changed = false, landed = !mover->under_way().empty();
    for (cudaEvent_t e : {x_in_done, x_out_done}) {
        if (!landed) break;
        const cudaError_t got = cudaEventQuery(e);
        if (got == cudaErrorNotReady) landed = false;   // the old addresses hold on; the next window asks again
        else FP4_TRY(gpu::check(got, "moving experts"));
    }
    if (landed) {
        for (const ExpertMover::Move& m : mover->under_way()) xwhere_host[m.expert] = reinterpret_cast<uint64_t>(expert_at(m.to, false));
        mover->commit();
        changed = true;
    }
    if (!lend_at.empty() && job.slot < 0) {
        if (!mover->lending().empty()) {
            const cudaError_t got = cudaEventQuery(lend_done);
            if (got != cudaErrorNotReady) {
                FP4_TRY(gpu::check(got, "copying experts into the prompt buffers"));
                for (const ExpertMover::Lent& c : mover->lending()) xwhere_host[c.expert] = reinterpret_cast<uint64_t>(lend_at[static_cast<size_t>(c.block)]);
                mover->lend_land();
                changed = true;
            }
        }
        if (mover->lending().empty() && (mover->lent() < static_cast<int>(lend_at.size()) || --lend_wait < 0)) {
            lend_wait = 3;
            std::vector<int> dropped;
            const auto copies = mover->lend_pick(kLendStep, &dropped);
            // No kernel runs now, and those of the next window come after the new table: so a dropped copy's block is free at once
            for (const int e : dropped) xwhere_host[e] = reinterpret_cast<uint64_t>(expert_at(mover->place(e), false)), changed = true;
            for (const ExpertMover::Lent& c : copies)
                FP4_CUDA(cudaMemcpyAsync(lend_at[static_cast<size_t>(c.block)], expert_at(mover->place(c.expert), true), kExpertBytes, cudaMemcpyHostToDevice, x_in.get()));
            if (!copies.empty()) FP4_CUDA(cudaEventRecord(lend_done, x_in.get()));
            lend_copies += copies.size();
        }
    }
    if (!changed) return {};
    FP4_CUDA(cudaMemcpyAsync(xwhere, xwhere_host, static_cast<size_t>(x_layers) * kern::kMoeExperts * 8, cudaMemcpyHostToDevice, stream.get()));
    return {};
}

// The prompt path wants its buffers back: no copy runs into them any more, and no address points there.
Result<void> Core::Impl::lend_close() {
    if (!mover || mover->lent() == 0) return {};
    FP4_TRY(x_in.sync());
    FP4_TRY(stream.sync());   // the table queued last is on the card before its host copy changes
    for (const int e : mover->lend_end()) xwhere_host[e] = reinterpret_cast<uint64_t>(expert_at(mover->place(e), false));
    FP4_CUDA(cudaMemcpyAsync(xwhere, xwhere_host, static_cast<size_t>(x_layers) * kern::kMoeExperts * 8, cudaMemcpyHostToDevice, stream.get()));
    return stream.sync();     // as above, for the moves that may settle next
}

void Core::Impl::experts_log() {
    stage_log();
    if (x_log && (mtp || dflash2) && g_seen[0]) {
        std::string t;
        for (int j = 0; j < (mtp ? mtp : kDraftCount); ++j) t += std::format("{}{:.0f} % of {}", j ? ", " : "", g_seen[j] ? 100.0 * static_cast<double>(g_hit[j]) / static_cast<double>(g_seen[j]) : 0.0, g_seen[j]);
        std::fprintf(stderr, "%s: right drafts by place, given the ones before: %s\n", mtp ? "mtp" : "dflash2", t.c_str());
        std::fill(std::begin(g_seen), std::end(g_seen), 0), std::fill(std::begin(g_hit), std::end(g_hit), 0);
    }
    if (!mover) return;
    if (x_log && cp_all)
        std::fprintf(stderr, "experts: %llu tokens copied from the text before, %.0f %% of their choices as there\n", static_cast<unsigned long long>(cp_rows),
                     100.0 * static_cast<double>(cp_same) / static_cast<double>(cp_all));
    cp_all = cp_same = cp_rows = 0;
    if (x_log && w_n)
        std::fprintf(stderr, "experts: %llu windows, %llu rows, %.1f ms per window, %.2f choices from RAM per row, %.2f pairs moved per window\n",
                     static_cast<unsigned long long>(w_n), static_cast<unsigned long long>(w_rows), w_ms / static_cast<double>(w_n),
                     static_cast<double>(mover->misses() - w_miss0) / static_cast<double>(w_rows), static_cast<double>(mover->moved() - w_moved0) / static_cast<double>(w_n));
#if FP4_FLASH_NEXT
    if (x_log && cpu_pool) {
        const kern::CpuPool::Stats n = cpu_pool->stats();
        if (const double r = static_cast<double>(n.requests - cpu_seen.requests), e = static_cast<double>(n.experts - cpu_seen.experts); r > 0)
            std::fprintf(stderr, "experts: the CPU computed %.0f in %.0f requests (%.1f rows per expert), %.3f ms per request, %.3f ms per expert, %.1f GB/s of weights\n", e, r,
                         static_cast<double>(n.rows - cpu_seen.rows) / e, (n.ms - cpu_seen.ms) / r, (n.ms - cpu_seen.ms) / e, e * static_cast<double>(kExpertBytes) / (n.ms - cpu_seen.ms) / 1e6);
        cpu_seen = n;
    }
#endif
    if (x_log && w_n) {   // what a row costs: the table of policy.cpp was measured on another card
        std::string t;
        for (int r = 1; r <= kRows; ++r)
            if (by_rows_n[r]) t += std::format(" {}:{:.1f}x{}", r, by_rows_ms[r] / by_rows_n[r], by_rows_n[r]);
        std::fprintf(stderr, "windows by rows, rows:ms x count:%s\n", t.c_str());
    }
#if FP4_FLASH_NEXT
    if (x_log && w_n) {
        for (int b = 0; b < kBucketCount; ++b) {
            const RoundKind& k = kinds[b];
            if (!k.rounds) continue;
            const double n = static_cast<double>(k.rounds), m = static_cast<double>(std::max<uint64_t>(k.missing, 1)), q = static_cast<double>(std::max<uint64_t>(k.cpu.requests, 1));
            std::fprintf(stderr, "round kind: %2d-row graph, %.0f rounds, %.1f rows, %.1f kept, %.1f ms; the CPU %.1f ms for %.0f experts in %.1f layers (%.2f rows each, %.1f GB/s); of %.0f missing %.0f %% missed before in this answer, %.0f %% chosen by its prompt; %.0f pairs sent\n",
                         kBuckets[b], n, static_cast<double>(k.rows) / n, static_cast<double>(k.kept) / n, k.ms / n, k.cpu.ms / n, static_cast<double>(k.cpu.experts) / n, q / n,
                         static_cast<double>(k.cpu.rows) / static_cast<double>(std::max<uint64_t>(k.cpu.experts, 1)), k.cpu.ms > 0 ? static_cast<double>(k.cpu.experts) * static_cast<double>(kExpertBytes) / k.cpu.ms / 1e6 : 0.0,
                         m / n, 100 * static_cast<double>(k.again) / m, 100 * static_cast<double>(k.read) / m, static_cast<double>(k.pairs) / n);
        }
        std::fill(std::begin(kinds), std::end(kinds), RoundKind{});
        x_round0 = x_round, ++x_text_no;
    }
#endif
    std::fill(std::begin(by_rows_n), std::end(by_rows_n), 0), std::fill(std::begin(by_rows_ms), std::end(by_rows_ms), 0.0);
    if (x_log && w_n && !lend_at.empty())
        std::fprintf(stderr, "experts: %d of %zu lent blocks in use, %llu copies into them so far\n", mover->lent(), lend_at.size(), static_cast<unsigned long long>(lend_copies));
    w_n = w_rows = 0, w_ms = 0, w_miss0 = mover->misses(), w_moved0 = mover->moved();
}

// The trace: "NBLTRC1\0", int32 layers, experts, picks, bytes of a route entry, experts on the card, the model's own layers; then one byte per expert (on the
// card at the start) and its uint64 count of earlier runs; then records of int32 kind, rows and their data: 1 = a window's
// choices [rows][layers][picks], 2 = a prompt chunk's counts [layers][experts] as int32 (the end of a prompt: kind 3),
// 4 = the MTP layer's choices [rows][picks], 5 = a slot of the window just written: int32 slot, position, rows kept, source (WindowIn),
// 6 = the choices of a prompt chunk of at most 2048 tokens [rows][layers][picks], before int32 slot, position.
void Core::Impl::experts_trace(int32_t kind, int32_t rows, const void* data, size_t bytes) {
    const int32_t head[2] = {kind, rows};
    if (std::fwrite(head, sizeof head, 1, x_trace) == 1 && std::fwrite(data, 1, bytes, x_trace) == bytes) return;
    std::fprintf(stderr, "NIBBLER_EXPERT_TRACE: cannot write on, the trace ends here\n");
    std::fclose(x_trace), x_trace = nullptr;
}

#if FP4_FLASH_NEXT
// The choices of `rows` tokens of slot s from position pos on. What lies behind the slot's position is old: never read.
void Core::Impl::text_store(int s, int pos, int rows, const kern::MoeRoute* from) {
    constexpr size_t P = static_cast<size_t>(kLayers) * kExpertsPerRow;
    x_text.resize(static_cast<size_t>(opt.slots));
    std::vector<uint16_t>& t = x_text[static_cast<size_t>(s)];
    if (const size_t need = static_cast<size_t>(pos + rows) * P; t.size() < need) t.resize(need, 0xFFFF);
    std::memcpy(t.data() + static_cast<size_t>(pos) * P, from, static_cast<size_t>(rows) * P * 2);
}

// The slots that copy a part of their own text: what its next tokens chose when they were read, the nearest counting most.
// 512 tokens, 3 uses per token at first, falling to 1 / e in a third of the way. Off by default: in report 20261223-073750 a copied token
// repeats only 21-24 % of its source's choices (35-65 % in layers 0-7, mostly 5-20 % behind them), edits ran at 60.0 tok/s with it and 62.6
// without, and no weight, depth or choice of layers did better than the heat alone on that report's trace.
void Core::Impl::text_ahead() {
    constexpr size_t P = static_cast<size_t>(kLayers) * kExpertsPerRow;
    static const std::array<float, kAhead> weight = [] {
        std::array<float, kAhead> w{};
        for (int d = 0; d < kAhead; ++d) w[static_cast<size_t>(d)] = 3.f * std::exp(-3.f * static_cast<float>(d) / kAhead);
        return w;
    }();
    mover->ahead_start();
    if (!x_ahead) return;
    x_text.resize(static_cast<size_t>(opt.slots));
    for (size_t s = 0; s < slot.size(); ++s) {
        const SlotState& st = slot[s];
        if (st.source < 0 || st.source_age > kAheadAge) continue;
        const int end = std::min({st.source + kAhead, st.pos, static_cast<int>(x_text[s].size() / P)});
        for (int p = st.source; p < end; ++p) mover->ahead({x_text[s].data() + static_cast<size_t>(p) * P, P}, kExpertsPerRow, weight[static_cast<size_t>(p - st.source)]);
    }
}
#endif

Result<void> Core::Impl::experts_count(int rows, std::span<const WindowIn> in, std::span<const WindowOut> out) {
    if (!mover) return {};
#if FP4_FLASH_NEXT
    if (croute_host) {   // text_ahead() or the trace wants them; collect() has moved the slots on by `keep`
        constexpr size_t P = static_cast<size_t>(kLayers) * kExpertsPerRow;
        x_text.resize(static_cast<size_t>(opt.slots));
        for (size_t i = 0; i < in.size(); ++i) {
            const qsa::Slot& q = ctl->qslot[i];
            text_store(q.state, q.pos0, q.nrows, route_host + static_cast<size_t>(q.row0) * P);
            const std::vector<uint16_t>& t = x_text[static_cast<size_t>(q.state)];
            for (int j = 0; in[i].source > 0 && j < out[i].keep; ++j) {   // row j reads the token at source - 1 + j once more
                const size_t a = static_cast<size_t>(in[i].source - 1 + j) * P, b = static_cast<size_t>(q.pos0 + j) * P;
                if (a >= b) break;
                ++cp_rows;
                for (size_t g = 0; g < P; g += kExpertsPerRow)
                    for (size_t x = 0; x < kExpertsPerRow; ++x) {
                        const uint16_t* v = t.data() + a + g;
                        cp_all += v[0] != 0xFFFF, cp_same += v[0] != 0xFFFF && std::find(v, v + kExpertsPerRow, t[b + g + x]) != v + kExpertsPerRow;
                    }
            }
            if (x_trace) {
                const int32_t r[4] = {q.state, q.pos0, out[i].keep, in[i].source};
                experts_trace(5, q.nrows, r, sizeof r);
            }
        }
    }
#endif
    if (x_trace) experts_trace(1, rows, route_host, static_cast<size_t>(rows) * kLayers * kExpertsPerRow * sizeof(kern::MoeRoute));
    ++w_n, w_rows += static_cast<uint64_t>(rows), w_ms += (launch_us + wait_us) / 1e3;
    if (rows <= kRows) ++by_rows_n[rows], by_rows_ms[rows] += (launch_us + wait_us) / 1e3;
    const kern::MoeRoute* e = route_host;
#if FP4_FLASH_NEXT
    if (x_log && rows <= kRows) {
        constexpr size_t all = static_cast<size_t>(kLayers) * kern::kMoeExperts;
        x_missed.resize(all), x_read.resize(all);
        RoundKind& k = kinds[bucket_index(rows)];
        ++x_round, ++k.rounds, k.rows += static_cast<uint64_t>(rows), k.ms += (launch_us + wait_us) / 1e3;
        for (size_t i = 0; i < std::min(in.size(), out.size()); ++i) k.kept += static_cast<uint64_t>(out[i].keep);
        if (cpu_pool) {
            const kern::CpuPool::Stats n = cpu_pool->stats();
            k.cpu.requests += n.requests - cpu_round.requests, k.cpu.experts += n.experts - cpu_round.experts, k.cpu.rows += n.rows - cpu_round.rows, k.cpu.ms += n.ms - cpu_round.ms;
        }
        for (int r = 0; r < rows; ++r)
            for (int l = 0; l < kLayers; ++l)
                for (int j = 0; j < kExpertsPerRow; ++j) {
                    const int x = e[(r * kLayers + l) * kExpertsPerRow + j];
                    const size_t at = static_cast<size_t>(l) * kern::kMoeExperts + static_cast<size_t>(x);
                    if (x >= kern::kMoeExperts || mover->place(static_cast<int>(at)).card || x_missed[at] == x_round) continue;
                    ++k.missing, k.again += x_missed[at] > x_round0, k.read += x_read[at] == x_text_no;
                    x_missed[at] = x_round;
                }
    }
#endif
    for (int r = 0; r < rows; ++r)
        for (int l = 0; l < kLayers; ++l)
            for (int k = 0; k < kExpertsPerRow; ++k, ++e)
                if (*e < kern::kMoeExperts) mover->used(l, *e);
    if (mtp && ctl->ds_n > 0) {
        const int cap = std::min(ctl->ds_n == 1 ? 1 : draft_cap(), ws), nd = ctl->ds_n;
        for (int j = 0; j < mtp_steps(nd); ++j) {
            const kern::MoeRoute* m = mroute_host + static_cast<size_t>(j) * kMtpMaxSlots * kExpertsPerRow;
            if (x_trace) experts_trace(4, nd, m, static_cast<size_t>(nd) * kExpertsPerRow * sizeof(kern::MoeRoute));
            for (int k = 0; k < std::min(nd, cap) * kExpertsPerRow; ++k)
                if (m[k] < kern::kMoeExperts) mover->used(kLayers, m[k]);
        }
    }
#if FP4_FLASH_NEXT
    if (mover->due(rows) || (x_hurry > 0 && mover->under_way().empty())) text_ahead();
#endif
    // The window is over (its done word was seen), so no kernel reads the spare blocks, not even through old addresses.
    auto moves = mover->begin(rows);
    if (x_hurry > 0) {   // just after a read, whose text may want other experts: a round of moves as soon as the last has landed
        --x_hurry;
        if (moves.empty()) moves = mover->more();
    }
#if FP4_FLASH_NEXT
    if (x_log && rows <= kRows) kinds[bucket_index(rows)].pairs += moves.size() / 2;
#endif
    FP4_TRY(experts_copy(moves));
    if (++x_windows >= 4096) experts_save();
    return {};
}

// Starts the copies of a round of moves; experts_settle() ends it.
Result<void> Core::Impl::experts_copy(std::span<const ExpertMover::Move> moves) {
    if (moves.empty()) return {};
    for (const ExpertMover::Move& m : moves)
        FP4_CUDA(cudaMemcpyAsync(expert_at(m.to, true), expert_at(m.from, true), kExpertBytes,
                                 m.to.card ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, (m.to.card ? x_in : x_out).get()));
    FP4_CUDA(cudaEventRecord(x_in_done, x_in.get()));
    FP4_CUDA(cudaEventRecord(x_out_done, x_out.get()));
    return {};
}

// A chunk stands for hundreds of windows, each of which would have moved its pairs. One round here, beside whatever runs next, and
// before it up to `wait_rounds` that are waited for (96 pairs take ~45 ms): at the end of a read, for the text that follows.
Result<void> Core::Impl::experts_count_chunk(int rows, int wait_rounds) {
    if (!mover) return {};
    experts_log();
    // The chunk is over, so no kernel reads any block, and the copy of the address table queued before it has run
    auto land = [&]() -> Result<void> {
        if (mover->under_way().empty()) return {};
        FP4_TRY(x_in.sync());
        FP4_TRY(x_out.sync());
        FP4_TRY(experts_settle());
        return stream.sync();   // the table is on the card before its host copy changes again
    };
    if (x_trace) experts_trace(wait_rounds > 0 ? 3 : 2, rows, xcount_host, static_cast<size_t>(x_layers) * kern::kMoeExperts * 4);
#if FP4_FLASH_NEXT
    if (x_log) {
        x_read.resize(static_cast<size_t>(kLayers) * kern::kMoeExperts);
        for (size_t i = 0; i < x_read.size(); ++i)
            if (xcount_host[i] > 0) x_read[i] = x_text_no;
    }
#endif
    mover->ahead_start();   // a new text: nothing is copied yet
    mover->used_chunk({xcount_host, static_cast<size_t>(x_layers) * kern::kMoeExperts}, rows, 32);   // as windows of 32 rows would
    for (int k = 0; k <= wait_rounds; ++k) {
        FP4_TRY(land());
        const auto moves = mover->more();
        if (moves.empty()) break;
        FP4_TRY(experts_copy(moves));
    }
    if ((x_windows += std::max(1, rows / 32)) >= 4096) experts_save();
    w_miss0 = mover->misses(), w_moved0 = mover->moved();   // the chunk's own do not count for the windows after it
    return {};
}

// One whole prompt chunk through the per-layer graphs of bucket b. Everything is queued at once: the copies of layer l wait for the
// kernels of the layers whose blocks they write over, the kernels of layer l for its copies. `next`: rows of the read's chunk after
// this one (0: none, or not read this way).
Result<void> Core::Impl::run_layers(int b, int rows, int next) {
    const size_t E = kern::kMoeExperts, n = static_cast<size_t>(kLayers) * E;
    const auto t_begin = Clock::now();
    double first = 0;
    // No kernel runs, and until this function returns no moves are begun or committed: every block stays what it is
    std::memcpy(xstage_host, xwhere_host, n * 8);
    std::fill(staged_now.begin(), staged_now.end(), uint8_t{0});
    stage_ring.start();
    struct Copy {
        int expert;
        StageRing::Taken to;
    };
    std::vector<Copy> copies[kLayers];
    std::vector<int> want;
    const int last = dead_tail && hess.empty() ? kLayers - 1 : kLayers;   // the dead end's experts are not used (record_chunk)
    // Already in the ring, copied beside the chunk before. What the counts since then add for these layers takes the ring's other
    // blocks only: a block of layer 1 must not be written over for layer 0
    int room = stage_blocks;
    if (!pre_staged.empty()) {
        for (const Pre& p : pre_staged) {
            const size_t i = static_cast<size_t>(p.expert);
            stage_ring.keep(p.block, static_cast<int>(i / E));
            if (mover->place(p.expert).card) continue;   // moved there since
            xstage_host[i] = reinterpret_cast<uint64_t>(stage_x + static_cast<size_t>(p.block) * kExpertBytes);
            staged_now[i] = 1;
        }
        room -= static_cast<int>(pre_staged.size());
        pre_staged.clear();
        FP4_CUDA(cudaStreamWaitEvent(stream.get(), ev_pre, 0));
    }
    for (int l = 0; l < last; ++l) {
        mover->likely(l, rows, kExpertsPerRow, x_before, stage_least, stage_blocks, &want);
        if (l < kPreLayers) {
            std::erase_if(want, [&](int e) { return staged_now[static_cast<size_t>(l) * E + static_cast<size_t>(e)] != 0; });
            if (static_cast<int>(want.size()) > room) want.resize(static_cast<size_t>(room));   // the likeliest come first
            room -= static_cast<int>(want.size());
        }
        for (const int e : want) {
            const size_t i = static_cast<size_t>(l) * E + static_cast<size_t>(e);
            const StageRing::Taken t = stage_ring.take(l);
            copies[l].push_back({static_cast<int>(i), t});
            xstage_host[i] = reinterpret_cast<uint64_t>(stage_x + static_cast<size_t>(t.block) * kExpertBytes);
            staged_now[i] = 1;
        }
        staged_n += want.size();
    }
    FP4_CUDA(cudaMemcpyAsync(xstage, xstage_host, n * 8, cudaMemcpyHostToDevice, stream.get()));
    for (int l = 0; l < kLayers; ++l) {
        int waited = -1;
        for (const Copy& c : copies[l]) {
            if (c.to.after > waited) {
                waited = c.to.after;
                FP4_CUDA(cudaStreamWaitEvent(x_in.get(), ev_layer[static_cast<size_t>(waited)], 0));
            }
            FP4_CUDA(cudaMemcpyAsync(stage_x + static_cast<size_t>(c.to.block) * kExpertBytes, expert_at(mover->place(c.expert), true),
                                     kExpertBytes, cudaMemcpyHostToDevice, x_in.get()));
        }
        if (!copies[l].empty()) {
            FP4_CUDA(cudaEventRecord(ev_staged[static_cast<size_t>(l)], x_in.get()));
            FP4_CUDA(cudaStreamWaitEvent(stream.get(), ev_staged[static_cast<size_t>(l)], 0));
        }
        if (st_times.on) {   // the same kernels one by one, layer after layer (the wait for the copies lies before the first stage)
            rec_stage = true;
            auto ran = stage_chunk(b, rows, l, l + 1, false);
            rec_stage = false;
            FP4_TRY(ran);
        } else {
            FP4_TRY(g_layer[b][static_cast<size_t>(l)].launch(stream.get()));
        }
        FP4_CUDA(cudaEventRecord(ev_layer[static_cast<size_t>(l)], stream.get()));
    }
    if (next >= kStageRows && x_pre) {
        // Three quarters of the ring at most, so that the next chunk has blocks of its own for these layers
        int most = stage_blocks * 3 / 4, waited = -1;
        for (int l = 0; l < std::min(kPreLayers, last) && most > 0; ++l) {
            mover->likely(l, next, kExpertsPerRow, x_before, stage_least, most, &want);
            most -= static_cast<int>(want.size());
            for (const int e : want) {
                const int i = l * static_cast<int>(E) + e;
                const StageRing::Taken t = stage_ring.take(kLayers);   // of no layer of this chunk
                if (t.after > waited) {
                    waited = t.after;
                    FP4_CUDA(cudaStreamWaitEvent(x_in.get(), ev_layer[static_cast<size_t>(waited)], 0));
                }
                FP4_CUDA(cudaMemcpyAsync(stage_x + static_cast<size_t>(t.block) * kExpertBytes, expert_at(mover->place(i), true), kExpertBytes,
                                         cudaMemcpyHostToDevice, x_in.get()));
                pre_staged.push_back({i, t.block});
            }
        }
        staged_n += pre_staged.size();
        if (!pre_staged.empty()) FP4_CUDA(cudaEventRecord(ev_pre, x_in.get()));
    }
    // Every graph sets the done word, so the end is the last layer's event
    const auto t0 = Clock::now();
    x_queue_ms = std::chrono::duration<double, std::milli>(t0 - t_begin).count(), x_first_ms = 0;
    for (;;) {
        if (x_log && first == 0 && cudaEventQuery(ev_layer[0]) == cudaSuccess) first = x_first_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const cudaError_t got = cudaEventQuery(ev_layer[kLayers - 1]);
        if (got == cudaSuccess) break;
        if (got != cudaErrorNotReady) return gpu::check(got, "a prompt chunk");
        if (std::chrono::duration<double, std::milli>(Clock::now() - t0).count() > kChunkTimeoutMs) return fail("a prompt chunk of {} rows did not end", rows);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    std::atomic_thread_fence(std::memory_order_acquire);   // the counts, read next
    for (int l = 0; l < last; ++l)
        for (size_t i = static_cast<size_t>(l) * E; i < (static_cast<size_t>(l) + 1) * E; ++i) {
            if (staged_now[i]) staged_used += xcount_host[i] > 0;
            else if (!mover->place(static_cast<int>(i)).card) unstaged_reads += static_cast<uint64_t>((xcount_host[i] + 31) / 32);
        }
    if (x_log) {
        // what the chunk waited for, and how many of its rows chose each expert that lives in RAM
        double wait = 0, all = 0;
        for (int l = 1; l < last; ++l) {
            float ms = 0;
            if (copies[l].empty()) continue;
            FP4_CUDA(cudaEventElapsedTime(&ms, ev_layer[static_cast<size_t>(l) - 1], ev_staged[static_cast<size_t>(l)]));
            wait += std::max(0.f, ms);
        }
        float ms = 0;
        FP4_CUDA(cudaEventElapsedTime(&ms, ev_layer[0], ev_layer[kLayers - 1]));
        all = ms;
        constexpr int kTo[] = {0, 2, 4, 8, 16, 32, 64, 128, 1 << 30};
        int copied[std::size(kTo)] = {}, not_copied[std::size(kTo)] = {};
        for (size_t i = 0; i < static_cast<size_t>(last) * E; ++i) {
            if (mover->place(static_cast<int>(i)).card) continue;
            size_t k = 0;
            while (static_cast<int64_t>(xcount_host[i]) > kTo[k]) ++k;
            ++(staged_now[i] ? copied : not_copied)[k];
        }
        std::string s = std::format("chunk: {} rows, layers 2 to {} in {:.0f} ms, {:.0f} of them waiting for copies; experts in RAM by the rows that chose them (0, to 2, 4, 8, 16, 32, 64, 128, more): copied", rows, kLayers, all, wait);
        for (int c : copied) s += std::format(" {}", c);
        s += ", not copied";
        for (int c : not_copied) s += std::format(" {}", c);
        std::fprintf(stderr, "%s\n", s.c_str());
    }
    return {};
}

// The counts of all runs together; old ones fade by halving beyond a million tokens.
void Core::Impl::experts_save() {
    x_windows = 0;
    if (!mover || x_file.empty() || mover->hits() + mover->misses() == 0) return;
    std::vector<uint64_t> c(mover->counts().begin(), mover->counts().end());
    uint64_t sum = 0;
    for (size_t i = 0; i < c.size(); ++i) sum += c[i] += i < x_before.size() ? x_before[i] : 0;
    if (sum / (static_cast<uint64_t>(kLayers) * kExpertsPerRow) > 1000000)
        for (uint64_t& x : c) x /= 2;
    if (auto r = save_expert_counts(x_file, x_layers, kern::kMoeExperts, c); !r) {
        std::fprintf(stderr, "%s: the next start does not know this run's experts\n", r.error().message.c_str());
        x_file.clear();   // said once
    }
}
#endif

Result<void> Core::Impl::init() {
    const auto t0 = Clock::now();
    auto d = gpu::start();
    if (!d) return std::unexpected(d.error());
    dev = *d;
    // An open that failed before in this thread (the server's retry after an out-of-memory) may have left its error in
    // the last-error slot, where a later cudaGetLastError() would find it.
    (void)cudaGetLastError();
    // The kernels' own start-up first: whatever device memory it takes (hc::setup: ~38 MB, measured 2026-12-08)
    // then counts before the plan and the arena, whose placement check expects the dedicated counter to grow by the
    // arena alone.
    FP4_CUDA(hc::setup());
    FP4_CUDA(ple::setup());
    auto sm = gpu::system_memory();
    if (!sm) return std::unexpected(sm.error());
    sys = *sm;
    auto plan = configure();
    if (!plan) return std::unexpected(plan.error());
    if (!pool.ok) return std::unexpected(Error{pool.error});   // a sentence for people: no prefix
    const size_t weights = plan->device_bytes();
    const size_t mine = block_mine;
    auto a = gpu::Arena::create(weights + mine + (16ull << 20));
    if (!a) return std::unexpected(a.error());   // its messages are for people (the share too small): no prefix
    arena = std::move(*a);
    auto st = gpu::Stream::create(dev.priority_greatest);
    if (!st) return std::unexpected(st.error());
    stream = std::move(*st);
    auto lw = load::load(std::move(*plan), *arena, stream.get());
    if (!lw) return fail_with("load", lw.error());
    w = std::move(*lw);
    load_s = w->stats().total_s;
    FP4_TRY(layout(false, nullptr));
    auto dw = gpu::DoneWord::create(*arena);
    if (!dw) return std::unexpected(dw.error());
    done = *dw;
#if FP4_FLASH_NEXT
    if (mover) FP4_TRY(experts_open());
    if (mtp) FP4_TRY(mtp_experts());
    std::fprintf(stderr, "%s\n", xplan.why.c_str());
#endif
    // before the layers: their descriptions hold the pages' base
    growth = GrowState{};
    growth.map.pool = reinterpret_cast<uint64_t>(kv_pool), growth.map.page_bytes = page_b, growth.map.pool_pages = kv_pages;
    growth.window = std::min(start_context, kv_pages * 256);
    if (opt.grow_context > start_context && !key16) {   // the 16-bit copy of the keys has a block for the pool's own pages only
        growth.ceiling = opt.max_context, growth.keep_ram = opt.grow_keep_gib * kGiB;
#if FP4_FLASH_NEXT
        if (mover) {
            growth.map.experts = reinterpret_cast<uint64_t>(w->plan().regions[w->plan().expert_card].ptr);
            growth.map.block_bytes = kExpertBytes, growth.map.blocks = mover->card_blocks();
            growth.least_blocks = mover->card_blocks() / 2;
        }
#endif
    }
    kv_base = reinterpret_cast<uint8_t*>(growth.map.base()), kv_first = growth.map.first_id(), kv_ids = growth.map.ids();
    FP4_TRY(describe_layers());
    FP4_TRY(relayout());
    FP4_TRY(convert_stage2());
#if FP4_FLASH_NEXT
    if (mtp && mhead4) FP4_CUDA(kern::nvfp4_copy(static_cast<const uint16_t*>(lm_head), kVocab, kH, mhead4, stream.get(), &mtp_lm));
#endif
    if (drafter) FP4_CUDA(kern::draft_rings_clear(rings, -1, stream.get()));
    auto pl = arena->verify();
    if (!pl) return std::unexpected(pl.error());
    if (!pl->ok) return fail("placement check failed:\n{}", pl->report);

    slot.resize(static_cast<size_t>(opt.slots));
    saved.resize(static_cast<size_t>(opt.slots));
    std::fill_n(pages_host, static_cast<size_t>(opt.slots) * ld_pages, kv_first);   // what no page is mapped to: the pool, never an expert
    page_ref.assign(static_cast<size_t>(kv_ids), 0);
    for (int i = kv_pages - 1; i >= 0; --i) free_pages.push_back(kv_first + i);
    next_id.assign(static_cast<size_t>(opt.slots), -1);
    for (int s = 0; mtp && s < opt.slots; ++s) {
        mtp_page.push_back(alloc_page());
        if (mtp_page.back() < 0) return fail("the KV pool is too small for {} slots", opt.slots);
    }
    for (int s = 0; s < opt.slots; ++s) FP4_TRY(do_reset(s));
    FP4_TRY(hess_init());   // before the chunk graphs, which record its accumulations
    if (const char* e = std::getenv("NIBBLER_DUMP_QSA"); e && *e && chunk_cap) {   // before the chunk graphs too
        qdump_dir = e;
        qdump_rows = opt.max_context / 64;
        for (float*& qd : qdump) {
            FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&qd), static_cast<size_t>(qdump_rows) * 512 * 4));
            FP4_CUDA(cudaMemset(qd, 0, static_cast<size_t>(qdump_rows) * 512 * 4));
        }
#if FP4_SM80
        FP4_CUDA(cudaDeviceSynchronize());
#endif
        std::fprintf(stderr, "NIBBLER_DUMP_QSA: index queries of every 64th position, layers 0, 4, 8, dump to %s\n", e);
    }

    // the chunks' PLE gather branch (README "PLE gather beside layer 0"): a stream and two events the captures fork
    // and join through; the graphs hold only the edges
    ple_ctas = chunk_graphs ? ple_branch_ctas() : 0;
    if (ple_ctas > 0) {
        auto ss = gpu::Stream::create(dev.priority_greatest);
        if (!ss) return std::unexpected(ss.error());
        ple_side = std::move(*ss);
        FP4_CUDA(cudaEventCreateWithFlags(&ple_ev.fork, cudaEventDisableTiming));
        FP4_CUDA(cudaEventCreateWithFlags(&ple_ev.join, cudaEventDisableTiming));
    }

    FP4_TRY(tune_products());   // before the graphs, which keep the launch shapes

    // graphs (design F3): one per bucket and form, built and uploaded once
    const auto tg = Clock::now();
    size_t nodes_body = 0, nodes_full = 0, nodes_draft = 0, nodes_chunk = 0;
    for (int b = 0; b < kBucketCount; ++b) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll); });
        if (!g) return fail_with(std::format("capturing the {}-row round", kBuckets[b]), g.error());
        g_full[b] = std::move(*g);
        auto gb = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], false, false, kAll); });
        if (!gb) return fail_with(std::format("capturing the {}-row prompt round", kBuckets[b]), gb.error());
        g_body[b] = std::move(*gb);
        nodes_full += g_full[b].nodes(), nodes_body += g_body[b].nodes();
        if (drafter || mtp) {
            auto gd = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll, 1); });
            if (!gd) return fail_with(std::format("capturing the {}-row round with the drafter", kBuckets[b]), gd.error());
            g_draft[b] = std::move(*gd);
            nodes_draft += g_draft[b].nodes();
            // the drafter block for 2..4, 5..8 and 9..16 slots, one draft_round call each (A18, I9); a tier needs a
            // bucket that holds one row of each of its slots
            for (int t = 1; t < draft_tiers && kBuckets[b] > kDraftTier[t - 1]; ++t) {
                auto gt = gpu::Graph::capture(stream.get(), [&] { return record(kBuckets[b], true, false, kAll, kDraftTier[t]); });
                if (!gt) return fail_with(std::format("capturing a round with the {}-slot drafter", kDraftTier[t]), gt.error());
                g_dtier[t][b] = std::move(*gt);
                nodes_draft += g_dtier[t][b].nodes();
            }
        }
    }
    for (int b = 0; wide && b < kWideBucketCount && kWideBuckets[b] <= wide; ++b) {   // wide copy rounds
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(kWideBuckets[b], true, false, kAll); });
        if (!g) return fail_with(std::format("capturing the {}-row wide round", kWideBuckets[b]), g.error());
        g_wide[b] = std::move(*g);
        nodes_full += g_wide[b].nodes();
        if (drafter) {
            auto gd = gpu::Graph::capture(stream.get(), [&] { return record(kWideBuckets[b], true, false, kAll, 1); });
            if (!gd) return fail_with(std::format("capturing the {}-row wide round with the drafter", kWideBuckets[b]), gd.error());
            g_wided[b] = std::move(*gd);
            nodes_draft += g_wided[b].nodes();
        }
    }
    for (int b = 0; b < chunk_graphs; ++b) {
        bool layers = false;
#if FP4_FLASH_NEXT
        layers = staged_bucket(b);
        for (int l = 0; layers && l < kLayers; ++l) {   // instead of the whole chunk's graph (run_layers)
            rec_stage = true;
            auto gl = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], l, l + 1); });
            rec_stage = false;
            if (!gl) return fail_with(std::format("capturing layer {} of the {}-row prompt chunk", l, kChunkBuckets[b]), gl.error());
            g_layer[b][static_cast<size_t>(l)] = std::move(*gl);
            nodes_chunk += g_layer[b][static_cast<size_t>(l)].nodes();
        }
#endif
        if (!layers) {
            auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b]); });
            if (!g) return fail_with(std::format("capturing the {}-row prompt chunk", kChunkBuckets[b]), g.error());
            g_chunk[b] = std::move(*g);
            nodes_chunk += g_chunk[b].nodes();
        }
        if (opt.score) {   // the same chunk with the head on every row (design A7)
            auto gs = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], 0, kLayers, true); });
            if (!gs) return fail_with("capturing a score chunk", gs.error());
            g_score[b] = std::move(*gs);
        }
        for (int part = 0; part < part_n[b]; ++part) {   // the same chunk as part_n[b] sub-graphs (D8)
            const int l0 = part * part_l[b], l1 = std::min(kLayers, l0 + part_l[b]);
            auto gp = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], l0, l1); });
            if (!gp) return fail_with("capturing a prompt chunk part", gp.error());
            g_part[b][part] = std::move(*gp);
            nodes_chunk += g_part[b][part].nodes();
        }
    }
    // prompt_k8_min: the NVFP4 chunk (and its parts) of every bucket a read shorter than k8_min can use
    chunk4_graphs = 0;
    for (int b = 0; prompt_k8 && k8_min > 0 && b < chunk_graphs && (b == 0 || kChunkBuckets[b - 1] < k8_min); ++b) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], 0, kLayers, false, true); });
        if (!g) return fail_with(std::format("capturing the {}-row NVFP4 prompt chunk", kChunkBuckets[b]), g.error());
        g_chunk4[b] = std::move(*g);
        nodes_chunk += g_chunk4[b].nodes();
        for (int part = 0; part < part_n[b]; ++part) {
            const int l0 = part * part_l[b], l1 = std::min(kLayers, l0 + part_l[b]);
            auto gp = gpu::Graph::capture(stream.get(), [&] { return record_chunk(kChunkBuckets[b], l0, l1, false, true); });
            if (!gp) return fail_with("capturing an NVFP4 prompt chunk part", gp.error());
            g_part4[b][part] = std::move(*gp);
            nodes_chunk += g_part4[b][part].nodes();
        }
        chunk4_graphs = b + 1;
    }
    if (drafter && chunk_graphs)
        for (int j = 0; j < kRingGraphs; ++j) {
            if (ring_calls(j) * kern::kDraftMaxCommit > kDraftReach + 1 && !stage_snap) break;   // only a snapshot read
            auto g = gpu::Graph::capture(stream.get(), [&] { return record_ring(ring_calls(j)); });
            if (!g) return fail_with("capturing the ring commit", g.error());
            g_ring[j] = std::move(*g);
        }
    {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record_flush(); });
        if (!g) return fail_with("capturing the GDN flush", g.error());
        g_flush = std::move(*g);
    }
    kernels_full = g_full[0].nodes();
    if (opt.debug) {
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(1, true, true, kAll); });
        if (!g) return fail_with("capturing the debug pass", g.error());
        g_debug = std::move(*g);
    }
    FP4_TRY(stream.sync());
    const double graph_s = seconds_since(tg);

    report = gpu::describe(dev);
    report += std::format("load {:.2f} s ({:.2f} GB/s), expert re-layout {:.2f} s, start-up total {:.2f} s, graphs {:.2f} s: "
                          "{} buckets, 1-row round {} nodes, 32-row round {} nodes; all rounds {} + prompt forms {} + "
                          "drafter rounds {} + prompt chunks {} nodes{}\n",
                          load_s, w->stats().gbps(), relayout_s, seconds_since(t0), graph_s, kBucketCount,
                          g_full[0].nodes(), g_full[kBucketCount - 1].nodes(), nodes_full, nodes_body,
                          nodes_draft, nodes_chunk, opt.debug ? std::format(", debug {} nodes", g_debug.nodes()) : std::string());
#ifndef _WIN32
    // Which way the weights came off the disk (O_DIRECT, or what stood in for it): the first thing to look at when a
    // load on a DGX Spark is slow or fills the page cache
    if (!w->stats().read_path.empty()) report += "load read path: " + w->stats().read_path + "\n";
#endif
    report += std::format("precision: {}{}{}\n", stage_name(stage2g),
                          null_weight ? " with one weight changed by one ulp (NIBBLER_GATE_NULL)" : "",
                          stage2g ? std::format(", converted in {:.2f} s, {:.2f} GB of BF16 bytes left unused in place", convert_s,
                                              k8_freed / 1e9)
                                : std::string());
    if (!w4_count && !w4_kept) report += w4_note;   // dense_w4 off (no valid side file): the warning
    else
        report += w4_note + std::format("dense_w4: {} matrices as NVFP4 ({} from the side file, {} by RTN at load), "
                                        "{:.1f} MB per pass (before {:.1f} MB: K8, BF16 {:.1f} MB){}\n", w4_count,
                                        w4_file_count, w4_count - w4_file_count, w4_bytes / 1e6, w4_k8 / 1e6,
                                        w4_bf16 / 1e6, w4_skip_note());
    if (w4_count || w4_kept)
        report += prompt_k8 ? std::format("prompt_k8: {} of them also K8 for prompt chunks ({:.1f} MB, behind the NVFP4 "
                                          "bytes in place: no extra memory); windows NVFP4, score mode {}\n",
                                          pk8_count, pk8_bytes / 1e6, score_k8 ? "K8 (NIBBLER_SCORE_FORM=prompt)" : "NVFP4")
                            : std::string("prompt_k8: off (prompt chunks NVFP4 like the windows, A1 exact)\n");
    if (prompt_r16)
        report += std::format("prompt_r16: the K8 prompt chunks keep the streams in BF16 ({}; y rounded to BF16 where "
                              "read), the NVFP4 chunks and windows f32\n",
                              cr16_only ? "streams buffer at BF16 size" : "in the f32 streams buffer");
    if (hc2)
        report += std::format("prompt_hc2: the hc reads of those chunks run the faster kernels (level {})\n", hc2);
    else if (hc2_asked)
        report += "prompt_hc2: off (it needs prompt_r16)\n";
    if (chunk_cap && a16_asked && (!prompt_k8 || !kv8))
        report += std::format("prompt_a16: off, it runs in the K8 prompt chunks on kv8 pages only ({} is off)\n",
                              !kv8 ? "kv8" : "prompt_k8");
    else if (chunk_cap && a16_asked)
        report += std::format("prompt_a16: the K8 prompt chunks (reads of {} tokens and more) attend with q and P rounded "
                              "once to bf16 and ex2.approx (score mode {}); windows and shorter reads keep the exact "
                              "form, so those long reads are not the windows' bits\n",
                              k8_min, score_k8 ? "too (NIBBLER_SCORE_FORM=prompt)" : "keeps the exact form");
    if (chunk_cap && gdnc && !prompt_k8)
        report += "prompt_gdnc: off, it runs in the K8 prompt chunks only and prompt_k8 is off\n";
    else if (chunk_cap && gdnc)
        report += std::format("prompt_gdnc: the K8 prompt chunks (reads of {} tokens and more) run the GDN scan in chunked "
                              "form on tensor cores (16 rows at a time, f16 operands{}, f32 sums and state; score mode {}); "
                              "windows and shorter reads keep the serial scan, so those long reads are not the windows' "
                              "bits\n",
                              k8_min, gdn::chunk_wy_split() ? ", the state as hi + lo halves (NIBBLER_GDNC_SPLIT=1)" : "",
                              score_k8 ? "too (NIBBLER_SCORE_FORM=prompt)" : "keeps the serial scan");
    if (chunk_cap && k4x2)
        report += prompt_k8 ? std::format("prompt_k4x2: the K8 prompt chunks (reads of {} tokens and more) run the routed "
                                          "experts' x and h as two NVFP4 terms on mxf4nvf4 (score mode {}); decode, "
                                          "windows and shorter reads keep the layers' form\n",
                                          k8_min, score_k8 ? "too (NIBBLER_SCORE_FORM=prompt)" : "keeps the layers' form")
                            : std::string("prompt_k4x2: off, it runs in the K8 prompt chunks only and prompt_k8 is off\n");
    std::string parts_note;
    if (have_parts) {
        const int pb = chunk_bucket_index(part_rows, part_rows);
        parts_note = std::format(", chunk parts: {}-row chunks in {} parts of {} layers{}", part_rows, part_n[pb], part_l[pb],
                                 part_far > 0 && part_l[pb] == 1 && pb > 0
                                     ? std::format(" ({} rows beyond position {})", kChunkBuckets[pb - 1], part_far)
                                     : std::string());
    }
    report += std::format("slots {}, context {} per slot{}, KV pool {} pages = {} tokens ({:.2f} GiB{}, {} {} B per token{}), "
                          "snapshot pool {} x {:.1f} MiB = {:.2f} GiB pinned{}{}\n",
                          opt.slots, growth.window,
                          growth.ceiling > growth.window ? std::format(" (doubles as needed, to {} at most, while {:.1f} GiB of the RAM stay free)", growth.ceiling, growth.keep_ram / kGiB) : std::string(),
                          kv_pages, kv_pages * 256, kv_pages * double(page_b) / kGiB,
                          kv_auto ? " auto" : "",
                          kv8 ? "int8" : "BF16", page_b / 256,
                          kvq ? std::format(", values rounded to kv8 with groups of {} (NIBBLER_KV8_EMU)", kvq)
                          : key16 ? std::format(", + key16 copy {:.2f} GiB ({} B per token; decode selects from it)",
                                                (kv_pages + 1) * double(qsa::kK16Page) / kGiB, qsa::kK16Page / 256)
                                  : std::string(),
                          opt.snapshots, snap_bytes / 1048576.0, opt.snapshots * double(snap_bytes) / kGiB,
                          parts_note, have_multi ? ", multi-slot drafter" : "");
#ifdef _WIN32
    report += std::format("memory plan: {}; the machine: share {:.2f} GiB ({:.2f} used), shared GPU memory {:.2f} GiB "
                          "({:.2f} used), Windows RAM {:.2f} GiB ({:.2f} free)\n",
                          pool.why, sys.share / kGiB, sys.share_used / kGiB, sys.shared_segment / kGiB,
                          sys.shared_used / kGiB, sys.ram_total / kGiB, sys.ram_free / kGiB);
#else
    // Linux has two cases and nobody could try the first one here, so the line says which one was taken
    // (gpu::system_memory decides it: src/gpu/system_memory.h).
    report += sys.unified
                  ? std::format("memory plan: {}; the machine: UNIFIED memory (the GPU allocates from the RAM), {:.2f} GiB, "
                                "{:.2f} free\n",
                                pool.why, sys.ram_total / kGiB, sys.ram_free / kGiB)
                  : std::format("memory plan: {}; the machine: NOT unified memory (the GPU's memory is apart from this "
#if FP4_SM80
                                "system's RAM): GPU memory {:.2f} GiB ({:.2f} used) as CUDA reports it, RAM "
#else
                                "system's RAM, as under WSL): GPU memory {:.2f} GiB ({:.2f} used) as CUDA reports it, RAM "
#endif
                                "{:.2f} GiB ({:.2f} free)\n",
                                pool.why, sys.share / kGiB, sys.share_used / kGiB, sys.ram_total / kGiB, sys.ram_free / kGiB);
#endif
    if (host_n)
        report += std::format("host tier: {} blocks = {} tokens ({:.2f} GiB pinned Windows RAM), a snapshot takes {} blocks\n",
                              host_n, static_cast<int64_t>(host_n) * 256, host_n * double(page_b) / kGiB,
                              (snap_bytes + page_b - 1) / page_b);
    if (chunk_cap)
        report += share_bytes ? std::format("prompt scratch: one shared region of {:.1f} MiB for {} rows (projections, attention, "
                                            "MoE, PLE value, tap and image rows; {:.1f} MiB less than apart; "
                                            "NIBBLER_SCRATCH_SHARE=0: apart)\n",
                                            share_bytes / 1048576.0, chunk_cap, share_saved / 1048576.0)
                              : std::format("prompt scratch: separate buffers ({})\n", share_note);
#if FP4_FLASH_NEXT
    report += std::format("MTP drafts: {}\n", mtp_note.empty() ? "off" : mtp_note);
#endif
    report += "placement:\n" + pl->report;
    report += "budget:\n" + arena->budget();
    return {};
}

// One snapshot entry (A17): [GDN states | TAIL | PLE ring | DFlash ring kv | tags], 4 KiB aligned pieces.
void Core::Impl::snap_layout() {
    auto al = [](size_t b) { return (b + 4095) & ~size_t{4095}; };
    size_t o = al(static_cast<size_t>(kGdnLayers) * gdn::kStateBytes);
    snap_off_tail = o;
    o += al(qsa::kTailFloats * 4);
    snap_off_ple = o;
    o += al(static_cast<size_t>(ring_rows) * kW * 4);
    snap_off_dkv = o;
    if (drafter) o += al(kern::kDraftRingKvBytes);
    snap_off_dtag = o;
    if (drafter) o += al(kern::kDraftRingTagBytes);
    snap_bytes = o;
}

namespace {

// Shared prompt scratch (README "Shared prompt scratch", 2026-12-16): chunk buffers whose lifetimes never meet take
// one region. The phases of one layer in record_chunk, in stream order; every kernel touches activations only after
// its PDL wait, so a phase's first write comes after the phase before has ended (the gated out_proj keeps the chain
// transitive: its last CTA waits, src/kern/prod README "Row gate"):
//   kPhRead  the attention hc read and its tap rows; the score chunks' final mixer read and head (cX); before layer
//            0 also the image rows' copy, queued on the stream ahead of the graph (emb_x)
//   kPhProd  the attention in-products: write cproj, read cx16 / cq8 or the MoE scratch's xh (NVFP4 q / k)
//   kPhCore  gdn::chunk and out_proj, or qsa::prompt (qn, iq, sel; the dead end's prep) and o_proj: read cproj
//   kPhScan  gdn::chunk alone: also its raw outputs o (GA100, the scan in parts), dead before out_proj
//   kPhMlp   the MLP hc read and the MoE block (score chunks: the expert copy of idx)
//   kPhPle   layer 0's PLE: key product into cproj (cple_K), value product (cple_V), mix
//   kPhMlpRead   the MLP hc read alone, before the MoE block writes its tail: Flash-Next's hc workspace (102 KB per row) lies
//            there; Qwen4's (hc_cwork) stays apart
// Nothing in the region lives across a layer's end, so the part graphs (cut at layer ends) carry nothing in it (cR,
// cY, cWv, crwin, which do, stay apart), and nothing in it is read across chunks. The MoE scratch's plan words
// (logits .. qdone: cnt must stay zero between calls) live in every phase and are never shared. cple_e stays apart:
// the PLE gather branch writes it beside the whole of layer 0. Windows never touch any of these buffers.
enum : unsigned { kPhRead = 1, kPhProd = 2, kPhCore = 4, kPhMlp = 8, kPhPle = 16, kPhMlpRead = 32, kPhScan = 64, kPhAll = 127 };

struct SharePlan {
    size_t bytes = 0, separate = 0;   // the region, and the same buffers allocated apart
    size_t moe = 0, proj = 0, x = 0, emb = 0, qn = 0, iq = 0, sel = 0, ple_v = 0;   // byte offsets in the region
    size_t hcw = 0, hcw_bytes = 0;    // the hc workspace (0 bytes: not in the region)
    size_t gdn_o = 0;                 // the scan's o rows (gdn::Layer::o_rows)
    std::string error;                // not empty: no valid plan (the separate buffers then)
};

size_t align256(size_t b) { return (b + 255) & ~size_t{255}; }

SharePlan share_plan(int cap, int yfmt) {
    SharePlan p;
    const size_t C = static_cast<size_t>(cap);
    // the MoE scratch's own carve at a made-up base, for its offsets only (moe_prompt_scratch only adds)
    constexpr std::uintptr_t kBase = std::uintptr_t{1} << 40;
    const kern::MoePromptScratch ms = kern::moe_prompt_scratch(reinterpret_cast<void*>(kBase), cap, yfmt);
    auto rel = [&](const void* q) { return static_cast<size_t>(reinterpret_cast<std::uintptr_t>(q) - kBase); };
    const size_t mb = align256(kern::moe_prompt_scratch_bytes(cap, yfmt));
    const size_t o_xh = rel(ms.xh), o_plan = rel(ms.logits), o_tail = rel(ms.spair);
    // the carve this plan expects: xb, xh | logits, idx, w, cnt, cursor, nq, qt, qdone | spair, h, y, hs, xq
    bool order = rel(ms.xb) == 0 && 0 < o_xh && o_xh < o_plan && o_plan < o_tail && o_tail < mb;
    for (const void* q : {static_cast<const void*>(ms.idx), static_cast<const void*>(ms.w), static_cast<const void*>(ms.cnt),
                          static_cast<const void*>(ms.cursor), static_cast<const void*>(ms.nq),
                          static_cast<const void*>(ms.qt), static_cast<const void*>(ms.qdone)})
        order = order && rel(q) >= o_plan && rel(q) < o_tail;
    for (const void* q : {static_cast<const void*>(ms.h), static_cast<const void*>(ms.y), static_cast<const void*>(ms.hs),
                          static_cast<const void*>(ms.xq)})
        order = order && rel(q) >= o_tail && rel(q) < mb;
    if (!order) {
        p.error = "the MoE prompt scratch is carved in another order than share_plan expects (src/kern/moe moe.h)";
        return p;
    }
    const size_t b_proj = align256(C * kGdnProj * 4), b_x = align256(C * kH * 4), b_emb = align256(C * kH * 2);
    const size_t b_qn = align256(qsa::scratch_qn(cap) * 4), b_iq = align256(qsa::scratch_iq(cap) * 4);
    const size_t b_sel = align256(C * qsa::kBudget * 4), b_v = align256(C * kH * 4), b_q = b_qn + b_iq + b_sel;
#if FP4_FLASH_NEXT
    p.hcw_bytes = align256(hc::chunk_workspace_bytes(cap));
#endif
    const size_t b_o = FP4_SM80 ? align256(C * gdn::kValue * 4) : 0;
    p.separate = b_proj + b_x + b_emb + b_qn + b_iq + b_sel + b_v + mb + p.hcw_bytes + b_o;
    // cproj over the MoE tail (spair .. xq: the routed h and y, hs, xq); cX and emb_x at its start (dead before the
    // products write it); cple_V over xb, xh (dead between layer 0's MoE and layer 1's attention read); qn, iq, sel
    // behind cproj in the tail if it has room (y as f32), else ending where xh ends and reaching back before xb
    if (mb - o_tail >= b_proj + b_q) {
        p.moe = 0;
        p.qn = o_tail + b_proj;
    } else {
        p.moe = b_q > o_plan ? b_q - o_plan : 0;
        p.qn = p.moe + o_plan - b_q;
    }
    p.iq = p.qn + b_qn, p.sel = p.iq + b_iq;
    p.proj = p.moe + o_tail;
    p.hcw = p.proj;
    p.x = p.proj + p.hcw_bytes, p.emb = p.x + b_x;   // the read that uses the workspace writes cX and reads emb_x
    p.ple_v = p.moe;
    p.gdn_o = p.proj + b_proj;   // Flash-Next: where the hc workspace reaches past cproj
    p.bytes = std::max({p.moe + mb, p.proj + b_proj, p.emb + b_emb, p.sel + b_sel, p.ple_v + b_v, p.gdn_o + b_o});
    // the check: no two pieces that live in one phase share a byte
    struct Piece {
        const char* name;
        size_t off, bytes;
        unsigned ph;
    };
    const Piece pc[] = {
        {"MoE xb", p.moe, o_xh, kPhMlp | kPhMlpRead},
        {"MoE xh", p.moe + o_xh, o_plan - o_xh, kPhRead | kPhProd | kPhMlp | kPhMlpRead},
        {"MoE plan words", p.moe + o_plan, o_tail - o_plan, kPhAll},
        {"MoE tail", p.moe + o_tail, mb - o_tail, kPhMlp},
        {"cproj", p.proj, b_proj, kPhProd | kPhCore | kPhPle | kPhScan},
        {"GDN o", p.gdn_o, b_o, kPhScan},
        {"cX", p.x, b_x, kPhRead},
        {"emb_x", p.emb, b_emb, kPhRead},
        {"qn", p.qn, b_qn, kPhCore},
        {"iq", p.iq, b_iq, kPhCore},
        {"sel", p.sel, b_sel, kPhCore},
        {"cple_V", p.ple_v, b_v, kPhPle},
        {"hc workspace", p.hcw, p.hcw_bytes, kPhRead | kPhMlpRead},
    };
    for (size_t i = 0; i < std::size(pc); ++i) {
        if (pc[i].off % 256 || pc[i].off + pc[i].bytes > p.bytes) {
            p.error = std::format("{} lies outside the region or unaligned", pc[i].name);
            return p;
        }
        for (size_t j = i + 1; j < std::size(pc); ++j)
            if (pc[i].bytes && pc[j].bytes && (pc[i].ph & pc[j].ph) && pc[i].off < pc[j].off + pc[j].bytes && pc[j].off < pc[i].off + pc[i].bytes) {
                p.error = std::format("{} and {} overlap in a phase where both live", pc[i].name, pc[j].name);
                return p;
            }
    }
    return p;
}

}  // namespace

// The engine's own buffers, in the arena after the weights (dry: only the total).
Result<void> Core::Impl::layout(bool dry, size_t* total) {
    size_t sum = 0;
    Result<void> err{};
    if (dry) dry_parts = {};
    auto take = [&](size_t bytes, std::string_view tag) -> void* {
        bytes = (bytes + 255) & ~size_t{255};
        if (dry) {
            sum += bytes;
            // --plan's parts of the block (MemoryReport::engine_parts), by the tag's first word
            const int part = tag == "KV pool: key16 copy" ? kPartKey16
                             : tag.starts_with("KV pool") ? kPartKv
                             : tag.starts_with("prompt:") ? kPartPrompt
                             : tag.starts_with("slots:")  ? kPartSlots
                             : tag.starts_with("drafter:") ? kPartDrafter
                             : tag.starts_with("engine:") ? kPartRows
                                                          : kPartOther;
            dry_parts[part] += static_cast<double>(bytes);
            return nullptr;
        }
        auto s = arena->device(bytes, 256, tag);
        if (!s) {
            if (err) err = std::unexpected(s.error());
            return nullptr;
        }
        return s->ptr;
    };
    auto f = [&](size_t n, std::string_view tag) { return static_cast<float*>(take(n * 4, tag)); };
    const int S = opt.slots;
    const size_t N = static_cast<size_t>(rows_max);
    R = f(N * kW, "engine: row buffers");
    X = f(N * kH, "engine: row buffers");
    Y = f(N * kH, "engine: row buffers");
    Wv = f(N * 4, "engine: row buffers");
    proj = f(N * kGdnProj, "engine: row buffers");
    qs = f(N * 2048, "engine: row buffers");
    stage = f(2 * kGdnLayers * N * gdn::kRowFloats, "engine: GDN staging");   // two buffers per layer (lazy commit)
    r = f(N * gdn::kValue, "engine: row buffers");
    q = f(N * qsa::kQg, "engine: row buffers");
    k = f(N * qsa::kKv, "engine: row buffers");
    v = f(N * qsa::kKv, "engine: row buffers");
    ik = f(N * qsa::kIk, "engine: row buffers");
    qn = f(qsa::scratch_qn(rows_max), "engine: row buffers");
    iq = f(qsa::scratch_iq(rows_max), "engine: row buffers");
    scores = f(N * static_cast<size_t>(ld_scores), "engine: row buffers");
    sel = static_cast<int32_t*>(take(N * qsa::kBudget * 4, "engine: row buffers"));
    hist = static_cast<uint32_t*>(take(qsa::scratch_hist(rows_max) * 4, "engine: row buffers"));
    part_o = f(qsa::scratch_part_o(rows_max), "engine: row buffers");
    part_ml = f(qsa::scratch_part_ml(rows_max), "engine: row buffers");
    rwin = f(qsa::kPoolLayers * qsa::scratch_rwin(rows_max), "engine: row buffers");
    u = f(N * qsa::kOut, "engine: row buffers");
    moe_base = take(kern::moe_scratch_bytes(), "engine: scratch");
#if FP4_FLASH_NEXT
    if (dry || xplan.in_ram > 0) xwhere = static_cast<uint64_t*>(take(sizeof(uint64_t) * static_cast<size_t>(x_layers) * kern::kMoeExperts, "engine: scratch"));
    if (cpu_threads) mail_state = static_cast<kern::MoeMailState*>(take(sizeof(kern::MoeMailState), "engine: scratch"));
#endif
    ple_e = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    X16 = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    if (w4) X16h = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    Z16 = static_cast<uint16_t*>(take(N * std::max(gdn::kValue, qsa::kOut) * 2, "engine: row buffers"));
    if (a8) {
        Q8 = static_cast<int8_t*>(take(N * std::max(gdn::kValue, qsa::kOut), "engine: row buffers"));
        // row form: [N] and, for the shared expert's hs, [N] more; groups: [N][4096 / 32]
        QS = f(a8g ? N * std::max(gdn::kValue, qsa::kOut) / 32 : 2 * N, "engine: row buffers");
    }
    ple_K = f(N * kW, "engine: row buffers");
    ple_V = f(N * kH, "engine: row buffers");
    ple_work = take(ple::workspace_bytes(), "engine: scratch");
    hc_work = take(hc::workspace_bytes(), "engine: scratch");
    head_scratch = take(std::max(kern::head_scratch_bytes(), stage2g & kStageHead ? kern::head2_scratch_bytes() : size_t{0}),
                        "engine: scratch");
    if (stage2g & kStageHead) head2_table = static_cast<float2*>(take(kern::head2_table_bytes(), "engine: head table"));
    if ((stage2g & kStageHead) && head_approx > 0) head_screen = take(kern::draft_screen_bytes(0), "engine: head screen (approx)");
    // wide copy rounds: the approximate head's screen of all rows at once reads f16 rows from here (head2_screen_rows)
    if (wide && (stage2g & kStageHead) && head_approx > 0)
        head_x16w = static_cast<uint16_t*>(take(N * kH * 2, "engine: row buffers"));
    logits = f(N * kVocab, "engine: logits");
    ctl_gpu = static_cast<Control*>(take(sizeof(Control), "engine: control copy"));
    fctl_gpu = static_cast<FlushControl*>(take(sizeof(FlushControl), "engine: control copy"));
    force_dev = nullptr;
    if (opt.test_hooks)
        if (const char* e = std::getenv("NIBBLER_CUT_TAP"); e && *e) {
            cut_tap = std::clamp(std::atoi(e), 0, kLayers - 1);
            cut_taps = f(N * kH, "test: cut taps");
        }
    if (drafter) {
        const size_t tap_floats = FP4_FLASH_NEXT && !std::getenv("NIBBLER_DRAFT16") ? kTapLd / 2 : kTapLd;   // f16 rows need half
        dtaps = f(N * tap_floats, "drafter: taps");
        draft_scratch = take(kern::draft_scratch_bytes(kDraftTier[draft_tiers - 1]), "drafter: scratch");
        draft_screen = take(kern::draft_screen_bytes(draft_vocab_env()), "drafter: head screen");
        rings.kv = static_cast<uint16_t*>(take(static_cast<size_t>(S) * kern::kDraftRingKvBytes, "slots: drafter rings"));
        rings.tag = static_cast<int*>(take(static_cast<size_t>(S) * kern::kDraftRingTagBytes, "slots: drafter rings"));
        rings.count = S;
        ring_end = static_cast<int32_t*>(take(static_cast<size_t>(S) * 4, "drafter: ring ends"));
        dslot = static_cast<int32_t*>(take(kWS * 16, "drafter: block slots"));
        qtab = static_cast<kern::DraftQ*>(take(static_cast<size_t>(S) * sizeof(kern::DraftQ), "drafter: sampled drafts"));
        if (chunk_cap) taps_ring = f(static_cast<size_t>(kRingTapRows) * tap_floats, "drafter: prompt taps");
    }
#if FP4_FLASH_NEXT
    if (mtp) {
        const size_t D = static_cast<size_t>(draft_cap());
        mt = static_cast<MtpTables*>(take(sizeof(MtpTables), "drafter: MTP"));
        mR = f(N * kW, "drafter: MTP"), mE = f(N * kH, "drafter: MTP");
        mxh = static_cast<uint16_t*>(take(4 * N * kH * 2, "drafter: MTP")), mxe = static_cast<uint16_t*>(take(N * kH * 2, "drafter: MTP"));
        mRb = f(D * kW, "drafter: MTP"), mXb = f(D * kH, "drafter: MTP"), mYb = f(D * kH, "drafter: MTP"), mWb = f(D * 4, "drafter: MTP");
        mlogits = f(D * kVocab, "drafter: MTP");
        mhead = static_cast<HeadHost*>(take(sizeof(HeadHost), "drafter: MTP"));
        if (head4) mhead4 = take(kern::nvfp4_bytes(kVocab, kH), "drafter: MTP");
        mtail = f(static_cast<size_t>(S) * qsa::kTailFloats, "drafter: MTP");
        ms2 = f(2 * kern::kMoeExperts, "drafter: MTP");
        mtp_sh = static_cast<uint16_t*>(take(4ull * kern::kMoeInner * kH, "drafter: MTP"));
        ring_end = static_cast<int32_t*>(take(static_cast<size_t>(S) * 4, "drafter: MTP"));   // the accept's: the token after the kept rows
        dslot = static_cast<int32_t*>(take(kWS * 16, "drafter: MTP"));
    }
    if (stage_blocks > 0 && chunk_cap >= kStageRows && (dry || xplan.in_ram > 0)) {
        stage_x = static_cast<uint8_t*>(take(static_cast<size_t>(stage_blocks) * kExpertBytes, "prompt: experts copied ahead"));
        xstage = static_cast<uint64_t*>(take(sizeof(uint64_t) * kLayers * kern::kMoeExperts, "engine: scratch"));
    }
#endif
    if (chunk_cap) {   // prompt chunks (A16)
        const size_t C = static_cast<size_t>(chunk_cap);
        // shared prompt scratch (share_plan): cX, cproj, cqn, ciq, csel, cple_V, emb_x and the MoE scratch in one
        // region below; apart (as before 2026-12-16) with NIBBLER_SCRATCH_SHARE=0, NIBBLER_W4_HESS or no valid plan
        const SharePlan sp = scratch_share ? share_plan(chunk_cap, moe_yfmt) : SharePlan{};
        const bool share = scratch_share && sp.error.empty();
        if (scratch_share && !share) share_note = "no valid plan: " + sp.error;
        share_bytes = share ? sp.bytes : 0, share_saved = share ? sp.separate - sp.bytes : 0;
        cR = f(cr16_only ? C * kW / 2 : C * kW, "prompt: streams");   // cr16_only: BF16 streams only
        cR16 = reinterpret_cast<uint16_t*>(cR);
        if (!share) cX = f(C * kH, "prompt: rows");
        cY = f(C * kH, "prompt: rows");
        cWv = f(C * 4, "prompt: rows");
        if (!share && FP4_SM80) cgdn_o = f(C * gdn::kValue, "prompt: products");
        if (!share) cproj = f(C * kGdnProj, "prompt: products");   // GDN [a|b|qkv|z]; QSA q|k|v|ik; PLE K
        // bf16 rows of the products' inputs: hc's mixed rows, and GDN r / QSA u straight from gdn::chunk and
        // qsa::prompt (Layer::out16: rounded once in their epilogues, no f32 rows, no prod_round_rows pass)
        cx16 = static_cast<uint16_t*>(take(C * gdn::kValue * 2, "prompt: products"));
        if (dfa) dq16 = static_cast<uint16_t*>(take(C * std::max(gdn::kValue, qsa::kOut) * 2, "gate emulation"));
        if (a8) {
            cq8 = static_cast<int8_t*>(take(C * std::max(gdn::kValue, qsa::kOut), "prompt: products"));
            cqs = f(a8g ? C * std::max(gdn::kValue, qsa::kOut) / 32 : 2 * C, "prompt: products");
        }
        cgate = static_cast<unsigned*>(take(kGdnLayers * 64 * 4, "prompt: control copy"));
        if (!share) {
            cqn = f(qsa::scratch_qn(chunk_cap), "prompt: attention");
            ciq = f(qsa::scratch_iq(chunk_cap), "prompt: attention");
            csel = static_cast<int32_t*>(take(C * qsa::kBudget * 4, "prompt: attention"));
        }
        crwin = f(qsa::kPoolLayers * qsa::scratch_rwin(chunk_cap), "prompt: attention");
        cscores = f(static_cast<size_t>(ctile) * ld_scores, "prompt: attention");
        chist = static_cast<uint32_t*>(take(qsa::scratch_hist(ctile) * 4, "prompt: attention"));
        if (qsa::bound_form() == 3) ckg16 = static_cast<uint8_t*>(take(qsa::scratch_kg16(ld_scores), "prompt: attention"));
        cple_e = static_cast<uint16_t*>(take(C * kH * 2, "prompt: PLE"));
        if (!share) cple_V = f(C * kH, "prompt: PLE");
        if (ple_ring) {   // one sub-chunk for chunks up to 1,024 rows (a smaller cap needs only cap + 9 rows)
            cple_ring_rows = std::max(ring_rows, std::min(kPleRingRows, chunk_cap + 9));
            cple_ring = f(static_cast<size_t>(cple_ring_rows) * kW, "prompt: PLE");
        }
        if (!share) emb_x = static_cast<uint16_t*>(take(C * kH * 2, "prompt: image rows"));
        if (!share || !sp.hcw_bytes) hc_cwork = take(hc::chunk_workspace_bytes(chunk_cap), "prompt: scratch");
        if (share) {
            uint8_t* sb = static_cast<uint8_t*>(take(sp.bytes, "prompt: shared scratch"));
            auto at = [&](size_t o) -> void* { return sb ? sb + o : nullptr; };
            share_base = sb;
            moe_pbase = at(sp.moe);
            cproj = static_cast<float*>(at(sp.proj));
            cX = static_cast<float*>(at(sp.x));
            emb_x = static_cast<uint16_t*>(at(sp.emb));
            cqn = static_cast<float*>(at(sp.qn));
            ciq = static_cast<float*>(at(sp.iq));
            csel = static_cast<int32_t*>(at(sp.sel));
            cple_V = static_cast<float*>(at(sp.ple_v));
            if (FP4_SM80) cgdn_o = static_cast<float*>(at(sp.gdn_o));
            if (sp.hcw_bytes) hc_cwork = static_cast<decltype(hc_cwork)>(at(sp.hcw));
        } else {
            moe_pbase = take(kern::moe_prompt_scratch_bytes(chunk_cap, moe_yfmt), "prompt: MoE scratch");
        }
        cctl_gpu = static_cast<ChunkControl*>(take(sizeof(ChunkControl), "prompt: control copy"));
        if (opt.score) slogits = f(static_cast<size_t>(kScoreBlock) * kVocab, "score: logits");
        rctl_gpu = static_cast<RingControl*>(take(sizeof(RingControl), "prompt: control copy"));
        // 65.9 MB: a snapshot point near a read's end costs no piece of its own (README "Snapshot inside the chunk")
        if (opt.snapshots > 0)
            stage_snap = f(static_cast<size_t>(kGdnLayers) * gdn::kStateFloats + qsa::kTailFloats, "prompt: snapshot staging");
    }
    ring = f(static_cast<size_t>(S + leaf_cap) * ring_rows * kW, "slots: PLE rings");   // + the leaves' spare rings
    leaf_kv = static_cast<uint8_t*>(take(qsa::kLayers * qsa::kLeafKvBytes, "engine: draft tree cells"));
    tail = f(static_cast<size_t>(S) * qsa::kTailFloats, "slots: TAIL");
    gdn_state = f(static_cast<size_t>(S) * kGdnLayers * gdn::kStateFloats, "slots: GDN states");
    kv_pool = static_cast<uint8_t*>(take(static_cast<size_t>(kv_pages) * page_b, "KV pool"));
    if (key16) ikey16 = static_cast<uint8_t*>(take(static_cast<size_t>(kv_pages + 1) * qsa::kK16Page, "KV pool: key16 copy"));
    if (opt.test_hooks) {
        snap_gdn = f(static_cast<size_t>(S) * kGdnLayers * gdn::kStateFloats, "test: saved states");
        snap_tail = f(static_cast<size_t>(S) * qsa::kTailFloats, "test: saved states");
        if (drafter)
            snap_ring = static_cast<uint8_t*>(take(static_cast<size_t>(S) * (kern::kDraftRingKvBytes + kern::kDraftRingTagBytes),
                                                   "test: saved states"));
        hash_acc = static_cast<unsigned long long*>(take(64, "test: hashes"));
    }
    if (opt.debug) {
        taps.stream0 = f(kW, "debug taps");
        taps.R = f(kLayers * kW, "debug taps");
        taps.Y = f(kLayers * kH, "debug taps");
        taps.w_attn = f(kLayers * 4, "debug taps");
        taps.w_mlp = f(kLayers * 4, "debug taps");
        taps.idx = f(kLayers * kExpertsPerRow, "debug taps");
        taps.wts = f(kLayers * kExpertsPerRow, "debug taps");
        taps.h = f(kH, "debug taps");
    }
    if (dry) {
        *total = sum;
        return {};
    }
    if (!err) return err;
    moe_s = kern::moe_scratch(moe_base);
    if (a8_shared) {   // dense_a8: the K8 shared expert's int8 rows in Q8 / QS (free while the MoE block runs)
        moe_s.a8x = Q8, moe_s.a8xs = QS;
        moe_s.a8h = Q8 + N * kH, moe_s.a8hs = QS + N;
    }
    cple_K = cproj;   // PLE's K [rows][8192] fits the projection buffer (layer 0's PLE runs after its block)
    if (chunk_cap) {
        moe_ps = kern::moe_prompt_scratch(moe_pbase, chunk_cap, moe_yfmt);
        FP4_CUDA(cudaMemset(moe_ps.cnt, 0, kern::kMoeExperts * 4));   // the x16 form of moe_prompt starts from zero counters
        if (a8_shared) {
            const size_t C = static_cast<size_t>(chunk_cap);
            moe_ps.a8x = cq8, moe_ps.a8xs = cqs;
            moe_ps.a8h = cq8 + C * kH, moe_ps.a8hs = cqs + C;
        }
#if FP4_FLASH_NEXT
        // What carries nothing from one read to the next, and what windows never touch (share_plan, above). Not the MoE plan words in
        // the middle of the shared region: their counters stay zero between calls.
        const char* e = std::getenv("NIBBLER_LEND");
        if (xplan.in_ram > 0 && !wide && !opt.score && !opt.debug && !opt.test_hooks && e && *e == '1') {
            const size_t C = static_cast<size_t>(chunk_cap);
            lend_at.clear();
            if (share_bytes) {
                uint8_t *const from = static_cast<uint8_t*>(share_base), *const words = reinterpret_cast<uint8_t*>(moe_ps.logits), *const rest = reinterpret_cast<uint8_t*>(moe_ps.spair);
                lend_area(from, static_cast<size_t>(words - from));
                lend_area(rest, static_cast<size_t>(from + share_bytes - rest));
            }
            lend_area(stage_x, static_cast<size_t>(stage_blocks) * kExpertBytes);
            lend_area(cR, cr16_only ? C * kW * 2 : C * kW * 4);
            lend_area(cx16, C * gdn::kValue * 2);
        }
#endif
    }
    FP4_CUDA(cudaMemset(ple_work, 0, ple::workspace_bytes()));
    FP4_CUDA(cudaMemset(hc_work, 0, hc::workspace_bytes()));
    if (cgate) FP4_CUDA(cudaMemset(cgate, 0, kGdnLayers * 64 * 4));   // the row gate's words start at zero (prod.h RowGate)
#if FP4_SM80
    // cudaMemset and a pageable cudaMemcpy to a card of its own return before they are done, and the engine's streams are
    // non-blocking: they do not wait for the default stream. So every such start value is waited for here (and below).
    FP4_CUDA(cudaDeviceSynchronize());
#endif
    gdn_gate = opt.gdn_gate > 0;
    if (opt.gdn_gate < 0) {
        const char* e = std::getenv("NIBBLER_GDN_GATE");
        gdn_gate = !(e && std::string_view(e) == "0");
    }

    // mapped: control, page table, head results, accept results, token history, forced routing
    auto m1 = arena->mapped(sizeof(Control), "mapped: control");
    if (!m1) return std::unexpected(m1.error());
    ctl = static_cast<Control*>(m1->host), ctl_dev = static_cast<Control*>(m1->dev);
    std::memset(ctl, 0, sizeof(Control));
    auto m2 = arena->mapped(static_cast<size_t>(S) * ld_pages * 4, "mapped: page table");
    if (!m2) return std::unexpected(m2.error());
    pages_host = static_cast<int32_t*>(m2->host), pages_dev = static_cast<int32_t*>(m2->dev);
    std::memset(pages_host, 0, static_cast<size_t>(S) * ld_pages * 4);
    auto m3 = arena->mapped(sizeof(HeadHost), "mapped: head results");
    if (!m3) return std::unexpected(m3.error());
    head_host = static_cast<HeadHost*>(m3->host), head_dev = static_cast<HeadHost*>(m3->dev);
    auto m5 = arena->mapped(sizeof(AcceptOut) * kWS, "mapped: accept results");
    if (!m5) return std::unexpected(m5.error());
    acc_host = static_cast<AcceptOut*>(m5->host), acc_dev = static_cast<AcceptOut*>(m5->dev);
    std::memset(acc_host, 0, sizeof(AcceptOut) * kWS);
    auto m6 = arena->mapped(static_cast<size_t>(S) * opt.max_context * 4, "mapped: token history");
    if (!m6) return std::unexpected(m6.error());
    history_host = static_cast<int32_t*>(m6->host), history_dev = static_cast<int32_t*>(m6->dev);
    std::memset(history_host, 0, static_cast<size_t>(S) * opt.max_context * 4);
    auto m4 = arena->mapped(kLayers * kExpertsPerRow * 4, "mapped: forced routing");
    if (!m4) return std::unexpected(m4.error());
    force_host = static_cast<int32_t*>(m4->host), force_dev = static_cast<int32_t*>(m4->dev);
    for (int i = 0; i < kLayers * kExpertsPerRow; ++i) force_host[i] = -1;
    {   // the route copy (README "Model view"): 10 KB the top-k kernels of the full windows write beside their idx
        auto m9 = arena->mapped(static_cast<size_t>(kRows) * kLayers * kExpertsPerRow * sizeof(kern::MoeRoute), "mapped: routes");
        if (!m9) return std::unexpected(m9.error());
        route_host = static_cast<kern::MoeRoute*>(m9->host), route_dev = static_cast<kern::MoeRoute*>(m9->dev);
        std::memset(route_host, 0, static_cast<size_t>(kRows) * kLayers * kExpertsPerRow * sizeof(kern::MoeRoute));
    }
    if (const char* e = std::getenv("NIBBLER_TRIM_STATS"); e && *e) {
        auto m8 = arena->mapped(kLayers * kMaxWindow * kExpertsPerRow * 4, "mapped: expert stats");
        if (!m8) return std::unexpected(m8.error());
        xstat_host = static_cast<int32_t*>(m8->host), xstat_dev = static_cast<int32_t*>(m8->dev);
    }
    if (drafter || mtp) {
        constexpr size_t kA = kern::kDraftAlt;
        auto m7 = arena->mapped(kWS * (kDraftCount + kA) * 8, "mapped: drafts");
        if (!m7) return std::unexpected(m7.error());
        dout_ids_host = static_cast<int32_t*>(m7->host), dout_ids_dev = static_cast<int32_t*>(m7->dev);
        dout_q_host = reinterpret_cast<float*>(dout_ids_host + kWS * kDraftCount);
        dout_q_dev = reinterpret_cast<float*>(dout_ids_dev + kWS * kDraftCount);
        dout_alt_host = dout_ids_host + 2 * kWS * kDraftCount, dout_alt_dev = dout_ids_dev + 2 * kWS * kDraftCount;
        dout_altq_host = reinterpret_cast<float*>(dout_alt_host + kWS * kA);
        dout_altq_dev = reinterpret_cast<float*>(dout_alt_dev + kWS * kA);
        std::memset(dout_ids_host, 0, kWS * (kDraftCount + kA) * 8);
        FP4_CUDA(cudaMemset(ring_end, 0, static_cast<size_t>(S) * 4));
        FP4_CUDA(cudaMemset(dslot, 0, kWS * 16));
        if (qtab) FP4_CUDA(cudaMemset(qtab, 0, static_cast<size_t>(S) * sizeof(kern::DraftQ)));
#if FP4_SM80
        FP4_CUDA(cudaDeviceSynchronize());
#endif
        if (const char* e = std::getenv("NIBBLER_SPEC_Q"); e && std::string_view(e) == "head") spec_src = 1;
        if (const char* e = std::getenv("NIBBLER_SPEC_QT"); e && std::atof(e) > 0) spec_qtemp = static_cast<float>(std::atof(e));
    }
#if FP4_FLASH_NEXT
    if (mtp) {
        const size_t b = static_cast<size_t>(kMtpMaxDrafts) * kMtpMaxSlots * kExpertsPerRow * sizeof(kern::MoeRoute);
        auto mr = arena->mapped(b, "mapped: routes");
        if (!mr) return std::unexpected(mr.error());
        mroute_host = static_cast<kern::MoeRoute*>(mr->host), mroute_dev = static_cast<kern::MoeRoute*>(mr->dev);
        std::memset(mroute_host, 0xFF, b);
        FP4_CUDA(cudaMemset(mt, 0, sizeof(MtpTables)));
        FP4_CUDA(cudaDeviceSynchronize());
    }
#endif
    {   // snapshot pool (A17, snap_layout)
        snap_layout();
        snap_info.assign(static_cast<size_t>(opt.snapshots), SnapshotInfo{});
        if (opt.snapshots > 0) {
            auto ms = arena->mapped(snap_bytes * static_cast<size_t>(opt.snapshots), "mapped: snapshot pool");
            if (!ms) return std::unexpected(ms.error());
            snap_pool = static_cast<uint8_t*>(ms->host);
        }
    }
    if (host_gib > 0) {   // host tier (README "Host tier"): blocks of one KV page, a copy stream, events
        host_n = static_cast<int>(std::min(host_gib * kGiB / static_cast<double>(page_b), 2.0e9));
        if (host_n > 0) {
            auto mh = arena->mapped(static_cast<size_t>(host_n) * page_b, "mapped: host tier (conversation cache)");
            if (!mh) return std::unexpected(mh.error());
            host_pool = static_cast<uint8_t*>(mh->host);
            auto cs = gpu::Stream::create(0);   // the lowest priority: copies give way to the rounds' kernels
            if (!cs) return std::unexpected(cs.error());
            copy_stream = std::move(*cs);
            FP4_CUDA(cudaEventCreateWithFlags(&host_main, cudaEventDisableTiming));
        }
    }
    {
        auto mf = arena->mapped(sizeof(FlushControl), "mapped: control");
        if (!mf) return std::unexpected(mf.error());
        fctl = static_cast<FlushControl*>(mf->host), fctl_dev = static_cast<FlushControl*>(mf->dev);
        std::memset(fctl, 0, sizeof(FlushControl));
    }
    if (chunk_cap) {
        auto m8 = arena->mapped(sizeof(ChunkControl), "mapped: prompt control");
        if (!m8) return std::unexpected(m8.error());
        cctl = static_cast<ChunkControl*>(m8->host), cctl_dev = static_cast<ChunkControl*>(m8->dev);
        std::memset(cctl, 0, sizeof(ChunkControl));
        if (opt.score) {
            const size_t C = static_cast<size_t>(chunk_cap), K = kScoreTop;
            const size_t words = kScoreCtlWords + C + C * K + C * K + C * K + C + C + C * K + C + 2 * kLayers * C * kExpertsPerRow;
            auto ms = arena->mapped(words * 4, "mapped: score rows");
            if (!ms) return std::unexpected(ms.error());
            std::memset(ms->host, 0, words * 4);
            auto carve = [&](void* base) {
                ScoreIo o;
                int32_t* p = static_cast<int32_t*>(base);
                o.ctl = p, p += kScoreCtlWords;
                o.next = p, p += C;
                o.gather = p, p += C * K;
                o.top_id = p, p += C * K;
                o.top_lp = reinterpret_cast<float*>(p), p += C * K;
                o.rest = reinterpret_cast<float*>(p), p += C;
                o.next_lp = reinterpret_cast<float*>(p), p += C;
                o.g_lp = reinterpret_cast<float*>(p), p += C * K;
                o.g_rest = reinterpret_cast<float*>(p), p += C;
                o.force = p, p += kLayers * C * kExpertsPerRow;
                o.experts = p;
                return o;
            };
            sio = carve(ms->host), sio_dev = carve(ms->dev);
            std::memset(sio.force, 0xFF, kLayers * C * kExpertsPerRow * 4);   // free routing
        }
        auto m9 = arena->mapped(sizeof(RingControl), "mapped: prompt control");
        if (!m9) return std::unexpected(m9.error());
        rctl = static_cast<RingControl*>(m9->host), rctl_dev = static_cast<RingControl*>(m9->dev);
        std::memset(rctl, 0, sizeof(RingControl));
        if (draft_extra_env()) {   // the slots' prompt ids outside the hot set (src/kern/draft README)
            const size_t xb = static_cast<size_t>(S) * (kern::kDraftExtra + 1) * 4;
            auto mx = arena->mapped(xb, "mapped: drafter prompt ids");
            if (!mx) return std::unexpected(mx.error());
            extra_host = static_cast<int32_t*>(mx->host), extra_dev = static_cast<int32_t*>(mx->dev);
            std::memset(extra_host, 0, xb);
        }
    }
    return {};
}

// Weight pointers and the kernels' layer descriptors.
Result<void> Core::Impl::describe_layers() {
    if (!kv_base) return fail("the KV pool has no base yet (a bug)");   // the kernels would write at page id * page bytes
    const model::TextConfig& c = w->plan().config;
    if (c.layers != kLayers || c.hidden != kH || c.vocab != kVocab) return fail("unexpected config sizes");
    kind = c.layer_kind;
    auto ptr = [&](const std::string& name, uint64_t bytes = 0) -> Result<const void*> {
        const load::WeightRef* r = w->find(name);
        if (!r || !r->ptr) return fail("tensor {} not loaded", name);
        if (bytes && r->info->bytes != bytes) return fail("tensor {} has {} bytes, expected {}", name, r->info->bytes, bytes);
        return static_cast<const void*>(r->ptr);
    };
#define GET(var, name, bytes)                         \
    const void* var;                                  \
    {                                                 \
        auto p_ = ptr(name, bytes);                   \
        if (!p_) return std::unexpected(p_.error());  \
        var = *p_;                                    \
    }
    auto u16 = [](const void* p) { return static_cast<const uint16_t*>(p); };
    auto hcmod = [&](const std::string& base, bool inject, hc::Module* m) -> Result<void> {
        GET(norm, base + ".hc_norm.weight", kW * 2);
        GET(down, base + ".input_mix_weight_down.weight", 1ull * hc::kRank * kW * 2);
        GET(up, base + ".input_mix_weight_up.weight", 1ull * hc::kRank * kW * 2);
        m->norm = u16(norm), m->down = u16(down), m->up = u16(up), m->inject = nullptr;
        fam_bytes[0] += kW * 2 + 2.0 * hc::kRank * kW * 2;
        if (inject) {
            GET(inj, base + ".block_inject_weight.weight", 4ull * kW * 2);
            m->inject = u16(inj);
            fam_bytes[0] += 4.0 * kW * 2;
        }
        return {};
    };
    std::fill(std::begin(fam_bytes), std::end(fam_bytes), 0.0);
    for (int l = 0; l < kLayers; ++l) {
        FP4_TRY(hcmod(lname(l, "attn_hyper_connection"), true, &hc_attn[l]));
        FP4_TRY(hcmod(lname(l, "mlp_hyper_connection"), true, &hc_mlp[l]));
    }
    FP4_TRY(hcmod("model.language_model.hyper_connection_mixer", false, &hc_mixer));

    int ng = 0, nq = 0;
    gdn.clear(), qsa.clear();
    for (int l = 0; l < kLayers; ++l) {
        if (kind[l] == model::LayerKind::gdn) {
            gdn_index[l] = ng++;
            GdnLayer g;
            GET(pa, lname(l, "linear_attn.in_proj_a.weight"), 1ull * gdn::kHeads * kH * 2);
            GET(pb, lname(l, "linear_attn.in_proj_b.weight"), 1ull * gdn::kHeads * kH * 2);
            GET(pqkv, lname(l, "linear_attn.in_proj_qkv.weight"), 1ull * gdn::kQkv * kH * 2);
            GET(pz, lname(l, "linear_attn.in_proj_z.weight"), 1ull * gdn::kValue * kH * 2);
            GET(po, lname(l, "linear_attn.out_proj.weight"), 1ull * kH * gdn::kValue * 2);
            GET(pconv, lname(l, "linear_attn.conv1d.weight"), 1ull * gdn::kQkv * 4 * 2);
            GET(palog, lname(l, "linear_attn.A_log"), 2ull * gdn::kHeads);
            GET(pdt, lname(l, "linear_attn.dt_bias"), 2ull * gdn::kHeads);
            GET(pnorm, lname(l, "linear_attn.norm.weight"), 256);
            const auto* ba = static_cast<const uint8_t*>(pa);
            // [a; b; qkv; z] stored back to back: one canonical product of 12,352 rows (its own K-plan, A1)
            g.fused = static_cast<const uint8_t*>(pb) == ba + static_cast<size_t>(kOffB) * kH * 2 &&
                      static_cast<const uint8_t*>(pqkv) == ba + static_cast<size_t>(kOffM) * kH * 2 &&
                      static_cast<const uint8_t*>(pz) == ba + static_cast<size_t>(kOffZ) * kH * 2;
            g.in = bf16_matrix(pa, kGdnProj, kH);
            g.a = bf16_matrix(pa, gdn::kHeads, kH);
            g.b = bf16_matrix(pb, gdn::kHeads, kH);
            g.qkv = bf16_matrix(pqkv, gdn::kQkv, kH);
            g.z = bf16_matrix(pz, gdn::kValue, kH);
            g.out = bf16_matrix(po, kH, gdn::kValue);
            gdn::Layer& L = g.L;
            L.w = {u16(pconv), u16(palog), u16(pdt), u16(pnorm)};
            L.m = proj + kOffM, L.ld_m = kGdnProj;
            L.z = proj + kOffZ, L.ld_z = kGdnProj;
            L.b = proj + kOffB, L.ld_b = kGdnProj;
            L.a = proj + kOffA, L.ld_a = kGdnProj;
            L.state_base = gdn_state + static_cast<size_t>(gdn_index[l]) * gdn::kStateFloats;
            L.state_stride = kGdnLayers * gdn::kStateFloats;
            L.stage = stage + static_cast<size_t>(gdn_index[l]) * rows_max * gdn::kRowFloats;
            L.stage_b = L.stage + static_cast<size_t>(kGdnLayers) * rows_max * gdn::kRowFloats;
            L.qs = qs;
            L.out = r, L.ld_out = gdn::kValue;
            L.o_debug = nullptr;
            L.slots = ctl_gpu->gslot;
            L.max_slots = ws;
            if (chunk_cap) {   // the chunk form: one sequence, in place, no staging
                gdn::Layer& C = g.Lc;
                C = L;
                C.m = cproj + kOffM, C.z = cproj + kOffZ, C.b = cproj + kOffB, C.a = cproj + kOffA;
                C.stage = nullptr, C.qs = nullptr, C.out = nullptr;
                C.out16 = cx16, C.ld_out16 = gdn::kValue;
                C.o_rows = cgdn_o, C.ld_o = gdn::kValue;
                C.slots = cctl_gpu->gslot, C.max_slots = 1;
                C.snap = stage_snap ? stage_snap + static_cast<size_t>(gdn_index[l]) * gdn::kStateFloats : nullptr;
            }
            g.Lf = L;
            g.Lf.slots = fctl_gpu->gslot, g.Lf.max_slots = opt.slots;
            gdn.push_back(g);
            fam_bytes[1] += (double)kGdnProj * kH * 2 + (double)kH * gdn::kValue * 2 + gdn::kQkv * 8.0 + 4.0 * gdn::kHeads + 256 +
                            2.0 * gdn::kStateBytes;
        } else {
            qsa_index[l] = nq++;
            QsaLayer a;
            GET(pq, lname(l, "self_attn.q_proj.weight"), 1ull * qsa::kQg * kH * 2);
            GET(pk, lname(l, "self_attn.k_proj.weight"), 1ull * qsa::kKv * kH * 2);
            GET(pv, lname(l, "self_attn.v_proj.weight"), 1ull * qsa::kKv * kH * 2);
            GET(pik, lname(l, "self_attn.indexer.index_qk_proj.weight"), 1ull * qsa::kIk * kH * 2);
            GET(po, lname(l, "self_attn.o_proj.weight"), 1ull * kH * qsa::kOut * 2);
            GET(nq_, lname(l, "self_attn.q_norm.weight"), 512);
            GET(nk_, lname(l, "self_attn.k_norm.weight"), 512);
            GET(niq, lname(l, "self_attn.indexer.q_layernorm.weight"), 256);
            GET(nik, lname(l, "self_attn.indexer.k_layernorm.weight"), 256);
            a.q = bf16_matrix(pq, qsa::kQg, kH);
            a.k = bf16_matrix(pk, qsa::kKv, kH);
            a.v = bf16_matrix(pv, qsa::kKv, kH);
            a.ik = bf16_matrix(pik, qsa::kIk, kH);
            a.o = bf16_matrix(po, kH, qsa::kOut);
            qsa::Layer& L = a.L;
            L.layer = qsa_index[l];
            L.budget = qsa::kBudget;
            L.w = {u16(nq_), u16(nk_), u16(niq), u16(nik)};
            L.q = q, L.ld_q = qsa::kQg;
            L.k = k, L.ld_k = qsa::kKv;
            L.v = v, L.ld_v = qsa::kKv;
            L.ik = ik, L.ld_ik = qsa::kIk;
            L.pool = kv_base, L.pages = pages_dev, L.ld_pages = ld_pages;
            L.tail = tail;
            L.qn = qn, L.iq = iq, L.scores = scores, L.ld_scores = ld_scores, L.sel = sel, L.hist = hist;
            L.part_o = part_o, L.part_ml = part_ml;
            L.rwin = rwin + static_cast<size_t>(qsa_index[l]) * qsa::scratch_rwin(rows_max);
            L.out = u, L.ld_out = qsa::kOut;
            L.slots = ctl_gpu->qslot, L.max_slots = std::min(kQsaSlots, ws + leaf_cap);
            L.leaf_kv = leaf_kv + static_cast<size_t>(qsa_index[l]) * qsa::kLeafKvBytes;
            L.kv8 = kv8, L.kvq = kvq;
            L.ikey16 = ikey16, L.ikey16_leaf = kv_pages;   // nullptr unless Key16 (the chunk form below writes the copy too)
            if (chunk_cap) {   // the chunk form (qsa::prompt): its own scratch for chunk_cap rows
                qsa::Layer& C = a.Lc;
                C = L;
                C.q = cproj + kCq, C.ld_q = kGdnProj;
                C.k = cproj + kCk, C.ld_k = kGdnProj;
                C.v = cproj + kCv, C.ld_v = kGdnProj;
                C.ik = cproj + kCik, C.ld_ik = kGdnProj;
                C.qn = cqn, C.iq = ciq, C.scores = cscores, C.sel = csel, C.hist = chist, C.kg16 = ckg16;
                C.part_o = nullptr, C.part_ml = nullptr;
                C.rwin = crwin + static_cast<size_t>(qsa_index[l]) * qsa::scratch_rwin(chunk_cap);
                C.out = nullptr, C.out16 = cx16, C.ld_out16 = qsa::kOut;
                C.slots = cctl_gpu->qslot, C.max_slots = 1;
                C.leaf_kv = nullptr;
                // images: the rows' (t, h, w) from the chunk control when pos3_on (windows: none, pos + delta)
                C.pos3 = &cctl_gpu->pos3[0][0], C.pos3_on = &cctl_gpu->pos3_on;
            }
            qsa.push_back(a);
            fam_bytes[2] += ((double)qsa::kQg + 2 * qsa::kKv + qsa::kIk) * kH * 2 + (double)kH * qsa::kOut * 2 + 1536;
        }
        // MoE (codes and scales get their moe layout in relayout())
        GET(prouter, lname(l, "mlp.gate.weight"), 1ull * kern::kMoeExperts * kH * 2);
        GET(pgate, lname(l, "mlp.shared_expert_gate.weight"), 1ull * kH * 2);
        GET(psg, lname(l, "mlp.shared_expert.gate_proj.weight"), 1ull * kern::kMoeInner * kH * 2);
        GET(psu, lname(l, "mlp.shared_expert.up_proj.weight"), 1ull * kern::kMoeInner * kH * 2);
        GET(psd, lname(l, "mlp.shared_expert.down_proj.weight"), 1ull * kH * kern::kMoeInner * 2);
        if (static_cast<const uint8_t*>(psu) != static_cast<const uint8_t*>(psg) + 1ull * kern::kMoeInner * kH * 2)
            return fail("layer {}: shared expert gate_proj and up_proj are not stored back to back", l);
        const load::ExpertLayer ex = w->experts(l);
        kern::MoeLayer& M = moe[l];
        M.router = prouter, M.gate_vec = pgate, M.sh_gu = psg, M.sh_down = psd;
#if FP4_FLASH_NEXT
        if (xwhere) M.where = xwhere + static_cast<size_t>(l) * kern::kMoeExperts;
        else M.fixed = static_cast<const uint8_t*>(w->plan().regions[w->plan().expert_card].ptr) + static_cast<size_t>(l) * kern::kMoeExperts * kExpertBytes;
#else
        M.gu_codes = ex.codes, M.gu_scales = ex.scales;
        M.dn_codes = ex.codes + kern::kMoeGuCodeBytes * kern::kMoeExperts;
        M.dn_scales = ex.scales + kern::kMoeGuScaleBytes * kern::kMoeExperts;
#endif
        M.gu_scale2 = ex.scale2;                                  // rewritten as [gu 256 | dn 256 | up 256]
        M.dn_scale2 = ex.scale2 + kern::kMoeExperts;
        M.force = nullptr;
        // k4x2's units (prompt_k4x2): the input_scale of gate/up and of down, one value per layer (S04 3.4; checked)
        if (ex.input_scale_host.size() >= 3ull * kern::kMoeExperts) {
            M.sx = ex.input_scale_host[0], M.sh = ex.input_scale_host[2];
            for (int e = 0; e < kern::kMoeExperts && k4x2; ++e)
                if (ex.input_scale_host[3 * e] != M.sx || ex.input_scale_host[3 * e + 1] != M.sx ||
                    ex.input_scale_host[3 * e + 2] != M.sh)
                    return fail("prompt_k4x2: layer {} expert {}: input_scale not one value per layer", l, e);
        }
        if (k4x2 && !(M.sx > 0.f && M.sh > 0.f)) return fail("prompt_k4x2: layer {}: no expert input_scale", l);
        fam_bytes[3] += (1.0 * kern::kMoeExperts + 1 + 3 * kern::kMoeInner) * kH * 2 + 1.0 * kExpertsPerRow * kExpertBytes;
    }
    // PLE (layer c.ple_layer)
    {
        const int l = c.ple_layer;
        GET(pk, lname(l, "ple.key_proj.weight"), 1ull * kW * kH * 2);
        GET(pv, lname(l, "ple.value_proj.weight"), 1ull * kH * kH * 2);
        GET(pnk, lname(l, "ple.norm_key.weight"), kW * 2);
        GET(pnq, lname(l, "ple.norm_query.weight"), kW * 2);
        GET(pnc, lname(l, "ple.norm_conv.weight"), kW * 2);
        GET(pconv, lname(l, "ple.conv1d.weight"), 1ull * kW * 4 * 2);
        ple_key = bf16_matrix(pk, kW, kH);
        ple_value = bf16_matrix(pv, kH, kH);
        ple::Consts cs{};
        auto host = [&](const std::string& name, void* dst, size_t bytes) -> Result<void> {
            const load::WeightRef* r = w->find(name);
            if (!r || !r->host || r->info->bytes != bytes) return fail("constant {} not available on the host", name);
            std::memcpy(dst, r->host, bytes);
            return {};
        };
        FP4_TRY(host(lname(l, "ple.ple_embedding.layer_multipliers"), cs.m, 24));
        FP4_TRY(host(lname(l, "ple.ple_embedding.ngram_heads_vocab_sizes"), cs.P, 128));
        FP4_TRY(host(lname(l, "ple.ple_embedding.ngram_heads_offsets"), cs.O, 128));
        // One f32 (RadixArk's files) or one bf16, the upper half of one (NVIDIA's)
        const std::string scale_name = lname(l, "ple.ple_embedding.ngram_embedding.weight_scale");
        if (const load::WeightRef* r = w->find(scale_name); r && r->info->dtype == model::DType::bf16) {
            uint16_t half = 0;
            FP4_TRY(host(scale_name, &half, 2));
            const uint32_t bits = static_cast<uint32_t>(half) << 16;
            std::memcpy(&cs.scale, &bits, 4);
        } else {
            FP4_TRY(host(scale_name, &cs.scale, 4));
        }
        const load::Region& tbl = w->plan().regions[w->plan().ngram_region];
        if (tbl.bytes != ple::kTableRows * ple::kRowBytes) return fail("n-gram table has {} bytes", tbl.bytes);
        ple_gather.table = static_cast<const uint8_t*>(tbl.ptr);
        ple_gather.c = cs;
        ple_gather.rows = ctl_gpu->prow;
        ple_gather.nrows = &ctl_gpu->nrows;
        ple_gather.e = ple_e;
        ple_gather.g = nullptr;
        ple::Mix& m = ple_mix;
        m.w = {u16(pnk), u16(pnq), u16(pnc), u16(pconv)};
        m.rows = ctl_gpu->prow;
        m.nrows = &ctl_gpu->nrows;
        m.R = R;
        m.y = Y;
        m.w_in = Wv;
        m.K = ple_K;
        m.V = ple_V;
        m.ring = ring;
        m.ring_rows = ring_rows;
        m.work = ple_work;
        fam_bytes[4] = (1.0 * kW + kH) * kH * 2 + 3.0 * kW * 2 + kW * 8.0 + 16 * ple::kRowBytes;
    }
#if FP4_FLASH_NEXT
    if (mtp) {
        const std::string b = "mtp.", l0 = b + "layers.0.";
        FP4_TRY(hcmod(l0 + "attn_hyper_connection", true, &mtp_attn));
        FP4_TRY(hcmod(l0 + "mlp_hyper_connection", true, &mtp_mlp));
        FP4_TRY(hcmod(b + "hyper_connection_mixer", false, &mtp_mixer));
        GET(fh, b + "fc_hidden.weight", 1ull * kH * kH * 2);
        GET(fe, b + "fc_embedding.weight", 1ull * kH * kH * 2);
        GET(wh, b + "pre_fc_norm_hidden.weight", kW * 2);
        GET(we, b + "pre_fc_norm_embedding.weight", kH * 2);
        mtp_fh = bf16_matrix(fh, kH, kH), mtp_fe = bf16_matrix(fe, kH, kH), mtp_wh = u16(wh), mtp_we = u16(we);
        GET(pq, l0 + "self_attn.q_proj.weight", 1ull * qsa::kQg * kH * 2);
        GET(pk, l0 + "self_attn.k_proj.weight", 1ull * qsa::kKv * kH * 2);
        GET(pv, l0 + "self_attn.v_proj.weight", 1ull * qsa::kKv * kH * 2);
        GET(pik, l0 + "self_attn.indexer.index_qk_proj.weight", 1ull * qsa::kIk * kH * 2);
        GET(po, l0 + "self_attn.o_proj.weight", 1ull * kH * qsa::kOut * 2);
        GET(nq_, l0 + "self_attn.q_norm.weight", 512);
        GET(nk_, l0 + "self_attn.k_norm.weight", 512);
        GET(niq, l0 + "self_attn.indexer.q_layernorm.weight", 256);
        GET(nik, l0 + "self_attn.indexer.k_layernorm.weight", 256);
        QsaLayer& a = mtp_q;
        a = qsa.front();   // the buffers of the model's first attention layer: its round is over when the block runs
        a.q = bf16_matrix(pq, qsa::kQg, kH), a.k = bf16_matrix(pk, qsa::kKv, kH), a.v = bf16_matrix(pv, qsa::kKv, kH);
        a.ik = bf16_matrix(pik, qsa::kIk, kH), a.o = bf16_matrix(po, kH, qsa::kOut);
        for (qsa::Layer* L : {&a.L, &a.Lc}) L->layer = qsa::kLayers, L->w = {u16(nq_), u16(nk_), u16(niq), u16(nik)}, L->leaf_kv = nullptr;
        a.L.rwin = rwin + static_cast<size_t>(qsa::kLayers) * qsa::scratch_rwin(rows_max);
        if (chunk_cap) a.Lc.rwin = crwin + static_cast<size_t>(qsa::kLayers) * qsa::scratch_rwin(chunk_cap);
        GET(prouter, l0 + "mlp.gate.weight", 1ull * kern::kMoeExperts * kH * 2);
        GET(pgate, l0 + "mlp.shared_expert_gate.weight", 1ull * kH * 2);
        GET(psg, l0 + "mlp.shared_expert.gate_proj.weight", 1ull * kern::kMoeInner * kH * 2);
        GET(psu, l0 + "mlp.shared_expert.up_proj.weight", 1ull * kern::kMoeInner * kH * 2);
        GET(psd, l0 + "mlp.shared_expert.down_proj.weight", 1ull * kH * kern::kMoeInner * 2);
        constexpr size_t half = 1ull * kern::kMoeInner * kH;
        FP4_CUDA(cudaMemcpyAsync(mtp_sh, psg, half * 2, cudaMemcpyDeviceToDevice, stream.get()));
        FP4_CUDA(cudaMemcpyAsync(mtp_sh + half, psu, half * 2, cudaMemcpyDeviceToDevice, stream.get()));
        FP4_CUDA(interleave_shared(mtp_sh, kv_pool, stream.get()));
        mtp_moe = moe[0];
        mtp_moe.router = prouter, mtp_moe.gate_vec = pgate, mtp_moe.sh_gu = mtp_sh, mtp_moe.sh_down = psd;
        if (xwhere) mtp_moe.where = xwhere + static_cast<size_t>(kLayers) * kern::kMoeExperts;
        else mtp_moe.fixed = static_cast<const uint8_t*>(w->plan().regions[w->plan().expert_card].ptr) + static_cast<size_t>(kLayers) * kern::kMoeExperts * kExpertBytes;
        mtp_moe.gu_scale2 = ms2, mtp_moe.dn_scale2 = ms2 + kern::kMoeExperts;
    }
#endif
    GET(phead, "lm_head.weight", 1ull * kVocab * kH * 2);
    lm_head = phead;
    fam_bytes[5] = (double)kVocab * kH * 2;
    fam_bytes[6] = drafter ? 2.0 * kern::kDraftHidden * (kern::kDraftTapWidth + 2.0 * kern::kDraftLayers * kern::kDraftKvHeads * kern::kDraftHeadDim) : 0;   // ring commit: fc, k, v
    GET(pemb, "model.language_model.embed_tokens.weight", 1ull * kVocab * kH * 2);
    embed = u16(pemb);
#undef GET
    if (drafter) {   // DFlash 2 as shipped (src/kern/draft README "What the engine calls" 1)
        kern::DraftWeights dw{};
        Result<void> err{};
        auto D = [&](const std::string& name) -> const uint16_t* {
            const load::WeightRef* r = w->find_drafter(name);
            if (!r || !r->ptr) {
                if (err) err = fail("drafter tensor {} not loaded", name);
                return nullptr;
            }
            return static_cast<const uint16_t*>(r->ptr);
        };
        dw.fc = D("fc.weight");
        dw.hidden_norm = D("hidden_norm.weight");
        for (int l = 0; l < kern::kDraftLayers; ++l) {
            const std::string p = std::format("layers.{}.", l);
            kern::DraftLayerWeights& y = dw.layer[l];
            y.input_norm = D(p + "input_layernorm.weight");
            y.attn_conv_base = D(p + "attention_conv.base_kernel");
            y.attn_conv_proj = D(p + "attention_conv.kernel_projection.weight");
            y.q_proj = D(p + "self_attn.q_proj.weight");
            y.k_proj = D(p + "self_attn.k_proj.weight");
            y.v_proj = D(p + "self_attn.v_proj.weight");
            y.q_norm = D(p + "self_attn.q_norm.weight");
            y.k_norm = D(p + "self_attn.k_norm.weight");
            y.o_proj = D(p + "self_attn.o_proj.weight");
            y.post_norm = D(p + "post_attention_layernorm.weight");
            y.mlp_conv_base = D(p + "mlp_conv.base_kernel");
            y.mlp_conv_proj = D(p + "mlp_conv.kernel_projection.weight");
            y.gate_proj = D(p + "mlp.gate_proj.weight");
            y.up_proj = D(p + "mlp.up_proj.weight");
            y.down_proj = D(p + "mlp.down_proj.weight");
        }
        dw.norm = D("norm.weight");
        dw.hidden_proj = D("candidate_selector.hidden_projection.weight");
        dw.pred_codebook = D("candidate_selector.predecessor_codebook");
        dw.succ_codebook = D("candidate_selector.successor_codebook");
        dw.embed = embed;
        dw.lm_head = static_cast<const uint16_t*>(lm_head);
        if (!err) return err;
        dmodel = kern::draft_model(dw);
        dmodel.scratch_slots = kDraftTier[draft_tiers - 1];
        // The fast drafter (screened head, NVFP4 matrices, tensor-core attention): drafts only, never output tokens,
        // so it is judged by acceptance (A7 gate passed). NIBBLER_DRAFT16=1 keeps the 16-bit drafter. Before any capture.
        if (!std::getenv("NIBBLER_DRAFT16")) {
            const std::vector<int> order = draft_vocab_order();
            FP4_CUDA(kern::draft_screen_build(dmodel, draft_screen, stream.get(), draft_vocab_env(), order.data(),
                                              static_cast<int>(order.size())));
            if (dmodel.hot && extra_host) {   // the prompt ids outside the hot set: the host needs the set
                std::vector<int> ids(static_cast<size_t>(dmodel.screen.M));
                FP4_CUDA(cudaMemcpy(ids.data(), dmodel.hot, ids.size() * 4, cudaMemcpyDeviceToHost));
                hot_host.assign(kVocab, 0);
                for (int id : ids) hot_host[static_cast<size_t>(id)] = 1;
                dmodel.extra = extra_dev;
                dmodel.extra_n = extra_dev + static_cast<size_t>(rings.count) * kern::kDraftExtra;
            }
            FP4_CUDA(kern::draft_compress(dmodel, draft_scratch, stream.get()));
        }
    }
    if (ng != kGdnLayers || nq != qsa::kLayers) return fail("layer plan: {} GDN and {} attention layers", ng, nq);
    return {};
}

// The routed experts and the shared expert into the forms src/kern/moe reads (one copy, in place). The KV pool is
// the scratch: nothing lives there before the first request.
Result<void> Core::Impl::relayout() {
    const auto t = Clock::now();
    const int E = kern::kMoeExperts;
    std::vector<float> s2(3ull * E);
    for (int l = 0; l < kLayers; ++l) {
        const load::ExpertLayer ex = w->experts(l);
#if !FP4_FLASH_NEXT   // Flash-Next: the loader has put every expert into its block already
        if (ex.code_stride != 1572864 || ex.scale_stride != 196608 || ex.down_codes != kern::kMoeGuCodeBytes ||
            ex.down_scales != kern::kMoeGuScaleBytes)
            return fail("layer {}: unexpected expert layout of the loader", l);
        FP4_CUDA(relayout_experts(const_cast<uint8_t*>(ex.codes), const_cast<uint8_t*>(ex.scales), E, kv_pool,
                                  stream.get()));
#endif
        // weight_scale_2 [e][gate, up, down] -> [gate 256 | down 256 | up 256]; gate == up is what moe assumes
        for (int e = 0; e < E; ++e) {
            const float g = ex.scale2_host[3 * e], up = ex.scale2_host[3 * e + 1], dn = ex.scale2_host[3 * e + 2];
            if (g != up) return fail("layer {} expert {}: gate and up weight_scale_2 differ ({} vs {})", l, e, g, up);
            s2[e] = g, s2[E + e] = dn, s2[2 * E + e] = up;
        }
        FP4_CUDA(cudaMemcpyAsync(const_cast<float*>(ex.scale2), s2.data(), s2.size() * 4, cudaMemcpyHostToDevice, stream.get()));
        FP4_CUDA(cudaStreamSynchronize(stream.get()));   // s2 is reused, the scratch too
        FP4_CUDA(interleave_shared(static_cast<uint16_t*>(const_cast<void*>(moe[l].sh_gu)), kv_pool, stream.get()));
    }
    FP4_TRY(stream.sync());
    relayout_s = seconds_since(t);
    return {};
}

namespace {

// Host E4M3 / E2M1 of the dense_w4 side file's RTN rows (the GDN in_proj_a / _b rows it does not hold): the same rule
// as draft.cu's quantiser (screen_scale without search, e2m1_code).
float e4m3_host(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(static_cast<float>(m), -9);
    return b & 0x80 ? -v : v;
}
int e4m3_rn_host(float x) {   // x >= 0: the nearest E4M3 byte (ties to the even byte), saturating at 448
    if (!(x > 0.f)) return 0;
    if (x >= 448.f) return 0x7E;
    int best = 0;
    float bd = INFINITY;
    for (int b = 0; b <= 0x7E; ++b) {
        const float d = std::fabs(e4m3_host(b) - x);
        if (d < bd || (d == bd && !(b & 1))) bd = d, best = b;
    }
    return best;
}
uint32_t e2m1_host(float x) {
    const float a = std::fabs(x);
    const uint32_t m = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f);
    return (x < 0.f && m ? 8u : 0u) | m;
}

#ifdef _WIN32
// SHA-256 of a file (Windows CNG), lower-case hex; empty on failure.
std::string sha256_file(const std::filesystem::path& p) {
    std::FILE* f = _wfopen(p.c_str(), L"rb");
    if (!f) return {};
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE h = nullptr;
    std::string hex;
    if (BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0)) &&
        BCRYPT_SUCCESS(BCryptCreateHash(alg, &h, nullptr, 0, nullptr, 0, 0))) {
        std::vector<uint8_t> buf(16u << 20);
        bool ok = true;
        for (size_t n; ok && (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;)
            ok = BCRYPT_SUCCESS(BCryptHashData(h, buf.data(), static_cast<ULONG>(n), 0));
        uint8_t d[32];
        if (ok && BCRYPT_SUCCESS(BCryptFinishHash(h, d, 32, 0)))
            for (uint8_t b : d) hex += std::format("{:02x}", b);
    }
    if (h) BCryptDestroyHash(h);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    std::fclose(f);
    return hex;
}
#else
// SHA-256 of a file (our own, on the Arm SHA2 instructions: sha256_linux.h), lower-case hex; empty on failure.
std::string sha256_file(const std::filesystem::path& p) { return sha256_file_hex(p); }
#endif

}  // namespace

// dense_w4 side file (coordinator, 2026-12-09; defaults since branch pr-w4def): a safetensors file with calibrated
// NVFP4 values of the dense matrices (GPTQ; names of the BF16 tensors they replace: <name>.weight U8 [N][K/2] (low
// nibble = even column), .weight_scale E4M3 [N][K/16], .weight_scale_2 F32), CoreOptions::w4_file (by default our
// own file, every dense_w4 matrix: <models>\w4\ or this machine's folder), NIBBLER_W4_FILE=<path> another one.
// Checked by SHA-256 (NIBBLER_W4_SHA256, default any of kW4Known). A missing or unreadable file or a wrong checksum
// turns dense_w4 OFF (K8 as without it, a WARNING line in the start log): never RTN for the serving set. NIBBLER_W4_FILE=rtn: every matrix by RTN at load (test
// form). In a checked file a matrix it lacks is made by RTN (the HDCharles file has no index q/k, GDN _a / _b).
// NIBBLER_W4_SKIP=<type>[@a[-b]],... (2026-12-09, which matrix types cost dense_w4's quality): those matrices stay K8
// under dense_w4; unset: kW4DefaultSkip (the gate's choice); `none`: nothing. Types gdn_in (the fused in_proj),
// gdn_out, attn_q, attn_k, attn_o, shared (gate+up and down); and attn_v, attn_ik (the index q/k projection), attn_o
// of layers 11, 15, 19: those stay BF16 (branch pr-w4dec); a..b model layers (0..39), every layer of the type without
// them. Calls with an unknown type are refused by w4_open.
static bool w4_skip_parse(std::string_view s, std::string_view type, int layer, std::string* bad) {
    static constexpr std::string_view kTypes[] = {"gdn_in", "gdn_out", "attn_q", "attn_k", "attn_o",
                                                  "attn_v", "attn_ik", "shared"};
    bool hit = false;
    for (size_t a0 = 0; a0 < s.size();) {
        size_t a1 = s.find(',', a0);
        if (a1 == std::string_view::npos) a1 = s.size();
        std::string_view tok = s.substr(a0, a1 - a0);
        a0 = a1 + 1;
        if (tok.empty()) continue;
        int lo = 0, hi = 1 << 20;
        if (const size_t at = tok.find('@'); at != std::string_view::npos) {
            const std::string r(tok.substr(at + 1));
            lo = hi = std::atoi(r.c_str());
            if (const size_t d = r.find('-'); d != std::string::npos) hi = std::atoi(r.c_str() + d + 1);
            tok = tok.substr(0, at);
        }
        if (bad && std::find(std::begin(kTypes), std::end(kTypes), tok) == std::end(kTypes)) *bad = std::string(tok);
        if (tok == type && layer >= lo && layer <= hi) hit = true;
    }
    return hit;
}

bool Core::Impl::w4_skip(std::string_view type, int layer) const {
    return w4 && !w4_skip_list.empty() && w4_skip_parse(w4_skip_list, type, layer, nullptr);
}

std::string Core::Impl::w4_skip_note() const {
    if (!w4 || w4_skip_list.empty()) return {};
    return std::format("; {}{}: {} matrices stay K8 (BF16 ones stay BF16)", w4_skip_env ? "NIBBLER_W4_SKIP=" : "skip ",
                       w4_skip_list, w4_kept) + (w4_skip_env ? "" : " (default)");
}

// At open, before the layout (so a refused file leaves the int29 form exactly, X16h included): the skip list, then
// the side file. dense_w4 runs only with a checked file (or NIBBLER_W4_FILE=rtn): otherwise it is switched off here.
Result<void> Core::Impl::w4_open() {
    if (!w4) return {};
    const char* sk = std::getenv("NIBBLER_W4_SKIP");
    w4_skip_env = sk != nullptr;
    w4_skip_list = !sk ? kW4DefaultSkip : std::string_view(sk) == "none" ? "" : sk;
    if (!w4_skip_list.empty()) {
        std::string bad;
        w4_skip_parse(w4_skip_list, "", -1, &bad);
        if (!bad.empty()) return fail("NIBBLER_W4_SKIP: {} (none, or gdn_in, gdn_out, attn_q, attn_k, attn_o, attn_v, attn_ik, shared, each [@a[-b]])", bad);
    }
    const char* e = std::getenv("NIBBLER_W4_FILE");
    if (e && std::string_view(e) == "rtn") {
        w4_note = "dense_w4: NIBBLER_W4_FILE=rtn: every matrix by RTN at load (a test form, not the gated values)\n";
        std::fputs(w4_note.c_str(), stderr);
        return {};
    }
    const std::filesystem::path p(e && *e ? std::string(e) : opt.w4_file);
    const char* es = std::getenv("NIBBLER_W4_SHA256");
    auto off = [&](const std::string& why) -> Result<void> {
        w4 = false;
        stage2g &= ~kStageDenseW4;
        w4_index.reset();
        if (w4_fp) std::fclose(w4_fp), w4_fp = nullptr;
        w4_note = std::format("WARNING: dense_w4 is OFF: {}. The dense matrices stay K8 / BF16 as without dense_w4 "
                              "(no RTN fallback; the server works, slower). --w4-file, NIBBLER_W4_FILE / "
                              "NIBBLER_W4_SHA256 choose the file; an installed server has it in <models>\\w4\\.\n", why);
        std::fputs(w4_note.c_str(), stderr);
        return {};
    };
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return off(std::format("side file {} not found", p.string()));
    if (plan_only) return {};   // Core::plan: the sizes do not depend on the hash, and hashing takes seconds
    const auto t = Clock::now();
    const std::string got = sha256_file(p);
    std::string what, want;
    if (es && *es) {
        want = es;
        if (got == want) what = "NIBBLER_W4_SHA256";
    } else {
        for (const W4Known& known : kW4Known) {
            want += (want.empty() ? "" : " or ") + std::string(known.sha, 8) + "...";
            if (got == known.sha) what = known.what;
        }
    }
    if (what.empty())
        return off(std::format("side file {}: sha256 {} is not {}", p.string(), got.empty() ? "(unreadable)" : got, want));
    auto idx = model::TensorIndex::open(p.parent_path());
    if (!idx) return off(std::format("side file {}: {}", p.string(), idx.error().message));
    w4_index = std::make_unique<model::TensorIndex>(std::move(*idx));
#ifdef _MSC_VER
    w4_fp = _wfopen(p.c_str(), L"rb");
#else
    w4_fp = std::fopen(p.c_str(), "rb");
#endif
    if (!w4_fp) return off(std::format("side file {} cannot be opened", p.string()));
    w4_note = std::format("dense_w4: side file {} ({}, sha256 checked in {:.2f} s)\n", p.string(), what, seconds_since(t));
    return {};
}

// The matrix's rows from the side file: parts in row order, each a file tensor (all of one matrix sharing one
// weight_scale_2) or RTN rows (empty name: quantised here from the BF16 rows with the file's scale2; false if one of
// their blocks would saturate). Natural layout -> K3 fragment order (prod_nvfp4_layout) -> over the BF16 bytes.
// false (with a line in w4_note): something does not fit, the caller makes the matrix by RTN.
Result<bool> Core::Impl::w4_side(const kern::ProdMatrix& m, const std::vector<W4Part>& parts, kern::ProdMatrix* out,
                                  bool gu8) {
    const int M = m.M, K = m.K;
    auto no = [&](const std::string& why) -> Result<bool> {
        w4_note += std::format("dense_w4: {}x{} ({}): {}: RTN\n", M, K, parts.empty() ? "" : parts.back().name, why);
        return false;
    };
    auto rd = [&](const model::TensorInfo* ti, void* dst) {
#ifdef _MSC_VER
        return _fseeki64(w4_fp, static_cast<long long>(ti->offset), SEEK_SET) == 0 &&
               std::fread(dst, 1, ti->bytes, w4_fp) == ti->bytes;
#else
        return fseeko(w4_fp, static_cast<off_t>(ti->offset), SEEK_SET) == 0 &&
               std::fread(dst, 1, ti->bytes, w4_fp) == ti->bytes;
#endif
    };
    FP4_TRY(stream.sync());   // earlier conversions run on the stream; the copies below are plain cudaMemcpy
    float s2 = 0.f;
    for (const W4Part& p : parts) {
        if (p.name.empty()) continue;
        const model::TensorInfo* t2 = w4_index->find(p.name + ".weight_scale_2");
        if (!t2 || t2->dtype != model::DType::f32 || t2->bytes != 4) return no("no weight_scale_2");
        float sv2 = 0.f;
        if (!rd(t2, &sv2)) return no("read error");
        if (s2 != 0.f && sv2 != s2) return no("weight_scale_2 differs between the parts");
        s2 = sv2;
    }
    if (!(s2 > 0.f)) return no("no file part");
    std::vector<uint8_t> codes(static_cast<size_t>(M) * K / 2), scales(static_cast<size_t>(M) * K / 16);
    std::vector<uint16_t> bf;
    int row = 0;
    for (const W4Part& p : parts) {
        uint8_t* c = codes.data() + static_cast<size_t>(row) * K / 2;
        uint8_t* sc = scales.data() + static_cast<size_t>(row) * K / 16;
        if (!p.name.empty()) {
            const model::TensorInfo* tw = w4_index->find(p.name + ".weight");
            const model::TensorInfo* ts = w4_index->find(p.name + ".weight_scale");
            if (!tw || tw->dtype != model::DType::u8 || tw->ndim != 2 || tw->shape[0] != p.rows || tw->shape[1] != K / 2)
                return no(std::format("{}.weight missing or not U8 [{}][{}]", p.name, p.rows, K / 2));
            if (!ts || ts->dtype != model::DType::f8_e4m3 || ts->ndim != 2 || ts->shape[0] != p.rows || ts->shape[1] != K / 16)
                return no(std::format("{}.weight_scale missing or not E4M3 [{}][{}]", p.name, p.rows, K / 16));
            if (!rd(tw, c) || !rd(ts, sc)) return no("read error");
        } else {   // RTN rows with the file's scale2 (the device rows are still BF16 here)
            bf.resize(static_cast<size_t>(p.rows) * K);
            FP4_CUDA(cudaMemcpy(bf.data(), static_cast<const uint16_t*>(m.w) + static_cast<size_t>(row) * K, bf.size() * 2,
                                cudaMemcpyDeviceToHost));
            for (int rr = 0; rr < p.rows; ++rr)
                for (int b = 0; b < K / 16; ++b) {
                    float x[16], a = 0.f;
                    for (int j = 0; j < 16; ++j) {
                        x[j] = std::bit_cast<float>(static_cast<uint32_t>(bf[static_cast<size_t>(rr) * K + 16 * b + j]) << 16);
                        a = std::max(a, std::fabs(x[j]));
                    }
                    const float want = a / 6.f / s2;
                    if (want > 448.f) return no(std::format("RTN rows would saturate (block amax {} > 6 x 448 x scale2)", a));
                    const int sb = e4m3_rn_host(want);
                    const float sv = e4m3_host(sb) * s2;
                    sc[static_cast<size_t>(rr) * K / 16 + b] = static_cast<uint8_t>(sb);
                    for (int j = 0; j < 16; j += 2) {
                        const uint32_t lo = sv > 0.f ? e2m1_host(x[j] / sv) : 0u, hi = sv > 0.f ? e2m1_host(x[j + 1] / sv) : 0u;
                        c[static_cast<size_t>(rr) * K / 2 + 8 * b + j / 2] = static_cast<uint8_t>(lo | hi << 4);
                    }
                }
        }
        row += p.rows;
    }
    if (row != M) return no(std::format("parts hold {} rows, not {}", row, M));
    if (gu8) {   // [gate; up] -> fused row 16 i + j = gate row 8 i + j, 16 i + 8 + j = up row 8 i + j (the device's order)
        if (parts.size() != 2 || parts[0].rows != M / 2 || parts[1].rows != M / 2 || M % 16) return no("not gate + up");
        const std::vector<uint8_t> c0 = codes, s0 = scales;
        const size_t cb = static_cast<size_t>(K) / 2, sb = static_cast<size_t>(K) / 16;
        for (int fr = 0; fr < M; ++fr) {
            const int src = (fr & 8) ? M / 2 + 8 * (fr >> 4) + (fr & 7) : 8 * (fr >> 4) + (fr & 7);
            std::memcpy(codes.data() + fr * cb, c0.data() + src * cb, cb);
            std::memcpy(scales.data() + fr * sb, s0.data() + src * sb, sb);
        }
    }
    std::vector<uint8_t> cf(codes.size()), sf(scales.size());
    kern::prod_nvfp4_layout(codes.data(), scales.data(), M, K, cf.data(), sf.data());
    uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
    FP4_CUDA(cudaMemcpy(dst, cf.data(), cf.size(), cudaMemcpyHostToDevice));
    FP4_CUDA(cudaMemcpy(dst + cf.size(), sf.data(), sf.size(), cudaMemcpyHostToDevice));
#if FP4_SM80
    FP4_CUDA(cudaDeviceSynchronize());
#endif
    *out = kern::ProdMatrix{kern::WFmt::nvfp4, M, K, kern::prod_chains(kern::WFmt::nvfp4, M, K), dst, dst + cf.size(), s2};
    return true;
}

// dense_w4 calibration (NIBBLER_W4_HESS=<dir>, a debug switch, default off; 2026-12-09, branch pr-w4cal): one f32
// H = X^T X per input of a dense_w4 matrix (GDN in_proj input and out_proj input, attention q/k/v/index input and
// o_proj input, all 40 layers: 3.35 GB of device memory outside the arena; branch pr-w4def: also the shared expert's
// input (gate+up, sh_in) and its hs (down, sh_down) in the layers whose shared expert is K8, 0..19), accumulated by
// the prompt chunk graphs (record_chunk, prompt and score alike) from the bf16 rows the products read. Needs the bf16
// rows, so not with dense_w4 itself (calibrate on the serving set: the upstream values are the BF16 / K8 ones).
// NIBBLER_W4_HESS_SET=<what>,... captures only those kinds (gdn_in, gdn_out, attn_in, attn_o, sh_in, sh_down).
// Core::hess_dump writes the matrices (tools/w4cal).
Result<void> Core::Impl::hess_init() {
    const char* e = std::getenv("NIBBLER_W4_HESS");
    if (!e || !*e) return {};
    if (w4) return fail("NIBBLER_W4_HESS: calibrate without dense_w4 (its rows are f16)");
    if (!chunk_cap) return fail("NIBBLER_W4_HESS needs the prompt chunk path");
    hess_dir = e;
    const char* hs = std::getenv("NIBBLER_W4_HESS_SET");
    const std::string set = hs && *hs ? std::string(",") + hs + "," : std::string();
    auto add = [&](int l, int which, int K, const char* w) {
        hess_at[l][which] = -1;
        if (!set.empty() && set.find(std::string(",") + w + ",") == std::string::npos) return;
        hess_at[l][which] = static_cast<int>(hess.size());
        hess.push_back({l, K, w, nullptr});
    };
    for (int l = 0; l < kLayers; ++l) {
        const bool g = kind[l] == model::LayerKind::gdn;
        add(l, 0, kH, g ? "gdn_in" : "attn_in");
        add(l, 1, g ? gdn::kValue : qsa::kOut, g ? "gdn_out" : "attn_o");
        hess_at[l][2] = hess_at[l][3] = -1;
        if (moe[l].sh_gu8.w) {   // the K8 shared expert (kStageShared): its inputs are the bf16 xb and hs
            add(l, 2, kH, "sh_in");
            add(l, 3, kern::kMoeInner, "sh_down");
        }
    }
    if (hess.empty()) return fail("NIBBLER_W4_HESS_SET={} selects nothing", hs ? hs : "");
    size_t total = 0;
    for (Hess& h : hess) {
        const size_t b = static_cast<size_t>(h.K) * h.K * 4;
        FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&h.H), b));
        FP4_CUDA(cudaMemset(h.H, 0, b));
        total += b;
    }
    FP4_CUDA(cudaMalloc(reinterpret_cast<void**>(&hess_n), hess.size() * 8));
    FP4_CUDA(cudaMemset(hess_n, 0, hess.size() * 8));
#if FP4_SM80
    FP4_CUDA(cudaDeviceSynchronize());
#endif
    std::fprintf(stderr, "NIBBLER_W4_HESS: %zu input Hessians, %.2f GB, dump to %s\n", hess.size(), total / 1e9, e);
    return {};
}

// dense_w4: one BF16 matrix -> NVFP4 in place (codes, then the E4M3 scales, in the tensor's own bytes; K3 fragment
// order of src/kern/prod). From the side file when one is open (w4_side, `parts`); else with draft.h nvfp4_compress:
// scale2 = amax / (6 448), per 16 values e4m3(amax_16 / 6 / scale2), codes rounded to the nearest E2M1 value
// (NIBBLER_W4_SEARCH=1: the drafter's +-1 scale search by squared error). No kernel depends on where they came from.
Result<void> Core::Impl::convert_w4(const kern::ProdMatrix& m, kern::ProdMatrix* out, const std::vector<W4Part>& parts,
                                     bool gu8) {
    if (m.fmt != kern::WFmt::bf16 || m.M % 16 || m.K % 256) return fail("dense_w4: {}x{} cannot be NVFP4", m.M, m.K);
    if (w4_index && !parts.empty()) {
        const int M = m.M, K = m.K;
        auto sr = w4_side(m, parts, out, gu8);
        if (!sr) return std::unexpected(sr.error());
        if (*sr) {
            w4_k8 += static_cast<double>(kern::k8_bytes(M, K));
            w4_bytes += static_cast<double>(M) * K * 9 / 16;
            ++w4_count, ++w4_file_count;
            return {};
        }
    }
    const size_t need = static_cast<size_t>(m.M) * m.K / 16 * 9 + 256;
    if (static_cast<double>(kv_pages) * page_b < static_cast<double>(need)) return fail("KV pool too small for the conversion");
    static const bool search = [] {
        const char* e = std::getenv("NIBBLER_W4_SEARCH");
        return e && std::string_view(e) == "1";
    }();
    FP4_CUDA(kern::nvfp4_compress(static_cast<const uint16_t*>(m.w), m.M, m.K, kv_pool, stream.get(), out, search));
    w4_k8 += static_cast<double>(kern::k8_bytes(m.M, m.K));
    w4_bytes += static_cast<double>(m.M) * m.K * 9 / 16;
    ++w4_count;
    return {};
}

// Stage 2 (design A6): the selected groups' BF16 matrices become K8 matrices in place - codes and row scales in the
// first k8_bytes of the tensor's own bytes (one copy; the rest of the BF16 bytes stays unused). The quantization
// writes to the KV pool (nothing lives there before the first request), then the result is copied over the tensor.
Result<void> Core::Impl::convert_stage2() {
    const auto t = Clock::now();
    cudaStream_t cs = stream.get();
    auto convert = [&](const kern::ProdMatrix& m, kern::K8Matrix* out) -> Result<void> {
        const size_t b8 = kern::k8_bytes(m.M, m.K);
        if (static_cast<double>(kv_pages) * page_b < static_cast<double>(b8)) return fail("KV pool too small for the conversion");
        uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
        FP4_CUDA(kern::prod8_quantize(static_cast<const uint16_t*>(m.w), m.M, m.K, kv_pool,
                                      reinterpret_cast<float*>(kv_pool + static_cast<size_t>(m.M) * m.K), cs));
        FP4_CUDA(cudaMemcpyAsync(dst, kv_pool, b8, cudaMemcpyDeviceToDevice, cs));
        *out = kern::K8Matrix{m.M, m.K, kern::prod8_chains(m.M, m.K), dst,
                              reinterpret_cast<const float*>(dst + static_cast<size_t>(m.M) * m.K)};
        k8_freed += static_cast<double>(m.M) * m.K * 2 - static_cast<double>(b8);
        return {};
    };
    // prompt_k8: one BF16 matrix -> NVFP4 (convert_w4, the front of its bytes) AND K8 (behind it, at the next 256 B:
    // 9/16 + 1 of the BF16 2 bytes per value, so both fit in place). K8 is quantized first (into the KV pool, behind
    // what convert_w4's RTN path uses there), then copied behind the NVFP4 bytes: the same values as convert() gives.
    auto both = [&](const kern::ProdMatrix& m, kern::ProdMatrix* out4, kern::K8Matrix* out8,
                    const std::vector<W4Part>& parts) -> Result<void> {
        const int M = m.M, K = m.K;
        if (dfw) {   // gate emulation of D3: the matrix stays BF16 with its MXFP8 values (score mode: prompt form only)
            if (!dfw_bf) FP4_CUDA(kern::mx8_fake_weights(static_cast<uint16_t*>(const_cast<void*>(m.w)), M, K, cs));
            FP4_TRY(stream.sync());
            *out4 = m, *out8 = kern::K8Matrix{};
            dfw_m.push_back(m.w);
            ++pk8_count;
            return {};
        }
        const size_t mk = static_cast<size_t>(M) * K, b8 = kern::k8_bytes(M, K);
        const size_t at = (mk / 16 * 9 + 255) / 256 * 256, so = (mk / 16 * 9 + 256 + 255) / 256 * 256;
        if (at + b8 > mk * 2) return fail("prompt_k8: {}x{}: NVFP4 + K8 do not fit in the BF16 bytes", M, K);
        if (static_cast<double>(kv_pages) * page_b < static_cast<double>(so + b8)) return fail("KV pool too small for the conversion");
        uint8_t* dst = static_cast<uint8_t*>(const_cast<void*>(m.w));
        FP4_CUDA(kern::prod8_quantize(static_cast<const uint16_t*>(m.w), M, K, kv_pool + so,
                                      reinterpret_cast<float*>(kv_pool + so + mk), cs));
        FP4_TRY(convert_w4(m, out4, parts));   // syncs the stream before it writes (w4_side) / runs on it (RTN)
        FP4_CUDA(cudaMemcpyAsync(dst + at, kv_pool + so, b8, cudaMemcpyDeviceToDevice, cs));
        FP4_TRY(stream.sync());
        *out8 = kern::K8Matrix{M, K, kern::prod8_chains(M, K), dst + at, reinterpret_cast<const float*>(dst + at + mk)};
        ++pk8_count, pk8_bytes += static_cast<double>(b8);
        return {};
    };
    if (const char* nv = std::getenv("NIBBLER_GATE_NULL"); nv && !gdn.empty()) {
        // the gate's null candidates (tests/gate/README.md): stage 1 with one ulp of one weight changed, to measure
        // the noise floor of the gate metrics. 1: the first GDN layer's in_proj_a row 0, column 0; n > 1: a weight
        // of a GDN in_proj (a, b, qkv, z) picked by a hash of n
        const int nsel = std::max(1, std::atoi(nv));
        size_t layer = 0, off = 0;
        if (nsel > 1) {
            uint64_t h = static_cast<uint64_t>(nsel) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
            layer = h % gdn.size();
            h *= 0x94D049BB133111EBull, h ^= h >> 31;
            off = h % (static_cast<size_t>(gdn[layer].fused ? kGdnProj : 32) * kH);
        }
        uint16_t u1 = 0;
        auto* w0 = static_cast<uint16_t*>(const_cast<void*>(gdn[layer].fused ? gdn[layer].in.w : gdn[layer].a.w)) + off;
        FP4_CUDA(cudaMemcpy(&u1, w0, 2, cudaMemcpyDeviceToHost));
        u1 ^= 1;
        FP4_CUDA(cudaMemcpy(w0, &u1, 2, cudaMemcpyHostToDevice));
#if FP4_SM80
        FP4_CUDA(cudaDeviceSynchronize());
#endif
        stage2g = 0, w4 = false;
        null_weight = true;
    }
    if (const char* fq = std::getenv("NIBBLER_GATE_FAKEQ"); fq && *fq) {
        // gate audit (tests/gate/README.md): stage 1 with parts of the K8 groups replaced by their int8-row values
        // (K8's amax / 127 scale and RN codes, q * s rounded back to BF16): which part of a group costs the quality.
        // A list of gdn.ab (in_proj_a and _b), gdn.qkvz, gdn.out, attn.qkv, attn.q, attn.k, attn.v, attn.o. The attn
        // parts take options: .gN a power-of-two scale 2^-e per N values of a row (e <= 15, the largest with
        // amax_group 2^e <= amax_row: the K8 group form of design A6), .bB codes of B bits (default 8), .dK the
        // scale times 1 + K / 1000 (the same precision, other roundings), @a-b or @a only attention layers a..b (0..9).
        const std::string parts = std::string(",") + fq + ",";
        auto has = [&](const std::string& p) { return parts.find("," + p + ",") != std::string::npos; };
        std::vector<uint16_t> buf;
        auto fake = [&](const void* w, size_t row0, size_t rows, size_t K, size_t group = 0, int bits = 8,
                        float stretch = 1.f) -> Result<void> {
            const float lv = static_cast<float>((1 << (bits - 1)) - 1);
            auto* p = static_cast<uint16_t*>(const_cast<void*>(w)) + row0 * K;
            buf.resize(rows * K);
            FP4_CUDA(cudaMemcpy(buf.data(), p, buf.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t r = 0; r < rows; ++r) {
                uint16_t* row = buf.data() + r * K;
                auto f = [](uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); };
                float amax = 0.f;
                for (size_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(f(row[c])));
                const float s = amax / lv * stretch;
                const size_t gs = group ? group : K;
                for (size_t g0 = 0; g0 < K && s > 0.f; g0 += gs) {
                    float ga = 0.f;
                    for (size_t c = g0; c < g0 + gs; ++c) ga = std::max(ga, std::fabs(f(row[c])));
                    int e = 0;
                    while (group && e < 15 && ga > 0.f && std::ldexp(ga, e + 1) <= amax) ++e;
                    const float sg = std::ldexp(s, -e);
                    for (size_t c = g0; c < g0 + gs; ++c) {
                        const float q = std::clamp(std::nearbyint(f(row[c]) / sg), -lv, lv);
                        const uint32_t u = std::bit_cast<uint32_t>(q * sg);
                        row[c] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // RN to bf16
                    }
                }
            }
            FP4_CUDA(cudaMemcpy(p, buf.data(), buf.size() * 2, cudaMemcpyHostToDevice));
#if FP4_SM80
            FP4_CUDA(cudaDeviceSynchronize());
#endif
            return {};
        };
        for (const GdnLayer& g : gdn) {
            if (has("gdn.ab")) {
                FP4_TRY(fake(g.a.w, 0, 32, kH));
                FP4_TRY(fake(g.b.w, 0, 32, kH));
            }
            if (has("gdn.qkvz")) {
                FP4_TRY(fake(g.qkv.w, 0, gdn::kQkv, kH));
                FP4_TRY(fake(g.z.w, 0, gdn::kValue, kH));
            }
            if (has("gdn.out")) FP4_TRY(fake(g.out.w, 0, kH, gdn::kValue));
        }
        for (size_t li = 0; li < qsa.size(); ++li) {
            const QsaLayer& a = qsa[li];
            if (has("attn.qkv")) {
                FP4_TRY(fake(a.q.w, 0, static_cast<size_t>(a.q.M), static_cast<size_t>(a.q.K)));
                FP4_TRY(fake(a.k.w, 0, static_cast<size_t>(a.k.M), static_cast<size_t>(a.k.K)));
                FP4_TRY(fake(a.v.w, 0, static_cast<size_t>(a.v.M), static_cast<size_t>(a.v.K)));
            }
            for (size_t a0 = 1; a0 < parts.size();) {   // the tokens attn.<q|k|v|o>[.gN][.bB][@a[-b]]
                const size_t a1 = parts.find(',', a0);
                const std::string tok = parts.substr(a0, a1 - a0);
                a0 = a1 + 1;
                if (tok.size() < 6 || !tok.starts_with("attn.") || (tok.size() > 6 && tok[6] != '.' && tok[6] != '@')) continue;
                const kern::ProdMatrix* m = tok[5] == 'q' ? &a.q : tok[5] == 'k' ? &a.k : tok[5] == 'v' ? &a.v : tok[5] == 'o' ? &a.o : nullptr;
                if (!m) continue;
                size_t group = 0;
                int bits = 8, lo = 0, hi = 9;
                if (const size_t g = tok.find(".g"); g != std::string::npos) group = std::strtoul(tok.c_str() + g + 2, nullptr, 10);
                if (const size_t b = tok.find(".b"); b != std::string::npos) bits = std::atoi(tok.c_str() + b + 2);
                float stretch = 1.f;   // .dK: the scale times 1 + K / 1000 (another rounding of the same precision)
                if (const size_t d = tok.find(".d"); d != std::string::npos) stretch = 1.f + std::atoi(tok.c_str() + d + 2) / 1000.f;
                if (const size_t at = tok.find('@'); at != std::string::npos) {
                    lo = hi = std::atoi(tok.c_str() + at + 1);
                    if (const size_t d = tok.find('-', at); d != std::string::npos) hi = std::atoi(tok.c_str() + d + 1);
                }
                if (static_cast<int>(li) < lo || static_cast<int>(li) > hi || bits < 2 || bits > 16 || (group && m->K % group)) continue;
                FP4_TRY(fake(m->w, 0, static_cast<size_t>(m->M), static_cast<size_t>(m->K), group, bits, stretch));
            }
        }
        stage2g = 0, w4 = false;
        null_weight = true;
    }
    if (stage2g & kStageGdn) {
        bool all_fused = true;
        for (const GdnLayer& g : gdn) all_fused = all_fused && g.fused;
        if (!all_fused) stage2g &= ~kStageGdn;   // the K8 path needs [a; b; qkv; z] back to back (this checkpoint has it)
        else {
            for (int l = 0; l < kLayers; ++l) {
                if (kind[l] != model::LayerKind::gdn) continue;
                GdnLayer& g = gdn[gdn_index[l]];
                // dense_w4: NVFP4 instead of K8 (in / out become K3 matrices), each unless NIBBLER_W4_SKIP keeps it
                // K8 (then in8 / out8 hold it and the other one is NVFP4); the side file has in_proj_qkv and _z
                // (one scale2), not _a / _b: those rows by RTN with that scale2
                const double in_mk = (double)kGdnProj * kH, out_mk = (double)kH * gdn::kValue;
                // (a side file may hold _a and _b too, with the same scale2: then those rows come from it as well)
                if (w4 && !w4_skip("gdn_in", l)) {
                    const std::string na = lname(l, "linear_attn.in_proj_a"), nb = lname(l, "linear_attn.in_proj_b");
                    const bool ab = w4_index && w4_index->find(na + ".weight") && w4_index->find(nb + ".weight");
                    std::vector<W4Part> parts;
                    if (ab) parts = {{na, 32}, {nb, 32}};
                    else parts = {{"", 64}};
                    parts.push_back({lname(l, "linear_attn.in_proj_qkv"), gdn::kQkv});
                    parts.push_back({lname(l, "linear_attn.in_proj_z"), gdn::kValue});
                    if (prompt_k8) FP4_TRY(both(g.in, &g.in, &g.in8, parts));   // in8: prompt chunks only
                    else FP4_TRY(convert_w4(g.in, &g.in, parts));
                    g.w4 = true;
                    fam_bytes[1] -= in_mk * (2 - 9.0 / 16);
                } else {
                    FP4_TRY(convert(g.in, &g.in8));
                    w4_kept += w4;
                    fam_bytes[1] -= in_mk - 4.0 * kGdnProj;
                }
                if (w4 && !w4_skip("gdn_out", l)) {
                    if (prompt_k8) FP4_TRY(both(g.out, &g.out, &g.out8, {{lname(l, "linear_attn.out_proj"), kH}}));
                    else FP4_TRY(convert_w4(g.out, &g.out, {{lname(l, "linear_attn.out_proj"), kH}}));
                    g.Lc.out16_h = true;   // prompt chunks: r as f16(bf16(r)), decode's Z16 rows (round_z)
                    fam_bytes[1] -= out_mk * (2 - 9.0 / 16);
                } else {
                    FP4_TRY(convert(g.out, &g.out8));
                    w4_kept += w4;
                    fam_bytes[1] -= out_mk - 4.0 * kH;
                }
                g.k8 = g.in8.w || g.out8.w;
            }
        }
    }
    // The model layers whose part a group converts (bit l = layer l): o_proj and the shared expert only where the gate
    // measured them harmless (tests/gate/README.md, M9: their forced delta NLL is spread over the layers, about
    // +0.001 to +0.004 per layer for o_proj in layers 11-19 and +0.0026 for the shared expert of layers 20-39).
    // Gate audit: NIBBLER_GATE_LAYERS=a-b (or a) converts the attn parts and the shared expert in layers a..b instead.
    uint64_t mask_qkv = ~0ull, mask_o = FP4_FLASH_NEXT ? ~0ull : kAttnOLayers, mask_shared = kSharedLayers;
    if (const char* gl = std::getenv("NIBBLER_GATE_LAYERS"); gl && *gl) {
        const int lo = std::atoi(gl);
        const char* d = std::strchr(gl, '-');
        const int hi = d ? std::atoi(d + 1) : lo;
        uint64_t m = 0;
        for (int l = std::max(lo, 0); l <= std::min(hi, kLayers - 1); ++l) m |= 1ull << l;
        mask_qkv = mask_o = mask_shared = m;
    }
    if (stage2g & kStageAttn) {   // each part on its own (q, k, v, o), so the gate can judge them one by one
        auto part = [&](unsigned bit, kern::ProdMatrix QsaLayer::*bf, kern::K8Matrix QsaLayer::*k8, uint64_t mask) -> Result<void> {
            if (!(stage2g & bit)) return {};
            for (int l = 0; l < kLayers; ++l) {
                if (kind[l] == model::LayerKind::gdn || !(mask >> l & 1)) continue;
                QsaLayer& a = qsa[qsa_index[l]];
                const kern::ProdMatrix& m = a.*bf;
                const double mk = static_cast<double>(m.M) * m.K;
                const char* skip_t = bit == kStageAttnQ ? "attn_q" : bit == kStageAttnK ? "attn_k" : "attn_o";
                if (w4 && bit != kStageAttnV && w4_skip(skip_t, l)) ++w4_kept;   // NIBBLER_W4_SKIP: stays K8
                else if (w4 && bit != kStageAttnV) {   // dense_w4: the BF16 matrix becomes an NVFP4 one (K3), no K8
                    const char* nm = bit == kStageAttnQ ? "self_attn.q_proj" : bit == kStageAttnK ? "self_attn.k_proj"
                                                                                                  : "self_attn.o_proj";
                    if (prompt_k8) FP4_TRY(both(m, &(a.*bf), &(a.*k8), {{lname(l, nm), m.M}}));   // k8: prompt chunks
                    else FP4_TRY(convert_w4(m, &(a.*bf), {{lname(l, nm), m.M}}));
                    if (bit == kStageAttnO) {
                        a.Lc.out16_h = true;   // prompt chunks: u as f16(bf16(u))
                        // decode windows: the merge writes f16(bf16(u)) into Z16 itself (no round_z pass before o_proj)
                        a.L.out16 = Z16, a.L.ld_out16 = qsa::kOut, a.L.out16_h = true;
                    }
                    fam_bytes[2] -= mk * (2 - 9.0 / 16);
                    continue;
                }
                fam_bytes[2] -= mk - 4.0 * m.M;
                FP4_TRY(convert(a.*bf, &(a.*k8)));
            }
            return {};
        };
        FP4_TRY(part(kStageAttnQ, &QsaLayer::q, &QsaLayer::q8, mask_qkv));
        FP4_TRY(part(kStageAttnK, &QsaLayer::k, &QsaLayer::k8m, mask_qkv));
        FP4_TRY(part(kStageAttnV, &QsaLayer::v, &QsaLayer::v8, mask_qkv));
        FP4_TRY(part(kStageAttnO, &QsaLayer::o, &QsaLayer::o8, mask_o));
    }
    // dense_w4, more coverage (2026-12-09, branch pr-w4dec): the attention matrices still BF16 after the groups above
    // - v_proj (attn_v is not in the serving set), the index q/k projection (side file since pr-w4def) and o_proj of
    // the layers outside kAttnOLayers (11, 15, 19) - as NVFP4 too, in every attention layer. NIBBLER_W4_SKIP types
    // attn_v, attn_ik, attn_o (@11 etc.) leave those BF16.
    if (w4) {
        const kern::K8Matrix none{};
        for (int l = 0; l < kLayers; ++l) {
            if (kind[l] == model::LayerKind::gdn) continue;
            QsaLayer& a = qsa[qsa_index[l]];
            auto one = [&](kern::ProdMatrix& m, const kern::K8Matrix& m8, const char* nm, const char* tag) -> Result<bool> {
                if (w4_skip(tag, l) || m.fmt != kern::WFmt::bf16 || m8.w) return false;
                if (std::find(dfw_m.begin(), dfw_m.end(), m.w) != dfw_m.end()) return false;   // gate emulation: stays BF16
                const double mk = static_cast<double>(m.M) * m.K;
                std::vector<W4Part> parts;
                if (nm) parts.push_back({lname(l, nm), m.M});
                const size_t k8b = kern::k8_bytes(m.M, m.K);
                FP4_TRY(convert_w4(m, &m, parts));
                fam_bytes[2] -= mk * (2 - 9.0 / 16);
                w4_k8 += mk * 2 - static_cast<double>(k8b);   // the bytes before: BF16, not K8
                w4_bf16 += mk * 2;
                return true;
            };
            FP4_TRY(one(a.v, a.v8, "self_attn.v_proj", "attn_v"));
            FP4_TRY(one(a.ik, none, "self_attn.indexer.index_qk_proj", "attn_ik"));
            auto o = one(a.o, a.o8, "self_attn.o_proj", "attn_o");
            if (!o) return std::unexpected(o.error());
            if (*o) {
                a.Lc.out16_h = true;   // prompt chunks: u as f16(bf16(u))
                // decode windows: the merge writes f16(bf16(u)) into Z16 itself (no round_z pass before o_proj)
                a.L.out16 = Z16, a.L.ld_out16 = qsa::kOut, a.L.out16_h = true;
            }
        }
    }
    if (stage2g & kStageShared) {   // shared expert gate+up (interleaved by relayout) and down as K8, with the BF16
                                    // K-plans of moe_plans() (src/kern/moe README "Shared expert as K8")
        const kern::MoePlans pl = kern::moe_plans();
        for (int l = 0; l < kLayers; ++l) {
            if (!(mask_shared >> l & 1)) continue;
            kern::MoeLayer& M = moe[l];
            const double mk = 1024.0 * kH + static_cast<double>(kH) * kern::kMoeInner;
            if (w4 && !w4_skip("shared", l)) {   // dense_w4: NVFP4 instead of K8, gate/up rows interleaved like the
                                                 // relayout (src/kern/moe README "Shared expert as NVFP4"); K-plans 8, 2
                FP4_TRY(convert_w4(bf16_matrix(M.sh_gu, 1024, kH), &M.sh_gu4,
                                   {{lname(l, "mlp.shared_expert.gate_proj"), 512}, {lname(l, "mlp.shared_expert.up_proj"), 512}},
                                   true));
                FP4_TRY(convert_w4(bf16_matrix(M.sh_down, kH, kern::kMoeInner), &M.sh_dn4,
                                   {{lname(l, "mlp.shared_expert.down_proj"), kH}}));
                if (M.sh_gu4.chains != 8 || M.sh_dn4.chains != 2)
                    return fail("dense_w4: shared expert K-plans {} {}", M.sh_gu4.chains, M.sh_dn4.chains);
                fam_bytes[3] -= mk * (2 - 9.0 / 16);
                continue;
            }
            w4_kept += 2 * w4;   // gate+up and down
            FP4_TRY(convert(bf16_matrix(M.sh_gu, 1024, kH), &M.sh_gu8));
            FP4_TRY(convert(bf16_matrix(M.sh_down, kH, kern::kMoeInner), &M.sh_dn8));
            M.sh_gu8.chains = pl.sh_gu, M.sh_dn8.chains = pl.sh_down;
            fam_bytes[3] -= mk - 4.0 * (1024 + kH);
        }
    }
    if (stage2g & kStageMoeY)   // y as f16 in every layer, decode and prompt paths alike (MoeLayer::yfmt)
        for (int l = 0; l < kLayers; ++l) moe[l].yfmt = kern::kMoeYf16;
    if (stage2g & kStageMoeA8)   // W4A8 routed experts in every layer, decode and prompt alike (MoeLayer::a8; 2 = the
        for (int l = 0; l < kLayers; ++l) moe[l].a8 = 2;   // prompt tile shape measured fastest: 4 warps x 32 rows)
    if (stage2g & kStageMoeA8)   // form H4 by default (h and down int8); NIBBLER_MOE_A8=full: E1, =gu: E2
        if (const char* e = std::getenv("NIBBLER_MOE_A8"); e && *e) {
            const std::string_view fv(e);
            if (fv != "full" && fv != "gu" && fv != "h4") return fail("NIBBLER_MOE_A8: {} (h4, gu, full)", fv);
            for (int l = 0; l < kLayers; ++l) moe[l].a8form = fv == "full" ? kern::kMoeA8E1 : fv == "gu" ? kern::kMoeA8E2 : kern::kMoeA8H4;
        }
    if (stage2g & kStageHc) {   // E4M3 + a power-of-two scale per 32 (src/kern/hc e4m3.cu), in place
        auto conv = [&](hc::Module& m) -> Result<void> {
            FP4_CUDA(hc::convert_e4m3(m, kv_pool, cs));
            hc_e4_bytes += static_cast<double>(hc::read_bytes(m));
            return {};
        };
        if (static_cast<double>(kv_pages) * page_b < static_cast<double>(hc::e4m3_scratch_bytes()))
            return fail("KV pool too small for the conversion");
        for (int l = 0; l < kLayers; ++l) {
            FP4_TRY(conv(hc_attn[l]));
            FP4_TRY(conv(hc_mlp[l]));
        }
        FP4_TRY(conv(hc_mixer));
        fam_bytes[0] = hc_e4_bytes;
    }
    if (stage2g & kStageHead) {   // two int16 planes in the BF16 head's bytes (src/kern/head head2.h), after the
                                  // drafter's screen was built from the BF16 head (load)
        kern::ProdMatrix screen{};
        if (head_approx > 0 && (stage2g & kStageHead) && head_screen) {   // the approximate head's NVFP4 copy, from BF16
            kern::DraftModel tmp{};
            tmp.w.lm_head = static_cast<const uint16_t*>(lm_head);
            FP4_CUDA(kern::draft_screen_build(tmp, head_screen, cs, 0));
            screen = tmp.screen;
        }
        FP4_CUDA(kern::head2_convert(const_cast<void*>(lm_head), head2_table, cs));
        head2m = kern::Head2{lm_head, head2_table};
        if (drafter) dmodel.head2 = head2m;   // the drafter's rescoring stays exact
        fam_bytes[5] = static_cast<double>(kVocab) * kH + kern::head2_table_bytes();   // pass 1: the high plane
        if (screen.M) {
            head2m.screen = screen, head2m.approx = head_approx, head2m.exact_full = true;
            fam_bytes[5] = static_cast<double>(kern::draft_screen_bytes(0)) + kern::head2_table_bytes();
            std::fprintf(stderr, "head approx: C = %d (NVFP4 screen %.1f MB, the C best ids rescored exactly)\n", head_approx,
                         kern::draft_screen_bytes(0) / 1e6);
        }
    }
    FP4_TRY(stream.sync());
    if (w4_fp) std::fclose(w4_fp), w4_fp = nullptr;
    w4_index.reset();
    if (w4_count || w4_kept)   // also without verbose (gate_run): the variant and its bytes belong in every log
        std::fprintf(stderr, "dense_w4: %d matrices as NVFP4 (%d from the side file), %.1f MB per pass (before %.1f MB: "
                     "K8, BF16 %.1f MB)%s\n", w4_count, w4_file_count, w4_bytes / 1e6, w4_k8 / 1e6, w4_bf16 / 1e6,
                     w4_skip_note().c_str());
    prompt_k8 = prompt_k8 && pk8_count > 0;
    score_k8 = score_k8 && prompt_k8;
    if (!prompt_k8) k8_min = 0;
    prompt_r16 = prompt_r16 && prompt_k8;
    if (cr16_only && !prompt_r16)   // the streams buffer was sized for BF16 rows (layout) and the chunks now need f32
        return fail("prompt_r16: prompt_k8 went off after the buffers were sized for BF16 streams; start without "
                    "prompt_r16");
    if (prompt_r16)
        std::fprintf(stderr, "prompt_r16: K8 prompt chunks keep the streams in BF16 (y rounded to BF16 where read)\n");
    else if (r16_asked)
        std::fprintf(stderr, "prompt_r16: off (it needs prompt_k8, which is off)\n");
    hc2 = prompt_r16 ? hc2 : 0;
    if (hc2) std::fprintf(stderr, "prompt_hc2: the K8 prompt chunks' hc reads run the faster kernels (level %d)\n", hc2);
    else if (hc2_asked) std::fprintf(stderr, "prompt_hc2: off (it needs prompt_r16 and prompt_k8)\n");
    if (k4x2)
        std::fprintf(stderr, "prompt_k4x2: %s\n", prompt_k8 ? "K8 prompt chunks run the routed experts as k4x2 (two NVFP4 terms)"
                                                          : "off (it needs prompt_k8, which is off)");
    if (w4_count || w4_kept)
        std::fprintf(stderr, "prompt_k8: %s\n",
                     prompt_k8 ? std::format("{} matrices also K8 for prompt chunks ({:.1f} MB in place), score mode {}", pk8_count,
                                             pk8_bytes / 1e6, score_k8 ? "K8" : "NVFP4").c_str()
                               : "off");
    if (prompt_k8)
        std::fprintf(stderr, "prompt_k8: reads of fewer than %d tokens run NVFP4 chunks (NIBBLER_PROMPT_K8_MIN)\n", k8_min);
    convert_s = seconds_since(t);
    return {};
}

// ------------------------------------------------------------------------------------------------ the round

// Enqueues one round for `rows` = the bucket's row capacity (design A10 steps 1-8; the live rows come from the mapped
// control block). full: final mixer, head, accept and the GDN commit; without it the prompt form (every row kept, GDN
// in place, no head). debug: the 1-row ref_match pass with taps and forced routing (no accept, no drafter).
// families: profile. With the drafter: the taps of layers 20, 24, .., 36 and the ring commit of the window's rows
// (kept rows only, by ring_end from the accept); draft_slots: then the DFlash 2 block for the window's first slots (1, 4, 8).
Result<void> Core::Impl::record(int rows, bool full, bool debug, unsigned fam, int draft_slots) {
    cudaStream_t s = stream.get();
    const int* nlive = &ctl_gpu->nrows;
    const bool with_drafter = drafter && !debug && (fam & kDraft);
    // A wide copy round (rows > kMaxWindow, one slot, no leaves; README "Wide copy rounds"): the row-parallel parts run
    // their many-row forms, whose rows have the window kernels' bits (A1: hc read_chunk, prod_rows / prod8*_rows,
    // moe_prompt, head2 in 32-row slices, draft_commit in 32-row slices); GDN, QSA, PLE and the accept run their window
    // forms on all rows, so the lazy commit keeps exactly the accepted rows.
    const bool many = rows > kMaxWindow;
    if (many && (debug || !full || !chunk_cap || rows > rows_max)) return fail("record: a {}-row window", rows);
    // Its K8 products run the int8 tiles from 33 rows (prompt chunks: from k8_loop_rows + 1): a 64-row round as two
    // 32-row slices read every K8 matrix twice (GDN family 8.5 -> 6.9 ms, the round 48.3 -> 46.6 ms; same bits, k8.h).
    const int wide_loop = kMaxWindow;
    auto count = [&](int f, int n) { fam_kernels[f] += n; };
    std::fill(std::begin(fam_kernels), std::end(fam_kernels), 0);
    static_assert(sizeof(Control) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(ctl_dev), reinterpret_cast<int32_t*>(ctl_gpu),
                        static_cast<int>(sizeof(Control) / 4), s));
    // the draft tree: a leaf needs 3 rows (anchor, row 1, the leaf); its PLE ring gets the slot's tap rows
    const bool tree = full && !debug && rows >= 4 && !many && leaf_cap > 0 && (fam & kPle);
    if (tree)
        FP4_CUDA(leaf_ring(ctl_gpu->leaf, &ctl_gpu->nl, leaf_cap, ring, ring_rows, kW, false, &ctl_gpu->qslot[0].take,
                           sizeof(qsa::Slot) / 4, s));
    // Windows of kX16Rows rows and more feed the BF16 and K8 products 16-bit rows: the attention reads write X16
    // beside X, the GDN output r and the attention output u are rounded into Z16 (one small kernel each).
    const bool x16 = rows >= kX16Rows && !debug;
    using kern::XFmt;
    // a product of the attention read's rows (X / X16) or of Z (r or u, rounded into Z16 first by round_z)
    // (ldy 0: the matrix's own M)
    // dense_a8: the K8 products quantize their input rows once into Q8 / QS (the attention read's rows once for
    // q, k, v; hc_read and every Z input start a new quantization), then the int8 loop (prod8a8).
    bool q8x = false;   // Q8 holds the current attention read's rows
    auto prodx = [&](const kern::ProdMatrix& m, const kern::K8Matrix* m8, bool from_z, const float* xf, float* y,
                     int ldy = 0) -> Result<void> {
        if (m.fmt == kern::WFmt::nvfp4) {
            // dense_w4 (K3, f16 rows): the attention read's f32 rows, rounded to f16 in the product (RN: the values
            // hc's mixed_f16 writes in prompt chunks); r / u as f16(bf16(z)) in Z16 (round_z), what prompt chunks make
            // of gdn::chunk's / qsa::prompt's bf16 rows (prod_round_rows_bh)
            if (many)   // x16 is on: Z16 / X16h hold the f16 rows
                return gpu::check(kern::prod_rows(m, XFmt::x16, from_z ? Z16 : X16h, m.K, y, ldy ? ldy : m.M, rows, nlive, s),
                                  "prod_rows (w4, wide)");
            return gpu::check(from_z ? kern::prod(m, XFmt::x16, Z16, m.K, y, ldy ? ldy : m.M, rows, nlive, s)
                                     : x16 && X16h ? kern::prod(m, XFmt::x16, X16h, m.K, y, ldy ? ldy : m.M, rows, nlive, s)
                                                   : kern::prod(m, XFmt::f32, xf, m.K, y, ldy ? ldy : m.M, rows, nlive, s),
                              "prod (w4)");
        }
        const void* xp = x16 ? static_cast<const void*>(from_z ? Z16 : X16) : static_cast<const void*>(xf);
        const XFmt xfmt = x16 ? XFmt::x16 : XFmt::f32;
        if (m8 && m8->w && a8 && (a8_out || !from_z)) {
            if (from_z || !q8x) {
                // r / u straight from their f32 rows (round_z skips them): the quantization rounds them to bf16 itself,
                // RN, the values prod_round_rows would have written (k8.h)
                const bool zf = from_z && x16;
                FP4_TRY(gpu::check((a8g ? kern::prod8g_quantize : kern::prod8a8_quantize)(zf ? XFmt::f32 : xfmt,
                                                                                          zf ? static_cast<const void*>(xf) : xp,
                                                                                          m8->K, m8->K, Q8, m8->K, QS,
                                                                                          rows, nlive, s, true),
                                   "prod8a8_quantize"));
                q8x = !from_z;
            }
            if (many)
                return gpu::check((a8g ? kern::prod8g_rows : kern::prod8a8_rows)(*m8, Q8, m8->K, QS, y, ldy ? ldy : m8->M, rows,
                                                                                 nlive, s, true,
                                                                                 kern::Prod8RowsLaunch{wide_loop}, nullptr),
                                  "prod8a8_rows (wide)");
            return gpu::check((a8g ? kern::prod8g : kern::prod8a8)(*m8, Q8, m8->K, QS, y, ldy ? ldy : m8->M, rows, nlive,
                                                                   s, true, 0, kern::Prod8Launch{}),
                              "prod8a8");
        }
        if (many && m8 && m8->w)   // bf16 rows (X16, or Z16 from round_z)
            return gpu::check(kern::prod8_rows(*m8, static_cast<const uint16_t*>(xp), m8->K, y, ldy ? ldy : m8->M, rows, nlive, s,
                                               true, nullptr, kern::Prod8RowsLaunch{wide_loop}),
                              "prod8_rows (wide)");
        if (many) return gpu::check(kern::prod_rows(m, xfmt, xp, m.K, y, ldy ? ldy : m.M, rows, nlive, s), "prod_rows (wide)");
        if (m8 && m8->w) return gpu::check(kern::prod8(*m8, xfmt, xp, m8->K, y, ldy ? ldy : m8->M, rows, nlive, s), "prod8");
        return gpu::check(kern::prod(m, xfmt, xp, m.K, y, ldy ? ldy : m.M, rows, nlive, s), "prod");
    };
    // (not for an 8-bit product with int8 rows: prodx quantizes the f32 rows directly)
    auto round_z = [&](const float* z, int K, const kern::K8Matrix& next, const kern::ProdMatrix& m) -> Result<void> {
        if (m.fmt == kern::WFmt::nvfp4)   // dense_w4: f16(bf16(z)) at every row count (prodx)
            return gpu::check(kern::prod_round_rows_bh(XFmt::f32, z, K, Z16, K, K, rows, nlive, s), "prod_round_rows_bh");
        if (!x16 || (next.w && a8 && a8_out)) return {};
        return gpu::check(kern::prod_round_rows(kern::WFmt::bf16, z, K, Z16, K, K, rows, nlive, s), "prod_round_rows");
    };
    auto hc_read = [&](const hc::Module& m, hc::Source src, bool attn = false) -> Result<void> {
        if (!(fam & kHc)) return {};
        hc::Read rd{};
        rd.m = m, rd.src = src, rd.R = R, rd.y = Y, rd.w_in = Wv, rd.emb = embed;
        rd.ids = ctl_gpu->ids, rd.ids_stride = 1;
        rd.mixed = X, rd.w_out = Wv, rd.nrows = nlive, rd.work = hc_work;
        if (attn && x16) rd.mixed_bf16 = X16;
        if (attn && x16 && X16h) rd.mixed_f16 = X16h;
        count(0, 1);
        q8x = false;
        if (many) {   // the chunk read: the same bits per row as read_window (hc.h), its own workspace
            rd.work = hc_cwork;
            return gpu::check(hc::read_chunk(rd, rows, s), "hc::read_chunk (wide)");
        }
        return gpu::check(hc::read_window(rd, rows, s), "hc::read_window");
    };
    auto tap = [&](TapPiece a, TapPiece b = {}, TapPiece c = {}) -> Result<void> {
        return gpu::check(engine::tap(a, b, c, s), "tap");
    };
    FP4_TRY(stage_mark("control"));
    int tap_k = 0;
    for (int l = 0; l < kLayers; ++l) {
        FP4_TRY(hc_read(hc_attn[l], l == 0 ? hc::Source::kEmbed : l == 1 ? hc::Source::kStreams : hc::Source::kFold, true));
        FP4_TRY(stage_mark("hyper-connections"));
        if (debug) {
            FP4_TRY(tap({Wv, taps.w_attn + 4 * l, 4}, l == 0 ? TapPiece{R, taps.stream0, kW} : TapPiece{}));
        }
        if (cut_taps && l == cut_tap) FP4_CUDA(tap_rows(X, cut_taps, kH, nlive, rows, nullptr, rows, s));
        if (with_drafter && tap_k < 5 && l == tap_layer(tap_k)) {   // DFlash 2 tap k: `mixed` of this read
#if FP4_FLASH_NEXT
            FP4_CUDA(tap_mean(R, dmodel.nvfp4 ? static_cast<void*>(reinterpret_cast<uint16_t*>(dtaps) + tap_k * kH) : dtaps + tap_k * kH, dmodel.nvfp4,
                              kTapLd, nlive, rows, nullptr, rows, s));
#else
            if (dmodel.nvfp4) FP4_CUDA(tap_rows(X, reinterpret_cast<uint16_t*>(dtaps) + tap_k * kH, kTapLd, nlive, rows, nullptr, rows, s));
            else FP4_CUDA(tap_rows(X, dtaps + tap_k * kH, kTapLd, nlive, rows, nullptr, rows, s));
#endif
            count(6, 1);
            ++tap_k;
        }
        if (kind[l] == model::LayerKind::gdn) {
            if (fam & kGdn) {
                const GdnLayer& g = gdn[gdn_index[l]];
                if (g.k8 || g.fused) {
                    FP4_TRY(prodx(g.in, &g.in8, false, X, proj, kGdnProj));
                    count(1, 1);
                } else {
                    FP4_TRY(prodx(g.a, nullptr, false, X, proj + kOffA, kGdnProj));
                    FP4_TRY(prodx(g.b, nullptr, false, X, proj + kOffB, kGdnProj));
                    FP4_TRY(prodx(g.qkv, nullptr, false, X, proj + kOffM, kGdnProj));
                    FP4_TRY(prodx(g.z, nullptr, false, X, proj + kOffZ, kGdnProj));
                    count(1, 4);
                }
                FP4_TRY(stage_mark("linear attention: in"));
                FP4_CUDA(gdn::prep(g.L, rows, s));
                FP4_CUDA(gdn::window(g.L, s));
                FP4_TRY(stage_mark("linear attention: scan"));
                FP4_TRY(round_z(r, gdn::kValue, g.out8, g.out));
                FP4_TRY(prodx(g.out, &g.out8, true, r, Y, kH));
                FP4_TRY(stage_mark("linear attention: out"));
                count(1, x16 && !(g.out8.w && a8 && a8_out) ? 4 : 3);
            }
        } else if (fam & kQsa) {
            const QsaLayer& a = qsa[qsa_index[l]];
            // a part converted to K8 (stage 2) runs prod8, the others their BF16 product
            FP4_TRY(prodx(a.q, &a.q8, false, X, q));
            FP4_TRY(prodx(a.k, &a.k8m, false, X, k));
            FP4_TRY(prodx(a.v, &a.v8, false, X, v));
            FP4_TRY(prodx(a.ik, nullptr, false, X, ik));
            FP4_TRY(stage_mark("attention: q k v"));
            FP4_CUDA(qsa::forward(a.L, rows, s));
            FP4_TRY(stage_mark("attention: cells"));
            if (!a.L.out16) FP4_TRY(round_z(u, qsa::kOut, a.o8, a.o));   // out16: the merge wrote Z16
            FP4_TRY(prodx(a.o, &a.o8, true, u, Y));
            FP4_TRY(stage_mark("attention: out"));
            count(2, x16 && !(a.o8.w && a8 && a8_out) ? 11 : 10);
        }
        FP4_TRY(hc_read(hc_mlp[l], hc::Source::kFold));
        FP4_TRY(stage_mark("hyper-connections"));
        if (debug) FP4_TRY(tap({Wv, taps.w_mlp + 4 * l, 4}));
        if (fam & kMoe) {
            kern::MoeLayer M = moe[l];
            if (debug) M.force = force_dev + kExpertsPerRow * l;
            if (many) {   // moe_prompt equals moe() per row (src/kern/moe README); no route copy (the model view skips wide rounds)
                FP4_CUDA(kern::moe_prompt(M, X, kH, Y, kH, rows, nlive, moe_ps, s));
                count(3, 8);
            } else {
                if ((full || FP4_FLASH_NEXT) && !debug) M.route = route_dev + kExpertsPerRow * l, M.route_ld = kLayers * kExpertsPerRow;   // [row][layer][rank]
#if FP4_FLASH_NEXT
                cpu_mail(M);
#endif
                FP4_CUDA(kern::moe(M, X, kH, Y, kH, rows, nlive, moe_s, s));
                FP4_TRY(stage_mark("experts"));
                count(3, moe_s.a8x ? 8 : 4);   // start (router + top-k + shared gate+up), routed gate+up, down, shared down
            }
            if (xstat_dev && full && !debug && !many)
                FP4_TRY(tap({reinterpret_cast<const float*>(moe_s.idx), reinterpret_cast<float*>(xstat_dev) + l * kMaxWindow * kExpertsPerRow,
                             rows * kExpertsPerRow}));
        }
        if (debug) {
            FP4_TRY(tap({R, taps.R + static_cast<size_t>(l) * kW, kW}, {Y, taps.Y + static_cast<size_t>(l) * kH, kH},
                        {moe_s.w, taps.wts + kExpertsPerRow * l, kExpertsPerRow}));
            FP4_TRY(tap({reinterpret_cast<const float*>(moe_s.idx), taps.idx + kExpertsPerRow * l, kExpertsPerRow}));
        }
        if (l == 0 && (fam & kPle)) {
            ple::Gather g = ple_gather;
            g.rows = ctl_gpu->prow, g.nrows = nlive, g.e = ple_e;
            FP4_CUDA(ple::gather_rows(g, rows, s));
            if (many) {   // (mix_rows above 32 rows: sub-chunks of ring_rows - 9 rows through the slot's ring, same bits)
                FP4_CUDA(kern::prod_rows(ple_key, kern::XFmt::x16, ple_e, kH, ple_K, kW, rows, nlive, s));
                FP4_CUDA(kern::prod_rows(ple_value, kern::XFmt::x16, ple_e, kH, ple_V, kH, rows, nlive, s));
            } else {
                FP4_CUDA(kern::prod(ple_key, kern::XFmt::x16, ple_e, kH, ple_K, kW, rows, nlive, s));
                FP4_CUDA(kern::prod(ple_value, kern::XFmt::x16, ple_e, kH, ple_V, kH, rows, nlive, s));
            }
            ple::Mix m = ple_mix;
            m.rows = ctl_gpu->prow, m.nrows = nlive;
            FP4_CUDA(ple::mix_rows(m, rows, s));
            FP4_TRY(stage_mark("PLE"));
            count(4, 4);
        }
    }
    if (full) {
        FP4_TRY(hc_read(hc_mixer, hc::Source::kFold));
        FP4_TRY(stage_mark("hyper-connections"));
        if (debug) FP4_TRY(tap({X, taps.h, kH}));
        if (fam & kHead) {
            kern::HeadOut ho;
            ho.logits = logits, ho.ldl = kVocab;
            ho.argmax = head_dev->argmax, ho.max_logit = head_dev->max_logit, ho.lse = head_dev->lse;
            ho.top_id = head_dev->top_id, ho.top_logit = head_dev->top_logit, ho.top_logprob = head_dev->top_logprob;
            if (many) {   // the head in 32-row slices: a row's bits never depend on the other rows (head2.h)
                // The approximate head's screen (286 MB) once for all rows, not once per slice: the same y per row
                // (head2_screen_rows), then each slice skips its own screen product.
                const bool screened = (stage2g & kStageHead) && head2m.approx > 0 && head_x16w;
                if (screened)
                    FP4_CUDA(kern::head2_screen_rows(head2m, X, kH, rows, nlive, logits, kVocab, head_x16w, s));
                for (int g = 0; g * 32 < rows; ++g) {
                    const size_t r0 = static_cast<size_t>(g) * 32;
                    kern::HeadOut hs = ho;
                    hs.logits = logits + r0 * kVocab;
                    hs.argmax = head_dev->argmax + r0, hs.max_logit = head_dev->max_logit + r0, hs.lse = head_dev->lse + r0;
                    hs.top_id = head_dev->top_id + r0 * kTopK, hs.top_logit = head_dev->top_logit + r0 * kTopK;
                    hs.top_logprob = head_dev->top_logprob + r0 * kTopK;
                    if (stage2g & kStageHead)
                        FP4_CUDA(kern::head2(head2m, kern::XFmt::f32, X + r0 * kH, kH, 32, &ctl_gpu->hn[g], kTopK,
                                             ctl_gpu->hk + r0, ctl_gpu->hfull + r0, hs, nullptr, head_scratch, s, true,
                                             screened));
                    else
                        FP4_CUDA(kern::head(lm_head, kern::XFmt::f32, X + r0 * kH, kH, 32, &ctl_gpu->hn[g], kTopK, hs,
                                            head_scratch, s));
                }
                count(5, rows / 32 * (screened ? 9 : 10) + (screened ? 2 : 0));
            } else if (stage2g & kStageHead) {
                if (debug)
                    FP4_CUDA(kern::head2_full(head2m, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ho, head_scratch, s, true,
                                              ctl_gpu->hfull));
                else
                    FP4_CUDA(kern::head2(head2m, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ctl_gpu->hk, ctl_gpu->hfull, ho,
                                         nullptr, head_scratch, s));
                count(5, head2m.approx ? 10 : 9);
            } else {
                FP4_CUDA(kern::head(lm_head, kern::XFmt::f32, X, kH, rows, nlive, kTopK, ho, head_scratch, s));
                count(5, 3);
            }
            FP4_TRY(stage_mark("head"));
            if (!debug) {
                AcceptArgs a;
                a.slots = ctl_gpu->acc, a.max_slots = ws, a.ids = ctl_gpu->ids;
                a.argmax = head_dev->argmax, a.top_id = head_dev->top_id, a.top_logit = head_dev->top_logit;
                a.history = history_dev, a.ld_history = opt.max_context;
                a.gdn_keep = &ctl_gpu->gslot[0].keep, a.gdn_stride = sizeof(gdn::Slot) / 4;
                a.qsa_keep = &ctl_gpu->qslot[0].keep, a.qsa_stride = sizeof(qsa::Slot) / 4;
                a.out = acc_dev;
                if (drafter || mtp) a.ring_end = ring_end, a.draft_slot = dslot, a.qtab = qtab;
                a.gdn_take = &ctl_gpu->gslot[0].take, a.qsa_take = &ctl_gpu->qslot[0].take;
                a.drow = reinterpret_cast<int32_t*>(ctl_gpu->drow);
                FP4_CUDA(accept(a, s));
                count(5, 1);
                if (tree)   // a kept leaf's PLE ring row into its slot's ring
                    FP4_CUDA(leaf_ring(ctl_gpu->leaf, &ctl_gpu->nl, leaf_cap, ring, ring_rows, kW, true,
                                       &ctl_gpu->qslot[0].take, sizeof(qsa::Slot) / 4, s));
            }
        }
        // No GDN commit here: the kept rows are replayed by the slot's next window (lazy commit, README) or a flush.
    }
    if (fam & kQsa) {
        // TAIL commit; it reads keep (written by the accept) after griddepcontrol.wait (src/kern/qsa README).
        qsa::Commit cm{ctl_gpu->qslot, ws, tail, rwin, qsa::scratch_rwin(rows_max), leaf_kv, qsa::kLeafKvBytes, kv_base,
                       pages_dev, ld_pages, kv8};
        cm.ikey16 = ikey16, cm.ikey16_leaf = kv_pages;   // Key16: a kept leaf's copy too
        FP4_CUDA(qsa::commit(cm, s));
        FP4_TRY(stage_mark("accept and commit"));
        count(2, 1);
    }
#if FP4_FLASH_NEXT
    if (mtp && !debug && (fam & kDraft)) FP4_TRY(record_mtp(rows, full, draft_slots));
#endif
    if (with_drafter) {
        // DFlash 2 ring commit of the window's rows (A11): in a round only rows below ring_end (the kept ones) land;
        // the prompt form keeps every row.
        // A wide round commits in 32-row slices (kDraftMaxCommit; rows are independent and gated by ring_end).
        for (int c = 0; c * kern::kDraftMaxCommit < rows; ++c) {
            const int r0 = c * kern::kDraftMaxCommit, nc = std::min(rows - r0, kern::kDraftMaxCommit);
            const int* cnt = many ? &ctl_gpu->dcn[c] : &ctl_gpu->dc_n;
            if (dmodel.nvfp4)   // f16 taps: the fc product reads them once per CTA (src/kern/draft "Many-row products")
                FP4_CUDA(kern::draft_commit(dmodel, rings, reinterpret_cast<const uint16_t*>(dtaps) + static_cast<size_t>(r0) * kTapLd,
                                            kTapLd, ctl_gpu->drow + r0, nc, cnt, full ? ring_end : nullptr, draft_scratch, s));
            else
                FP4_CUDA(kern::draft_commit(dmodel, rings, dtaps + static_cast<size_t>(r0) * kTapLd, kTapLd, ctl_gpu->drow + r0,
                                            nc, cnt, full ? ring_end : nullptr, draft_scratch, s));
        }
        FP4_TRY(stage_mark("drafts: rows of the window"));
        count(6, 13);
        // The block for the first draft_slots slots' new anchors -> drafts and shares (mapped): one draft_round call
        // for all of them (src/kern/draft: above 4 slots its products run as tiles, each weight read once), the live
        // count from ds_n.
        if (full && draft_slots > 0) {
            kern::DraftOut o{dout_ids_dev, dout_q_dev, dout_alt_dev, dout_altq_dev, ctl_gpu->dsamp, qtab};
            FP4_CUDA(kern::draft_round(dmodel, rings, reinterpret_cast<const kern::DraftSlot*>(dslot), draft_slots,
                                       &ctl_gpu->ds_n, o, draft_scratch, s));
            FP4_TRY(stage_mark("drafts: the block"));
            count(6, 92);
        }
    }
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

#if FP4_FLASH_NEXT
// The MTP block after a round (mtp.h: A, and with `drafted` slots B and S). R holds the streams before the final mixer: the
// round's last read has folded the last layer's experts into them.
Result<void> Core::Impl::record_mtp(int rows, bool full, int drafted) {
    static_assert(kVocab == 248320 && kMtpMaxDrafts == kDraftCount && kMtpMaxSlots == kWS && kMtpMaxRows == kRows);
    using kern::XFmt;
    cudaStream_t s = stream.get();
    const int* nlive = &ctl_gpu->nrows;
    const int D = std::min(drafted, ws), layer = qsa::kLayers, steps = mtp_steps(drafted);
    MtpPlan p;
    p.nrows = nlive, p.ids = ctl_gpu->ids, p.slots = ctl_gpu->qslot, p.max_slots = ws;
    p.anchor = dslot, p.host_next = full ? nullptr : ctl_gpu->mnext;
    p.drafted = D, p.n_drafted = &ctl_gpu->ds_n;
    FP4_CUDA(mtp_plan(p, mt, s));
    // the streams of the next step from those before the mixer (h) and the token that follows
    auto enter = [&](const float* h, const int32_t* next, const int32_t* n, const int32_t* n4, int cap, float* to) -> Result<void> {
        FP4_CUDA(mtp_in({h, mtp_wh, mtp_we, embed, next, n, mxh, mxe, nullptr}, cap, s));
        FP4_CUDA(kern::prod_rows(mtp_fh, XFmt::x16, mxh, kH, to, kH, 4 * cap, n4, s));
        FP4_CUDA(kern::prod_rows(mtp_fe, XFmt::x16, mxe, kH, mE, kH, cap, n, s));
        FP4_CUDA(mtp_add(to, mE, n, cap, s));
        return {};
    };
    auto read = [&](const hc::Module& m, hc::Source src, float* r, const float* y, float* w_io, float* x, const int32_t* n, int cap) -> Result<void> {
        hc::Read rd{};
        rd.m = m, rd.src = src, rd.R = r, rd.y = y, rd.w_in = w_io, rd.emb = embed, rd.ids = ctl_gpu->ids, rd.ids_stride = 1;
        rd.mixed = x, rd.w_out = w_io, rd.nrows = n, rd.work = hc_work;
        return gpu::check(hc::read_window(rd, cap, s), "hc::read_window (MTP)");
    };
    auto prod = [&](const kern::ProdMatrix& m, const float* x, float* y, const int32_t* n, int cap) -> Result<void> {
        return gpu::check(kern::prod(m, XFmt::f32, x, m.K, y, m.M, cap, n, s), "prod (MTP)");
    };
    auto commit = [&](const qsa::Slot* slots, int n, float* to) -> Result<void> {
        qsa::Commit cm{slots, n, to, mtp_q.L.rwin, 0};
        cm.kv8 = kv8, cm.first = layer, cm.count = 1;
        return gpu::check(qsa::commit(cm, s), "qsa::commit (MTP)");
    };
    // a prompt window has no final read: the last layer's experts are still to be folded into its streams
    if (!full) FP4_TRY(read(hc_mixer, hc::Source::kFold, R, Y, Wv, X, nlive, rows));
    // A: every row of the window
    FP4_TRY(enter(R, mt->next, nlive, &mt->n4, rows, mR));
    FP4_TRY(read(mtp_attn, hc::Source::kStreams, mR, nullptr, Wv, X, nlive, rows));
    FP4_TRY(prod(mtp_q.k, X, k, nlive, rows));
    FP4_TRY(prod(mtp_q.v, X, v, nlive, rows));
    FP4_TRY(prod(mtp_q.ik, X, ik, nlive, rows));
    {
        qsa::Layer L = mtp_q.L;
        L.slots = mt->a, L.max_slots = ws;
        L.qn = nullptr, L.iq = nullptr, L.hist = nullptr;   // keys and values only
        FP4_CUDA(qsa::prep(L, rows, s));
        FP4_TRY(commit(mt->a, ws, tail));
    }
    FP4_TRY(stage_mark("drafts: keys of the window"));
    if (D < 1) return {};
    // B: the last kept row of each drafted slot; then S, a row per further draft
    FP4_CUDA(mtp_pick(mt, mR, X, Wv, mRb, mXb, mWb, D, s));
    const int32_t* nd = &mt->nd;
    for (int j = 0; j < steps; ++j) {
        if (j) {
            FP4_TRY(enter(mRb, mt->draft, nd, &mt->nd4, D, mRb));
            FP4_TRY(read(mtp_attn, hc::Source::kStreams, mRb, nullptr, mWb, mXb, nd, D));
        }
        if (j == 1) FP4_CUDA(mtp_tail_copy(mt, tail, mtail, D, s));   // the guesses' index keys stay out of the slots' own
        FP4_TRY(stage_mark("drafts: in and hyper-conn."));
        FP4_TRY(prod(mtp_q.q, mXb, q, nd, D));
        FP4_TRY(prod(mtp_q.k, mXb, k, nd, D));
        FP4_TRY(prod(mtp_q.v, mXb, v, nd, D));
        FP4_TRY(prod(mtp_q.ik, mXb, ik, nd, D));
        qsa::Layer L = mtp_q.L;
        L.slots = mt->step[j], L.max_slots = D, L.tail = j ? mtail : tail;
        FP4_CUDA(qsa::forward(L, D, s));
        if (j == 0 || j + 1 < steps) FP4_TRY(commit(mt->step[j], D, L.tail));
        FP4_TRY(prod(mtp_q.o, u, mYb, nd, D));
        FP4_TRY(stage_mark("drafts: attention"));
        FP4_TRY(read(mtp_mlp, hc::Source::kFold, mRb, mYb, mWb, mXb, nd, D));
        FP4_TRY(stage_mark("drafts: in and hyper-conn."));
        kern::MoeLayer M = mtp_moe;
        M.route = mroute_dev + static_cast<size_t>(j) * kMtpMaxSlots * kExpertsPerRow, M.route_ld = kExpertsPerRow;
        cpu_mail(M);
        FP4_CUDA(kern::moe(M, mXb, kH, mYb, kH, D, nd, moe_s, s));
        FP4_TRY(stage_mark("drafts: experts"));
        FP4_TRY(read(mtp_mixer, hc::Source::kFold, mRb, mYb, mWb, mXb, nd, D));
        FP4_TRY(stage_mark("drafts: in and hyper-conn."));
        kern::HeadOut ho;
        ho.logits = mlogits, ho.ldl = kVocab;
        ho.argmax = mhead->argmax, ho.max_logit = mhead->max_logit, ho.lse = mhead->lse;
        if (mhead4) {
            static_assert(kMtpBest <= kTopK);
            ho.top_id = mhead->top_id, ho.top_logit = mhead->top_logit, ho.top_logprob = mhead->top_logprob;
            FP4_CUDA(kern::prod(mtp_lm, XFmt::f32, mXb, kH, mlogits, kVocab, D, nd, s));
            FP4_CUDA(kern::head_select(D, nd, kMtpBest, ho, head_scratch, s));
            FP4_CUDA(mtp_rescore(static_cast<const uint16_t*>(lm_head), mXb, mhead->top_id, nd, mhead->argmax, D, s));
        } else {
            FP4_CUDA(kern::head(lm_head, XFmt::f32, mXb, kH, D, nd, 0, ho, head_scratch, s));
        }
        FP4_CUDA(mtp_out(mt, mhead->argmax, mhead->max_logit, mhead->lse, dout_ids_dev, dout_q_dev, kDraftCount, j, D, s));
        FP4_TRY(stage_mark("drafts: head"));
    }
    return {};
}

// The block's experts into their places on the card and in RAM (the loader leaves them out: the checkpoint has them in FP8).
Result<void> Core::Impl::mtp_experts() {
    const load::LoadPlan& pl = w->plan();
    const std::filesystem::path file = std::filesystem::path(opt.model_dir) / "nibbler-mtp-experts.bin";
    uint8_t* const all = static_cast<uint8_t*>(pl.regions[pl.expert_card].ptr);
    auto got = load::load_mtp_experts(pl.main, pl.config, file, [&](int e, const uint8_t* block) -> Result<void> {
        const int i = kLayers * kern::kMoeExperts + e;
        const ExpertMover::Place at = mover ? mover->place(i) : ExpertMover::Place{true, i};
        if (at.card) FP4_CUDA(cudaMemcpy(mover ? expert_at(at, true) : all + static_cast<size_t>(i) * kExpertBytes, block, kExpertBytes, cudaMemcpyHostToDevice));
        else std::memcpy(expert_at(at, true), block, kExpertBytes);
        return {};
    });
    if (!got) return fail_with("the MTP block's experts", got.error());
    if (got->block_bytes != kExpertBytes) return fail("an expert of the MTP block has {} bytes, its kernel reads {}", got->block_bytes, kExpertBytes);
    std::vector<float> s2(got->gu2);
    s2.insert(s2.end(), got->dn2.begin(), got->dn2.end());
    FP4_CUDA(cudaMemcpy(ms2, s2.data(), s2.size() * 4, cudaMemcpyHostToDevice));
    FP4_CUDA(cudaDeviceSynchronize());
    mtp_note = std::format("up to {} drafts per round, its experts {} in {:.1f} s{}", mtp, got->converted ? "converted from FP8" : "read from nibbler-mtp-experts.bin",
                           got->seconds, got->note.empty() ? "" : " (" + got->note + ")");
    return {};
}
#endif

// One prompt chunk of `rows` = the bucket's capacity (design A16): layer by layer over the whole chunk with the chunk
// kernels (hc::read_chunk, prod_rows tiles, gdn::chunk, qsa::prompt, moe_prompt, PLE gather_rows / mix_rows), every
// row kept, no head; then the TAIL commit. With the drafter, the taps of the rows that belong to the prompt's last
// kDraftReach positions go to taps_ring (ChunkControl::tap_off); record_ring() commits them.
// Layers l0 .. l1 - 1 only: one part of a chunk read in sub-graphs (D8); the streams and the other chunk buffers carry
// the rows from one part to the next, and the TAIL commit runs with the last part.
Result<void> Core::Impl::record_chunk(int rows, int l0, int l1, bool score, bool nv4) {
    // prompt_k8: a matrix with both forms runs its K8 form here (score mode: NVFP4, the windows' form, unless
    // NIBBLER_SCORE_FORM=prompt; nv4: the NVFP4 chunks of short reads, prompt_k8_min); nvfp4(m, m8): this chunk runs m
    // as NVFP4
    const bool pk8 = prompt_k8 && !nv4 && (!score || score_k8);
    // prompt_r16 (README "BF16 streams in K8 prompt chunks"): the K8 chunks keep the streams in BF16 (cR16). Every
    // reader and writer of the streams in this graph takes the same form: the hc reads (hc.h Read::R16) and layer 0's
    // PLE mix (ple.h Mix::R16); cY stays f32 and those same three readers round it to BF16. Nothing of R or y crosses
    // a chunk's border (the next chunk starts from the embedding), only the part graphs of one chunk carry them.
    const bool r16 = prompt_r16 && pk8;
    if (!r16 && cr16_only) return fail("record_chunk: f32 streams in a BF16-sized buffer (prompt_r16)");
    cudaStream_t s = stream.get();
    const int* nlive = &cctl_gpu->nrows;
    static_assert(sizeof(ChunkControl) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(cctl_dev), reinterpret_cast<int32_t*>(cctl_gpu),
                        static_cast<int>(sizeof(ChunkControl) / 4), s));
    // PLE gather beside layer 0 (README "PLE gather beside layer 0"): it reads only the control copy's rows and live
    // count, and writes only cple_e, which nothing reads before layer 0's key product, where the branch joins. Only
    // a graph that holds layer 0 (l0 == 0: whole chunks, score chunks, the first part); its first kernel waits for
    // the whole control copy (no PDL edge: its dependency comes through an event).
    ple::Gather pg = ple_gather;
    pg.rows = cctl_gpu->prow, pg.nrows = nlive, pg.e = cple_e;
    const bool ple_branch = l0 == 0 && ple_ctas > 0;
    if (ple_branch) {
        FP4_CUDA(cudaEventRecord(ple_ev.fork, s));
        FP4_CUDA(cudaStreamWaitEvent(ple_side.get(), ple_ev.fork, 0));
        FP4_CUDA(ple::gather_grid(pg, rows, ple_ctas, ple_side.get(), false));
        FP4_CUDA(cudaEventRecord(ple_ev.join, ple_side.get()));
    }
    FP4_TRY(stage_mark("control"));
    kern::MoePromptScratch moe_ps = this->moe_ps;   // with the marks of the experts' steps, when the stages are timed
    if (st_times.live)
        moe_ps.mark = [](void* to, const char* name) { return static_cast<Impl*>(to)->stage_mark(name) ? cudaSuccess : cudaErrorUnknown; },
        moe_ps.mark_to = this;
    using kern::XFmt;
    // The read writes `mixed` already rounded for the products that read it (hc::Read::mixed_bf16 / mixed_f16, the
    // same values as prod_round_rows): bf16 rows into cx16 (GDN / QSA input products, the score head) or bf16 + f16
    // rows into the MoE scratch; the f32 rows (cX) only where a tap reads them.
    bool cq8x = false;   // cq8 holds the current hc read's rows
    const uint16_t* cxh = nullptr;   // dense_w4: f16 rows of the current product input (NVFP4 matrices read these)
    auto hc_read = [&](const hc::Module& m, hc::Source src, bool f32, uint16_t* xb, uint16_t* xh) -> Result<void> {
        hc::Read rd{};
        rd.m = m, rd.src = src, rd.R = r16 ? nullptr : cR, rd.y = cY, rd.w_in = cWv, rd.emb = embed;
        rd.R16 = r16 ? cR16 : nullptr;
        rd.hc2 = r16 ? hc2 : 0;   // prompt_hc2: the faster chunk kernels (hc.h Read::hc2)
        rd.emb_x = emb_x;   // image rows: ids >= kVocab (job_fill_chunk)
        rd.ids = cctl_gpu->ids, rd.ids_stride = 1;
        rd.mixed = f32 ? cX : nullptr, rd.w_out = cWv, rd.nrows = nlive, rd.work = hc_cwork;
        rd.mixed_bf16 = xb, rd.mixed_f16 = xh;
        cq8x = false;
        cxh = xh;
        return gpu::check(hc::read_chunk(rd, rows, s), "hc::read_chunk");
    };
    // gate emulation of D3 (NIBBLER_GATE_DFAKE, score mode, K8 chunks): the D3 candidates' input rows (cx16) in the
    // emulated form into dq16 (dfa), and their products on those rows: K8 weights with bf16 activations, or (dfw) the
    // BF16 matrices holding MXFP8 values on the K0 tiles. No row gate behind the scan (the rows are rounded first).
    const bool dfake = score && pk8 && (dfa || dfw);
    const bool dfake8 = dfake && !dfw;   // the K8 products too (mx8, i8g32); with dfw the K8 ones (gdn out_proj) stay D2
    const uint16_t* dfx = dfa ? dq16 : cx16;
    auto fake_rows = [&](int K) -> Result<void> {
        if (!dfa) return {};
        return gpu::check(kern::mx8_fake_rows(dfa, cx16, K, dq16, K, K, rows, nlive, s), "mx8_fake_rows");
    };
    auto prod16 = [&](const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
        if (dfake && dfw && std::find(dfw_m.begin(), dfw_m.end(), m.w) != dfw_m.end()) {
            FP4_TRY(fake_rows(m.K));
            return gpu::check(kern::prod_rows(m, XFmt::x16, dfx, m.K, y, ldy, rows, nlive, s), "prod_rows (dfake)");
        }
        if (m.fmt == kern::WFmt::nvfp4)
            return gpu::check(kern::prod_rows(m, XFmt::x16, cxh, m.K, y, ldy, rows, nlive, s), "prod_rows (w4)");
        return gpu::check(kern::prod_rows(m, XFmt::x16, cx16, m.K, y, ldy, rows, nlive, s), "prod_rows");
    };
    // dense_w4's out_proj / o_proj: gdn::chunk / qsa::prompt wrote their input rows into cx16 as f16(bf16(r / u))
    // (Layer::out16_h), the rows decode makes from the f32 r / u (prod_round_rows_bh); then the K3 tiles
    auto prod4o = [&](const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
        cxh = cx16;
        return prod16(m, y, ldy);
    };
    // K8 reads the same bf16 rows (K0's rounding, k8.h); above k8_loop_rows rows its int8 tiles (no scratch)
    // dense_a8: cx16 quantized once into cq8 / cqs (per hc read, and per GDN r / QSA u), then the int8 tiles
    auto quant8 = [&](int K) -> Result<void> {
        return gpu::check((a8g ? kern::prod8g_quantize : kern::prod8a8_quantize)(XFmt::x16, cx16, K, K, cq8, K, cqs, rows,
                                                                                  nlive, s, true),
                          "prod8a8_quantize");
    };
    auto prod8d = [&](const kern::K8Matrix& m, float* y, int ldy) -> Result<void> {   // dfake: K8 x emulated rows
        FP4_TRY(fake_rows(m.K));
        return gpu::check(kern::prod8_rows(m, dfx, m.K, y, ldy, rows, nlive, s, true, nullptr,
                                           kern::Prod8RowsLaunch{opt.k8_loop_rows}),
                          "prod8_rows (dfake)");
    };
    auto prod8x = [&](const kern::K8Matrix& m, float* y, int ldy) -> Result<void> {
        if (dfake8) return prod8d(m, y, ldy);
        if (a8) {
            if (!cq8x) FP4_TRY(quant8(m.K));
            cq8x = true;
            return gpu::check((a8g ? kern::prod8g_rows : kern::prod8a8_rows)(m, cq8, m.K, cqs, y, ldy, rows, nlive, s, true,
                                                                             kern::Prod8RowsLaunch{opt.k8_loop_rows}, nullptr),
                              "prod8a8_rows");
        }
        return gpu::check(kern::prod8_rows(m, cx16, m.K, y, ldy, rows, nlive, s, true, nullptr,
                                           kern::Prod8RowsLaunch{opt.k8_loop_rows}),
                          "prod8_rows");
    };
    // the out_proj / o_proj input (r / u in cx16): a new quantization
    auto prod8o = [&](const kern::K8Matrix& m, float* y, int ldy) -> Result<void> {
        if (dfake8) return prod8d(m, y, ldy);
        FP4_TRY(quant8(m.K));
        cq8x = false;
        return gpu::check((a8g ? kern::prod8g_rows : kern::prod8a8_rows)(m, cq8, m.K, cqs, y, ldy, rows, nlive, s, true,
                                                                         kern::Prod8RowsLaunch{opt.k8_loop_rows}, nullptr),
                          "prod8a8_rows (out)");
    };
    // NIBBLER_W4_HESS (hess_init): H += X^T X of the bf16 rows in cx16 (the layer's input, which = 0, or the input of
    // its out_proj / o_proj, which = 1) or in the MoE scratch (the shared expert's xb, which = 2, and hs, which = 3)
    auto hacc = [&](int l, int which, int K, const uint16_t* x = nullptr) -> Result<void> {
        if (hess.empty()) return {};
        const int i = hess_at[l][which];
        if (i < 0) return {};
        return gpu::check(hess_accum(x ? x : cx16, K, K, nlive, rows, hess[i].H, hess_n + i, s), "hess_accum");
    };
    int tap_k = 0;
    while (tap_k < 5 && tap_layer(tap_k) < l0) ++tap_k;
    auto nvfp4 = [&](const kern::ProdMatrix& m, const kern::K8Matrix& m8) {
        return m.fmt == kern::WFmt::nvfp4 && !(pk8 && m8.w);
    };
    const kern::K8Matrix no8{};
    // The dead end (README "Dead end of layer 39"): without the head (score mode) nothing reads the streams cR, the
    // block outputs cY or the MoE scratch after a chunk graph that ends with the last layer (the next chunk starts
    // from the embedding, the taps are layers 20..36, PLE folds after layer 0). So the last attention layer only
    // writes its K, V cells, raw index keys and group keys (qsa::prep's KV-only form, the same kernel and bits as
    // qsa::prompt's prep) and skips q, the attention output, o_proj, the MLP read and the MoE block. Kept whole while
    // NIBBLER_W4_HESS collects (hacc reads u, xb and hs).
    const bool tail_dead = dead_tail && !score && l1 == kLayers && hess.empty();
    for (int l = l0; l < l1; ++l) {
        const bool tap = drafter && tap_k < 5 && l == tap_layer(tap_k);
        // dense_w4: the NVFP4 in-projections read f16 rows: a GDN layer's only product is in_proj (f16 into cx16, no
        // bf16 rows); an attention layer's q / k (NVFP4) read f16 rows in the MoE scratch's xh (free until the MLP
        // read), its v / index key (BF16 or K8) the bf16 rows in cx16
        uint16_t *xb = cx16, *xh = nullptr;
        if (kind[l] == model::LayerKind::gdn ? nvfp4(gdn[gdn_index[l]].in, gdn[gdn_index[l]].in8) : false) xb = nullptr, xh = cx16;
        else if (kind[l] != model::LayerKind::gdn) {
            const QsaLayer& a = qsa[qsa_index[l]];
            if (nvfp4(a.q, a.q8) || nvfp4(a.k, a.k8m) || nvfp4(a.v, a.v8) || nvfp4(a.ik, no8)) xh = moe_ps.xh;
        }
        FP4_TRY(hc_read(hc_attn[l], l == 0 ? hc::Source::kEmbed : l == 1 ? hc::Source::kStreams : hc::Source::kFold, tap,
                        xb, xh));
        FP4_TRY(stage_mark("hyper-connections"));
        FP4_TRY(hacc(l, 0, kH));
        if (tap) {
#if FP4_FLASH_NEXT
            if (r16) return fail("DFlash 2 taps need the f32 streams");
            FP4_CUDA(tap_mean(cR, dmodel.nvfp4 ? static_cast<void*>(reinterpret_cast<uint16_t*>(taps_ring) + tap_k * kH) : taps_ring + tap_k * kH,
                              dmodel.nvfp4, kTapLd, nlive, rows, &cctl_gpu->tap_off, kRingTapRows, s));
#else
            if (dmodel.nvfp4)
                FP4_CUDA(tap_rows(cX, reinterpret_cast<uint16_t*>(taps_ring) + tap_k * kH, kTapLd, nlive, rows,
                                  &cctl_gpu->tap_off, kRingTapRows, s));
            else
                FP4_CUDA(tap_rows(cX, taps_ring + tap_k * kH, kTapLd, nlive, rows, &cctl_gpu->tap_off, kRingTapRows, s));
#endif
            ++tap_k;
        }
        if (kind[l] == model::LayerKind::gdn) {
            const GdnLayer& g = gdn[gdn_index[l]];
            if (g.in8.w && !nvfp4(g.in, g.in8)) {
                FP4_TRY(prod8x(g.in8, cproj, kGdnProj));
            } else if (g.fused) {
                FP4_TRY(prod16(g.in, cproj, kGdnProj));
            } else {
                FP4_TRY(prod16(g.a, cproj + kOffA, kGdnProj));
                FP4_TRY(prod16(g.b, cproj + kOffB, kGdnProj));
                FP4_TRY(prod16(g.qkv, cproj + kOffM, kGdnProj));
                FP4_TRY(prod16(g.z, cproj + kOffZ, kGdnProj));
            }
            FP4_TRY(stage_mark("linear attention: in"));
            // out_proj behind the scan (row gate, README "GDN out_proj behind the scan"): the scan publishes its
            // finished rows, the product's first tiles run on the 16 SMs the scan leaves free. The tile paths only
            // (the K8 32-row slices of small chunks wait for the whole scan).
            unsigned* gw = cgate + static_cast<size_t>(gdn_index[l]) * 64;
            // W8A8 out_proj: behind the scan too, through a gated quantization (prod8a8_quantize_gated publishes its
            // progress in words 40..55 of the layer's gate block, its product's exits in word 56); NIBBLER_A8_GATE=0
            // quantizes after the whole scan instead
            const bool o4 = nvfp4(g.out, g.out8);   // prompt_k8: out8 (K8) instead of the NVFP4 out
            const kern::K8Matrix& go8 = o4 ? no8 : g.out8;
            const bool out8 = go8.w && a8 && a8_out;
            // (dense_w4: the NVFP4 tiles behind the gate, prod_rows_gated, on the f16 rows the scan writes)
            const bool gated = gdn_gate && !dfake8 && (!out8 || a8_gate) && rows > (go8.w ? std::max(opt.k8_loop_rows, 32) : 32);
            gdn::Layer Lc = g.Lc;
            if (gated) Lc.done = gw;
            Lc.out16_h = Lc.out16_h && o4;   // the K8 out reads bf16 rows
            // prompt_gdnc: the chunked (WY) form on tensor cores, same Layer, same outputs, other arithmetic; only in
            // the K8 chunks (pk8: reads of prompt_k8_min tokens and more, score mode with NIBBLER_SCORE_FORM=prompt),
            // so short reads keep the windows' bits: a short read in another form changes the text written after it,
            // and the drafter kept 4.5 % fewer tokens per round on the speed test's prompts (prompt_k8_min, README)
            if (gdnc && pk8) FP4_CUDA(gdn::chunk_wy(Lc, s));
            else FP4_CUDA(gdn::chunk(Lc, s));   // r as bf16 rows into cx16 (out16)
            FP4_TRY(stage_mark("linear attention: scan"));
            const kern::RowGate rg{gw, gdn::kHeads, gw + gdn::kHeads};
            if (o4 && !gated) {
                FP4_TRY(prod4o(g.out, cY, kH));
            } else if (out8 && gated) {
                const kern::RowGate qg{gw + 40, 16, gw + 56};
                FP4_TRY(gpu::check((a8g ? kern::prod8g_quantize_gated : kern::prod8a8_quantize_gated)(
                                       cx16, g.out8.K, g.out8.K, cq8, g.out8.K, cqs, rows, nlive, rg, qg, s, true),
                                   "prod8a8_quantize_gated"));
                cq8x = false;
                FP4_TRY(gpu::check((a8g ? kern::prod8g_rows : kern::prod8a8_rows)(g.out8, cq8, g.out8.K, cqs, cY, kH, rows,
                                                                                  nlive, s, true,
                                                                                  kern::Prod8RowsLaunch{opt.k8_loop_rows}, &qg),
                                   "prod8a8_rows (out_proj)"));
            } else if (out8) {
                FP4_TRY(prod8o(g.out8, cY, kH));
            } else if (go8.w) {
                FP4_TRY(gpu::check(kern::prod8_rows(g.out8, cx16, g.out8.K, cY, kH, rows, nlive, s, true, nullptr,
                                                    kern::Prod8RowsLaunch{opt.k8_loop_rows}, gated ? &rg : nullptr),
                                   "prod8_rows (out_proj)"));
            } else if (gated) {
                FP4_TRY(gpu::check(kern::prod_rows_gated(g.out, cx16, g.out.K, cY, kH, rows, nlive, s, true, rg),
                                   "prod_rows_gated (out_proj)"));
            } else {
                FP4_TRY(prod16(g.out, cY, kH));
            }
            FP4_TRY(stage_mark("linear attention: out"));
            FP4_TRY(hacc(l, 1, gdn::kValue));
        } else {
            const QsaLayer& a = qsa[qsa_index[l]];
            auto pq = [&](const kern::K8Matrix& m8, const kern::ProdMatrix& m, float* y, int ldy) -> Result<void> {
                return m8.w && !nvfp4(m, m8) ? prod8x(m8, y, ldy) : prod16(m, y, ldy);
            };
            if (tail_dead && l == kLayers - 1 && !tap) {
                // k, v and the index key as below (the first K8 product quantizes the same cx16 rows q would have)
                FP4_TRY(pq(a.k8m, a.k, cproj + kCk, kGdnProj));
                FP4_TRY(pq(a.v8, a.v, cproj + kCv, kGdnProj));
                FP4_TRY(prod16(a.ik, cproj + kCik, kGdnProj));
                qsa::Layer Lk = a.Lc;
                // KV only: no queries, no index queries; no histogram (it holds ctile rows, qsa::prep zeroes rows_cap)
                Lk.qn = nullptr, Lk.iq = nullptr, Lk.hist = nullptr;
                FP4_CUDA(qsa::prep(Lk, rows, s));
                FP4_TRY(stage_mark("attention: last layer"));
                continue;
            }
            FP4_TRY(pq(a.q8, a.q, cproj + kCq, kGdnProj));
            FP4_TRY(pq(a.k8m, a.k, cproj + kCk, kGdnProj));
            FP4_TRY(pq(a.v8, a.v, cproj + kCv, kGdnProj));
            FP4_TRY(prod16(a.ik, cproj + kCik, kGdnProj));
            FP4_TRY(stage_mark("attention: q k v"));
            const bool o4 = nvfp4(a.o, a.o8);   // prompt_k8: o8 (K8) instead of the NVFP4 o_proj
            qsa::Layer Lc = a.Lc;
            Lc.out16_h = Lc.out16_h && o4;     // the K8 o_proj reads bf16 rows
            Lc.a16 = a16 && pk8;               // prompt_a16: only the K8 chunks (as prompt_gdnc), kv8 pages only
            FP4_CUDA(qsa::prompt(Lc, rows, std::min(ctile, rows), s));   // u as bf16 rows into cx16 (out16)
            FP4_TRY(stage_mark("attention: cells"));
            for (int qi = 0; qi < kQdumpLayers; ++qi)
                if (qdump[qi] && !score && qsa_index[l] == kQdumpLayer[qi])
                    FP4_CUDA(dump_iq(Lc.iq, nlive, rows, &cctl_gpu->qslot[0].pos0, qdump[qi], qdump_rows, s));
            if (o4) FP4_TRY(prod4o(a.o, cY, kH));
            else if (a.o8.w && a8 && a8_out) FP4_TRY(prod8o(a.o8, cY, kH));
            else if (a.o8.w && dfake8) FP4_TRY(prod8d(a.o8, cY, kH));
            else if (a.o8.w) {
                FP4_TRY(gpu::check(kern::prod8_rows(a.o8, cx16, a.o8.K, cY, kH, rows, nlive, s, true, nullptr,
                                                    kern::Prod8RowsLaunch{opt.k8_loop_rows}),
                                   "prod8_rows (o_proj)"));
            } else FP4_TRY(prod16(a.o, cY, kH));
            FP4_TRY(stage_mark("attention: out"));
            FP4_TRY(hacc(l, 1, qsa::kOut));
        }
        FP4_TRY(hc_read(hc_mlp[l], hc::Source::kFold, false, moe_ps.xb, moe_ps.xh));
        FP4_TRY(stage_mark("hyper-connections"));
        FP4_TRY(hacc(l, 2, kH, moe_ps.xb));
        if (score) {   // score mode (A7): routing given per row (or its own), the experts used recorded
            kern::MoeLayer M = moe[l];
            M.force = sio_dev.force + static_cast<size_t>(l) * chunk_cap * 8;
            M.a4 = k4x2 && pk8;
            FP4_CUDA(kern::moe_prompt(M, moe_ps.xb, moe_ps.xh, kH, cY, kH, rows, nlive, moe_ps, s));
            FP4_CUDA(copy_words(moe_ps.idx, sio_dev.experts + static_cast<size_t>(l) * chunk_cap * 8, rows * 8, s));
        } else {
            kern::MoeLayer M = moe[l];
            M.a4 = k4x2 && pk8;   // prompt_k4x2: the K8 chunks only (README "k4x2 routed experts in K8 prompt chunks")
#if FP4_FLASH_NEXT
            if (croute_dev) M.route = croute_dev + static_cast<size_t>(l) * kExpertsPerRow, M.route_ld = kLayers * kExpertsPerRow;
            if (xcount_dev) M.counts = xcount_dev + static_cast<size_t>(l) * kern::kMoeExperts;
            if (rec_stage) M.where = xstage + static_cast<size_t>(l) * kern::kMoeExperts;
#endif
            FP4_CUDA(kern::moe_prompt(M, moe_ps.xb, moe_ps.xh, kH, cY, kH, rows, nlive, moe_ps, s));
        }
        FP4_TRY(hacc(l, 3, kern::kMoeInner, moe_ps.hs));   // the shared expert's hs (bf16 for the K8 one)
        if (l == 0) {
            // the join: the key product is the first reader of cple_e; launched without PDL there, so both of its
            // parents (layer 0's last kernel, the gather) end before it starts. The value product after it waits
            // for it, so for the gather too.
            if (ple_branch) FP4_CUDA(cudaStreamWaitEvent(s, ple_ev.join, 0));
            else FP4_CUDA(ple::gather_rows(pg, rows, s));
            FP4_CUDA(kern::prod_rows(ple_key, XFmt::x16, cple_e, kH, cple_K, kW, rows, nlive, s, !ple_branch));
            FP4_CUDA(kern::prod_rows(ple_value, XFmt::x16, cple_e, kH, cple_V, kH, rows, nlive, s));
            ple::Mix m = ple_mix;
            m.rows = cctl_gpu->prow, m.nrows = nlive;
            m.R = r16 ? nullptr : cR, m.y = cY, m.w_in = cWv, m.K = cple_K, m.V = cple_V;
            m.R16 = r16 ? cR16 : nullptr;   // prompt_r16: the hc reads' BF16 streams
            m.pring = cple_ring, m.pring_rows = cple_ring_rows;   // a chunk is one sequence, consecutive positions
            FP4_CUDA(ple::mix_rows(m, rows, s));
            FP4_TRY(stage_mark("PLE"));
        }
    }
#if FP4_FLASH_NEXT
    if (mtp && l1 == kLayers && !score) {
        // The MTP block's keys and values (mtp.h, A): the streams after the last layer's experts, then its attention's inputs.
        // Every buffer in cproj (65.9 KB per row) is free here; the reads' workspace lies there too, so nothing stays across one.
        FP4_TRY(hc_read(hc_mixer, hc::Source::kFold, false, cx16, nullptr));   // for the fold; its rows are not used
        const size_t C = static_cast<size_t>(chunk_cap);
        uint16_t* const xh = reinterpret_cast<uint16_t*>(cproj);
        uint16_t* const xe = xh + 4 * C * kH;
        float* const e = reinterpret_cast<float*>(xe + C * kH);
        static_assert(4 * kH * 2 + kH * 2 + kH * 4 <= kGdnProj * 4);
        FP4_CUDA(mtp_in({cR, mtp_wh, mtp_we, embed, cctl_gpu->next, nlive, xh, xe, nullptr}, rows, s));
        FP4_CUDA(kern::prod_rows(mtp_fh, XFmt::x16, xh, kH, cR, kH, 4 * rows, &cctl_gpu->n4, s));
        FP4_CUDA(kern::prod_rows(mtp_fe, XFmt::x16, xe, kH, e, kH, rows, nlive, s));
        FP4_CUDA(mtp_add(cR, e, nlive, rows, s));
        FP4_TRY(hc_read(mtp_attn, hc::Source::kStreams, false, cx16, nullptr));
        FP4_TRY(prod16(mtp_q.k, cproj + kCk, kGdnProj));
        FP4_TRY(prod16(mtp_q.v, cproj + kCv, kGdnProj));
        FP4_TRY(prod16(mtp_q.ik, cproj + kCik, kGdnProj));
        qsa::Layer Lk = mtp_q.Lc;
        Lk.qn = nullptr, Lk.iq = nullptr, Lk.hist = nullptr;   // keys and values only
        FP4_CUDA(qsa::prep(Lk, rows, s));
    }
#endif
    if (l1 == kLayers) {
        // a snapshot point inside this chunk (ChunkControl::snap > 0): its TAIL, from the slot's TAIL before the
        // commit below changes it (the GDN states were stored by gdn::chunk)
        if (stage_snap && !score)
            FP4_CUDA(snapshot_tail(&cctl_gpu->snap, &cctl_gpu->qslot[0].pos0, &cctl_gpu->qslot[0].state, tail, crwin,
                               qsa::scratch_rwin(chunk_cap), stage_snap + static_cast<size_t>(kGdnLayers) * gdn::kStateFloats, s));
        qsa::Commit cm{cctl_gpu->qslot, 1, tail, crwin, qsa::scratch_rwin(chunk_cap)};
        cm.kv8 = kv8;
        if (mtp && !score) cm.count = qsa::kPoolLayers;
        FP4_CUDA(qsa::commit(cm, s));
    }
    if (score) {
        // Score mode (A7): the final mixer and the canonical head product on every row (the decode path's bits,
        // A1), in blocks of kScoreBlock rows, then the selection. The place to wire a stage-2 head (kStageHead).
        // f32 rows too when the stage-2 head reads them (cX below; merge of prompt-x16 and gate-audit)
        FP4_TRY(hc_read(hc_mixer, hc::Source::kFold, (stage2g & kStageHead) != 0, cx16, nullptr));
        const kern::ProdMatrix head = kern::head_matrix(lm_head);
        for (int b = 0; b * kScoreBlock < rows; ++b) {
            const int hb = std::min(kScoreBlock, rows - b * kScoreBlock);
            const int32_t* bl = sio_dev.ctl + 1 + b;
            const uint16_t* xb = cx16 + static_cast<size_t>(b) * kScoreBlock * kH;
            if (stage2g & kStageHead) {   // the stage-2 head's full two-plane pass (the decode path's full rows)
                // from the f32 rows, as decode: the head rounds them once to f16. The bf16 rows of cx16 would be
                // rounded twice (f32 -> bf16 -> f16) and give other logits than decode (A1; gate_probe identity)
                const float* xf = cX + static_cast<size_t>(b) * kScoreBlock * kH;
                kern::HeadOut ho;
                ho.ldl = kVocab;
                ho.argmax = head_dev->argmax, ho.max_logit = head_dev->max_logit, ho.lse = head_dev->lse;
                ho.top_id = head_dev->top_id, ho.top_logit = head_dev->top_logit, ho.top_logprob = head_dev->top_logprob;
                kern::Head2 hx = head2m;   // score mode wants exact log-probabilities: never the approximate head
                hx.approx = 0, hx.screen = {};
                for (int g = 0; g * 32 < hb; ++g) {
                    ho.logits = slogits + static_cast<size_t>(g) * 32 * kVocab;
                    FP4_CUDA(kern::head2_full(hx, XFmt::f32, xf + static_cast<size_t>(g) * 32 * kH, kH,
                                              std::min(32, hb - 32 * g), sio_dev.ctl + kScoreSub + b * (kScoreBlock / 32) + g,
                                              1, ho, head_scratch, s));
                }
            } else {
                FP4_TRY(gpu::check(kern::prod_rows(head, XFmt::x16, xb, kH, slogits, kVocab, hb, bl, s), "prod_rows (head)"));
            }
            const size_t r0 = static_cast<size_t>(b) * kScoreBlock, k0 = r0 * kScoreTop;
            ScoreArgs sa;
            sa.logits = slogits, sa.ldl = kVocab, sa.vocab = kVocab, sa.ncap = hb, sa.n_live = bl;
            sa.next = sio_dev.next + r0, sa.has_gather = sio_dev.ctl, sa.gather = sio_dev.gather + k0;
            sa.top_id = sio_dev.top_id + k0, sa.top_lp = sio_dev.top_lp + k0, sa.rest = sio_dev.rest + r0;
            sa.next_lp = sio_dev.next_lp + r0, sa.g_lp = sio_dev.g_lp + k0, sa.g_rest = sio_dev.g_rest + r0;
            FP4_CUDA(score_select(sa, s));
        }
    }
    FP4_TRY(stage_mark("commit"));
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

// The DFlash 2 ring commit after a chunked prompt: `calls` commits of 32 rows of taps_ring (rows and live counts
// from the mapped RingControl).
Result<void> Core::Impl::record_ring(int calls) {
    cudaStream_t s = stream.get();
    static_assert(sizeof(RingControl) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(rctl_dev), reinterpret_cast<int32_t*>(rctl_gpu),
                        static_cast<int>(sizeof(RingControl) / 4), s));
    constexpr int kc = kern::kDraftMaxCommit;
    for (int c = 0; c < calls; ++c) {
        if (dmodel.nvfp4)
            FP4_CUDA(kern::draft_commit(dmodel, rings, reinterpret_cast<const uint16_t*>(taps_ring) + static_cast<size_t>(c) * kc * kTapLd,
                                        kTapLd, rctl_gpu->drow + c * kc, kc, &rctl_gpu->cnt[c], nullptr, draft_scratch, s));
        else
            FP4_CUDA(kern::draft_commit(dmodel, rings, taps_ring + static_cast<size_t>(c) * kc * kTapLd, kTapLd,
                                        rctl_gpu->drow + c * kc, kc, &rctl_gpu->cnt[c], nullptr, draft_scratch, s));
    }
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

// The lazy GDN commit's flush: the window kernel of every GDN layer on the FlushControl entries (nrows 0: they only
// replay their pending rows into S and hist).
Result<void> Core::Impl::record_flush() {
    cudaStream_t s = stream.get();
    static_assert(sizeof(FlushControl) % 4 == 0);
    FP4_CUDA(copy_words(reinterpret_cast<const int32_t*>(fctl_dev), reinterpret_cast<int32_t*>(fctl_gpu),
                        static_cast<int>(sizeof(FlushControl) / 4), s));
    for (const GdnLayer& g : gdn) FP4_CUDA(gdn::window(g.Lf, s));
    FP4_CUDA(gpu::enqueue_done(s, done.device_ptr(), 1, true));
    return {};
}

Result<void> Core::Impl::flush(int s) {
    int n = 0;
    for (int i = 0; i < opt.slots; ++i) {
        SlotState& st = slot[static_cast<size_t>(i)];
        if ((s >= 0 && i != s) || st.pkeep <= 0) continue;
        fctl->gslot[n++] = gdn::Slot{0, 0, i, 0, 0, 0, 0, stage_buf ^ 1, st.pkeep, st.prow0, st.palt, {}};
    }
    if (n == 0) return {};
    for (int i = n; i < opt.slots; ++i) fctl->gslot[i] = gdn::Slot{};
    FP4_TRY(launch(g_flush));
    for (int i = 0; i < opt.slots; ++i)
        if (s < 0 || i == s) slot[static_cast<size_t>(i)].pkeep = 0;
    return {};
}

Result<void> Core::Impl::launch(const gpu::Graph& g, double timeout_ms) {
    done.reset(0);
    std::atomic_thread_fence(std::memory_order_seq_cst);   // the control block is written before the launch
    const auto t0 = Clock::now();
    FP4_TRY(g.launch(stream.get()));
    const auto t1 = Clock::now();
    auto waited = done.wait(1, stream.get(), timeout_ms);
    launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    wait_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();
    return waited;
}

// Writes the row table of a window into the mapped control block; returns the number of rows.
Result<int> Core::Impl::fill(std::span<const WindowIn> in, Mode mode) {
    if (in.empty() || in.size() > static_cast<size_t>(kWS)) return fail("a window holds 1..{} slots, not {}", kWS, in.size());
    Control& c = *ctl;
    int n = 0, nl = 0;
    // a wide copy round (CoreOptions::wide): one decode slot without leaves or speculative acceptance may hold up to
    // rows_max rows; every other window at most kMaxWindow
    const bool wide_ok = wide > 0 && in.size() == 1 && mode == Mode::decode && in[0].leaves.empty() &&
                         !(in[0].spec & kSpecAccept);
    const int cap = wide_ok ? rows_max : kMaxWindow;
    for (int i = 0; i < kWS; ++i) c.gslot[i] = gdn::Slot{}, c.acc[i] = AcceptSlot{}, c.dsamp[i] = kern::DraftSample{};
    for (int i = 0; i < kQsaSlots; ++i) c.qslot[i] = qsa::Slot{};
    for (size_t i = 0; i < in.size(); ++i) {
        const WindowIn& wi = in[i];
        const int s = wi.slot;
        if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
        for (size_t j = 0; j < i; ++j)
            if (in[j].slot == s) return fail("slot {} twice in one window", s);
        const int W = static_cast<int>(wi.tokens.size());
        const int NL = static_cast<int>(wi.leaves.size());
        if (W < 1 || n + W + NL > cap) return fail("a window holds 1..{} rows", cap);
        if (NL > 0) {   // the draft tree: leaves beside row 1 (README "Draft tree")
            if (mode != Mode::decode || W < 2 || wi.force_keep >= 0 || NL > gdn::kMaxLeaves)
                return fail("leaves need a decode window of >= 2 rows without force_keep, at most {}", gdn::kMaxLeaves);
            if (nl + NL > leaf_cap) return fail("a window holds at most {} leaves", leaf_cap);
            for (int32_t t : wi.leaves)
                if (t < 0 || t >= kVocab || t == wi.tokens[1]) return fail("leaf id {} out of range or equal to row 1", t);
            if (NL == 2 && wi.leaves[0] == wi.leaves[1]) return fail("two equal leaves");
        }
        SlotState& st = slot[s];
        if (st.pos + W > opt.max_context) return fail("slot {} is full ({} + {} tokens)", s, st.pos, W);
        // images (docs/design/vision.md 3.4): a window row sits at cell + delta on all axes and rotates its group key
        // at (cell & ~3) + delta - right only when no image row lies at or after its group start
        if ((st.pos & ~3) < st.media_end)
            return fail("slot {}: window rows from {} are within 4 cells of an image ending at {} (a prompt chunk with "
                        "the media plan reads them)", s, st.pos, st.media_end);
        for (int32_t t : wi.tokens)
            if (t < 0 || t >= kVocab) return fail("token id {} out of range", t);
        if (wi.force_keep > W) return fail("force_keep {} > {} rows", wi.force_keep, W);
        FP4_TRY(map_pages(s, st.pos + W));
        if (mtp) {
            if (static_cast<int>(st.pages.size()) < ld_pages) pages_host[static_cast<size_t>(s) * ld_pages + st.pages.size()] = mtp_page[static_cast<size_t>(s)];
            c.mnext[i] = next_id[static_cast<size_t>(s)] >= 0 ? next_id[static_cast<size_t>(s)] : wi.tokens[static_cast<size_t>(W) - 1];
            next_id[static_cast<size_t>(s)] = -1;
        }
        int32_t* hist_row = history_host + static_cast<size_t>(s) * opt.max_context;
        for (int j = 0; j < W; ++j) {
            const int32_t t = wi.tokens[static_cast<size_t>(j)];
            hist_row[st.pos + j] = t;
            c.ids[n + j] = t;
            const int32_t p1 = j >= 1 ? wi.tokens[static_cast<size_t>(j) - 1] : st.prev1;
            const int32_t p2 = j >= 2 ? wi.tokens[static_cast<size_t>(j) - 2] : j == 1 ? st.prev1 : st.prev2;
            c.prow[n + j] = ple::Row{t, p1, p2, st.pos + j, s};
        }
        for (int j = 0; j < W; ++j) c.drow[n + j] = kern::DraftCommitRow{s, st.pos + j};
        const bool decode = mode == Mode::decode;
        {   // stage-2 head: logprob rows run the full pass; greedy rows without penalties screen for their top 1.
            // CoreOptions::head_exact: every row runs the full pass (a screened row's top-k equals the full pass's by
            // construction, kern_head2_tests, but its logits row holds pass-1 scores).
            const DecodeParams hp = wi.decode ? *wi.decode : DecodeParams{};
            const bool full = mode == Mode::score || wi.full_head || opt.head_exact;
            const bool greedy1 = decode && hp.temperature <= 0.f && hp.presence == 0.f && hp.frequency == 0.f &&
                                 hp.repetition == 1.f;
            for (int j = 0; j < W + NL; ++j) c.hfull[n + j] = full ? 1 : 0, c.hk[n + j] = greedy1 ? 1 : kTopK;
        }
        for (int j = 0; j < NL; ++j) {   // leaf rows after the slot's chain: position p + 1, children of row 0
            const int lr = n + W + j, lk = nl + j;
            const int32_t t = wi.leaves[static_cast<size_t>(j)];
            c.ids[lr] = t;
            c.prow[lr] = ple::Row{t, wi.tokens[0], st.prev1, st.pos + 1, opt.slots + lk};
            c.drow[lr] = kern::DraftCommitRow{s, st.pos + 1};
            c.qslot[in.size() + static_cast<size_t>(lk)] = qsa::Slot{lr, 1, st.pos + 1, 0, s, n + 1, 0, {}};
            c.qslot[in.size() + static_cast<size_t>(lk)].delta = st.delta;
            c.leaf[lk] = LeafRow{s, st.pos + 1, lr, static_cast<int32_t>(i), opt.slots + lk, {}};
        }
        // A decode slot with one row commits in place unless it keeps nothing (cancel, A12); more rows: replay (A2).
        const bool inplace = !decode || (W == 1 && wi.force_keep != 0);
        // lazy commit: the window stages its rows in buffer stage_buf ^ 1 and first replays the slot's pending rows
        c.gslot[i] = gdn::Slot{n, W + NL, s, inplace ? gdn::kInPlace : 0, decode ? 0 : W, NL, 0, stage_buf ^ 1,
                               st.pkeep, st.prow0, st.palt, {}};
        c.qslot[i] = qsa::Slot{n, W, st.pos, decode ? 0 : W, s, 0, 0, {}};
        c.qslot[i].delta = st.delta;
        AcceptSlot& a = c.acc[i];
        a.row0 = n, a.nrows = W + NL, a.pos0 = st.pos, a.state = s, a.nleaf = NL;
        a.mode = !decode ? kAcceptAll : wi.force_keep >= 0 ? kAcceptForced : kAcceptMatch;
        a.force_keep = wi.force_keep;
        const DecodeParams dp = wi.decode ? *wi.decode : DecodeParams{};
        a.budget = std::max(1, dp.budget);
        a.n_stop = static_cast<int32_t>(std::min<size_t>(dp.stop_ids.size(), kMaxStopIds));
        for (int j = 0; j < a.n_stop; ++j) a.stop[j] = dp.stop_ids[static_cast<size_t>(j)];
        a.temperature = dp.temperature, a.top_p = dp.top_p, a.min_p = dp.min_p, a.top_k = dp.top_k;
        a.presence = dp.presence, a.frequency = dp.frequency, a.repetition = dp.repetition, a.last_n = dp.last_n;
        a.seed_lo = static_cast<uint32_t>(dp.seed), a.seed_hi = static_cast<uint32_t>(dp.seed >> 32);
        // speculative sampling (A14 "rs"): sampled decode slots only; the accept by the rule needs >= 2 rows
        const bool sampled = decode && dp.temperature > 0.f;
        if ((wi.spec & kSpecAccept) && !(sampled && wi.force_keep < 0 && W >= 2 && drafter))
            return fail("speculative acceptance needs a sampled decode window of >= 2 rows");
        a.spec = wi.spec & kSpecAccept ? kSpecRs : 0;
        if (wi.draft && (wi.spec & kSpecDraw) && sampled)
            c.dsamp[i] = kern::DraftSample{1, a.seed_lo, a.seed_hi, dp.temperature, dp.top_p, dp.min_p, dp.top_k,
                                           spec_src, spec_qtemp, {}};
        n += W + NL;
        nl += NL;
    }
    // Lazy commit: slots outside this window with pending rows get an entry with no rows that only replays them (the
    // window overwrites the other buffer next time); without a free entry they are flushed first.
    {
        int e = static_cast<int>(in.size());
        for (int s = 0; s < opt.slots; ++s) {
            const SlotState& st = slot[static_cast<size_t>(s)];
            if (st.pkeep <= 0) continue;
            bool inside = false;
            for (const WindowIn& wi : in) inside |= wi.slot == s;
            if (inside) continue;
            if (e < ws) c.gslot[e++] = gdn::Slot{0, 0, s, 0, 0, 0, 0, stage_buf ^ 1, st.pkeep, st.prow0, st.palt, {}};
            else FP4_TRY(flush(s));
        }
    }
    c.nrows = n;
    c.dc_n = n;
    c.nl = nl;
    for (int g = 0; g < kRows / 32; ++g) c.hn[g] = c.dcn[g] = std::clamp(n - 32 * g, 0, 32);
    int nd = 0;
    while (mode == Mode::decode && nd < static_cast<int>(in.size()) && in[static_cast<size_t>(nd)].draft) ++nd;
    for (size_t i = static_cast<size_t>(nd); i < in.size(); ++i)
        if (mode == Mode::decode && in[i].draft) return fail("the drafted slots must come first in a window");
    c.ds_n = nd;
    if (nd && !drafter && !mtp) return fail("a drafted window needs the drafter (CoreOptions::drafter)");
    if (nd > 1 && !have_multi) return fail("{} drafted slots in one window need CoreOptions::multi_draft", nd);
    if (nd > kDraftSlotsPerCall) return fail("{} drafted slots in one window: at most {}", nd, kDraftSlotsPerCall);
    return n;
}

// After the done word: what each slot kept and emitted; the slots advance.
void Core::Impl::collect(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out) {
    // lazy commit: the window replayed every pending row (its slots' and the flush entries'); its own kept rows of
    // non-in-place slots now wait in the buffer it staged them in
    stage_buf ^= 1;
    for (SlotState& st : slot) st.pkeep = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        const WindowIn& wi = in[i];
        const int W = static_cast<int>(wi.tokens.size());
        WindowOut o{};
        if (mode == Mode::decode) {
            const AcceptOut& a = acc_host[i];
            const int NL = static_cast<int>(wi.leaves.size());
            o.keep = std::clamp(a.keep, 0, W);
            o.emitted = std::clamp(a.emitted, 0, W);
            o.finish = a.finish;
            o.taken = NL > 0 && a.take >= 1 && a.take <= NL && o.keep == 2 ? a.take : 0;
            std::copy(a.token, a.token + o.emitted, o.token);
            std::copy(a.choice, a.choice + W + NL, o.choice);
        } else {
            o.keep = W;
        }
        if (mode == Mode::decode && wi.draft) {   // drafted slots come first: entry i has pass slot i
            o.drafted = true;
            std::copy(dout_ids_host + i * kDraftCount, dout_ids_host + (i + 1) * kDraftCount, o.draft);
            std::copy(dout_q_host + i * kDraftCount, dout_q_host + (i + 1) * kDraftCount, o.draft_q);
            if (mtp)   // places this round did not draft for: ids of an earlier one, never worth offering
                for (int j = mtp_steps(ctl->ds_n); j < kDraftCount; ++j) o.draft_q[j] = 0.f;
            std::copy(dout_alt_host + i * kDraftAlt, dout_alt_host + (i + 1) * kDraftAlt, o.alt);
            std::copy(dout_altq_host + i * kDraftAlt, dout_altq_host + (i + 1) * kDraftAlt, o.alt_q);
        }
        SlotState& st = slot[wi.slot];
        if ((mtp || dflash2) && mode == Mode::decode) {   // how good the drafts are, whether this round offered them or others
            for (int j = 0; wi.force_keep < 0 && j < std::min(st.guessed, o.emitted); ++j) {
                ++g_seen[j];
                if (st.guess[j] != o.token[j]) break;
                ++g_hit[j];
            }
            st.guessed = o.drafted && o.keep > 0 ? (mtp ? mtp_steps(ctl->ds_n) : kDraftCount) : 0;
            std::copy(o.draft, o.draft + kDraftCount, st.guess);
        }
        for (int j = 0; j < o.keep; ++j) {
            const int32_t t = j == 1 && o.taken ? wi.leaves[static_cast<size_t>(o.taken) - 1] : wi.tokens[static_cast<size_t>(j)];
            st.prev2 = st.prev1, st.prev1 = t;
        }
        if (o.taken)   // the kept leaf holds position p + 1 (fill wrote row 1's token there)
            history_host[static_cast<size_t>(wi.slot) * opt.max_context + st.pos + 1] = wi.leaves[static_cast<size_t>(o.taken) - 1];
        st.pos += o.keep;
        if (wi.source >= 0) st.source = wi.source + o.keep, st.source_age = 0;
        else st.source_age = std::min(st.source_age + o.keep, 1 << 20);
        const gdn::Slot& g = ctl->gslot[i];
        if (!(g.flags & gdn::kInPlace) && o.keep > 0) st.pkeep = o.keep, st.prow0 = g.row0, st.palt = o.taken ? W + o.taken - 1 : 1;
        if (i < out.size()) out[i] = o;
    }
}

Result<void> Core::Impl::run_window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, const gpu::Graph* g) {
    if (out.size() < in.size()) return fail("window: {} results for {} slots", out.size(), in.size());
#if FP4_FLASH_NEXT
    FP4_TRY(experts_settle());
#endif
    auto n = fill(in, mode);
    if (!n) return std::unexpected(n.error());
    if (mode == Mode::prompt)
        for (const WindowIn& wi : in) extra_add(wi.slot, wi.tokens);
    if (*n > kMaxWindow) {   // a wide copy round (fill checked it: one decode slot, n <= rows_max)
        const int wb = *n <= kWideBuckets[0] ? 0 : 1;
        if (!g) g = ctl->ds_n ? &g_wided[wb] : &g_wide[wb];
        if (g->nodes() == 0) return fail("no graph for a {}-row wide round", kWideBuckets[wb]);
        FP4_TRY(launch(*g));
        if (rounds_on) {
            auto& [count, ms] = rounds_by[{1, ctl->ds_n, *n}];
            ++count, ms += (launch_us + wait_us) / 1e3;
        }
        collect(in, mode, out);
        last_bucket = kWideBuckets[wb];
        have_logits = true, logit_rows = *n;
        return {};
    }
    const int b = bucket_index(*n);
    [[maybe_unused]] auto tier_of = [&](int nd) {   // the drafter slots of the round's graph
        int t = 0;
        while (t + 1 < kDraftTiers && nd > kDraftTier[t]) ++t;
        return kDraftTier[t];
    };
    const bool staged = st_times.on && !g && mode != Mode::prompt;
    if (!g) {
        const int nd = ctl->ds_n;
        int t = 0;
        while (t + 1 < kDraftTiers && nd > kDraftTier[t]) ++t;
        g = mode == Mode::prompt ? &g_body[b]
            : nd == 0            ? &g_full[b]
            : nd == 1            ? &g_draft[b]
                                 : &g_dtier[t][b];
        if (nd > 1 && (t >= draft_tiers || g->nodes() == 0)) return fail("no drafter graph for {} slots in a {}-row window", nd, kBuckets[b]);
    }
#if FP4_FLASH_NEXT
    if (cpu_pool) cpu_round = cpu_pool->stats(), cpu_pool->start();
    int tier = 0;   // the drafter slots of the round's graph (below)
    while (tier + 1 < kDraftTiers && ctl->ds_n > kDraftTier[tier]) ++tier;
    const auto ran = staged ? stage_round(kBuckets[b], ctl->ds_n < 2 ? ctl->ds_n : kDraftTier[tier], *n) : launch(*g);
    if (cpu_pool) cpu_pool->stop();
    FP4_TRY(ran);
    if (mail_host && std::atomic_ref(mail_host->late).exchange(0)) return fail("the CPU did not compute its experts in time");
#else
    FP4_TRY(staged ? stage_round(kBuckets[b], ctl->ds_n < 2 ? ctl->ds_n : tier_of(ctl->ds_n), *n) : launch(*g));
#endif
    if (rounds_on && mode == Mode::decode) {
        auto& [count, ms] = rounds_by[{static_cast<int>(in.size()), ctl->ds_n, *n}];
        ++count, ms += (launch_us + wait_us) / 1e3;
    }
    collect(in, mode, out);
    last_bucket = kBuckets[b];
#if FP4_FLASH_NEXT
    if (g != &g_debug) FP4_TRY(experts_count(*n, in, out));   // the debug graph writes no routes
#endif
    if (mode != Mode::prompt) have_logits = true, logit_rows = *n;
    return {};
}

// A free page of the pool with one reference, or -1.
int Core::Impl::alloc_page() {
    if (free_pages.empty()) return -1;
    const int p = free_pages.back();
    free_pages.pop_back();
    page_ref[static_cast<size_t>(p)] = 1;
    return p;
}

void Core::Impl::release_page(int p) {
    if (p < 0 || p >= kv_ids || page_ref[static_cast<size_t>(p)] <= 0) return;
    if (--page_ref[static_cast<size_t>(p)] == 0) free_pages.push_back(p);
}

// A window twice as large (ctxgrow.h). No kernel may be running: called between two rounds or parts of a prompt chunk.
Result<bool> Core::Impl::grow_step(bool for_pages) {
    if (growth.ceiling <= 0) return false;
    [[maybe_unused]] const auto t0 = Clock::now();
    const int before = growth.window;
    auto free_ram = []() -> Result<double> {
        auto m = gpu::system_memory();
        if (!m) return std::unexpected(m.error());
        return static_cast<double>(m->ram_free);
    };
    GrowStep g;
    double ram = 0;
    for (;;) {
        auto r = free_ram();
        if (!r) return std::unexpected(r.error());
        ram = *r, g = plan_growth(growth, ram);
        if (!g) {
            if (g.stop != grow_said) {
                grow_said = g.stop;
                const char* const why = g.stop == GrowStop::ceiling ? "it is at its largest (--ctx-max)" : g.stop == GrowStop::ram ? "too little of the RAM would stay free (--ctx-ram-gib)"
                                      : g.stop == GrowStop::card ? "the card has no more room to give" : "an earlier step failed";
                std::fprintf(stderr, "context window: stays at %d tokens: %s; %.1f GiB of RAM free\n", growth.window, why, ram / kGiB);
            }
            return growth.window > before;
        }
        if (g.pages > 0) break;
        const int was = growth.window;
        take_growth(growth, g), grow_said = GrowStop::none;   // the pool holds the larger window already
        std::fprintf(stderr, "context window: %d -> %d tokens, the conversation cache has the room\n", was, growth.window);
        if (!for_pages) return true;
    }
#if FP4_FLASH_NEXT
    if (!mover) return false;
    // Whatever is under way ends first: kernels, copies into the prompt path's ring, moves
    FP4_TRY(stream.sync());
    FP4_TRY(x_in.sync());
    FP4_TRY(x_out.sync());
    FP4_TRY(experts_settle());
    FP4_TRY(lend_close());   // after it: it may lend again
    FP4_TRY(stream.sync());
    const ExpertMover::Shrink s = mover->shrink(g.blocks);
    if (!s.ok || !mover->under_way().empty() || static_cast<int>(s.out.size()) != g.moved) {
        growth.off = true;
        std::fprintf(stderr, "context window: stays at %d tokens: the experts' places do not allow a step (a bug)\n", growth.window);
        return false;
    }
    if (g.moved > 0) {
        auto m = arena->mapped(static_cast<size_t>(g.moved) * kExpertBytes, "mapped: experts of a grown window");
        const load::Region& first = w->plan().regions[w->plan().expert_ram];
        // the CPU pool knows one distance between a block's two addresses
        const bool same = m && static_cast<uint8_t*>(m->dev) - static_cast<uint8_t*>(m->host) == static_cast<uint8_t*>(first.ptr) - static_cast<uint8_t*>(first.host);
        if (!same) {   // nothing has changed yet
            growth.off = true;
            std::fprintf(stderr, "context window: stays at %d tokens: %s\n", growth.window, m ? "the new RAM has another address on the card" : m.error().message.c_str());
            return false;
        }
        x_more.push_back({mover->ram_blocks(), g.moved, static_cast<uint8_t*>(m->host), static_cast<uint8_t*>(m->dev)});
    }
    for (const ExpertMover::Move& m : s.out) FP4_CUDA(cudaMemcpyAsync(expert_at(m.to, true), expert_at(m.from, true), kExpertBytes, cudaMemcpyDeviceToHost, x_out.get()));
    // in one stream: a block is read before it is written over
    for (const ExpertMover::Move& m : s.within) FP4_CUDA(cudaMemcpyAsync(expert_at(m.to, true), expert_at(m.from, true), kExpertBytes, cudaMemcpyDeviceToDevice, x_out.get()));
    FP4_TRY(x_out.sync());
    for (const auto* v : {&s.out, &s.within})
        for (const ExpertMover::Move& m : *v) xwhere_host[m.expert] = reinterpret_cast<uint64_t>(expert_at(m.to, false));
    mover->shrunk(s);
    FP4_CUDA(cudaMemcpyAsync(xwhere, xwhere_host, static_cast<size_t>(x_layers) * kern::kMoeExperts * 8, cudaMemcpyHostToDevice, stream.get()));
    FP4_TRY(stream.sync());
    // no address points above the card's last block any more: the room is the pool's
    for (int id = g.from; id < g.from + g.pages; ++id) free_pages.push_back(id);
    const int was = growth.window;
    take_growth(growth, g), grow_said = GrowStop::none;
    std::fprintf(stderr, "context window: %d -> %d tokens in %.0f ms: %d pages (%.2f GiB) more for conversations, %d experts went from the card to %.2f GiB of RAM, %d stay; %.1f GiB of RAM free\n",
                 was, growth.window, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), g.pages, static_cast<double>(g.pages) * static_cast<double>(page_b) / kGiB,
                 g.moved, g.ram / kGiB, g.blocks, (ram - g.ram) / kGiB);
    return true;
#else
    return false;
#endif
}

// KV pages for every position < upto of slot s (design A17: a page per 256 positions from the shared pool).
Result<void> Core::Impl::map_pages(int s, int upto) {
    SlotState& st = slot[s];
    while (static_cast<int>(st.pages.size()) * 256 < upto) {
        const int p = alloc_page();
        if (p < 0) return fail("the KV pool is full ({} pages)", growth.pages());
        pages_host[static_cast<size_t>(s) * ld_pages + st.pages.size()] = p;
        st.pages.push_back(p);
    }
    return {};
}

// The prompt path (design A16): chunks of at most chunk_cap rows, each through the graph of the smallest bucket that
// holds it; then, with the drafter, the ring commit of the last kDraftReach positions read here.
Result<void> Core::Impl::do_prompt(int s, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, int nv4) {
    FP4_TRY(job_start(s, tokens, nv4));
    for (;;) {
        int read = 0;
        bool finished = false;
        const int before = job.i;
        if (auto res = job_run(0, &read, &finished); !res) {
            job.slot = -1;
            return res;
        }
        if (finished) break;
        if (read != before && progress && !progress(read)) {   // stopped by the caller (empty message)
            job.slot = -1;
            return fail("");
        }
    }
    return {};
}

Result<void> Core::Impl::job_start(int s, std::span<const int32_t> tokens, int nv4, const MediaPlan* media, int snap) {
#if FP4_FLASH_NEXT
    pre_staged.clear();   // of a read that was dropped
#endif
    if (!chunk_cap) return fail("the core was opened without the prompt chunk path");
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (job.slot >= 0) return fail("a prompt read (slot {}) is still in progress", job.slot);
    const int n = static_cast<int>(tokens.size());
    SlotState& st = slot[s];
    if (st.pos + n > opt.max_context) return fail("slot {} is full ({} + {} tokens)", s, st.pos, n);
    if (snap >= 0 && (!stage_snap || snap <= st.pos || snap >= st.pos + n || st.pos + n - snap > kSnapReach))
        return fail("a snapshot at {} cannot be taken inside the read of {} .. {} (reach {})", snap, st.pos, st.pos + n,
                    stage_snap ? kSnapReach : 0);
    staged.valid = false;   // its rings are about to change
    for (int32_t t : tokens)
        if (t < 0 || t >= kVocab) return fail("token id {} out of range", t);
    job.spans.clear(), job.rows.clear();
    if ((!media || media->spans.empty()) && (st.pos & ~3) < st.media_end)
        return fail("slot {}: a read from {} is within 4 cells of an image ending at {}: it needs the media plan", s, st.pos,
                    st.media_end);
    if (media && !media->spans.empty()) {   // images (docs/design/vision.md 2, 3)
        const std::span<const MediaSpan> sp = media->spans;
        std::string why;
        if (!spans_valid(sp, opt.max_context, &why)) return fail("{}", why);
        if (media->rows.size() != sp.size()) return fail("media: {} row pointers for {} spans", media->rows.size(), sp.size());
        // the slot's state must be this sequence's: its delta and media end at the read's start
        if (st.delta != mrope_delta(sp, st.pos) || st.media_end != engine::media_end(sp, st.pos))
            return fail("media: slot {} at {} has rope delta {} and media end {}, the plan {} and {}", s, st.pos, st.delta,
                        st.media_end, mrope_delta(sp, st.pos), engine::media_end(sp, st.pos));
        for (size_t sk = 0; sk < sp.size(); ++sk) {
            const int a = std::max(sp[sk].cell, st.pos), b = std::min(span_end(sp[sk]), st.pos + n);
            if (a >= b) continue;
            if (!media->rows[sk]) return fail("media: span {} (cells {} .. {}) has no rows", sk, sp[sk].cell, span_end(sp[sk]) - 1);
            if (sp[sk].gh == 0) continue;   // the test form (mrope.h): any ids
            for (int c = a; c < b; ++c) {
                const int32_t t = tokens[static_cast<size_t>(c - st.pos)];
                if (t != kImagePad && t != kVideoPad) return fail("media: cell {} of span {} holds id {}, not a pad", c, sk, t);
            }
        }
        job.spans.assign(sp.begin(), sp.end());
        job.rows.assign(media->rows.begin(), media->rows.end());
    }
    FP4_TRY(map_pages(s, st.pos + n));
    FP4_TRY(flush(s));   // the chunk kernel reads S and hist directly
#if FP4_FLASH_NEXT
    FP4_TRY(lend_close());
#endif
    job.slot = s;
    job.tokens.assign(tokens.begin(), tokens.end());
    job.i = 0, job.part = 0, job.c = 0, job.b = 0;
    job.end = st.pos + n;
    job.next = std::exchange(next_id[static_cast<size_t>(s)], -1);
    job.w4 = chunk4_graphs > 0 && (nv4 < 0 ? n < k8_min : nv4 > 0);
    // positions whose taps the ring needs: the read's last kDraftReach, and with a snapshot inside the read those
    // the snapshot's position reads back (what a read cut at the point commits; at most kRingTapRows in all)
    job.snap = snap;
    job.ring_base = std::max(st.pos, (snap >= 0 ? snap : job.end) - kDraftReach);
    if (snap >= 0) {
        const auto tok = [&](int p) -> int {   // the id at position p (snap - 2 may lie before the read)
            return p >= st.pos ? tokens[static_cast<size_t>(p - st.pos)] : p == st.pos - 1 ? st.prev1 : st.prev2;
        };
        staging = Staged{false, s, job.end, snap, tok(snap - 1), tok(snap - 2),
                         job.spans.empty() ? st.delta : mrope_delta(job.spans, snap),
                         job.spans.empty() ? st.media_end : engine::media_end(job.spans, snap)};
    }
    extra_add(s, tokens);
    return {};
}

// The slot's prompt ids outside the drafter's hot set, first come, at most kDraftExtra (mapped; the slot's draft
// rounds read them; none is in flight for a slot whose prompt is read or reset).
void Core::Impl::extra_add(int s, std::span<const int32_t> tokens) {
    if (!dmodel.extra) return;
    int32_t* ids = extra_host + static_cast<size_t>(s) * kern::kDraftExtra;
    int32_t& n = extra_host[static_cast<size_t>(rings.count) * kern::kDraftExtra + s];
    for (int32_t t : tokens) {
        if (n >= kern::kDraftExtra) break;
        if (t < 0 || t >= kVocab || t == kImagePad || t == kVideoPad || hot_host[static_cast<size_t>(t)] ||
            std::find(ids, ids + n, t) != ids + n)
            continue;
        ids[n] = t;
        std::atomic_thread_fence(std::memory_order_release);   // the id before the count
        ++n;
    }
}

// The control block of the job's next chunk (rows i .. i + c - 1 of its tokens at the slot's position, c <= cap).
Result<void> Core::Impl::job_fill_chunk(int cap) {
    const int s = job.slot;
    SlotState& st = slot[s];
    const int n = static_cast<int>(job.tokens.size());
    const int c = std::min(cap, n - job.i);
    job.c = c;
    job.b = chunk_bucket_index(c, cap);
    int32_t* hist_row = history_host + static_cast<size_t>(s) * opt.max_context;
    ChunkControl& cc = *cctl;
    const int pos0 = st.pos;
    // images (docs/design/vision.md 3.3): when a span touches the chunk (a row's own or group-start cell is an image
    // row, or D changes inside it) every row's (t, h, w) comes from the table; else all rows sit at cell + D
    const bool media = !job.spans.empty();
    const bool table = media && media_touches(job.spans, pos0, pos0 + c);
    cc.nrows = c, cc.n4 = 4 * c;
    cc.tap_off = pos0 - job.ring_base;
    cc.pos3_on = table ? 1 : 0;
    cc.gslot[0] = gdn::Slot{0, c, s, gdn::kInPlace, c, {}};
    // the job's snapshot point in (pos0, pos0 + c]: gdn::chunk and snapshot_tail take the state after row k - 1
    cc.snap = job.snap > pos0 && job.snap <= pos0 + c ? job.snap - pos0 : 0;
    cc.gslot[0].snap = cc.snap;
    cc.qslot[0] = qsa::Slot{0, c, pos0, c, s, {}};
    cc.qslot[0].delta = table ? 0 : media ? mrope_delta(job.spans, pos0) : st.delta;
    if (table) mrope_rows(job.spans, pos0, c, cc.pos3);
    const int32_t* tok = job.tokens.data() + job.i;
    for (int j = 0; j < c; ++j) {
        const int32_t t = tok[j];
        hist_row[pos0 + j] = t;
        cc.ids[j] = t;
#if FP4_FLASH_NEXT
        cc.next[j] = job.i + j + 1 < n ? tok[j + 1] : job.next >= 0 ? job.next : t;
#endif
        const int32_t p1 = j >= 1 ? tok[j - 1] : st.prev1;
        const int32_t p2 = j >= 2 ? tok[j - 2] : j == 1 ? st.prev1 : st.prev2;
        cc.prow[j] = ple::Row{t, p1, p2, pos0 + j, s};
    }
    // image rows: row j reads staging row j (id kVocab + j); the staging copy runs on the stream before the chunk's
    // graph (window graphs never read emb_x; the next chunk's copy is queued after this chunk's graphs)
    for (size_t sk = 0; sk < job.spans.size(); ++sk) {
        const MediaSpan& m = job.spans[sk];
        const int a = std::max(m.cell, pos0), b = std::min(span_end(m), pos0 + c);
        if (a >= b) continue;
        for (int x = a; x < b; ++x) cc.ids[x - pos0] = kVocab + (x - pos0);
        FP4_CUDA(cudaMemcpyAsync(emb_x + static_cast<size_t>(a - pos0) * kH, job.rows[sk] + static_cast<size_t>(a - m.cell) * kH,
                                 static_cast<size_t>(b - a) * kH * 2, cudaMemcpyDeviceToDevice, stream.get()));
    }
    return {};
}

void Core::Impl::job_end_chunk() {
    SlotState& st = slot[job.slot];
#if FP4_FLASH_NEXT
    if (mover && croute_host) {
        text_store(job.slot, st.pos, job.c, croute_host);
        if (x_trace && job.c <= 2048) {
            constexpr size_t P = static_cast<size_t>(kLayers) * kExpertsPerRow;
            std::vector<uint16_t> r(4 + static_cast<size_t>(job.c) * P);
            const int32_t at[2] = {job.slot, st.pos};
            std::memcpy(r.data(), at, 8), std::memcpy(r.data() + 4, croute_host, static_cast<size_t>(job.c) * P * 2);
            experts_trace(6, job.c, r.data(), r.size() * 2);
        }
    }
#endif
    for (int j = std::max(0, job.c - 2); j < job.c; ++j)
        st.prev2 = st.prev1, st.prev1 = job.tokens[static_cast<size_t>(job.i + j)];   // the real ids (pads), not cc.ids
    st.pos += job.c;
    job.i += job.c;
    job.part = 0;
    last_bucket = kChunkBuckets[job.b];
    if (!job.spans.empty()) st.delta = mrope_delta(job.spans, st.pos), st.media_end = engine::media_end(job.spans, st.pos);
}

// The DFlash 2 ring commit of the read's last kDraftReach positions.
Result<void> Core::Impl::job_ring() {
    if (!drafter) return {};
    const int s = job.slot;
    const int nk = job.end - job.ring_base;
    if (nk <= 0) return {};
    if (nk > kRingTapRows) return fail("the ring commit of {} positions (at most {})", nk, kRingTapRows);
    int j = 0;
    while (ring_calls(j) * kern::kDraftMaxCommit < nk) ++j;
    RingControl& rc = *rctl;
    for (int c = 0; c < kRingCalls; ++c) rc.cnt[c] = std::clamp(nk - c * kern::kDraftMaxCommit, 0, kern::kDraftMaxCommit);
    for (int i = 0; i < nk; ++i) rc.drow[i] = kern::DraftCommitRow{s, job.ring_base + i};
    return launch(g_ring[j]);
}

// The rows of the job's next chunk when it is read in parts (the other slots' rounds wait for one part): part_rows,
// or the next smaller bucket when part_rows runs single-layer parts and the chunk would end beyond part_far.
int Core::Impl::job_part_cap() const {
    int b = chunk_bucket_index(part_rows, part_rows);
    if (b > 0 && part_far > 0 && part_l[b] == 1 && slot[job.slot].pos + part_rows > part_far) --b;
    return kChunkBuckets[b];
}

// One step of the job: the whole next chunk (parts <= 0 or no part graphs) or up to `parts` sub-graphs of it; the
// ring commit when the last chunk is done.
Result<void> Core::Impl::job_run(int parts, int* read, bool* finished) {
    if (job.slot < 0) return fail("no prompt read in progress");
    const int n = static_cast<int>(job.tokens.size());
    *finished = false;
    if (job.i < n) {
        if (job.part == 0) FP4_TRY(job_fill_chunk(parts > 0 && have_parts ? job_part_cap() : chunk_cap));
        const int np = part_n[job.b];   // the chunk's sub-graphs (0: the bucket has none)
        if (parts <= 0 && job.part != 0) parts = np;   // a chunk begun in parts ends in parts
        if (parts <= 0 || np == 0) {
            if (job.part != 0) return fail("a prompt chunk is half read");
            if (job.w4 && job.b >= chunk4_graphs) return fail("an NVFP4 prompt chunk of {} rows (prompt_k8_min {})", job.c, k8_min);
#if FP4_FLASH_NEXT
            const auto t0 = Clock::now();
            FP4_TRY(experts_settle());
            const auto t1 = Clock::now();
            if (staged_bucket(job.b)) {
                const int left = std::min(chunk_cap, n - job.i - job.c);
                FP4_TRY(run_layers(job.b, job.c, left > 0 && staged_bucket(chunk_bucket_index(left, chunk_cap)) ? left : 0));
            }
            else
#endif
            FP4_TRY(st_times.on ? stage_chunk(job.b, job.c, 0, kLayers, job.w4) : launch(job.w4 ? g_chunk4[job.b] : g_chunk[job.b], kChunkTimeoutMs));
#if FP4_FLASH_NEXT
            const auto t2 = Clock::now();
            const bool end = job.i + job.c >= n;
            FP4_TRY(experts_count_chunk(job.c, end ? std::clamp(n / 256, 2, 16) : 0));
            if (end) x_hurry = 64;
            const auto t3 = Clock::now();
#endif
            job_end_chunk();
#if FP4_FLASH_NEXT
            if (x_log && staged_bucket(job.b)) {
                auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                const auto t4 = Clock::now();
                std::fprintf(stderr, "chunk times: %d rows, ms: since the chunk before %.1f, moves landed %.1f, the chunk %.1f (queued in %.1f, layer 1 ended %.1f later), counts and moves%s %.1f, choices kept %.1f\n",
                             job.c, job.i > job.c && x_chunk_t != Clock::time_point{} ? ms(x_chunk_t, t0) : 0.0, ms(t0, t1), ms(t1, t2), x_queue_ms, x_first_ms, end ? " at the end" : "", ms(t2, t3), ms(t3, t4));
                x_chunk_t = t4;
            }
#endif
        } else {
            for (int done_parts = 0; done_parts < parts && job.part < np; ++done_parts) {
                if (job.w4 && job.b >= chunk4_graphs) return fail("an NVFP4 prompt chunk of {} rows (prompt_k8_min {})", job.c, k8_min);
#if FP4_FLASH_NEXT
                FP4_TRY(experts_settle());
#endif
                FP4_TRY(st_times.on ? stage_chunk(job.b, job.c, job.part * part_l[job.b], std::min(kLayers, (job.part + 1) * part_l[job.b]), job.w4)
                                    : launch(job.w4 ? g_part4[job.b][job.part] : g_part[job.b][job.part], kChunkTimeoutMs));
                ++job.part;
            }
            if (job.part == np) {
#if FP4_FLASH_NEXT
                // every layer's counts are this chunk's: only chunk graphs write them. Other slots wait for their next round: no waits
                FP4_TRY(experts_count_chunk(job.c, 0));
                if (job.i + job.c >= n) x_hurry = 64;
#endif
                job_end_chunk();
            }
        }
    }
    *read = job.i;
    if (job.i >= n && job.part == 0) {
        FP4_TRY(job_ring());
        if (job.snap >= 0) staged = staging, staged.valid = true;   // stage_snap and the rings now hold the point's state
        job.slot = -1;
        *finished = true;
    }
    return {};
}

// Score mode (A7): the prompt path chunk by chunk through the score graphs; per chunk the next ids and the gather
// rows go to mapped memory, the results come back from it.
Result<void> Core::Impl::do_score(int s, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                                  std::span<const uint8_t> force, ScoreRows* out, const MediaPlan* media) {
    if (!opt.score) return fail("the core was opened without score mode");
    const size_t n = tokens.size(), K = kScoreTop, E = static_cast<size_t>(kLayers) * 8, C = static_cast<size_t>(chunk_cap);
    if (!gather.empty() && gather.size() != n * K) return fail("score: {} gather ids for {} positions", gather.size(), n);
    if (!force.empty() && force.size() != n * E) return fail("score: {} forced experts for {} positions", force.size(), n);
    FP4_TRY(job_start(s, tokens, -1, media));
    out->top_id.assign(n * K, 0), out->top_lp.assign(n * K, 0), out->rest.assign(n, 0), out->next_lp.assign(n, 0);
    out->gather_lp.assign(gather.empty() ? 0 : n * K, 0), out->gather_rest.assign(gather.empty() ? 0 : n, 0);
    out->experts.assign(n * E, 0);
    std::memset(sio.force, 0xFF, kLayers * C * kExpertsPerRow * 4);   // free routing unless given
    while (job.i < static_cast<int>(n)) {
        if (auto e = job_fill_chunk(chunk_cap); !e) {
            job.slot = -1;
            return e;
        }
        const int c = job.c, i0 = job.i;
        sio.ctl[0] = gather.empty() ? 0 : 1;
        for (int b = 0; b < kScoreBlocks; ++b) sio.ctl[1 + b] = std::clamp(c - b * kScoreBlock, 0, kScoreBlock);
        for (int g = 0; kScoreSub + g < kScoreCtlWords; ++g) sio.ctl[kScoreSub + g] = std::clamp(c - g * 32, 0, 32);
        for (int j = 0; j < c; ++j) sio.next[j] = static_cast<size_t>(i0 + j + 1) < n ? tokens[static_cast<size_t>(i0 + j + 1)] : -1;
        if (!gather.empty()) std::memcpy(sio.gather, gather.data() + static_cast<size_t>(i0) * K, static_cast<size_t>(c) * K * 4);
        if (!force.empty())
            for (int j = 0; j < c; ++j)
                for (size_t l = 0; l < static_cast<size_t>(kLayers); ++l)
                    for (int ek = 0; ek < 8; ++ek)
                        sio.force[(l * C + static_cast<size_t>(j)) * 8 + static_cast<size_t>(ek)] =
                            force[(static_cast<size_t>(i0 + j)) * E + l * 8 + static_cast<size_t>(ek)];
        if (auto e = launch(g_score[job.b], kChunkTimeoutMs); !e) {
            job.slot = -1;
            return e;
        }
        if (const char* dh = std::getenv("NIBBLER_DUMP_H"); dh && *dh && (stage2g & kStageHead)) {
            // studies (head2_study approx): append the chunk's final f32 rows h (the head's input) to the file
            std::vector<float> hb(static_cast<size_t>(c) * kH);
            FP4_CUDA(cudaMemcpy(hb.data(), cX, hb.size() * 4, cudaMemcpyDeviceToHost));
            if (FILE* f = std::fopen(dh, "ab")) std::fwrite(hb.data(), 4, hb.size(), f), std::fclose(f);
        }
        const size_t o = static_cast<size_t>(i0);
        std::memcpy(out->top_id.data() + o * K, sio.top_id, static_cast<size_t>(c) * K * 4);
        std::memcpy(out->top_lp.data() + o * K, sio.top_lp, static_cast<size_t>(c) * K * 4);
        std::memcpy(out->rest.data() + o, sio.rest, static_cast<size_t>(c) * 4);
        std::memcpy(out->next_lp.data() + o, sio.next_lp, static_cast<size_t>(c) * 4);
        if (!gather.empty()) {
            std::memcpy(out->gather_lp.data() + o * K, sio.g_lp, static_cast<size_t>(c) * K * 4);
            std::memcpy(out->gather_rest.data() + o, sio.g_rest, static_cast<size_t>(c) * 4);
        }
        for (int j = 0; j < c; ++j)
            for (size_t l = 0; l < static_cast<size_t>(kLayers); ++l)
                for (int ek = 0; ek < 8; ++ek)
                    out->experts[(o + static_cast<size_t>(j)) * E + l * 8 + static_cast<size_t>(ek)] =
                        static_cast<uint8_t>(sio.experts[(l * C + static_cast<size_t>(j)) * 8 + static_cast<size_t>(ek)]);
        job_end_chunk();
    }
    auto e = job_ring();
    job.slot = -1;
    return e;
}

// ------------------------------------------------------------------------------------------------ snapshots (A17)

Result<void> Core::Impl::do_snapshot_save(int s, int e) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots) return fail("snapshot entry {} out of range", e);
    if (job.slot == s && job.part != 0) return fail("slot {} is in the middle of a prompt chunk", s);
    FP4_TRY(flush(s));
    const SlotState& st = slot[s];
    FP4_TRY(snap_copy(s, e, gdn_state + static_cast<size_t>(s) * kGdnLayers * gdn::kStateFloats,
                      tail + static_cast<size_t>(s) * qsa::kTailFloats));
    snap_info[static_cast<size_t>(e)] = SnapshotInfo{true, st.pos, st.prev1, st.prev2, st.delta, st.media_end};
    return {};
}

// The snapshot a finished read took inside its chunks (README "Snapshot inside the chunk"): the GDN states and the
// TAIL from stage_snap, the rings from the slot. The rings are positional: the at most kSnapReach rows read past the
// point pushed out nothing a resume at the point reads (kSnapReach), and the DFlash ring holds the point's reach
// (job_start's ring_base); the cells past the point are written again before anything reads them.
Result<void> Core::Impl::do_snapshot_save_staged(int s, int e) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots) return fail("snapshot entry {} out of range", e);
    if (!staged.valid || staged.slot != s || slot[s].pos != staged.end || job.slot >= 0)
        return fail("slot {} has no snapshot taken inside its last read", s);
    FP4_TRY(snap_copy(s, e, stage_snap, stage_snap + static_cast<size_t>(kGdnLayers) * gdn::kStateFloats));
    const Staged& g = staged;
    snap_info[static_cast<size_t>(e)] = SnapshotInfo{true, g.pos, g.prev1, g.prev2, g.delta, g.media_end};
    staged.valid = false;
    return {};
}

// One pool entry: the given GDN states and TAIL, the slot's PLE ring and DFlash ring (cells and tags); waits for the copy.
Result<void> Core::Impl::snap_copy(int s, int e, const float* gdn_src, const float* tail_src) {
    cudaStream_t cs = stream.get();
    uint8_t* dst = snap_pool + static_cast<size_t>(e) * snap_bytes;
    FP4_CUDA(cudaMemcpyAsync(dst, gdn_src, kGdnLayers * gdn::kStateBytes, cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_tail, tail_src, qsa::kTailFloats * 4, cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(dst + snap_off_ple, ring + static_cast<size_t>(s) * ring_rows * kW,
                             static_cast<size_t>(ring_rows) * kW * 4, cudaMemcpyDefault, cs));
    if (drafter) {
        FP4_CUDA(cudaMemcpyAsync(dst + snap_off_dkv, reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes,
                                 kern::kDraftRingKvBytes, cudaMemcpyDefault, cs));
        FP4_CUDA(cudaMemcpyAsync(dst + snap_off_dtag, reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes,
                                 kern::kDraftRingTagBytes, cudaMemcpyDefault, cs));
    }
    return stream.sync();
}

Result<void> Core::Impl::do_resume(int s, int e, std::span<const int32_t> history, std::span<const int> pages, bool adopt) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    if (e < 0 || e >= opt.snapshots || !snap_info[static_cast<size_t>(e)].valid) return fail("snapshot entry {} is empty", e);
    if (job.slot == s) return fail("slot {} is reading a prompt", s);
    const SnapshotInfo si = snap_info[static_cast<size_t>(e)];
    const int need = (si.pos + 255) / 256;
    if (static_cast<int>(history.size()) < si.pos) return fail("resume: {} history tokens for position {}", history.size(), si.pos);
    if (static_cast<int>(pages.size()) < need) return fail("resume: {} pages for position {}", pages.size(), si.pos);
    if (si.pos >= opt.max_context) return fail("resume: position {} beyond the context", si.pos);
    for (int i = 0; i < need; ++i)
        if (pages[static_cast<size_t>(i)] < 0 || pages[static_cast<size_t>(i)] >= kv_ids ||
            page_ref[static_cast<size_t>(pages[static_cast<size_t>(i)])] <= 0)
            return fail("resume: page {} is not in use", pages[static_cast<size_t>(i)]);
#if FP4_FLASH_NEXT
    if (mover && static_cast<size_t>(s) < x_text.size()) {   // the choices of the common beginning are still those of this text
        constexpr size_t P = static_cast<size_t>(kLayers) * kExpertsPerRow;
        const int32_t* h = history_host + static_cast<size_t>(s) * opt.max_context;
        std::vector<uint16_t>& t = x_text[static_cast<size_t>(s)];
        const size_t n = std::min(static_cast<size_t>(si.pos), t.size() / P);   // the tokens' row and these are written together, a reset leaves both
        t.resize(static_cast<size_t>(std::mismatch(h, h + n, history.begin()).first - h) * P);
        t.resize(static_cast<size_t>(si.pos) * P, 0xFFFF);
    }
#endif
    FP4_TRY(do_reset(s));
    extra_add(s, history.subspan(0, static_cast<size_t>(si.pos)));
    SlotState& st = slot[s];
    cudaStream_t cs = stream.get();
    const uint8_t* src = snap_pool + static_cast<size_t>(e) * snap_bytes;
    FP4_CUDA(cudaMemcpyAsync(gdn_state + static_cast<size_t>(s) * kGdnLayers * gdn::kStateFloats, src, kGdnLayers * gdn::kStateBytes,
                             cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(tail + static_cast<size_t>(s) * qsa::kTailFloats, src + snap_off_tail, qsa::kTailFloats * 4,
                             cudaMemcpyDefault, cs));
    FP4_CUDA(cudaMemcpyAsync(ring + static_cast<size_t>(s) * ring_rows * kW, src + snap_off_ple,
                             static_cast<size_t>(ring_rows) * kW * 4, cudaMemcpyDefault, cs));
    if (drafter) {
        FP4_CUDA(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(rings.kv) + static_cast<size_t>(s) * kern::kDraftRingKvBytes,
                                 src + snap_off_dkv, kern::kDraftRingKvBytes, cudaMemcpyDefault, cs));
        FP4_CUDA(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(rings.tag) + static_cast<size_t>(s) * kern::kDraftRingTagBytes,
                                 src + snap_off_dtag, kern::kDraftRingTagBytes, cudaMemcpyDefault, cs));
    }
    // pages: the slot's references (taken or adopted); the page of position pos, if partly filled and shared, is copied
    for (int i = 0; i < need; ++i) {
        const int p = pages[static_cast<size_t>(i)];
        if (!adopt) ++page_ref[static_cast<size_t>(p)];
        st.pages.push_back(p);
    }
    if (adopt)
        for (size_t i = static_cast<size_t>(need); i < pages.size(); ++i) release_page(pages[i]);
    if (si.pos % 256 && page_ref[static_cast<size_t>(st.pages.back())] > 1) {
        const int fresh = alloc_page();
        if (fresh < 0) {
            for (int p : st.pages) release_page(p);
            st.pages.clear();
            return fail("the KV pool is full ({} pages)", growth.pages());
        }
        FP4_CUDA(cudaMemcpyAsync(kv_base + static_cast<size_t>(fresh) * page_b,
                                 kv_base + static_cast<size_t>(st.pages.back()) * page_b, page_b,
                                 cudaMemcpyDeviceToDevice, cs));
        if (ikey16)   // Key16: the copy mirrors the page
            FP4_CUDA(cudaMemcpyAsync(ikey16 + static_cast<size_t>(fresh) * qsa::kK16Page,
                                     ikey16 + static_cast<size_t>(st.pages.back()) * qsa::kK16Page, qsa::kK16Page,
                                     cudaMemcpyDeviceToDevice, cs));
        release_page(st.pages.back());
        st.pages.back() = fresh;
    }
    for (size_t i = 0; i < st.pages.size(); ++i) pages_host[static_cast<size_t>(s) * ld_pages + i] = st.pages[i];
    std::memcpy(history_host + static_cast<size_t>(s) * opt.max_context, history.data(), static_cast<size_t>(si.pos) * 4);
    st.pos = si.pos, st.prev1 = si.prev1, st.prev2 = si.prev2;
    st.delta = si.rope_delta, st.media_end = si.media_end;
    return stream.sync();
}

// ------------------------------------------------------------------------------------------------ host tier

// The copy stream starts after everything queued on the main stream so far (a page an idle conversation holds was
// written by a round or chunk that may still be finishing); the wait is on the GPU, the host goes on.
Result<void> Core::Impl::host_order() {
    if (!host_n) return fail("the host tier is off (host_cache_gib 0)");
    FP4_CUDA(cudaEventRecord(host_main, stream.get()));
    FP4_CUDA(cudaStreamWaitEvent(copy_stream.get(), host_main, 0));
    return {};
}

// KV pages to blocks (put) or back; neighbouring pages that go to neighbouring blocks are one copy.
Result<void> Core::Impl::host_pages(std::span<const int> pages, std::span<const int> blocks, bool put) {
    if (pages.size() != blocks.size()) return fail("host tier: {} pages for {} blocks", pages.size(), blocks.size());
    for (size_t i = 0; i < pages.size(); ++i)
        if (pages[i] < 0 || pages[i] >= kv_ids || blocks[i] < 0 || blocks[i] >= host_n)
            return fail("host tier: page {} / block {} out of range", pages[i], blocks[i]);
    host_dst.clear(), host_src.clear(), host_len.clear();
    for (size_t i = 0; i < pages.size();) {
        size_t j = i + 1;
        while (j < pages.size() && pages[j] == pages[j - 1] + 1 && blocks[j] == blocks[j - 1] + 1) ++j;
        uint8_t* pg = kv_base + static_cast<size_t>(pages[i]) * page_b;
        uint8_t* bl = host_pool + static_cast<size_t>(blocks[i]) * page_b;
        host_dst.push_back(put ? bl : pg), host_src.push_back(put ? pg : bl), host_len.push_back((j - i) * page_b);
        i = j;
    }
    return host_batch();
}

// The copies in host_dst / host_src / host_len as one batch on the copy stream, after the main stream's work so far.
// One call: a cudaMemcpyAsync per piece costs ~30 us of the host's time (engine_hostcache_tests copy).
Result<void> Core::Impl::host_batch() {
    FP4_TRY(host_order());
    if (host_dst.empty()) return {};
    cudaMemcpyAttributes at{};
    at.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    at.flags = cudaMemcpyFlagPreferOverlapWithCompute;
    size_t idx = 0;
    FP4_CUDA(cudaMemcpyBatchAsync(host_dst.data(), host_src.data(), host_len.data(), host_dst.size(), &at, &idx, 1,
                                  copy_stream.get()));
    return {};
}

// A snapshot entry to blocks (put) or back, one block per page_b bytes of the entry.
Result<void> Core::Impl::host_snap(int e, std::span<const int> blocks, bool put) {
    if (e < 0 || e >= opt.snapshots) return fail("snapshot entry {} out of range", e);
    const size_t nb = (snap_bytes + page_b - 1) / page_b;
    if (blocks.size() != nb) return fail("host tier: a snapshot takes {} blocks, not {}", nb, blocks.size());
    for (int b : blocks)
        if (b < 0 || b >= host_n) return fail("host tier: block {} out of range", b);
    uint8_t* entry = snap_pool + static_cast<size_t>(e) * snap_bytes;
    host_dst.clear(), host_src.clear(), host_len.clear();
    for (size_t i = 0; i < nb; ++i) {
        const size_t off = i * page_b, len = std::min(page_b, snap_bytes - off);
        uint8_t* bl = host_pool + static_cast<size_t>(blocks[i]) * page_b;
        host_dst.push_back(put ? bl : entry + off), host_src.push_back(put ? entry + off : bl), host_len.push_back(len);
    }
    return host_batch();
}

// Moves host_upto past every fence whose event has fired (in order); a failed copy is kept in host_error.
void Core::Impl::host_poll() {
    size_t n = 0;
    for (; n < host_fences.size(); ++n) {
        const cudaError_t got = cudaEventQuery(host_fences[n].second);
        if (got == cudaErrorNotReady) break;
        if (got != cudaSuccess && host_error.empty()) host_error = std::string("host tier copy: ") + cudaGetErrorString(got);
        host_upto = host_fences[n].first;
        host_spare.push_back(host_fences[n].second);
    }
    host_fences.erase(host_fences.begin(), host_fences.begin() + static_cast<std::ptrdiff_t>(n));
}

void Core::Impl::read_row(int row, StepResult* out) const {
    const HeadHost& h = *head_host;
    out->argmax = h.argmax[row], out->max_logit = h.max_logit[row], out->lse = h.lse[row];
    std::memcpy(out->top_id, h.top_id + static_cast<size_t>(row) * kTopK, sizeof out->top_id);
    std::memcpy(out->top_logit, h.top_logit + static_cast<size_t>(row) * kTopK, sizeof out->top_logit);
    std::memcpy(out->top_logprob, h.top_logprob + static_cast<size_t>(row) * kTopK, sizeof out->top_logprob);
}

Result<void> Core::Impl::do_reset(int s) {
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
#if FP4_FLASH_NEXT
    experts_log();
#else
    stage_log();
#endif
    round_log();
    if (job.slot == s) job.slot = -1;   // a read in progress is dropped with the slot's content
    if (staged.slot == s) staged.valid = false;
    SlotState& st = slot[s];
    for (int p : st.pages) release_page(p);
    st = SlotState{};
    FP4_CUDA(cudaMemsetAsync(gdn_state + static_cast<size_t>(s) * kGdnLayers * gdn::kStateFloats, 0, kGdnLayers * gdn::kStateBytes,
                             stream.get()));
    if (drafter) FP4_CUDA(kern::draft_rings_clear(rings, s, stream.get()));
    if (dmodel.extra) extra_host[static_cast<size_t>(rings.count) * kern::kDraftExtra + s] = 0;
    return {};
}

Result<void> Core::Impl::do_profile(int s, int reps, Profile* out, std::span<const int32_t> window) {
    FP4_TRY(flush(-1));   // the timed graphs are launched again and again with one control block: nothing pending
    FP4_TRY(do_reset(s));
    // a few real tokens first, so every buffer the family graphs read holds the values of a real pass
    const int32_t warm[4] = {248045, 846, 198, 9419};
    WindowOut wo[1];
    for (int32_t t : warm) {
        const WindowIn wi{s, std::span<const int32_t>(&t, 1)};
        FP4_TRY(run_window(std::span(&wi, 1), Mode::score, wo, nullptr));
    }
    const int32_t timed = 1814;   // the timed passes all compute this position again
    const int rows = window.empty() ? 1 : static_cast<int>(window.size());
    const WindowIn wi{s, window.empty() ? std::span<const int32_t>(&timed, 1) : window};
    auto n = fill(std::span(&wi, 1), window.empty() ? Mode::score : Mode::decode);
    if (!n) return std::unexpected(n.error());
    for (int j = 0; j < rows; ++j) ctl->hfull[j] = 0, ctl->hk[j] = 1;   // the stage-2 head as for greedy decode rows (screened)
    auto timer = gpu::EventTimer::create();
    if (!timer) return std::unexpected(timer.error());
    auto time_graph = [&](const gpu::Graph& g) -> Result<double> {
        std::vector<double> ms;
        for (int i = 0; i < reps; ++i) {
            FP4_TRY(timer->start(stream.get()));
            FP4_TRY(g.launch(stream.get()));
            FP4_TRY(timer->stop(stream.get()));
            auto m = timer->ms();
            if (!m) return std::unexpected(m.error());
            ms.push_back(*m);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    if (rows > 1) {   // a decode window: its own graphs (the families with the head, no body graph)
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(rows, true, false, kAll); });
        if (!g) return fail_with("capturing the profiled window", g.error());
        auto full = time_graph(*g);
        if (!full) return std::unexpected(full.error());
        out->pass_ms = *full, out->body_ms = 0;
        out->kernels = static_cast<int>(g->nodes());
    } else {
        auto full = time_graph(g_full[0]);
        if (!full) return std::unexpected(full.error());
        auto body = time_graph(g_body[0]);
        if (!body) return std::unexpected(body.error());
        out->pass_ms = *full, out->body_ms = *body;
        out->kernels = static_cast<int>(g_full[0].nodes());
    }
    out->families.clear();
    const char* names[kFamilies] = {"hyper-connections (81 reads)", "Gated DeltaNet (30 layers)",
                                    "attention QSA (10 layers + commit)", "MoE (40 layers, 8 experts)",
                                    "PLE / n-gram (layer 1)", "head (lm_head + top-k + accept)",
                                    "DFlash 2 taps + ring commit"};
    out->bytes = 0;
    for (int f = 0; f < kFamilies; ++f) {
        if (f == 6 && !drafter) continue;
        auto g = gpu::Graph::capture(stream.get(), [&] { return record(rows, true, false, 1u << f); });
        if (!g) return fail_with("capturing a family graph", g.error());
        const int nk = fam_kernels[f];
        auto ms = time_graph(*g);
        if (!ms) return std::unexpected(ms.error());
        out->families.push_back({names[f], nk, *ms, fam_bytes[f]});
        out->bytes += fam_bytes[f];
    }
    // The machine's measured read rate, same process, same memory: plain reads of 1 GiB at 8 places in the device
    // block (the weights and buffers), the best one (best of 3 each). This is the plain-read ceiling of lab/memory
    // (278-286 GB/s). One read of the whole block is slower (195-244 GB/s, load_placement --probe); chained chunked
    // reads with PDL reach 2-4 % more (lab/stream).
    {
        const auto* base = static_cast<const uint8_t*>(arena->device_base());
        const size_t used = arena->device_used() & ~size_t{4095};
        const size_t piece = std::min(size_t{1} << 30, used);
        out->read_gbps = 0;
        for (int i = 0; i < 8; ++i) {
            const size_t off = ((used - piece) / 7 * i) & ~size_t{4095};
            auto g = gpu::read_gbps(base + off, piece, stream.get(), 3);
            if (!g) return std::unexpected(g.error());
            out->read_gbps = std::max(out->read_gbps, *g);
        }
    }
    FP4_TRY(stream.sync());
    return do_reset(s);
}

Result<void> Core::Impl::do_fingerprint(int s, Fingerprint* out) {
    if (!opt.test_hooks) return fail("the core was opened without test hooks");
    if (s < 0 || s >= opt.slots) return fail("slot {} out of range", s);
    FP4_TRY(flush(s));
    const SlotState& st = slot[s];
    cudaStream_t cs = stream.get();
    FP4_CUDA(cudaMemsetAsync(hash_acc, 0, 64, cs));
    FP4_CUDA(hash_add(gdn_state + static_cast<size_t>(s) * kGdnLayers * gdn::kStateFloats, kGdnLayers * gdn::kStateFloats, 0, hash_acc + 0, cs));
    // TAIL: only the entries of the open group's committed positions 4 floor(pos/4) .. pos-1 mean anything
    for (int l = 0; l < qsa::kLayers; ++l)
        for (int p = st.pos & ~3; p < st.pos; ++p)
            FP4_CUDA(hash_add(tail + static_cast<size_t>(s) * qsa::kTailFloats + (static_cast<size_t>(l) * 4 + (p & 3)) * qsa::kIdxDim,
                              qsa::kIdxDim, (uint64_t(l) * 4 + (p & 3)) << 32, hash_acc + 1, cs));
    // KV: K and V cells of positions < pos, group keys of the complete groups, every layer
    for (size_t pi = 0; pi * 256 < static_cast<size_t>(st.pos); ++pi) {
        const int cells = std::min(256, st.pos - static_cast<int>(pi) * 256);
        const int groups = std::clamp(st.pos / 4 - static_cast<int>(pi) * 64, 0, 64);
        const uint8_t* page = kv_base + static_cast<size_t>(st.pages[pi]) * page_b;
        for (int l = 0; l < qsa::kLayers; ++l) {
            const uint8_t* blk = page + static_cast<size_t>(l) * qsa::layer_bytes(kv8);
            const uint64_t salt = (static_cast<uint64_t>(pi) * 16 + l) << 36;
            for (int h = 0; h < qsa::kKvHeads; ++h) {
                if (kv8) {   // codes and exponents (4 per cell: one word)
                    const size_t off = static_cast<size_t>(h) * qsa::kPageTokens;
                    FP4_CUDA(hash_add(blk + off * qsa::kCell8, cells * qsa::kCell8 / 4, salt | (uint64_t(h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerV8 + off * qsa::kCell8, cells * qsa::kCell8 / 4,
                                      salt | (uint64_t(2 + h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerKe8 + off * qsa::kKv8Exps, cells, salt | (uint64_t(5 + h) << 32), hash_acc + 2, cs));
                    FP4_CUDA(hash_add(blk + qsa::kLayerVe8 + off * qsa::kKv8Exps, cells, salt | (uint64_t(7 + h) << 32), hash_acc + 2, cs));
                    continue;
                }
                const size_t off = static_cast<size_t>(h) * qsa::kPageTokens * qsa::kCellBytes;
                FP4_CUDA(hash_add(blk + qsa::kLayerK + off, cells * qsa::kCellBytes / 4, salt | (uint64_t(h) << 32), hash_acc + 2, cs));
                FP4_CUDA(hash_add(blk + qsa::kLayerV + off, cells * qsa::kCellBytes / 4, salt | (uint64_t(2 + h) << 32), hash_acc + 2, cs));
            }
            FP4_CUDA(hash_add(blk + qsa::layer_kg(kv8), static_cast<size_t>(groups) * qsa::kIdxDim, salt | (uint64_t(4) << 32), hash_acc + 2, cs));
        }
    }
    for (int p = std::max(0, st.pos - 9); p < st.pos; ++p)
        FP4_CUDA(hash_add(ring + (static_cast<size_t>(s) * ring_rows + p % ring_rows) * kW, kW, uint64_t(p) << 32, hash_acc + 3, cs));
    if (drafter)
        FP4_CUDA(hash_ring(rings.kv, rings.tag, s, std::max(0, st.pos - kDraftReach), st.pos, hash_acc + 5, cs));
    unsigned long long h[6];
    FP4_CUDA(cudaMemcpyAsync(h, hash_acc, sizeof h, cudaMemcpyDeviceToHost, cs));
    FP4_TRY(stream.sync());
    out->gdn = h[0], out->tail = h[1], out->kv = h[2], out->ring = h[3], out->draft = h[5];
    out->pos = st.pos, out->prev1 = st.prev1, out->prev2 = st.prev2;
    return {};
}

// ------------------------------------------------------------------------------------------------ Core

Core::Core(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Core::~Core() {
    if (impl_ && impl_->stream.get()) cudaStreamSynchronize(impl_->stream.get());
    if (impl_) impl_->round_log();
#if FP4_FLASH_NEXT
    if (impl_ && impl_->mover) {   // copies in flight end before their memory goes
        Impl& m = *impl_;
        for (gpu::Stream* s : {&m.x_in, &m.x_out})
            if (s->get()) cudaStreamSynchronize(s->get());
        for (cudaEvent_t e : {m.x_in_done, m.x_out_done})
            if (e) cudaEventDestroy(e);
        m.experts_log();
        if (m.ev_pre) cudaEventDestroy(m.ev_pre);
        for (auto* set : {&m.ev_staged, &m.ev_layer})
            for (cudaEvent_t e : *set)
                if (e) cudaEventDestroy(e);
        if (m.staged_n)
            std::fprintf(stderr, "experts: %llu copied ahead for prompt chunks, %.1f %% of them used; %llu reads of others from RAM\n",
                         static_cast<unsigned long long>(m.staged_n), 100.0 * static_cast<double>(m.staged_used) / static_cast<double>(m.staged_n),
                         static_cast<unsigned long long>(m.unstaged_reads));
        if (const double all = static_cast<double>(m.mover->hits() + m.mover->misses()); all > 0)
            std::fprintf(stderr, "experts: %.1f %% of the choices were on the card, %llu pairs moved\n", 100.0 * static_cast<double>(m.mover->hits()) / all,
                         static_cast<unsigned long long>(m.mover->moved()));
        m.experts_save();
        if (m.x_trace) std::fclose(m.x_trace), m.x_trace = nullptr;
    }
#endif
    if (impl_ && impl_->copy_stream.get()) {   // host tier: copies in flight end before their memory goes
        cudaStreamSynchronize(impl_->copy_stream.get());
        for (auto& f : impl_->host_fences) cudaEventDestroy(f.second);
        for (cudaEvent_t e : impl_->host_spare) cudaEventDestroy(e);
        if (impl_->host_main) cudaEventDestroy(impl_->host_main);
    }
}

std::unique_ptr<Core> Core::open(const CoreOptions& options, std::string* error, OpenInfo* info) {
    auto impl = std::make_unique<Impl>();
    impl->opt = options;
    auto r = impl->init();
    if (info) {
        info->planned = impl->planned;
        info->kv_gib = impl->pool.kv_gib, info->kv_auto = impl->pool.kv_auto;
        info->snapshots = impl->pool.snapshots, info->snapshots_auto = impl->pool.snapshots_auto;
    }
    if (!r) {
        if (error) *error = r.error().message;
        return nullptr;
    }
    if (options.verbose) std::printf("%s", impl->report.c_str());
    return std::unique_ptr<Core>(new Core(std::move(impl)));
}

bool Core::plan(const CoreOptions& options, double device_before, MemoryReport* out, std::string* error) {
    auto impl = std::make_unique<Impl>();
    impl->opt = options;
    impl->plan_only = true;
    impl->device_before = device_before;
    auto sm = gpu::system_memory();
    if (!sm) {
        if (error) *error = sm.error().message;
        return false;
    }
    impl->sys = *sm;
    auto lp = impl->configure();
    if (!lp) {
        if (error) *error = lp.error().message;
        return false;
    }
    const Impl& m = *impl;
    MemoryReport r;
    r.system = m.sys;
    r.pool = m.pool;
    r.device_weights = m.weights_device;
    r.device_tables = m.device_tables;
    r.engine_parts = m.dry_parts;
    if (!m.pool.ok) {   // the last dry layout had no pool: the planned pool's bytes (with Key16's copy) as the KV part
        double rest = m.pool.device_bytes - m.weights_device - static_cast<double>(16ull << 20);
        for (double x : r.engine_parts) rest -= x;
        r.engine_parts[kPartKv] += std::max(0.0, rest);
    }
    // without the pool's final layout (a plan that failed): the block less the weights
    r.device_engine = m.pool.ok ? m.engine_device : m.pool.device_bytes - m.weights_device;
    r.device_before = device_before;
    r.pinned_tables = m.pinned_tables, r.pinned_buffers = m.pinned_buffers, r.pinned_host = m.host_gib * kGiB;
    r.pinned_snapshots = static_cast<double>(m.pool.snapshots) * static_cast<double>(m.snap_bytes);
    r.kv_tokens = m.pool.kv_pages * 256;
    r.max_context = m.start_context, r.slots = m.opt.slots;
    *out = std::move(r);
    return true;
}

int Core::pin_launch_thread() {
    auto r = gpu::pin_launch_thread();
    return r ? *r : -1;
}

int Core::slots() const { return impl_->opt.slots; }
bool Core::has_drafter() const { return impl_->drafter || impl_->mtp > 0; }
int Core::draft_count() const { return impl_->mtp > 0 ? impl_->mtp : kDraftCount; }
bool Core::draft_alternatives() const { return impl_->drafter && !FP4_FLASH_NEXT; }   // (rounds with leaves were never tried with experts in RAM)
void Core::next_token(int slot, int32_t id) {
    if (slot >= 0 && slot < static_cast<int>(impl_->next_id.size())) impl_->next_id[static_cast<size_t>(slot)] = id >= 0 && id < kVocab ? id : -1;
}
int Core::prompt_chunk() const { return impl_->chunk_cap; }

bool Core::hess_dump(std::string* error) {
    Impl& m = *impl_;
    auto bad = [&](std::string w) {
        if (error) *error = std::move(w);
        return false;
    };
    if (m.hess.empty()) return bad("NIBBLER_W4_HESS was not set at open");
    if (cudaStreamSynchronize(m.stream.get()) != cudaSuccess) return bad("stream");
    std::vector<unsigned long long> n(m.hess.size());
    if (cudaMemcpy(n.data(), m.hess_n, n.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of the counts");
    std::error_code ec;
    std::filesystem::create_directories(m.hess_dir, ec);
    std::string js = "[\n";
    std::vector<float> h;
    for (size_t i = 0; i < m.hess.size(); ++i) {
        const Impl::Hess& e = m.hess[i];
        h.resize(static_cast<size_t>(e.K) * e.K);
        if (cudaMemcpy(h.data(), e.H, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of H");
        const std::string name = std::format("L{:02}_{}.f32", e.layer, e.what);
        std::FILE* f = std::fopen((std::filesystem::path(m.hess_dir) / name).string().c_str(), "wb");
        if (!f || std::fwrite(h.data(), 4, h.size(), f) != h.size()) {
            if (f) std::fclose(f);
            return bad("cannot write " + name);
        }
        std::fclose(f);
        js += std::format("  {{\"file\": \"{}\", \"layer\": {}, \"what\": \"{}\", \"K\": {}, \"rows\": {}}}{}\n", name, e.layer,
                          e.what, e.K, n[i], i + 1 < m.hess.size() ? "," : "");
    }
    js += "]\n";
    std::FILE* f = std::fopen((std::filesystem::path(m.hess_dir) / "hess.json").string().c_str(), "wb");
    if (!f) return bad("cannot write hess.json");
    std::fwrite(js.data(), 1, js.size(), f);
    std::fclose(f);
    return true;
}

// NIBBLER_DUMP_QSA: per dumped layer a (attention index) <dir>/iq_a<a>.f32 = int32 {64, rows, 4, 128} then
// [rows][4][128] f32, row i the index queries of position 64 i (zeros where no chunk row sat there; rows below
// position 2,052 hold stale values: they do not select), and <dir>/kg_a<a>.f32 = int32 {groups, 128, pos, 0} then
// [groups][128] f32, the slot's group keys of its complete groups.
bool Core::qsa_dump(int slot, std::string* error) {
    Impl& m = *impl_;
    auto bad = [&](std::string w) {
        if (error) *error = std::move(w);
        return false;
    };
    if (m.qdump_dir.empty()) return bad("NIBBLER_DUMP_QSA was not set at open");
    if (slot < 0 || slot >= m.opt.slots) return bad("slot");
    if (cudaStreamSynchronize(m.stream.get()) != cudaSuccess) return bad("stream");
    std::error_code ec;
    std::filesystem::create_directories(m.qdump_dir, ec);
    const int pos = m.slot[static_cast<size_t>(slot)].pos, groups = pos / 4;
    auto write = [&](const std::string& name, const int32_t (&hdr)[4], const std::vector<float>& v) {
        std::FILE* f = std::fopen((std::filesystem::path(m.qdump_dir) / name).string().c_str(), "wb");
        if (!f) return false;
        const bool ok = std::fwrite(hdr, 4, 4, f) == 4 && std::fwrite(v.data(), 4, v.size(), f) == v.size();
        std::fclose(f);
        return ok;
    };
    std::vector<float> v;
    for (int k = 0; k < Impl::kQdumpLayers; ++k) {
        const int a = Impl::kQdumpLayer[k];
        const int rows = std::min(m.qdump_rows, (pos + 63) / 64);
        v.resize(static_cast<size_t>(rows) * 512);
        if (cudaMemcpy(v.data(), m.qdump[k], v.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return bad("copy of iq");
        if (!write(std::format("iq_a{}.f32", a), {64, rows, 4, 128}, v)) return bad("cannot write iq");
        v.assign(static_cast<size_t>(groups) * 128, 0.0f);
        const size_t page_b = qsa::page_bytes(m.kv8);
        const size_t off = static_cast<size_t>(a) * qsa::layer_bytes(m.kv8) + qsa::layer_kg(m.kv8);
        for (int p = 0; p * 64 < groups; ++p) {
            const int id = m.slot[static_cast<size_t>(slot)].pages[static_cast<size_t>(p)];
            const int n = std::min(64, groups - p * 64);
            if (cudaMemcpy(v.data() + static_cast<size_t>(p) * 64 * 128, m.kv_base + static_cast<size_t>(id) * page_b + off,
                           static_cast<size_t>(n) * 128 * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                return bad("copy of KG");
        }
        if (!write(std::format("kg_a{}.f32", a), {groups, 128, pos, 0}, v)) return bad("cannot write KG");
    }
    return true;
}

int Core::max_context() const { return impl_->opt.max_context; }
int Core::kv_tokens() const { return impl_->growth.pages() * 256; }
int Core::context() const { return impl_->growth.window; }
const GrowState& Core::growth() const { return impl_->growth; }
bool Core::grow(bool for_pages, bool* grown, std::string* error) {
    auto r = impl_->grow_step(for_pages);
    if (!r) {
        if (error) *error = r.error().message;
        return false;
    }
    *grown = *r;
    return true;
}
int Core::rope_delta(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].delta : 0;
}
int Core::media_end(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].media_end : 0;
}
int Core::position(int slot) const {
    return slot >= 0 && slot < impl_->opt.slots ? impl_->slot[static_cast<size_t>(slot)].pos : 0;
}

int Core::wide_rows() const { return impl_->wide; }
int Core::leaf_capacity() const {
    return impl_->leaf_cap;
}
double Core::last_launch_us() const { return impl_->launch_us; }
double Core::last_wait_us() const { return impl_->wait_us; }
double Core::load_seconds() const { return impl_->load_s; }
std::string Core::startup_report() const { return impl_->report; }
int Core::last_bucket() const { return impl_->last_bucket; }

static bool fail_out(const Error& e, std::string* error) {
    if (error) *error = e.message;
    return false;
}

unsigned Core::stage2() const { return impl_->stage2g; }
bool Core::prompt_k8() const { return impl_->prompt_k8; }
bool Core::prompt_r16() const { return impl_->prompt_r16; }
int Core::prompt_hc2() const { return impl_->hc2; }
int Core::prompt_k8_min() const { return impl_->prompt_k8 ? impl_->k8_min : 0; }

bool Core::score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather, ScoreRows* out,
                 std::string* error) {
    return score(slot, tokens, gather, {}, out, error);
}

bool Core::score(int slot, std::span<const int32_t> tokens, std::span<const int32_t> gather,
                 std::span<const uint8_t> force, ScoreRows* out, std::string* error, const MediaPlan* media) {
    if (!out) return fail_out(Error{"score: no output"}, error);
    if (auto r = impl_->do_score(slot, tokens, gather, force, out, media); !r) return fail_out(r.error(), error);
    return true;
}

unsigned stage2_from_env() {
    if (const char* e = std::getenv("NIBBLER_STAGE2")) {
        unsigned m = 0;
        std::string_view v(e);
        for (size_t a = 0; a < v.size();) {
            size_t b = v.find(',', a);
            if (b == std::string_view::npos) b = v.size();
            const std::string_view w = v.substr(a, b - a);
            if (w == "gdn") m |= kStageGdn;
            else if (w == "attn") m |= kStageAttn;
            else if (w == "attn_q") m |= kStageAttnQ;
            else if (w == "attn_k") m |= kStageAttnK;
            else if (w == "attn_v") m |= kStageAttnV;
            else if (w == "attn_o") m |= kStageAttnO;
            else if (w == "shared") m |= kStageShared;
            else if (w == "hc") m |= kStageHc;
            else if (w == "head") m |= kStageHead;
            else if (w == "moe_y") m |= kStageMoeY;
            else if (w == "kv8") m |= kStageKv8;
            else if (w == "moe_a8") m |= kStageMoeA8;
            else if (w == "dense_a8") m |= kStageDenseA8;
            else if (w == "dense_w4") m |= kStageDenseW4;
            a = b + 1;
        }
        return m;
    }
    if (const char* e = std::getenv("NIBBLER_STAGE")) return std::atoi(e) == 2 ? kStageAvailable : 0u;
    return kStageDefault;
}

unsigned serve_stage2() {
#if FP4_SM80
    // The CMP 170HX reads its memory four to five times as fast as the Spark: there the savings cost more time than the bytes
    // they save (tools/compare.py, 2026-12-20: without them 9 % faster writing, 35 % faster reading, and closer to the
    // checkpoint). Its server runs the checkpoint as it is; NIBBLER_STAGE2 still chooses any groups.
    unsigned m = 0;
#else
    unsigned m = kStageServe;
#endif
    if (const char* e = std::getenv("NIBBLER_KV8"); e && *e) m = e[0] == '0' ? m & ~kStageKv8 : m | kStageKv8;
    return m;
}

std::string stage_name(unsigned g) {
    if (!g) return "stage 1";
    std::string s = "stage 2 (";
    // all four attention parts print as "attn" (the M7 name), fewer as their own names
    const bool attn = (g & kStageAttn) == kStageAttn;
    const std::pair<unsigned, const char*> names[] = {
        {kStageGdn, "gdn"},         {attn ? kStageAttn : kStageAttnQ, attn ? "attn" : "attn_q"},
        {attn ? 0u : kStageAttnK, "attn_k"}, {attn ? 0u : kStageAttnV, "attn_v"}, {attn ? 0u : kStageAttnO, "attn_o"},
        {kStageShared, "shared"},   {kStageHc, "hc"}, {kStageHead, "head"}, {kStageMoeY, "moe_y"},
        {kStageKv8, "kv8"}, {kStageMoeA8, "moe_a8"}, {kStageDenseA8, "dense_a8"}, {kStageDenseW4, "dense_w4"}};
    bool first = true;
    for (const auto& [bit, name] : names)
        if (g & bit) s += std::string(first ? "" : ", ") + name, first = false;
    return s + ")";
}

bool Core::reset(int slot, std::string* error) {
    if (auto r = impl_->do_reset(slot); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::step(int slot, int token, bool logits, StepResult* out, std::string* error) {
    Impl& m = *impl_;
    const int32_t t = token;
    const WindowIn wi{slot, std::span<const int32_t>(&t, 1)};
    WindowOut wo[1];
    if (auto r = m.run_window(std::span(&wi, 1), logits ? Mode::score : Mode::prompt, wo, nullptr); !r)
        return fail_out(r.error(), error);
    if (logits && out) m.read_row(0, out);
    return true;
}

bool Core::prompt(int slot, std::span<const int32_t> tokens, const std::function<bool(int)>& progress, std::string* error,
                  int nv4) {
    if (auto r = impl_->do_prompt(slot, tokens, progress, nv4); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::prompt_start(int slot, std::span<const int32_t> tokens, std::string* error, int w4, const MediaPlan* media,
                        int snap) {
    if (auto r = impl_->job_start(slot, tokens, w4, media, snap); !r) return fail_out(r.error(), error);
    return true;
}
int Core::snapshot_reach() const { return impl_->stage_snap ? kSnapReach : 0; }

bool Core::prompt_run(int parts, int* read, bool* finished, std::string* error) {
    int rd = 0;
    bool fin = false;
    if (auto r = impl_->job_run(parts, &rd, &fin); !r) {
        impl_->job.slot = -1;
        return fail_out(r.error(), error);
    }
    if (read) *read = rd;
    if (finished) *finished = fin;
    return true;
}

void Core::prompt_abort() { impl_->job.slot = -1; }
int Core::prompt_slot() const { return impl_->job.slot; }
bool Core::prompt_mid_chunk() const { return impl_->job.slot >= 0 && impl_->job.part != 0; }

int Core::kv_free_pages() const { return static_cast<int>(impl_->free_pages.size()); }
std::span<const int> Core::slot_pages(int slot) const {
    if (slot < 0 || slot >= impl_->opt.slots) return {};
    return impl_->slot[static_cast<size_t>(slot)].pages;
}
void Core::retain_pages(std::span<const int> pages) {
    for (int p : pages)
        if (p >= 0 && p < impl_->kv_ids && impl_->page_ref[static_cast<size_t>(p)] > 0) ++impl_->page_ref[static_cast<size_t>(p)];
}
void Core::release_pages(std::span<const int> pages) {
    for (int p : pages) impl_->release_page(p);
}
std::vector<int> Core::take_pages(int n) {
    std::vector<int> v;
    for (int p; static_cast<int>(v.size()) < n && (p = impl_->alloc_page()) >= 0;) v.push_back(p);
    return v;
}
int Core::page_refs(int page) const {
    return page >= 0 && page < impl_->kv_ids ? impl_->page_ref[static_cast<size_t>(page)] : 0;
}

int Core::host_blocks() const { return impl_->host_n; }
size_t Core::host_block_bytes() const { return impl_->page_b; }
int Core::host_snapshot_blocks() const {
    return static_cast<int>((impl_->snap_bytes + impl_->page_b - 1) / impl_->page_b);
}
bool Core::host_put_pages(std::span<const int> pages, std::span<const int> blocks, std::string* error) {
    if (auto r = impl_->host_pages(pages, blocks, true); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::host_get_pages(std::span<const int> blocks, std::span<const int> pages, std::string* error) {
    if (auto r = impl_->host_pages(pages, blocks, false); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::host_put_snapshot(int entry, std::span<const int> blocks, std::string* error) {
    if (auto r = impl_->host_snap(entry, blocks, true); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::host_get_snapshot(std::span<const int> blocks, const SnapshotInfo& info, int entry, std::string* error) {
    if (auto r = impl_->host_snap(entry, blocks, false); !r) return fail_out(r.error(), error);
    impl_->snap_info[static_cast<size_t>(entry)] = info;
    return true;
}
bool Core::host_fence(uint64_t* fence, std::string* error) {
    Impl& m = *impl_;
    if (!m.host_n) return fail_out(Error{"the host tier is off (host_cache_gib 0)"}, error);
    cudaEvent_t e = nullptr;
    if (!m.host_spare.empty()) {
        e = m.host_spare.back();
        m.host_spare.pop_back();
    } else if (const cudaError_t c = cudaEventCreateWithFlags(&e, cudaEventDisableTiming); c != cudaSuccess) {
        return fail_out(Error{std::string("cudaEventCreate: ") + cudaGetErrorString(c)}, error);
    }
    if (const cudaError_t c = cudaEventRecord(e, m.copy_stream.get()); c != cudaSuccess) {
        m.host_spare.push_back(e);
        return fail_out(Error{std::string("cudaEventRecord: ") + cudaGetErrorString(c)}, error);
    }
    m.host_fences.emplace_back(m.host_next, e);
    *fence = m.host_next++;
    return true;
}
bool Core::host_done(uint64_t fence) {
    Impl& m = *impl_;
    if (fence <= m.host_upto) return true;
    m.host_poll();
    return fence <= m.host_upto;
}
bool Core::host_wait(uint64_t fence, std::string* error) {
    Impl& m = *impl_;
    while (fence > m.host_upto && !m.host_fences.empty()) {
        cudaEventSynchronize(m.host_fences.front().second);   // its error, if any, comes from the query in host_poll
        m.host_poll();
    }
    if (!m.host_error.empty()) return fail_out(Error{m.host_error}, error);
    return true;
}

int Core::snapshot_count() const { return impl_->opt.snapshots; }
size_t Core::snapshot_bytes() const { return impl_->snap_bytes; }
SnapshotInfo Core::snapshot_info(int entry) const {
    return entry >= 0 && entry < impl_->opt.snapshots ? impl_->snap_info[static_cast<size_t>(entry)] : SnapshotInfo{};
}
bool Core::snapshot_save(int slot, int entry, std::string* error) {
    if (auto r = impl_->do_snapshot_save(slot, entry); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::snapshot_save_staged(int slot, int entry, std::string* error) {
    if (auto r = impl_->do_snapshot_save_staged(slot, entry); !r) return fail_out(r.error(), error);
    return true;
}
bool Core::resume(int slot, int entry, std::span<const int32_t> history, std::span<const int> pages, bool adopt,
                  std::string* error) {
    if (auto r = impl_->do_resume(slot, entry, history, pages, adopt); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::window(std::span<const WindowIn> in, Mode mode, std::span<WindowOut> out, std::string* error) {
    if (auto r = impl_->run_window(in, mode, out, nullptr); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::row_result(int row, StepResult* out, std::string* error) const {
    if (!impl_->have_logits || row < 0 || row >= impl_->logit_rows)
        return fail_out(Error{std::format("no logits for row {}", row)}, error);
    impl_->read_row(row, out);
    return true;
}

int Core::last_experts(std::string* error) const {
    int n = -1;
    if (auto r = gpu::check(cudaMemcpy(&n, impl_->moe_s.nexp, 4, cudaMemcpyDeviceToHost), "reading nexp"); !r) {
        fail_out(r.error(), error);
        return -1;
    }
    return n;
}

const int32_t* Core::expert_stats() const { return impl_->xstat_host; }

const uint8_t* Core::routes() const {
#if FP4_FLASH_NEXT
    return nullptr;   // 512 experts a layer, the view stores bytes: off
#else
    return impl_->route_host;
#endif
}

bool Core::read_logits(float* dst, std::string* error) const { return read_logits_row(0, dst, error); }

bool Core::read_logits_row(int row, float* dst, std::string* error) const {
    if (!impl_->have_logits || row < 0 || row >= impl_->logit_rows)
        return fail_out(Error{std::format("no logits for row {}", row)}, error);
    if (auto r = gpu::check(cudaMemcpy(dst, impl_->logits + static_cast<size_t>(row) * kVocab, kVocab * 4,
                                       cudaMemcpyDeviceToHost),
                            "reading logits");
        !r)
        return fail_out(r.error(), error);
    return true;
}

bool Core::save_state(int slot, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (slot < 0 || slot >= m.opt.slots) return fail_out(Error{"slot out of range"}, error);
    if (auto f = m.flush(slot); !f) return fail_out(f.error(), error);
    const Impl::SlotState& st = m.slot[slot];
    cudaStream_t s = m.stream.get();
    const size_t gs = static_cast<size_t>(slot) * kGdnLayers * gdn::kStateFloats, ts = static_cast<size_t>(slot) * qsa::kTailFloats;
    auto r = gpu::check(cudaMemcpyAsync(m.snap_gdn + gs, m.gdn_state + gs, kGdnLayers * gdn::kStateBytes, cudaMemcpyDeviceToDevice, s),
                        "saving the state");
    if (r) r = gpu::check(cudaMemcpyAsync(m.snap_tail + ts, m.tail + ts, qsa::kTailFloats * 4, cudaMemcpyDeviceToDevice, s),
                          "saving the TAIL");
    if (r && m.drafter) r = m.copy_ring(slot, true);
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    m.saved[slot] = {true, st.pos, st.prev1, st.prev2, st.delta, st.media_end};
    return true;
}

bool Core::restore_state(int slot, std::string* error) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.opt.slots || !m.saved[slot].valid) return fail_out(Error{"no saved state for this slot"}, error);
    Impl::SlotState& st = m.slot[slot];
    cudaStream_t s = m.stream.get();
    const size_t gs = static_cast<size_t>(slot) * kGdnLayers * gdn::kStateFloats, ts = static_cast<size_t>(slot) * qsa::kTailFloats;
    auto r = gpu::check(cudaMemcpyAsync(m.gdn_state + gs, m.snap_gdn + gs, kGdnLayers * gdn::kStateBytes, cudaMemcpyDeviceToDevice, s),
                        "restoring the state");
    if (r) r = gpu::check(cudaMemcpyAsync(m.tail + ts, m.snap_tail + ts, qsa::kTailFloats * 4, cudaMemcpyDeviceToDevice, s),
                          "restoring the TAIL");
    if (r && m.drafter) r = m.copy_ring(slot, false);
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    const Impl::Saved& sv = m.saved[slot];
    st.pos = sv.pos, st.prev1 = sv.prev1, st.prev2 = sv.prev2;   // pages stay: KV is position-addressed
    st.delta = sv.delta, st.media_end = sv.media_end;
    st.pkeep = 0;   // the saved state holds every committed row
    return true;
}

bool Core::fingerprint(int slot, Fingerprint* out, std::string* error) {
    if (auto r = impl_->do_fingerprint(slot, out); !r) return fail_out(r.error(), error);
    return true;
}

bool Core::logits_hash(int row, uint64_t* out, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (!m.have_logits || row < 0 || row >= m.logit_rows) return fail_out(Error{std::format("no logits for row {}", row)}, error);
    cudaStream_t s = m.stream.get();
    unsigned long long h = 0;
    auto r = gpu::check(cudaMemsetAsync(m.hash_acc + 4, 0, 8, s), "hash");
    if (r) r = gpu::check(hash_add(m.logits + static_cast<size_t>(row) * kVocab, kVocab, 0, m.hash_acc + 4, s), "hash");
    if (r) r = gpu::check(cudaMemcpyAsync(&h, m.hash_acc + 4, 8, cudaMemcpyDeviceToHost, s), "hash");
    if (r) r = m.stream.sync();
    if (!r) return fail_out(r.error(), error);
    *out = h;
    return true;
}

bool Core::draft_q(int slot, DraftQView* out, std::string* error) {
    static_assert(sizeof(DraftQView) == sizeof(kern::DraftQ) && kern::kDraftCand == 16 && kern::kDraftDrafts == kDraftCount);
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (!m.qtab || slot < 0 || slot >= m.opt.slots) return fail_out(Error{"no sampled drafts for this slot"}, error);
    auto r = gpu::check(cudaMemcpy(out, m.qtab + slot, sizeof(DraftQView), cudaMemcpyDeviceToHost), "draft_q");
    if (!r) return fail_out(r.error(), error);
    return true;
}

bool Core::cut_taps(int rows, float* out, std::string* error) {
    Impl& m = *impl_;
    if (!m.cut_taps) return fail_out(Error{"no cut taps (test_hooks and NIBBLER_CUT_TAP)"}, error);
    auto r = gpu::check(cudaMemcpy(out, m.cut_taps, static_cast<size_t>(rows) * kH * 4, cudaMemcpyDeviceToHost), "cut_taps");
    if (!r) return fail_out(r.error(), error);
    return true;
}

bool Core::draft_lattice(int s, int32_t* cand, float* lattice, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.test_hooks) return fail_out(Error{"the core was opened without test hooks"}, error);
    if (!m.draft_scratch || s < 0 || s >= kDraftTier[m.draft_tiers - 1]) return fail_out(Error{"no drafter pass slot"}, error);
    const kern::DraftDebug d = kern::draft_debug(m.draft_scratch, kDraftTier[m.draft_tiers - 1]);
    constexpr size_t kRow7 = kern::kDraftDrafts * kern::kDraftCand;
    auto r = gpu::check(cudaMemcpy(cand, d.cand + s * kRow7, kRow7 * 4, cudaMemcpyDeviceToHost), "draft_lattice");
    if (r) r = gpu::check(cudaMemcpy(lattice, d.lattice + s * kRow7 * kern::kDraftCand, kRow7 * kern::kDraftCand * 4,
                                     cudaMemcpyDeviceToHost), "draft_lattice");
    if (!r) return fail_out(r.error(), error);
    return true;
}

bool Core::step_debug(int slot, int token, const int* force, StepResult* out, DebugResult* dbg, std::string* error) {
    Impl& m = *impl_;
    if (!m.opt.debug) return fail_out(Error{"the core was opened without debug"}, error);
    for (int i = 0; i < kLayers * kExpertsPerRow; ++i) m.force_host[i] = force ? force[i] : -1;
    const int32_t t = token;
    const WindowIn wi{slot, std::span<const int32_t>(&t, 1)};
    WindowOut wo[1];
    if (auto r = m.run_window(std::span(&wi, 1), Mode::score, wo, &m.g_debug); !r) return fail_out(r.error(), error);
    if (out) m.read_row(0, out);
    if (!dbg) return true;
    std::vector<float> R(static_cast<size_t>(kLayers) * kW), Y(static_cast<size_t>(kLayers) * kH), wa(kLayers * 4),
        wm(kLayers * 4), idx(kLayers * kExpertsPerRow);
    dbg->streams.assign(41ull * kW, 0.f);
    dbg->weights.assign(kLayers * kExpertsPerRow, 0.f);
    dbg->h.assign(kH, 0.f);
    auto get = [&](void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, m.stream.get());
    };
    cudaError_t e = cudaSuccess;
    if (e == cudaSuccess) e = get(dbg->streams.data(), m.taps.stream0, kW * 4);
    if (e == cudaSuccess) e = get(R.data(), m.taps.R, R.size() * 4);
    if (e == cudaSuccess) e = get(Y.data(), m.taps.Y, Y.size() * 4);
    if (e == cudaSuccess) e = get(wa.data(), m.taps.w_attn, wa.size() * 4);
    if (e == cudaSuccess) e = get(wm.data(), m.taps.w_mlp, wm.size() * 4);
    if (e == cudaSuccess) e = get(idx.data(), m.taps.idx, idx.size() * 4);
    if (e == cudaSuccess) e = get(dbg->weights.data(), m.taps.wts, dbg->weights.size() * 4);
    if (e == cudaSuccess) e = get(dbg->h.data(), m.taps.h, kH * 4);
    if (e == cudaSuccess) e = cudaStreamSynchronize(m.stream.get());
    if (e != cudaSuccess) return fail_out(Error{std::string("reading the debug taps: ") + cudaGetErrorString(e)}, error);
    // stream after layer l = R + w_mlp * Y (the fold the next read does, bit for bit: fmaf in f32)
    for (int l = 0; l < kLayers; ++l)
        for (int c = 0; c < 4; ++c)
            for (int d = 0; d < kH; ++d) {
                const size_t i = static_cast<size_t>(c) * kH + d;
                dbg->streams[(l + 1ull) * kW + i] = std::fmaf(wm[4 * l + c], Y[static_cast<size_t>(l) * kH + d], R[static_cast<size_t>(l) * kW + i]);
            }
    dbg->experts.resize(kLayers * kExpertsPerRow);
    std::memcpy(dbg->experts.data(), idx.data(), idx.size() * 4);
    dbg->inject.resize(kLayers * 8);
    for (int l = 0; l < kLayers; ++l)
        for (int c = 0; c < 4; ++c) dbg->inject[8 * l + c] = wa[4 * l + c], dbg->inject[8 * l + 4 + c] = wm[4 * l + c];
    return true;
}

bool Core::profile(int slot, int reps, Profile* out, std::string* error, std::span<const int32_t> window) {
    if (auto r = impl_->do_profile(slot, reps, out, window); !r) return fail_out(r.error(), error);
    return true;
}

}  // namespace fp4::engine
