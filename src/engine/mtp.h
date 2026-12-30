// mtp.h - the small kernels of the MTP block (multi-token prediction, Qwen3.8-Flash-Next's own draft model: `mtp.*` in the
// checkpoint). One decoder layer that continues the model: from the four streams before the final mixer of the row at position i
// and the embedding of the token at i + 1 it predicts the token at i + 2.
//   x_c = fc_hidden rms(h; w_h)_c + fc_embedding rms(e; w_e)     c = 0..3, h normed as one vector of 4 x 2560 values, the gain 1 + w
//   then a layer of the model's own form: attention (QSA), experts, both behind hyper-connections, the mixer, the shared head.
//   Its streams before the mixer are the h of the next step, with the token just drafted.
// The heavy parts are the model's kernels (hc, qsa, moe, prod, head); core.cpp puts them together (record_mtp). Drafts only: what is
// computed here never changes a token, only how many are kept per round.
//
// The block's keys and values cover the whole conversation: every row the model keeps passes its attention's inputs too, one
// token late (the row's next token must be known). A decode round, after the accept:
//   A  every row of the window: x, the attention read, k, v and the index key into the pages (positions of the rows themselves)
//   B  the last kept row of each drafted slot: the rest of the layer -> the first draft
//   S  per further draft one row more, at the positions behind it. Its cells are guesses; A of the next round writes them again.
// No programmatic dependent launch in here: the tables are written inside the graph and the qsa kernels read them before their
// wait. So FP4_SM80 only, where a kernel starts when the one before it has ended.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kern/qsa/qsa.h"
#include "src/model/dims.h"

namespace fp4::engine {

inline constexpr int kMtpMaxDrafts = 7, kMtpMaxSlots = 32, kMtpMaxRows = 128;   // = kDraftCount, kMaxWindowSlots, kAcceptRows (core.cpp checks)

// Device memory, rewritten by mtp_plan in every round.
struct MtpTables {
    int32_t n4;                                  // 4 x the window's live rows
    int32_t nd, nd4;                             // drafted slots, 4 x
    int32_t pad;
    int32_t next[kMtpMaxRows];                   // the token after each row of the window
    int32_t last[kMtpMaxSlots];                  // the row B continues from, per drafted slot
    int32_t state[kMtpMaxSlots];
    int32_t draft[kMtpMaxSlots];                 // the newest draft of each slot: the next step's token
    qsa::Slot a[kMtpMaxSlots];                   // A: the window's slots; keep = the rows whose index keys are final (all but B's)
    qsa::Slot step[kMtpMaxDrafts][kMtpMaxSlots];   // B, then S: one row per drafted slot
};

struct MtpPlan {
    const int32_t* nrows = nullptr;       // live rows of the window
    const int32_t* ids = nullptr;         // [rows] its tokens
    const qsa::Slot* slots = nullptr;     // its slots, with the accept's keep
    int32_t max_slots = 0;
    const int32_t* anchor = nullptr;      // [max_slots][4] AcceptArgs::draft_slot: [1] = the token after the last kept row
    const int32_t* host_next = nullptr;   // prompt windows (no accept): [max_slots] that token, instead of `anchor`
    int32_t drafted = 0;                  // capacity of the drafting part (0: A only)
    const int32_t* n_drafted = nullptr;   // the window's first *n_drafted slots draft
};
cudaError_t mtp_plan(const MtpPlan& p, MtpTables* t, cudaStream_t s);

// h [rows][4 x kHidden] f32 -> xh [4 rows][kHidden] bf16; the embedding rows of next[r] -> xe [rows][kHidden] bf16; both normed.
// Rows r < min(ncap, *nrows). n4 (may be nullptr) = 4 x the live rows. emb: the whole table, mapped RAM or device.
struct MtpIn {
    const float* h = nullptr;
    const uint16_t *wh = nullptr, *we = nullptr;   // pre_fc_norm_hidden [4 x kHidden], pre_fc_norm_embedding [kHidden]
    const uint16_t* emb = nullptr;
    const int32_t* next = nullptr;
    const int32_t* nrows = nullptr;
    uint16_t *xh = nullptr, *xe = nullptr;
    int32_t* n4 = nullptr;
};
cudaError_t mtp_in(const MtpIn& a, int ncap, cudaStream_t s);
// x [rows][4][kHidden] += e [rows][kHidden]
cudaError_t mtp_add(float* x, const float* e, const int32_t* nrows, int ncap, cudaStream_t s);

// B's rows out of A's: streams, attention input and injection weights of row last[k] -> row k; and the slot's TAIL of the MTP
// layer is not touched. k < min(ncap, nd).
cudaError_t mtp_pick(const MtpTables* t, const float* R, const float* X, const float* W, float* Rb, float* Xb, float* Wb, int ncap,
                     cudaStream_t s);
// The MTP layer's TAIL of every drafted slot into a second array of TAILs (the guesses' rows commit there).
cudaError_t mtp_tail_copy(const MtpTables* t, const float* tail, float* spare, int ncap, cudaStream_t s);
// The drafts' head reads an NVFP4 copy of lm_head (0.36 GB instead of 1.27 GB per draft); this scores its kMtpBest best ids once more
// from the BF16 rows, as the BF16 head does: argmax[r] = the best of them (value desc, id asc). top [ncap][kMtpBest]; x f32 rows.
inline constexpr int kMtpBest = 16;
cudaError_t mtp_rescore(const uint16_t* lm_head, const float* x, const int32_t* top, const int32_t* nrows, int32_t* argmax, int ncap, cudaStream_t s);
// Draft j of every drafted slot: argmax -> t->draft and ids[k * ld + j]; its probability exp(max - lse) -> q[k * ld + j].
cudaError_t mtp_out(MtpTables* t, const int32_t* argmax, const float* max_logit, const float* lse, int32_t* ids, float* q, int ld,
                    int j, int ncap, cudaStream_t s);

}  // namespace fp4::engine
