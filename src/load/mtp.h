// mtp.h - the 512 experts of the MTP block (src/engine/mtp.h). NVIDIA's NVFP4 checkpoint keeps them in FP8: E4M3 values times one BF16
// factor per 128 x 128 block (`weight_scale_inv`, a factor in spite of its name). The engine's expert kernels read NVFP4, so they
// are converted once, on the CPU, and kept beside the weights (1.4 GB). They only draft: the conversion's loss costs accepted
// drafts, never an answer's bits.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "src/gpu/result.h"
#include "src/model/model.h"

namespace fp4::load {

struct MtpExperts {
    int experts = 0, inner = 0, hidden = 0;
    size_t block_bytes = 0;            // one expert's block, the layout of LoadOptions::expert_blocks (kern::MoeLayer::where)
    std::vector<float> gu2, dn2;       // [experts] weight_scale_2 of gate and up (one for both), of down
    double seconds = 0;
    bool converted = false;            // true: made now from the checkpoint, false: read from the file
    std::string note;                  // why the file was not used or not written (empty: all well)
};

// Is the whole MTP block in this checkpoint, its experts in the FP8 form above? Else the reason.
bool mtp_present(const model::TensorIndex& idx, const model::TextConfig& c, std::string* why);

// Every expert's block in turn, 0 .. experts - 1, to `take` (the calling thread). `file`: where the converted ones are kept; read if it is
// there and belongs to this checkpoint, else written.
Result<MtpExperts> load_mtp_experts(const model::TensorIndex& idx, const model::TextConfig& c, const std::filesystem::path& file,
                                    const std::function<Result<void>(int expert, const uint8_t* block)>& take);

// One matrix pair of the conversion (also the test's): x [M][K] -> NVFP4 codes [M][K / 2] (low nibble = even column) and E4M3 scales
// [M][K / 16] with the given weight_scale_2; the scale of every 16 values is the best of a few by squared error.
void nvfp4_quantize(const float* x, int M, int K, float scale2, uint8_t* codes, uint8_t* scales);
float nvfp4_scale2(float amax);        // so that the largest value is code 6 times the largest scale
float e4m3_value(uint8_t b);

}  // namespace fp4::load
