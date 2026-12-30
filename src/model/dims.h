// dims.h - the sizes of the one model a program is built for (NIBBLER_MODEL in CMakeLists.txt, build.sh): the kernels have them
// as constants, so every loop is unrolled for them and nothing of the other model is in the program.
//   qwen4        Qwen4-35B-A3B (the default)
//   flash-next   Qwen3.8-Flash-Next
// Names and values are those of config.json. Standard library only: CUDA sources include it.
#pragma once

#ifndef FP4_FLASH_NEXT
#error "FP4_FLASH_NEXT (0 or 1) comes from CMakeLists.txt: NIBBLER_MODEL"
#endif

namespace fp4::dims {

#if FP4_FLASH_NEXT
inline constexpr int kHidden = 2560, kLayers = 48;
inline constexpr int kExperts = 512, kTopK = 10, kInner = 640;   // moe_intermediate_size = shared_expert_intermediate_size
inline constexpr int kHcRank = 320;
inline constexpr int kHeads = 24, kAttnLayers = 12;              // full attention (key/value heads 2, head width 256: both models)
inline constexpr int kGdnValueHeads = 48, kGdnLayers = 36;       // linear attention (key heads 16, width 128: both models)
inline constexpr unsigned long long kNgramRows = 320001536ull;   // 128 shards of 2,500,012 rows
#else
inline constexpr int kHidden = 2048, kLayers = 40;
inline constexpr int kExperts = 256, kTopK = 8, kInner = 512;
inline constexpr int kHcRank = 256;
inline constexpr int kHeads = 16, kAttnLayers = 10;
inline constexpr int kGdnValueHeads = 32, kGdnLayers = 30;
inline constexpr unsigned long long kNgramRows = 160003584ull;   // 128 shards of 1,250,028 rows
#endif

// An NVFP4 matrix whose K is no multiple of 256 has a part-filled last scale quad (src/load/fragment.h), and its K-chain
// ends inside a unit of 4 steps: only then do the product loops carry the code for it.
inline constexpr bool kPartQuads = kInner % 256 != 0 || kHidden % 256 != 0;

}  // namespace fp4::dims
