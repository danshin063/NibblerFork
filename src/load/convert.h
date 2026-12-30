// convert.h - the load-time conversion kernel: takes one read block (in pinned mapped memory) and writes every
// piece of a tensor it holds to its place, as stored or permuted into fragment order (fragment.h). Plain types only:
// included by C++23 host code and by the CUDA file.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::load {

enum PieceLayout : uint32_t {
    kAsStored = 0,    // dst[b] = tensor byte b
    kFp4Codes = 1,    // codes [R][K/2] -> fragment order
    kFp4Scales = 2,   // scales [R][K/16] -> K3 scale order
};

// Added to kFp4Codes / kFp4Scales: the tensor is the gate (1) or the up (2) half of a fused gate+up matrix: stored row r is fused
// row 16 (r / 8) + r % 8, + 8 for up. Only where the loader places experts as blocks (LoadOptions::expert_blocks).
enum PieceHalf : uint32_t { kHalfShift = 8, kGateHalf = 1u << kHalfShift, kUpHalf = 2u << kHalfShift };

// One piece: the part of one tensor that lies in one read block. 32 bytes; the table lives in mapped memory.
struct GpuPiece {
    uint64_t dst;     // device address of the tensor's destination (its byte 0, whatever the layout)
    uint64_t tofs;    // tensor-relative byte of the piece's first byte (a multiple of 4; as stored: of 2)
    uint32_t src;     // offset of that byte in the block
    uint32_t bytes;   // a multiple of 4; as stored: of 2
    uint32_t layout;  // PieceLayout, PieceHalf
    uint32_t cols;    // K (columns of the matrix) for the FP4 layouts
};
static_assert(sizeof(GpuPiece) == 32);

// Converts all `count` pieces of the block at `block` (device-visible). Asynchronous on `stream`.
cudaError_t enqueue_convert(const GpuPiece* pieces, uint32_t count, const uint8_t* block, cudaStream_t stream);

}  // namespace fp4::load
