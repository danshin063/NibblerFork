// vec16_tests.cpp - src/json/vec16.h (the x86-64 stand-ins of the NEON operations) against the real NEON intrinsics,
// on an Arm machine: every operation on random blocks and on the byte values around its limits.
#if !defined(__aarch64__)
#include <cstdio>
int main() {
    std::printf("vec16: nothing to compare with on this processor (json_tests covers the users of vec16.h)\n");
    return 0;
}
#else
#include <arm_neon.h>

#include <cstdio>
#include <cstring>
#include <random>

#define FP4_VEC16_TEST
#include "src/json/vec16.h"

namespace v = fp4::vec16;

int main() {
    std::mt19937 rng(1);
    long checks = 0, wrong = 0;
    auto same = [&](const char* what, uint8x16_t want, v::uint8x16_t got) {
        ++checks;
        if (std::memcmp(&want, &got, 16) != 0 && ++wrong < 20) std::printf("%s differs\n", what);
    };
    for (int round = 0; round < 200000; ++round) {
        uint8_t x[16], y[16];
        for (int i = 0; i < 16; ++i) {
            x[i] = static_cast<uint8_t>(rng()), y[i] = static_cast<uint8_t>(rng());
            if (round & 1) y[i] = static_cast<uint8_t>(x[i] + static_cast<int>(rng() % 3) - 1);
            if (round & 2) x[i] &= 0x1F;
        }
        const uint8x16_t a = vld1q_u8(x), b = vld1q_u8(y);
        const v::uint8x16_t p = v::vld1q_u8(x), q = v::vld1q_u8(y);
        same("add", vaddq_u8(a, b), v::vaddq_u8(p, q));
        same("and", vandq_u8(a, b), v::vandq_u8(p, q));
        same("or", vorrq_u8(a, b), v::vorrq_u8(p, q));
        same("xor", veorq_u8(a, b), v::veorq_u8(p, q));
        same("eq", vceqq_u8(a, b), v::vceqq_u8(p, q));
        same("lt", vcltq_u8(a, b), v::vcltq_u8(p, q));
        same("lt signed", vcltq_s8(vreinterpretq_s8_u8(a), vdupq_n_s8(x[0])), v::vcltq_s8(v::vreinterpretq_s8_u8(p), v::vdupq_n_s8(x[0])));
        same("shr", vshrq_n_u8(a, 4), v::vshrq_n_u8(p, 4));
        same("qsub", vqsubq_u8(a, b), v::vqsubq_u8(p, q));
        same("table", vqtbl1q_u8(b, a), v::vqtbl1q_u8(q, p));
        same("table, any index", vqtbl1q_u8(a, b), v::vqtbl1q_u8(p, q));
        same("ext 13", vextq_u8(a, b, 13), v::vextq_u8(p, q, 13));
        same("ext 14", vextq_u8(a, b, 14), v::vextq_u8(p, q, 14));
        same("ext 15", vextq_u8(a, b, 15), v::vextq_u8(p, q, 15));
        ++checks;
        if (vmaxvq_u8(a) != v::vmaxvq_u8(p) && ++wrong < 20) std::printf("max differs\n");
        ++checks;
        // only ever taken of a comparison's result: bytes 00 and FF
        const uint8x16_t mask = vceqq_u8(a, b);
        if (vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(mask), 4)), 0) != v::nibbles_of(v::vceqq_u8(p, q)) &&
            ++wrong < 20)
            std::printf("nibbles differ\n");
    }
    std::printf("vec16: %ld checks, %ld wrong\n", checks, wrong);
    return wrong != 0;
}
#endif
