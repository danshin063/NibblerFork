// fragment_tests - the load-time layout of NVFP4 matrices (src/load/fragment.h) on the host, no GPU and no files: every stored
// code word and scale byte has a place of its own inside the matrix, for the sizes of Qwen4-35B-A3B (K 2048, 512) and of
// Qwen3.8-Flash-Next (K 2560, 640; the last scale quad of K = 640 is half filled).
#include <cstdio>
#include <vector>

#include "src/load/fragment.h"

using namespace fp4::load;

int main() {
    int checks = 0, failed = 0;
    auto expect = [&](bool ok, const char* what, unsigned R, unsigned K) {
        ++checks;
        if (!ok) ++failed, std::printf("FAILED %u x %u: %s\n", R, K, what);
    };
    const unsigned sizes[][2] = {{512, 2048}, {2048, 512}, {1024, 2048}, {640, 2560}, {1280, 2560}, {2560, 640}};
    for (const auto& z : sizes) {
        const unsigned R = z[0], K = z[1];
        std::vector<unsigned char> codes(size_t(R) * K / 2), scales(frag_scale_bytes(R, K));
        bool in = true, once = true, aligned = true;
        for (unsigned r = 0; r < R; ++r)
            for (unsigned cb = 0; cb < K / 2; cb += 4) {
                const auto a = frag_code_word(r, cb, K);
                aligned &= a % 4 == 0;
                if (a + 4 > codes.size()) { in = false; continue; }
                once &= codes[a]++ == 0;
            }
        expect(in, "codes inside the matrix", R, K);
        expect(once && aligned, "one place per code word", R, K);
        in = once = true;
        for (unsigned r = 0; r < R; ++r)
            for (unsigned b = 0; b < K / 16; ++b) {
                const auto a = frag_scale_byte(r, b, K);
                if (a >= scales.size()) { in = false; continue; }
                once &= scales[a]++ == 0;
            }
        expect(in, "scales inside the matrix", R, K);
        expect(once, "one place per scale", R, K);
        expect(scales.size() == size_t(R) / 16 * ((K + 255) / 256) * 256, "size of the scales", R, K);
        if (K % 256 == 0) expect(scales.size() == size_t(R) * K / 16, "no unused bytes when K is a multiple of 256", R, K);
    }
    std::printf("%d checks, %d failed\n", checks, failed);
    return failed != 0;
}
