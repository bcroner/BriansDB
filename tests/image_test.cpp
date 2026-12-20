// Round trip for the IGDC image mode (--image): grayscale and RGB images of
// many sizes and contents, plus inputs that are not 8-bit PGM/PPM files.
#include "igdc.hpp"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

static std::vector<uint8_t> pnm(bool rgb, unsigned w, unsigned h, std::mt19937& rng, int kind) {
    std::string hdr = std::string(rgb ? "P6" : "P5") + "\n# test\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> v(hdr.begin(), hdr.end());
    const unsigned c = rgb ? 3 : 1;
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x)
            for (unsigned k = 0; k < c; ++k) {
                uint8_t px;
                switch (kind) {
                    case 0: px = uint8_t(rng()); break;                                   // noise
                    case 1: px = uint8_t(x * 3 + y * 5 + k * 40); break;                  // gradient
                    case 2: px = uint8_t(((x / 4 + y / 4) & 1) ? 230 : 20); break;         // checkerboard
                    case 3: px = uint8_t(x * 2 + y + k * 30 + int(rng() % 7) - 3); break;  // smooth + noise
                    default: px = uint8_t(k == 0 ? 255 : 0); break;                       // flat
                }
                v.push_back(px);
            }
    return v;
}

int main() {
    std::mt19937 rng(7);
    unsigned tests = 0, failures = 0;
    // every image mode: IGDC bit planes, maximum compression, live
    auto check = [&](const std::vector<uint8_t>& in, const char* what) {
        for (auto t : {igdc::StreamType::Image, igdc::StreamType::ImageMax, igdc::StreamType::ImageLive}) {
            ++tests;
            std::vector<uint8_t> out;
            try {
                out = igdc::decompress(igdc::compress(in, t));
            } catch (const std::exception& e) {
                printf("FAIL %s (type %d): %s\n", what, int(t), e.what());
                ++failures;
                continue;
            }
            if (out != in) { printf("FAIL %s (type %d): mismatch\n", what, int(t)); ++failures; }
        }
    };
    const unsigned sizes[][2] = {{1, 1}, {1, 7}, {7, 1}, {2, 2}, {3, 5}, {17, 9}, {64, 64}, {100, 37}, {257, 129}};
    for (auto& s : sizes)
        for (int rgb = 0; rgb < 2; ++rgb)
            for (int kind = 0; kind < 5; ++kind)
                check(pnm(rgb, s[0], s[1], rng, kind), "image");
    std::vector<uint8_t> junk(5000);
    for (auto& b : junk) b = uint8_t(rng());
    check(junk, "random bytes");
    check({}, "empty");
    std::string bad = "P5\n4 4\n65535\n";   // 16-bit images are stored, not modelled
    check(std::vector<uint8_t>(bad.begin(), bad.end()), "16-bit header");
    std::string trunc = "P6\n10 10\n255\nabc";
    check(std::vector<uint8_t>(trunc.begin(), trunc.end()), "truncated raster");
    printf("image mode: %u tests, %u failures\n", tests, failures);
    return failures ? 1 : 0;
}
