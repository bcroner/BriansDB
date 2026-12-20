// Round trip for IGDC lossless video: synthetic YUV 4:2:0 clips of several
// sizes (odd ones included) with motion, noise, static and flat content.
#include "video_lossless.hpp"
#include "live_codec.hpp"

#include <cstdio>
#include <random>

int main() {
    std::mt19937 rng(11);
    unsigned tests = 0, failures = 0;
    const unsigned sizes[][3] = {{1, 1, 3}, {2, 3, 2}, {17, 9, 4}, {33, 20, 5}, {64, 48, 6}, {100, 37, 3}};
    for (auto& s : sizes)
        for (int kind = 0; kind < 4; ++kind) {
            const uint32_t w = s[0], h = s[1];
            const auto dims = igdc::video::plane_dims(w, h);
            std::vector<std::array<std::vector<uint8_t>, 3>> frames(s[2]);
            for (size_t f = 0; f < frames.size(); ++f)
                for (int c = 0; c < 3; ++c) {
                    auto& p = frames[f][c];
                    p.resize(size_t(dims[c].w) * dims[c].h);
                    for (uint32_t y = 0; y < dims[c].h; ++y)
                        for (uint32_t x = 0; x < dims[c].w; ++x) {
                            uint8_t v;
                            switch (kind) {
                                case 0: v = uint8_t(rng()); break;                                       // noise
                                case 1: v = uint8_t((x + 3 * f) * 4 + y * 2 + c * 50); break;            // panning
                                case 2: v = uint8_t(x * 3 + y + int(rng() % 5) - 2); break;              // static + noise
                                default: v = uint8_t(128); break;                                        // flat
                            }
                            p[size_t(y) * dims[c].w + x] = v;
                        }
                }
            // modes: IGDC bit planes and maximum compression, each with and without motion; live
            for (int m = 0; m < 5; ++m) {
                ++tests;
                const bool motion = m & 1, cm = m >= 2 && m < 4;
                try {
                    uint32_t dw, dh;
                    bool same;
                    if (m == 4) {
                        std::vector<igdc::live::Yuv> lf(frames.begin(), frames.end());
                        const auto dec = igdc::live::decode_video(igdc::live::encode_video(lf, w, h), dw, dh);
                        same = dec == lf;
                    } else {
                        const auto enc = igdc::video::encode(frames, w, h, motion, cm);
                        same = igdc::video::decode(enc, dw, dh, motion) == frames;
                    }
                    if (dw != w || dh != h || !same) { ++failures; std::printf("FAIL %ux%u kind %d mode %d\n", w, h, kind, m); }
                } catch (const std::exception& e) {
                    ++failures;
                    std::printf("FAIL %ux%u kind %d mode %d: %s\n", w, h, kind, m, e.what());
                }
            }
        }
    std::printf("video: %u tests, %u failures\n", tests, failures);
    return failures ? 1 : 0;
}
