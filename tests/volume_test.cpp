// Lossless round-trip tests for the IGDC volume codec (3D/4D):
//   volume_test                       random and edge-case volumes
//   volume_test file w h d frames ch [live]  benchmark on a raw file (maximum or live mode)
#include "volume_codec.hpp"
#include "live_codec.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
int main(int argc, char** argv) {
    if (argc >= 7) {
        const uint32_t w = std::stoul(argv[2]), h = std::stoul(argv[3]), d = std::stoul(argv[4]), f = std::stoul(argv[5]), ch = std::stoul(argv[6]);
        std::ifstream in(argv[1], std::ios::binary);
        std::vector<uint8_t> raw(size_t(w) * h * d * f * ch);
        in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
        if (!in) { std::fprintf(stderr, "short file\n"); return 2; }
        const bool live = argc > 7 && std::string(argv[7]) == "live";
        auto t0 = std::chrono::steady_clock::now();
        const auto enc = live ? igdc::live::encode_volume(raw, w, h, d, f, ch) : igdc::volume::encode(raw, w, h, d, f, ch);
        auto t1 = std::chrono::steady_clock::now();
        uint32_t a, b, c, e, g;
        const auto dec = live ? igdc::live::decode_volume(enc, a, b, c, e, g) : igdc::volume::decode(enc, a, b, c, e, g);
        auto t2 = std::chrono::steady_clock::now();
        std::printf("%s: raw %zu  stream %zu (%.2f%%)  encode %.2fs  decode %.2fs  lossless %s\n", live ? "live" : "maximum", raw.size(), enc.size(),
                    100.0 * double(enc.size()) / double(raw.size()), std::chrono::duration<double>(t1 - t0).count(),
                    std::chrono::duration<double>(t2 - t1).count(), dec == raw ? "yes" : "NO");
        return dec == raw ? 0 : 1;
    }
    std::mt19937 rng(7);
    int tests = 0, fails = 0;
    for (uint32_t w : {1u, 2u, 5u, 16u})
        for (uint32_t h : {1u, 3u, 8u})
            for (uint32_t d : {1u, 2u, 7u})
                for (uint32_t f : {1u, 3u})
                    for (uint32_t ch : {1u, 3u, 4u})
                        for (int kind = 0; kind < 3; ++kind) {
                            std::vector<uint8_t> raw(size_t(w) * h * d * f * ch);
                            for (size_t i = 0; i < raw.size(); ++i)
                                raw[i] = kind == 0 ? uint8_t(rng()) : kind == 1 ? uint8_t(i * 7 / 5) : uint8_t((i / ch) % 9 == 0 ? 200 : 10);
                            uint32_t a, b, c, e, g;
                            for (int live = 0; live < 2; ++live) {
                                ++tests;
                                try {
                                    const auto dec = live ? igdc::live::decode_volume(igdc::live::encode_volume(raw, w, h, d, f, ch), a, b, c, e, g)
                                                          : igdc::volume::decode(igdc::volume::encode(raw, w, h, d, f, ch), a, b, c, e, g);
                                    if (dec != raw || a != w || b != h || c != d || e != f || g != ch) { ++fails; std::printf("MISMATCH %u %u %u %u %u %d live %d\n", w, h, d, f, ch, kind, live); }
                                } catch (const std::exception& ex) { ++fails; std::printf("EXCEPTION %s\n", ex.what()); }
                            }
                        }
    std::printf("volume: %d tests, %d failures\n", tests, fails);
    return fails ? 1 : 0;
}
