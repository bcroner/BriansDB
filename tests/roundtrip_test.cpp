// Lossless round-trip tests for IGDC. Build:
//   g++ -std=c++20 -O2 -Iinclude tests/roundtrip_test.cpp src/igdc_engine.cpp -o roundtrip_test
#include "igdc.hpp"
#include "text_cm_whole.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
using namespace igdc;

static int tests = 0, fails = 0;
static const StreamType kTypes[] = {StreamType::GenericBinary, StreamType::Database,
                                    StreamType::Video4K, StreamType::TextEnwik,
                                    StreamType::Text, StreamType::TextCM, StreamType::TextCMWhole};

static void check(const std::vector<uint8_t>& v, StreamType t, const char* what) {
    ++tests;
    std::vector<uint8_t> d;
    try { d = decompress(compress(v, t)); } catch (const std::exception& e) {
        ++fails; std::printf("EXCEPTION %s n=%zu type=%d: %s\n", what, v.size(), int(t), e.what()); return;
    }
    if (d != v) { ++fails; if (fails < 20) std::printf("MISMATCH %s n=%zu type=%d\n", what, v.size(), int(t)); }
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    for (auto t : kTypes) check({}, t, "empty");
    for (auto t : kTypes) for (int a = 0; a < 256; ++a) check({uint8_t(a)}, t, "1-byte");
    for (auto t : kTypes) for (int a = 0; a < 256; ++a) for (int b = 0; b < 256; ++b)
        check({uint8_t(a), uint8_t(b)}, t, "2-byte");
    std::printf("exhaustive 0-2 byte inputs: %d tests, %d failures\n", tests, fails);

    std::mt19937 rng(12345);
    const std::string words = "<page> the of and [[Category: '''bold''' {{cite web | url=http://www. }} == History == ";
    for (size_t n : {3, 5, 7, 9, 15, 17, 31, 33, 63, 65, 100, 255, 257, 1000, 4096, 10000, 65536, 70000}) {
        for (int kind = 0; kind < 6; ++kind) {
            std::vector<uint8_t> v(n);
            for (size_t i = 0; i < n; ++i) {
                switch (kind) {
                    case 0: v[i] = uint8_t(rng()); break;                       // random
                    case 1: v[i] = 0; break;                                    // zeros
                    case 2: v[i] = 0xFF; break;                                 // ones
                    case 3: v[i] = uint8_t(words[i % words.size()]); break;     // markup text
                    case 4: v[i] = (rng() % 16 == 0) ? uint8_t(rng()) : 0; break; // sparse
                    case 5: v[i] = uint8_t(i / 37 + (rng() % 3)); break;        // slow ramp
                }
            }
            for (auto t : kTypes) check(v, t, "pattern");
        }
    }
    // TextCMWhole split into blocks when one block would exceed the memory
    // budget (5 bytes per byte): 3 MB of markup at a 6 MB budget -> 3 blocks
    {
        std::mt19937 rng(9);
        const char* words[] = {"<page>", "the ", "[[link]]", "&quot;", "of ", "{{cite}}", "\n", "and "};
        std::vector<uint8_t> v;
        while (v.size() < 3000000) { const char* w = words[rng() % 8]; v.insert(v.end(), w, w + std::strlen(w)); }
        const size_t blk = igdc::text_cm_whole::choose_block(v.size(), 6000000);
        const auto a = igdc::text_cm_whole::compress(v, 6000000);
        const auto b = igdc::text_cm_whole::decompress(a);
        ++tests;
        if (b != v || blk >= v.size()) { ++fails; std::printf("FAIL: TextCMWhole split into blocks\n"); }
        else std::printf("TextCMWhole split: %zu bytes in blocks of %zu -> %zu bytes\n", v.size(), blk, a.size());
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("total: %d tests, %d failures, %.1f s\n", tests, fails, s);
    return fails ? 1 : 0;
}
