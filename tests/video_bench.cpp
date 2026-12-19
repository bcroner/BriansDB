// Lossless video benchmark: video_bench <file.yuv> <width> <height> <frames> [nomotion]
// Encodes raw planar YUV 4:2:0 frames with IGDC video, decodes, and checks
// every frame is bit-identical.
#include "video_lossless.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: video_bench file.yuv w h frames [nomotion]\n"); return 2; }
    const uint32_t w = uint32_t(std::stoul(argv[2])), h = uint32_t(std::stoul(argv[3]));
    const size_t nf = std::stoul(argv[4]);
    const bool motion = !(argc > 5 && std::string(argv[5]) == "nomotion");
    const auto dims = igdc::video::plane_dims(w, h);
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<std::array<std::vector<uint8_t>, 3>> frames(nf);
    size_t raw = 0;
    for (auto& fr : frames)
        for (int c = 0; c < 3; ++c) {
            fr[c].resize(size_t(dims[c].w) * dims[c].h);
            in.read(reinterpret_cast<char*>(fr[c].data()), std::streamsize(fr[c].size()));
            raw += fr[c].size();
        }
    if (!in) { std::fprintf(stderr, "short file\n"); return 2; }
    auto t0 = std::chrono::steady_clock::now();
    const auto enc = igdc::video::encode(frames, w, h, motion);
    auto t1 = std::chrono::steady_clock::now();
    uint32_t dw = 0, dh = 0;
    const auto dec = igdc::video::decode(enc, dw, dh, motion);
    auto t2 = std::chrono::steady_clock::now();
    const bool ok = dw == w && dh == h && dec == frames;
    std::printf("raw %zu  igdc %zu (%.2f%%)  encode %.1fs  decode %.1fs  lossless %s\n", raw, enc.size(),
                100.0 * double(enc.size()) / double(raw), std::chrono::duration<double>(t1 - t0).count(),
                std::chrono::duration<double>(t2 - t1).count(), ok ? "yes" : "NO");
    // which prediction each plane used
    return ok ? 0 : 1;
}
