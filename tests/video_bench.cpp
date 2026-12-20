// Lossless video benchmark: video_bench <file.yuv> <width> <height> <frames> [nomotion] [max]
// max: context-model residual coder (maximum-compression mode)
// live: live mode (live_codec.hpp); live1: live mode on one thread
// Encodes raw planar YUV 4:2:0 frames with IGDC video, decodes, and checks
// every frame is bit-identical.
#include "video_lossless.hpp"
#include "live_codec.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: video_bench file.yuv w h frames [nomotion]\n"); return 2; }
    const uint32_t w = uint32_t(std::stoul(argv[2])), h = uint32_t(std::stoul(argv[3]));
    const size_t nf = std::stoul(argv[4]);
    bool motion = true, cm = false, live = false;
    unsigned threads = igdc::live::default_threads();
    for (int a = 5; a < argc; ++a) {
        const std::string s = argv[a];
        if (s == "nomotion") motion = false;
        if (s == "max") cm = true;
        if (s == "live") live = true;
        if (s == "live1") { live = true; threads = 1; }
    }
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
    if (live) {
        auto t0 = std::chrono::steady_clock::now();
        const auto enc = igdc::live::encode_video(frames, w, h, threads);
        auto t1 = std::chrono::steady_clock::now();
        uint32_t dw = 0, dh = 0;
        const auto dec = igdc::live::decode_video(enc, dw, dh, threads);
        auto t2 = std::chrono::steady_clock::now();
        bool ok = dw == w && dh == h && dec.size() == frames.size();
        for (size_t f = 0; ok && f < frames.size(); ++f) for (int c = 0; c < 3; ++c) ok = ok && dec[f][c] == frames[f][c];
        const double te = std::chrono::duration<double>(t1 - t0).count(), td = std::chrono::duration<double>(t2 - t1).count();
        std::printf("raw %zu  live %zu (%.2f%%)  encode %.3fs (%.1f fps)  decode %.3fs (%.1f fps)  threads %u  lossless %s\n", raw, enc.size(),
                    100.0 * double(enc.size()) / double(raw), te, double(nf) / te, td, double(nf) / td, threads, ok ? "yes" : "NO");
        return ok ? 0 : 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    const auto enc = igdc::video::encode(frames, w, h, motion, cm);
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
