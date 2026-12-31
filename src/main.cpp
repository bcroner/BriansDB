#include "sql_cli.hpp"
#include "igdc.hpp"
#include "media_db.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Failed to open file: " + path);
    auto size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<uint8_t> buffer(static_cast<size_t>(size));
    if (size > 0) file.read(reinterpret_cast<char*>(buffer.data()), size);
    return buffer;
}

void write_file(const std::string& path, std::span<const uint8_t> data) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Failed to write file: " + path);
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    file.close();
    if (!file) throw std::runtime_error("Failed to write file: " + path);
}

igdc::StreamType parse_stream_type(std::string_view flag) {
    if (flag == "--db") return igdc::StreamType::Database;
    if (flag == "--video4k") return igdc::StreamType::Video4K;
    if (flag == "--enwik") return igdc::StreamType::TextEnwik;
    if (flag == "--image") return igdc::StreamType::Image;
    if (flag == "--text") return igdc::StreamType::Text;
    if (flag == "--text-cm") return igdc::StreamType::TextCM;
    if (flag == "--text-whole") return igdc::StreamType::TextCMWhole;
    if (flag == "--image-max") return igdc::StreamType::ImageMax;
    if (flag == "--image-live") return igdc::StreamType::ImageLive;
    throw std::runtime_error("Unknown option: " + std::string(flag));
}

const char* stream_type_name(igdc::StreamType type) {
    switch (type) {
        case igdc::StreamType::Database: return "Database (Columnar+Delta)";
        case igdc::StreamType::Video4K:  return "Video4K (YCoCg-R+Spatial)";
        case igdc::StreamType::TextEnwik:return "Text (Enwik)";
        case igdc::StreamType::Image:    return "Image (MED predict + bit planes)";
        case igdc::StreamType::Text:     return "Text (16 MiB BWT blocks + IGDC)";
        case igdc::StreamType::TextCM:   return "Text (16 MiB BWT blocks + context-model ranks)";
        case igdc::StreamType::TextCMWhole: return "Text (whole input as one BWT block + context-model ranks)";
        case igdc::StreamType::ImageMax: return "Image, maximum compression (context-model residuals)";
        case igdc::StreamType::ImageLive: return "Image, live mode (striped Golomb-Rice)";
        default:                         return "GenericBinary";
    }
}

int run_media_demo() {
    igdc::MultimodalDB db;

    // 1. Insert 2D Image (32x32 RGB)
    std::vector<uint8_t> img(32 * 32 * 3, 60);
    auto id_img = db.insert("disneyland_castle_2d", igdc::MediaKind::Image2D, {32, 32, 1, 1, 3}, img, 15.0f);

    // 2. Insert 2D Video (16x16 RGB, 6 frames)
    std::vector<uint8_t> vid(16 * 16 * 6 * 3, 100);
    vid[16 * 16 * 3 + 10] = 220;
    auto id_vid = db.insert("parade_video_gop", igdc::MediaKind::Video2D, {16, 16, 1, 6, 3}, vid, 15.0f);

    // 3. Insert 3D Volume (8x8x8 RGBA)
    std::vector<uint8_t> vol3d(8 * 8 * 8 * 4, 180);
    auto id_3d = db.insert("matterhorn_3d", igdc::MediaKind::Scene3D, {8, 8, 8, 1, 4}, vol3d, 20.0f);

    // 4. Insert 4D Spatiotemporal Sequence (8x8x8x2 RGBA)
    std::vector<uint8_t> vol4d(8 * 8 * 8 * 2 * 4, 90);
    auto id_4d = db.insert("fireworks_4d", igdc::MediaKind::Scene4D, {8, 8, 8, 2, 4}, vol4d, 20.0f);

    // Save & reload .bdb database
    db.save_db("briansdb_snapshot.bdb");
    igdc::MultimodalDB reloaded;
    reloaded.load_db("briansdb_snapshot.bdb");

    // Test all 4 cross-modal geometric searches:
    // (A) Image -> Image
    auto hit_img2img = reloaded.search_2d(reloaded.get_record(0).index_2d, false);
    // (B) Image -> Video (single frame query sliding across video frames)
    auto hit_img2vid = reloaded.search_2d(reloaded.get_record(0).index_2d, true);
    // (C) Video Clip -> Video (multi-frame clip sliding across video frames)
    auto hit_vid2vid = reloaded.search_2d(reloaded.get_record(1).index_2d, true);
    // (D) 3D/4D Clip -> 3D/4D Space
    auto hit_4d24d   = reloaded.search_3d4d(reloaded.get_record(3).index_3d4d);

    auto clip_img = reloaded.extract_clip_igdc(id_img, {4, 20, 4, 20, 0, 1, 0, 1});
    auto clip_vid = reloaded.extract_clip_igdc(id_vid, {0, 8, 0, 8, 0, 1, 0, 4});
    auto clip_3d  = reloaded.extract_clip_igdc(id_3d,  {1, 5, 1, 5, 1, 5, 0, 1});
    auto clip_4d  = reloaded.extract_clip_igdc(id_4d,  {2, 6, 2, 6, 2, 6, 0, 2});

    std::cout << "BriansDB (.bdb) Reloaded: " << reloaded.size() << " assets\n"
              << "  [1] Image->Image Top:     " << hit_img2img.front().label
              << " (score=" << hit_img2img.front().score << ")\n"
              << "  [2] Image->Video Top:     " << hit_img2vid.front().label
              << " @ frame " << hit_img2vid.front().matched_frame_offset
              << " (score=" << hit_img2vid.front().score << ")\n"
              << "  [3] VideoClip->Video Top: " << hit_vid2vid.front().label
              << " @ frame " << hit_vid2vid.front().matched_frame_offset
              << " (score=" << hit_vid2vid.front().score << ")\n"
              << "  [4] 3D/4DClip->4D Top:    " << hit_4d24d.front().label
              << " @ frame " << hit_4d24d.front().matched_frame_offset
              << " (score=" << hit_4d24d.front().score << ")\n"
              << "Clips -> Img: " << clip_img.size() << "B | Vid: " << clip_vid.size()
              << "B | 3D: " << clip_3d.size() << "B | 4D: " << clip_4d.size() << "B\n";
    return 0;
}

} // namespace

// Raw video (planar YUV 4:2:0) and volume commands. Their dimensions are not
// in the raw file, so they are given on the command line.
//   video archive: "IGV1" | uint8 flags (bit 0 motion compensation) | IGDV, IGDX or IGDL stream
int run_media_command(const std::string& mode, int argc, char* argv[]) {
    auto has = [&](const char* f) { for (int a = 2; a < argc; ++a) if (std::string_view(argv[a]) == f) return true; return false; };
    auto pick = [&]() { return has("--live") ? 2 : has("--standard") ? 0 : 1; };   // default: maximum
    const char* mode_name[] = {"standard", "maximum", "live"};
    if (mode == "vc") {
        if (argc < 6) throw std::runtime_error("usage: igdc vc <in.yuv> <out> <width> <height> [--max|--live|--standard] [--nomotion]");
        const uint32_t w = uint32_t(std::stoul(argv[4])), h = uint32_t(std::stoul(argv[5]));
        const auto raw = read_file(argv[2]);
        const auto d = igdc::video::plane_dims(w, h);
        const size_t fb = size_t(d[0].w) * d[0].h + 2 * size_t(d[1].w) * d[1].h;
        if (fb == 0 || raw.empty() || raw.size() % fb) throw std::runtime_error("file size is not a whole number of YUV 4:2:0 frames");
        const size_t nf = raw.size() / fb;
        std::vector<std::array<std::vector<uint8_t>, 3>> frames(nf);
        for (size_t f = 0, at = 0; f < nf; ++f)
            for (int c = 0; c < 3; ++c) {
                const size_t n = size_t(d[c].w) * d[c].h;
                frames[f][c].assign(raw.begin() + std::ptrdiff_t(at), raw.begin() + std::ptrdiff_t(at + n));
                at += n;
            }
        const int m = pick();
        const bool motion = !has("--nomotion");
        std::vector<uint8_t> out = {'I', 'G', 'V', '1', uint8_t(motion ? 1 : 0)};
        const auto s = m == 2 ? igdc::live::encode_video(frames, w, h) : igdc::video::encode(frames, w, h, motion, m == 1);
        out.insert(out.end(), s.begin(), s.end());
        write_file(argv[3], out);
        std::cout << "[Video, " << mode_name[m] << "] " << nf << " frames, " << raw.size() << " -> " << out.size() << " bytes\n";
        return 0;
    }
    if (mode == "vd") {
        if (argc < 4) throw std::runtime_error("usage: igdc vd <in> <out.yuv>");
        const auto in = read_file(argv[2]);
        if (in.size() < 9 || std::memcmp(in.data(), "IGV1", 4) != 0) throw std::runtime_error("not an igdc video archive");
        const bool motion = in[4] & 1;
        const std::span<const uint8_t> s(in.data() + 5, in.size() - 5);
        uint32_t w = 0, h = 0;
        std::vector<std::array<std::vector<uint8_t>, 3>> frames;
        if (std::memcmp(s.data(), "IGDL", 4) == 0) frames = igdc::live::decode_video(s, w, h);
        else frames = igdc::video::decode(s, w, h, motion);
        std::vector<uint8_t> raw;
        for (auto& f : frames) for (auto& p : f) raw.insert(raw.end(), p.begin(), p.end());
        write_file(argv[3], raw);
        std::cout << "Decompressed " << frames.size() << " frames of " << w << "x" << h << ", " << raw.size() << " bytes\n";
        return 0;
    }
    if (mode == "sc") {
        if (argc < 9) throw std::runtime_error("usage: igdc sc <in.raw> <out> <width> <height> <depth> <frames> <channels> [--max|--live]");
        uint32_t v[5];
        for (int i = 0; i < 5; ++i) v[i] = uint32_t(std::stoul(argv[4 + i]));
        const auto raw = read_file(argv[2]);
        const int m = has("--live") ? 2 : 1;
        const auto out = m == 2 ? igdc::live::encode_volume(raw, v[0], v[1], v[2], v[3], v[4])
                                : igdc::volume::encode(raw, v[0], v[1], v[2], v[3], v[4]);
        write_file(argv[3], out);
        std::cout << "[Volume, " << mode_name[m] << "] " << raw.size() << " -> " << out.size() << " bytes\n";
        return 0;
    }
    if (mode == "sd") {
        if (argc < 4) throw std::runtime_error("usage: igdc sd <in> <out.raw>");
        const auto in = read_file(argv[2]);
        uint32_t w, h, d, f, ch;
        const auto raw = igdc::volume::is_volume_stream(in) ? igdc::volume::decode(in, w, h, d, f, ch)
                                                            : igdc::live::decode_volume(in, w, h, d, f, ch);
        write_file(argv[3], raw);
        std::cout << "Decompressed " << w << "x" << h << "x" << d << ", " << f << " frame(s), " << ch << " channel(s): "
                  << raw.size() << " bytes\n";
        return 0;
    }
    return -1;
}

int main(int argc, char* argv[]) {
    if (argc >= 2 && std::string_view(argv[1]) == "sql") {
        return briansdb::sql::run_sql_cli(argc, argv);
    }

    if (argc >= 2 && std::string_view(argv[1]) == "demo-media") {
        try {
            return run_media_demo();
        } catch (const std::exception& ex) {
            std::cerr << "Error: " << ex.what() << "\n";
            return 1;
        }
    }
    if (argc < 3) {
        std::cout << "IGDC - I'm Going To Disneyland Compression (BriansDB)\n"
                  << "Usage:\n"
                  << "  igdc c <input_file> <output.igdc> [--db|--video4k|--enwik|--text|--text-cm|--text-whole|--image|--image-max|--image-live]\n"
                  << "  igdc d <input.igdc> <output_file>\n"
                  << "  igdc b <input_file> [--db|--video4k|--enwik|--text|--text-cm|--text-whole|--image|--image-max|--image-live]\n"
                  << "  igdc vc <in.yuv> <out> <width> <height> [--max|--live|--standard] [--nomotion]   raw YUV 4:2:0 video\n"
                  << "  igdc vd <in> <out.yuv>\n"
                  << "  igdc sc <in.raw> <out> <width> <height> <depth> <frames> <channels> [--max|--live]   3D/4D volume\n"
                  << "  igdc sd <in> <out.raw>\n"
                  << briansdb::sql::sql_usage()
                  << "  igdc demo-media\n";
        return 1;
    }

    const std::string mode = argv[1];
    try {
        if (mode == "vc" || mode == "vd" || mode == "sc" || mode == "sd") return run_media_command(mode, argc, argv);
        if (mode == "c") {
            if (argc < 4) throw std::runtime_error("Missing output path");
            igdc::StreamType type = (argc >= 5) ? parse_stream_type(argv[4]) : igdc::StreamType::GenericBinary;
            auto input = read_file(argv[2]);
            auto compressed = igdc::compress(input, type);
            write_file(argv[3], compressed);
            std::cout << "[" << stream_type_name(type) << "] Compressed "
                      << input.size() << " -> " << compressed.size() << " bytes\n";
        } else if (mode == "d") {
            if (argc < 4) throw std::runtime_error("Missing output path");
            auto archive = read_file(argv[2]);
            auto restored = igdc::decompress(archive);
            write_file(argv[3], restored);
            std::cout << "Decompressed " << archive.size() << " -> " << restored.size() << " bytes\n";
        } else if (mode == "b") {
            igdc::StreamType type = (argc >= 4) ? parse_stream_type(argv[3]) : igdc::StreamType::GenericBinary;
            auto input = read_file(argv[2]);
            auto t0 = std::chrono::high_resolution_clock::now();
            auto compressed = igdc::compress(input, type);
            auto t1 = std::chrono::high_resolution_clock::now();
            auto restored = igdc::decompress(compressed);
            auto t2 = std::chrono::high_resolution_clock::now();

            bool lossless = (input.size() == restored.size()) &&
                            (std::memcmp(input.data(), restored.data(), input.size()) == 0);
            double comp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double decomp_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            double ratio = input.empty() ? 1.0 : static_cast<double>(input.size()) / compressed.size();

            std::cout << "Mode:         " << stream_type_name(type) << "\n"
                      << "Original:     " << input.size() << " bytes\n"
                      << "Compressed:   " << compressed.size() << " bytes (" << ratio << "x)\n"
                      << "Compress:     " << comp_ms << " ms\n"
                      << "Decompress:   " << decomp_ms << " ms\n"
                      << "Verification: " << (lossless ? "PASS (100% Lossless)" : "FAIL (Mismatch!)") << "\n";
            if (!lossless) return 2;
        } else {
            throw std::runtime_error("Unknown command: " + mode + " (run igdc without arguments for help)");
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
