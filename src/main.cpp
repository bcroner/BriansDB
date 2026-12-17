#include "igdc.hpp"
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
    if (size > 0) {
        file.read(reinterpret_cast<char*>(buffer.data()), size);
    }
    return buffer;
}

void write_file(const std::string& path, std::span<const uint8_t> data) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Failed to write file: " + path);
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

igdc::StreamType parse_stream_type(std::string_view flag) {
    if (flag == "--db") return igdc::StreamType::Database;
    if (flag == "--video4k") return igdc::StreamType::Video4K;
    if (flag == "--enwik") return igdc::StreamType::TextEnwik;
    return igdc::StreamType::GenericBinary;
}

const char* stream_type_name(igdc::StreamType type) {
    switch (type) {
        case igdc::StreamType::Database: return "Database (Columnar+Delta)";
        case igdc::StreamType::Video4K:  return "Video4K (YCoCg-R+Spatial)";
        case igdc::StreamType::TextEnwik:return "Text (Enwik)";
        default:                         return "GenericBinary";
    }
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cout << "IGDC - I'm Going To Disneyland Compression (BriansDB)\n"
                  << "Usage:\n"
                  << "  igdc c <input_file> <output.igdc> [--db|--video4k|--enwik]\n"
                  << "  igdc d <input.igdc> <output_file>\n"
                  << "  igdc b <input_file> [--db|--video4k|--enwik]\n";
        return 1;
    }

    const std::string mode = argv[1];
    try {
        if (mode == "c") {
            if (argc < 4) throw std::runtime_error("Missing output path for compress mode");
            igdc::StreamType type = (argc >= 5) ? parse_stream_type(argv[4]) : igdc::StreamType::GenericBinary;
            auto input = read_file(argv[2]);
            auto compressed = igdc::compress(input, type);
            write_file(argv[3], compressed);
            std::cout << "[" << stream_type_name(type) << "] Compressed "
                      << input.size() << " -> " << compressed.size() << " bytes\n";
        } else if (mode == "d") {
            if (argc < 4) throw std::runtime_error("Missing output path for decompress mode");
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
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
