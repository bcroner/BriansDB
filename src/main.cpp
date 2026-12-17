#include "igdc.hpp"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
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

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cout << "IGDC - I'm Going To Disneyland Compression (BriansDB)\n"
                  << "Usage:\n"
                  << "  igdc c <input_file> <output.igdc>   (Compress)\n"
                  << "  igdc d <input.igdc> <output_file>   (Decompress)\n"
                  << "  igdc b <input_file>                 (Benchmark & Verify Lossless)\n";
        return 1;
    }

    const std::string mode = argv[1];
    try {
        if (mode == "c") {
            auto input = read_file(argv[2]);
            auto compressed = igdc::compress(input);
            write_file(argv[3], compressed);
            std::cout << "Compressed " << input.size() << " -> " << compressed.size() << " bytes\n";
        } else if (mode == "d") {
            auto archive = read_file(argv[2]);
            auto restored = igdc::decompress(archive);
            write_file(argv[3], restored);
            std::cout << "Decompressed " << archive.size() << " -> " << restored.size() << " bytes\n";
        } else if (mode == "b") {
            auto input = read_file(argv[2]);
            
            auto t0 = std::chrono::high_resolution_clock::now();
            auto compressed = igdc::compress(input);
            auto t1 = std::chrono::high_resolution_clock::now();
            auto restored = igdc::decompress(compressed);
            auto t2 = std::chrono::high_resolution_clock::now();

            bool lossless = (input.size() == restored.size()) &&
                            (std::memcmp(input.data(), restored.data(), input.size()) == 0);

            double comp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double decomp_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            double ratio = input.empty() ? 1.0 : static_cast<double>(input.size()) / compressed.size();

            std::cout << "Original:     " << input.size() << " bytes\n"
                      << "Compressed:   " << compressed.size() << " bytes (" << ratio << "x)\n"
                      << "Compress:     " << comp_ms << " ms\n"
                      << "Decompress:   " << decomp_ms << " ms\n"
                      << "Verification: " << (lossless ? "PASS (100% Lossless)" : "FAIL (Mismatch!)") << "\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
