#pragma once

#include <cstdint>
#include <span>
#include <vector>
#include <string_view>

namespace igdc {

enum class StreamType : uint8_t {
    GenericBinary = 0,
    Database      = 1,
    Video4K       = 2,
    TextEnwik     = 3
};

#pragma pack(push, 1)
struct ArchiveHeader {
    char magic[4] = {'I', 'G', 'D', 'C'};
    uint8_t version = 2;
    StreamType type = StreamType::GenericBinary;
    uint64_t original_size = 0;
    uint64_t compressed_size = 0;
};
#pragma pack(pop)

// Core compression & decompression entry points
std::vector<uint8_t> compress(std::span<const uint8_t> input, StreamType type = StreamType::GenericBinary);
std::vector<uint8_t> decompress(std::span<const uint8_t> archive);

} // namespace igdc
