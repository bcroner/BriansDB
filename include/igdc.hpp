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
    TextEnwik     = 3,
    Image         = 4,  // 8-bit PGM/PPM, see image_codec.hpp
    Text          = 5,  // text front end with a stored sort block size (default 16 MiB)
    TextCM        = 6,  // same front end, ranks coded by a context model (text_cm.hpp)
    ImageMax      = 7,  // image mode with the context-model residual coder (archives are type Image)
    ImageLive     = 8,  // live (fast, integer-only) image mode, live_codec.hpp
    TextCMWhole   = 9   // TextCM with the whole input as one BWT block (libsais), text_cm_whole.hpp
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

// Optional modelling hints for the fix-up coder. The same hint must be given to
// decompress. row_bits: bits per row for 2-D data (0 = none). side: one value
// 0..3 per bit position, known to the decoder in advance (empty = none).
struct CodingHint {
    uint32_t row_bits = 0;
    std::span<const uint8_t> side{};
};

// Core compression & decompression entry points
std::vector<uint8_t> compress(std::span<const uint8_t> input, StreamType type = StreamType::GenericBinary);
std::vector<uint8_t> decompress(std::span<const uint8_t> archive);
std::vector<uint8_t> compress(std::span<const uint8_t> input, StreamType type, const CodingHint& hint);
std::vector<uint8_t> decompress(std::span<const uint8_t> archive, const CodingHint& hint);

} // namespace igdc
