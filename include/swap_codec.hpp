#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace igdc {

struct BitWriter {
    std::vector<uint8_t> bytes;
    uint64_t bit_pos = 0;

    void write_bit(uint32_t bit) {
        const size_t byte_idx = static_cast<size_t>(bit_pos >> 3);
        if (byte_idx >= bytes.size()) {
            bytes.push_back(0);
        }
        if (bit & 1U) {
            bytes[byte_idx] |= static_cast<uint8_t>(1U << (bit_pos & 7ULL));
        }
        ++bit_pos;
    }

    void write(uint32_t value, uint32_t num_bits) {
        for (uint32_t i = 0; i < num_bits; ++i) {
            write_bit((value >> i) & 1U);
        }
    }

    void write_gamma(uint64_t val) {
        const uint32_t len = static_cast<uint32_t>(std::bit_width(val));
        for (uint32_t i = 1; i < len; ++i) {
            write_bit(0);
        }
        for (uint32_t i = len; i > 0; --i) {
            write_bit(static_cast<uint32_t>((val >> (i - 1U)) & 1ULL));
        }
    }
};

struct BitReader {
    std::span<const uint8_t> bytes;
    uint64_t bit_pos = 0;

    uint32_t read_bit() {
        const size_t byte_idx = static_cast<size_t>(bit_pos >> 3);
        if (byte_idx >= bytes.size()) {
            throw std::runtime_error("IGDC archive truncated while reading bitstream");
        }
        const uint32_t bit = (bytes[byte_idx] >> (bit_pos & 7ULL)) & 1U;
        ++bit_pos;
        return bit;
    }

    uint32_t read(uint32_t num_bits) {
        uint32_t value = 0;
        for (uint32_t i = 0; i < num_bits; ++i) {
            value |= (read_bit() << i);
        }
        return value;
    }

    uint64_t read_gamma() {
        uint32_t zeros = 0;
        while (read_bit() == 0) {
            ++zeros;
            if (zeros > 62U) {
                throw std::runtime_error("Corrupt Elias-Gamma code in IGDC stream");
            }
        }
        uint64_t val = 1ULL;
        for (uint32_t i = 0; i < zeros; ++i) {
            val = (val << 1ULL) | static_cast<uint64_t>(read_bit());
        }
        return val;
    }
};

inline uint64_t zigzag_encode(int64_t n) {
    return (static_cast<uint64_t>(n) << 1ULL) ^ static_cast<uint64_t>(n >> 63);
}

inline int64_t zigzag_decode(uint64_t u) {
    return static_cast<int64_t>((u >> 1ULL) ^ (~(u & 1ULL) + 1ULL));
}

inline std::vector<uint8_t> encode_swaps_entropy(const std::vector<std::vector<uint32_t>>& level_swaps) {
    BitWriter writer;
    for (const auto& swaps : level_swaps) {
        if (swaps.empty()) continue;

        std::vector<int64_t> deltas(swaps.size());
        int64_t prev = 0;
        for (size_t i = 0; i < swaps.size(); ++i) {
            const int64_t cur = static_cast<int64_t>(swaps[i]);
            deltas[i] = cur - prev;
            prev = cur;
        }

        size_t idx = 0;
        while (idx < deltas.size()) {
            const int64_t d = deltas[idx];
            uint64_t run = 1;
            while (idx + run < deltas.size() && deltas[idx + run] == d) {
                ++run;
            }
            writer.write_gamma(run);
            writer.write_gamma(zigzag_encode(d) + 1ULL);
            idx += static_cast<size_t>(run);
        }
    }
    return writer.bytes;
}

inline std::vector<std::vector<uint32_t>> decode_swaps_entropy(std::span<const uint8_t> stream,
                                                               const std::vector<uint32_t>& counts) {
    BitReader reader{stream, 0};
    std::vector<std::vector<uint32_t>> level_swaps(counts.size());

    for (size_t level_idx = 0; level_idx < counts.size(); ++level_idx) {
        const uint32_t target_count = counts[level_idx];
        if (target_count == 0) continue;

        level_swaps[level_idx].reserve(std::min<size_t>(target_count, stream.size() * 8));
        int64_t acc = 0;
        uint32_t decoded = 0;

        while (decoded < target_count) {
            const uint64_t run = reader.read_gamma();
            const uint64_t zz  = reader.read_gamma() - 1ULL;
            const int64_t delta = zigzag_decode(zz);

            for (uint64_t r = 0; r < run && decoded < target_count; ++r) {
                acc += delta;
                level_swaps[level_idx].push_back(static_cast<uint32_t>(acc));
                ++decoded;
            }
        }
    }
    return level_swaps;
}

} // namespace igdc
